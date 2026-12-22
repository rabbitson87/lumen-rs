//! What keeps the accept loop alive.
//!
//! `main` used to read `server.accept().await?`. `atomic_http` returns an error
//! for every failed accept, including the ordinary ones — the process that
//! connected gave up before it was accepted, or the process is out of file
//! descriptors — and the `?` turned that error into the return of `main`: the
//! whole server, model and all, exited with status 1 and a one-line message
//! nobody saw. A desktop app hands its child macOS's default limit of 256 open
//! files, and each client connection, mapped shard and pack file takes one.
//!
//! Two parts, both on the way in: [`next_connection`] makes a failed accept a
//! pause instead of the end, and [`raise_open_file_limit`] gives the loop room
//! so that failure is rare.

use std::fmt::Display;
use std::future::Future;
use std::time::Duration;

/// Pause after the first failed accept; doubles each time it fails again in a row.
const FIRST_PAUSE: Duration = Duration::from_millis(50);
/// A failure that persists is retried at this pace.
const LONGEST_PAUSE: Duration = Duration::from_secs(2);

/// How long to wait before asking again, after `failures` accepts in a row have failed.
///
/// Never zero: a listener that fails at once, every time, must not spin.
pub fn accept_pause(failures: u32) -> Duration {
    let doublings = failures.saturating_sub(1).min(16);
    FIRST_PAUSE
        .saturating_mul(1 << doublings)
        .min(LONGEST_PAUSE)
}

/// The next connection from `accept`, or `None` once the failure has been logged and waited out.
///
/// A failed accept is the listener's problem, not the server's: it is reported on stderr (the
/// desktop app shows it) and the caller asks again. `failures` counts the ones in a row and is
/// reset by a success.
pub async fn next_connection<T, E: Display>(
    accept: impl Future<Output = Result<T, E>>,
    failures: &mut u32,
) -> Option<T> {
    match accept.await {
        Ok(connection) => {
            *failures = 0;
            Some(connection)
        }
        Err(e) => {
            *failures = failures.saturating_add(1);
            let pause = accept_pause(*failures);
            eprintln!(
                "[serve] accept failed ({e}); {failures} in a row, trying again in {} ms",
                pause.as_millis()
            );
            tokio::time::sleep(pause).await;
            None
        }
    }
}

/// Open files to ask for. Every client connection, mapped shard and expert-pack file takes one.
/// 10,240 is what macOS's `setrlimit` accepts without a sysctl (`OPEN_MAX`).
pub const WANTED_OPEN_FILES: u64 = 10_240;

/// The soft limit to set, or `None` when the current one already covers `wanted`.
///
/// Never above `hard`: the hard limit is the most an unprivileged process may ask for.
pub fn open_files_to_ask_for(soft: u64, hard: u64, wanted: u64) -> Option<u64> {
    let target = wanted.min(hard);
    (target > soft).then_some(target)
}

/// Raise the soft open-file limit to [`WANTED_OPEN_FILES`] (or the hard limit, if that is lower).
///
/// Says what it did on stderr; failing is a warning, not an error — the server still runs, with
/// the limit it was given.
#[cfg(unix)]
pub fn raise_open_file_limit() {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid, writable `rlimit` for the duration of the call.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        eprintln!(
            "[serve] WARN could not read the open-file limit: {}",
            std::io::Error::last_os_error()
        );
        return;
    }
    // `rlim_t` is `u64` on macOS and 64-bit Linux and narrower elsewhere; widen it either way.
    #[allow(clippy::unnecessary_cast)]
    let (soft, hard) = (limit.rlim_cur as u64, limit.rlim_max as u64);
    let Some(target) = open_files_to_ask_for(soft, hard, WANTED_OPEN_FILES) else {
        return;
    };
    let raised = libc::rlimit {
        rlim_cur: target as libc::rlim_t,
        rlim_max: limit.rlim_max,
    };
    // SAFETY: `raised` is a valid `rlimit`; only this process's soft limit changes.
    if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &raised) } == 0 {
        eprintln!("[serve] open-file limit raised from {soft} to {target}");
    } else {
        eprintln!(
            "[serve] WARN could not raise the open-file limit from {soft} to {target}: {}",
            std::io::Error::last_os_error()
        );
    }
}

/// Windows has no such limit to raise.
#[cfg(not(unix))]
pub fn raise_open_file_limit() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pause_grows_from_the_first_failure_and_stops_at_the_cap() {
        let pauses: Vec<u128> = (1..=8).map(|n| accept_pause(n).as_millis()).collect();
        assert_eq!(pauses, [50, 100, 200, 400, 800, 1600, 2000, 2000]);
        assert_eq!(
            accept_pause(u32::MAX),
            LONGEST_PAUSE,
            "no overflow at the extreme"
        );
    }

    #[test]
    fn the_pause_is_never_zero() {
        // A listener that fails instantly on every call must not turn the loop into a spin.
        assert!(accept_pause(0) > Duration::ZERO);
        assert!(accept_pause(1) > Duration::ZERO);
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_accept_is_a_pause_not_the_end() {
        let mut failures = 0;
        let before = tokio::time::Instant::now();
        let got =
            next_connection(async { Err::<u8, _>("Too many open files") }, &mut failures).await;
        assert_eq!(got, None, "the caller is told to ask again");
        assert_eq!(failures, 1);
        assert_eq!(
            before.elapsed(),
            accept_pause(1),
            "and the loop waited before the retry"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn failures_in_a_row_are_counted_and_a_success_clears_them() {
        let mut failures = 0;
        for expected in 1..=3 {
            let _ = next_connection(async { Err::<u8, _>("boom") }, &mut failures).await;
            assert_eq!(failures, expected);
        }
        let got = next_connection(async { Ok::<_, &str>(7u8) }, &mut failures).await;
        assert_eq!(got, Some(7));
        assert_eq!(failures, 0);
    }

    #[test]
    fn the_limit_is_raised_only_when_it_is_too_low_and_never_past_the_hard_limit() {
        // The GUI default: 256 open files, room to go up.
        assert_eq!(open_files_to_ask_for(256, u64::MAX, 10_240), Some(10_240));
        // Already enough: leave it alone.
        assert_eq!(open_files_to_ask_for(10_240, u64::MAX, 10_240), None);
        assert_eq!(open_files_to_ask_for(1 << 20, u64::MAX, 10_240), None);
        // The hard limit caps the request, and a soft limit already at it has nowhere to go.
        assert_eq!(open_files_to_ask_for(256, 4_096, 10_240), Some(4_096));
        assert_eq!(open_files_to_ask_for(4_096, 4_096, 10_240), None);
    }

    /// `main` is a binary, so no test can run its loop; read it instead. The `?` after `accept()`
    /// is the line that ended the server, and it is one keystroke from coming back.
    #[test]
    fn main_asks_for_connections_through_next_connection() {
        let main = include_str!("main.rs");
        let accept = [".accept()", ".await?"].concat();
        assert!(
            !main.contains(&accept),
            "an accept error must not end main: go through listener::next_connection"
        );
        assert!(
            main.contains("listener::next_connection("),
            "the accept loop has to use listener::next_connection"
        );
        assert!(
            main.contains("listener::raise_open_file_limit()"),
            "startup has to raise the open-file limit"
        );
    }
}

//! Why the server went away.
//!
//! The reaper in [`crate::server`] used to throw the child's exit status away
//! (`let _ = child.wait().await`) and record only "server exited unexpectedly".
//! Whether it was killed by the OS (SIGKILL: memory), aborted on an uncaught C++
//! exception (SIGABRT), crashed (SIGSEGV) or returned an error (exit code 1)
//! was not written down anywhere, and the stderr that says which only ever
//! lived in the window's memory. This module turns the status into a sentence
//! and keeps the last lines the server printed, so that after the next
//! unexpected exit the answer is in `server-exits.log` next to `config.toml`.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::ExitStatus;
use std::time::Duration;

/// File in the app's config directory that each unexpected exit is appended to.
pub const LOG_FILE: &str = "server-exits.log";
/// Past this size the log is moved to `server-exits.log.1` (replacing the one before) and restarted.
const LOG_CAP_BYTES: u64 = 256 * 1024;
/// Lines of stderr kept. The server prints a line per request, so this is the last few minutes.
const TAIL_LINES: usize = 200;
/// A line is cut here: with `LUMEN_DUMP_PROMPT` on, one line is a whole prompt.
const TAIL_LINE_CHARS: usize = 400;

/// How the server's process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitCause {
    /// It returned from `main` (or called `exit`) with this code.
    Code(i32),
    /// The OS ended it with this signal.
    Signal { number: i32, core_dumped: bool },
    /// Neither: the status could not be read.
    Unknown,
}

impl ExitCause {
    pub fn of(status: &ExitStatus) -> Self {
        match (status.code(), status.signal()) {
            (Some(code), _) => Self::Code(code),
            (None, Some(number)) => Self::Signal {
                number,
                core_dumped: status.core_dumped(),
            },
            (None, None) => Self::Unknown,
        }
    }

    /// One sentence on how it ended and, for the signals that have a usual cause, what that is.
    pub fn summary(&self) -> String {
        match *self {
            Self::Code(code) => format!("exited with code {code}"),
            Self::Unknown => "ended with neither an exit code nor a signal".to_string(),
            Self::Signal {
                number,
                core_dumped,
            } => {
                let mut text = match signal_name(number) {
                    Some(name) => format!("killed by {name} (signal {number})"),
                    None => format!("killed by signal {number}"),
                };
                if let Some(why) = signal_hint(number) {
                    text.push_str(": ");
                    text.push_str(why);
                }
                if core_dumped {
                    text.push_str(", core dumped");
                }
                text
            }
        }
    }

    /// What the app shows next to a crashed server.
    pub fn crashed_message(&self) -> String {
        format!("server exited unexpectedly: {}", self.summary())
    }
}

fn signal_name(number: i32) -> Option<&'static str> {
    const NAMES: [(i32, &str); 8] = [
        (libc::SIGHUP, "SIGHUP"),
        (libc::SIGILL, "SIGILL"),
        (libc::SIGABRT, "SIGABRT"),
        (libc::SIGBUS, "SIGBUS"),
        (libc::SIGSEGV, "SIGSEGV"),
        (libc::SIGKILL, "SIGKILL"),
        (libc::SIGTERM, "SIGTERM"),
        (libc::SIGPIPE, "SIGPIPE"),
    ];
    NAMES
        .iter()
        .find(|(n, _)| *n == number)
        .map(|(_, name)| *name)
}

/// The usual cause of a signal, for the ones that have one. `None` says nothing rather than guess.
fn signal_hint(number: i32) -> Option<&'static str> {
    match number {
        n if n == libc::SIGKILL => Some(
            "macOS ends a process this way when memory runs out (kill -9 does too); \
             it leaves no message and no crash report",
        ),
        n if n == libc::SIGABRT => Some(
            "the process aborted, usually on a C++ exception nothing caught; \
             the last stderr lines name it",
        ),
        n if n == libc::SIGSEGV || n == libc::SIGBUS => {
            Some("the process crashed on a bad memory access")
        }
        n if n == libc::SIGTERM => Some("something other than this app asked it to stop"),
        _ => None,
    }
}

/// The last lines the server printed on stderr, bounded in count and in length.
#[derive(Debug, Default)]
pub struct StderrTail {
    lines: VecDeque<String>,
}

impl StderrTail {
    pub fn push(&mut self, line: &str) {
        if self.lines.len() == TAIL_LINES {
            self.lines.pop_front();
        }
        let mut kept: String = line.chars().take(TAIL_LINE_CHARS).collect();
        if kept.len() < line.len() {
            kept.push('…');
        }
        self.lines.push_back(kept);
    }

    pub fn clear(&mut self) {
        self.lines.clear();
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

/// What the log gets for one unexpected exit.
pub struct ExitRecord<'a> {
    pub unix_secs: u64,
    pub pid: Option<u32>,
    pub model_id: Option<&'a str>,
    pub uptime: Option<Duration>,
    pub cause: ExitCause,
    pub tail: &'a StderrTail,
}

impl ExitRecord<'_> {
    pub fn render(&self) -> String {
        let mut out = format!(
            "== {}  server exited unexpectedly ==\n",
            utc_stamp(self.unix_secs)
        );
        let mut who = Vec::new();
        if let Some(pid) = self.pid {
            who.push(format!("pid {pid}"));
        }
        if let Some(model) = self.model_id {
            who.push(format!("model {model}"));
        }
        if let Some(up) = self.uptime {
            who.push(format!("up {}", duration_text(up)));
        }
        if !who.is_empty() {
            out.push_str(&who.join(" · "));
            out.push('\n');
        }
        out.push_str(&format!("exit: {}\n", self.cause.summary()));
        if self.tail.is_empty() {
            out.push_str("nothing was printed on stderr\n");
        } else {
            out.push_str(&format!("last {} lines on stderr:\n", self.tail.len()));
            for line in &self.tail.lines {
                out.push_str("  ");
                out.push_str(line);
                out.push('\n');
            }
        }
        out.push('\n');
        out
    }
}

/// Append `text` to the log in `dir`, starting a new file when the old one is past the cap.
pub fn append(dir: &Path, text: &str) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join(LOG_FILE);
    if fs::metadata(&path).is_ok_and(|m| m.len() > LOG_CAP_BYTES) {
        fs::rename(&path, dir.join(format!("{LOG_FILE}.1")))?;
    }
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(text.as_bytes())
}

fn duration_text(d: Duration) -> String {
    let s = d.as_secs();
    match (s / 3600, s % 3600 / 60, s % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, s) => format!("{m}m {s:02}s"),
        (h, m, s) => format!("{h}h {m:02}m {s:02}s"),
    }
}

/// `1766404984` as `2025-12-22 12:03:04 UTC`; the app carries no date crate for this one line.
fn utc_stamp(unix_secs: u64) -> String {
    // Days since 1970-01-01 to a civil date: Howard Hinnant's `civil_from_days`.
    let days = (unix_secs / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    let secs = unix_secs % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02} UTC",
        secs / 3600,
        secs % 3600 / 60,
        secs % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `wait(2)` status words: exit code in bits 8-15, the signal in the low 7, 0x80 for a core.
    fn exited(code: i32) -> ExitStatus {
        ExitStatus::from_raw(code << 8)
    }
    fn signalled(signal: i32) -> ExitStatus {
        ExitStatus::from_raw(signal)
    }

    #[test]
    fn a_status_is_read_as_a_code_or_as_the_signal_that_ended_the_process() {
        assert_eq!(ExitCause::of(&exited(0)), ExitCause::Code(0));
        assert_eq!(ExitCause::of(&exited(1)), ExitCause::Code(1));
        assert_eq!(
            ExitCause::of(&signalled(libc::SIGKILL)),
            ExitCause::Signal {
                number: libc::SIGKILL,
                core_dumped: false
            }
        );
        assert_eq!(
            ExitCause::of(&ExitStatus::from_raw(libc::SIGABRT | 0x80)),
            ExitCause::Signal {
                number: libc::SIGABRT,
                core_dumped: true
            }
        );
    }

    /// The statuses above are built by hand; these come from the OS, from real children.
    #[test]
    fn a_real_child_is_read_as_the_code_or_the_signal_it_ended_with() {
        let mut killed = std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("spawn sleep");
        killed.kill().expect("SIGKILL it");
        assert_eq!(
            ExitCause::of(&killed.wait().expect("reap")),
            ExitCause::Signal {
                number: libc::SIGKILL,
                core_dumped: false
            }
        );

        let failed = std::process::Command::new("sh")
            .args(["-c", "exit 3"])
            .status()
            .expect("run sh");
        assert_eq!(ExitCause::of(&failed), ExitCause::Code(3));
    }

    #[test]
    fn the_summary_names_the_signal_and_its_usual_cause() {
        let kill = ExitCause::of(&signalled(libc::SIGKILL)).summary();
        assert!(
            kill.contains("SIGKILL") && kill.contains("memory"),
            "{kill}"
        );
        let abort = ExitCause::of(&ExitStatus::from_raw(libc::SIGABRT | 0x80)).summary();
        assert!(
            abort.contains("SIGABRT")
                && abort.contains("C++ exception")
                && abort.contains("core dumped"),
            "{abort}"
        );
        let segv = ExitCause::of(&signalled(libc::SIGSEGV)).summary();
        assert!(segv.contains("SIGSEGV"), "{segv}");
        assert_eq!(ExitCause::Code(1).summary(), "exited with code 1");
    }

    #[test]
    fn a_signal_with_no_usual_cause_is_named_without_a_guess() {
        let text = ExitCause::Signal {
            number: 31,
            core_dumped: false,
        }
        .summary();
        assert_eq!(text, "killed by signal 31");
    }

    #[test]
    fn the_crashed_message_carries_the_cause() {
        let msg = ExitCause::of(&signalled(libc::SIGKILL)).crashed_message();
        assert!(
            msg.starts_with("server exited unexpectedly: killed by SIGKILL"),
            "{msg}"
        );
    }

    #[test]
    fn the_tail_keeps_the_last_lines_and_cuts_long_ones_on_a_character_boundary() {
        let mut tail = StderrTail::default();
        for n in 0..TAIL_LINES + 25 {
            tail.push(&format!("line {n}"));
        }
        assert_eq!(tail.len(), TAIL_LINES);
        assert_eq!(tail.lines.front().map(String::as_str), Some("line 25"));
        assert_eq!(
            tail.lines.back().map(String::as_str),
            Some(format!("line {}", TAIL_LINES + 24).as_str())
        );

        tail.clear();
        // Korean text is 3 bytes a character: a cut by bytes would split one.
        tail.push(&"가".repeat(TAIL_LINE_CHARS + 10));
        let kept = tail.lines.back().expect("a line");
        assert_eq!(
            kept.chars().count(),
            TAIL_LINE_CHARS + 1,
            "the cut line ends in …"
        );
        assert!(kept.ends_with('…'));
        tail.push("short");
        assert_eq!(tail.lines.back().map(String::as_str), Some("short"));
    }

    #[test]
    fn the_record_has_who_how_and_the_last_words() {
        let mut tail = StderrTail::default();
        tail.push("[serve] mode = Chat");
        tail.push("Error: Os { code: 24, kind: TooManyOpenFiles }");
        let text = ExitRecord {
            unix_secs: 1_766_404_984,
            pid: Some(4242),
            model_id: Some("Qwen4-35B-A3B-Lumen-4bit"),
            uptime: Some(Duration::from_secs(3_723)),
            cause: ExitCause::Code(1),
            tail: &tail,
        }
        .render();
        assert_eq!(
            text,
            "== 2025-12-22 12:03:04 UTC  server exited unexpectedly ==\n\
             pid 4242 · model Qwen4-35B-A3B-Lumen-4bit · up 1h 02m 03s\n\
             exit: exited with code 1\n\
             last 2 lines on stderr:\n  \
             [serve] mode = Chat\n  \
             Error: Os { code: 24, kind: TooManyOpenFiles }\n\n"
        );
    }

    #[test]
    fn a_server_that_printed_nothing_says_so() {
        let tail = StderrTail::default();
        let text = ExitRecord {
            unix_secs: 0,
            pid: None,
            model_id: None,
            uptime: None,
            cause: ExitCause::of(&signalled(libc::SIGKILL)),
            tail: &tail,
        }
        .render();
        assert!(text.contains("nothing was printed on stderr"), "{text}");
        assert!(text.starts_with("== 1970-01-01 00:00:00 UTC"), "{text}");
    }

    #[test]
    fn the_date_is_right_across_leap_days_and_the_year_end() {
        assert_eq!(utc_stamp(0), "1970-01-01 00:00:00 UTC");
        assert_eq!(utc_stamp(951_782_400), "2000-02-29 00:00:00 UTC");
        assert_eq!(utc_stamp(1_709_164_800), "2024-02-29 00:00:00 UTC");
        assert_eq!(utc_stamp(1_798_761_599), "2026-12-31 23:59:59 UTC");
        assert_eq!(utc_stamp(4_102_444_799), "2099-12-31 23:59:59 UTC");
    }

    #[test]
    fn the_log_is_appended_to_and_started_over_past_its_cap() {
        let dir = std::env::temp_dir().join(format!("lumen-server-exit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        append(&dir, "first\n").unwrap();
        append(&dir, "second\n").unwrap();
        assert_eq!(
            fs::read_to_string(dir.join(LOG_FILE)).unwrap(),
            "first\nsecond\n"
        );

        // Past the cap the old file moves aside and the new record starts a fresh one.
        fs::write(dir.join(LOG_FILE), vec![b'x'; LOG_CAP_BYTES as usize + 1]).unwrap();
        append(&dir, "after\n").unwrap();
        assert_eq!(fs::read_to_string(dir.join(LOG_FILE)).unwrap(), "after\n");
        assert_eq!(
            fs::metadata(dir.join(format!("{LOG_FILE}.1")))
                .unwrap()
                .len(),
            LOG_CAP_BYTES + 1
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// The reaper has no test harness (it needs a Tauri `AppHandle`), so read it: the line that
    /// dropped the status is the whole reason this module exists.
    #[test]
    fn the_reaper_keeps_the_exit_status() {
        let server = include_str!("server.rs");
        let dropped = ["let _ = child", ".wait().await;"].concat();
        assert!(
            !server.contains(&dropped),
            "the child's exit status must be kept, not dropped"
        );
        assert!(
            server.contains("ExitCause::of"),
            "the reaper has to describe the exit with server_exit::ExitCause"
        );
        assert!(
            server.contains("server_exit::append("),
            "the reaper has to write the exit to the log"
        );
    }
}

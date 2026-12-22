//! Parallel positional reads of expert bytes into slot memory.
//!
//! Measured on this Mac's SSD (random reads, `F_NOCACHE`): about 6.5 GB/s from
//! four threads once reads are 1 MB or larger, and under 2 GB/s through mmap
//! page faults. An expert is a handful of 50 KB to 800 KB ranges, so a miss
//! costs several reads and the pool exists to run them side by side.
//!
//! Two rules come from other projects' failures rather than from theory:
//!
//! * **Never read straight into GPU-visible memory.** Slotstream hit a 42-minute
//!   kernel stall inside a single `pread` aimed at a shared Metal buffer. Each
//!   worker reads into its own private, 16 KiB-aligned scratch buffer and
//!   copies the bytes into the destination afterwards.
//! * **A short read is an error.** `pread` may return fewer bytes than asked; a
//!   loop finishes it, and hitting end-of-file first is reported, never padded.
//!
//! [`IoPool::run`] blocks until the whole batch is done. A worker that fails
//! (or even panics) still counts its batch as finished, so the caller can
//! never be left waiting.

use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

lumen_flags::flag! {
    /// Diagnostic: pace the expert reads to the aggregate rate in this variable, in GB/s (`3`,
    /// `1.5`), to see how the offload behaves on a slower SSD than this machine's. Each read
    /// reserves its share of the rate across all reader threads, starts no earlier than its
    /// reservation and completes no earlier than its end. Only when the bytes arrive changes,
    /// never which bytes are read; `0` or unset reads at full speed.
    pub(crate) io_throttle {
        env: "LUMEN_MOE_IO_THROTTLE_GBPS",
        default: false,
        kind: Diagnostic,
    }
}

/// The variable's name, for reading its value after the registry flag said it is set.
const THROTTLE_ENV: &str = "LUMEN_MOE_IO_THROTTLE_GBPS";

/// The rate `LUMEN_MOE_IO_THROTTLE_GBPS` asks for, in GB/s; `None` when unset or `0`. Anything
/// that is not a positive number is an error: a typo that read at full speed would make a
/// slow-storage run measure this machine's SSD.
fn env_throttle_gbps() -> Result<Option<f64>> {
    if !io_throttle::get() {
        return Ok(None);
    }
    let raw = std::env::var(THROTTLE_ENV).unwrap_or_default();
    match raw.trim().parse::<f64>() {
        Ok(gbps) if gbps.is_finite() && gbps > 0.0 => Ok(Some(gbps)),
        _ => bail!("{THROTTLE_ENV}={raw:?} is not a rate in GB/s above 0"),
    }
}

/// Paces reads to an aggregate rate: every read reserves the next `len / rate` of time after the
/// previous reservation (a token bucket that holds no burst), so however many lanes read at once,
/// the bytes arrive no faster than the rate.
struct Throttle {
    /// Nanoseconds per byte as `f64` bits; 0 means no pacing.
    ns_per_byte: AtomicU64,
    /// End of the latest reservation.
    next: Mutex<Instant>,
}

impl Throttle {
    fn new() -> Self {
        Self {
            ns_per_byte: AtomicU64::new(0),
            next: Mutex::new(Instant::now()),
        }
    }

    fn set(&self, gbps: Option<f64>) {
        let bits = gbps.map_or(0, |g| (1.0 / g).to_bits()); // 1 GB/s = 1 byte per ns
        self.ns_per_byte.store(bits, Ordering::Relaxed);
    }

    fn rate_gbps(&self) -> Option<f64> {
        match self.ns_per_byte.load(Ordering::Relaxed) {
            0 => None,
            bits => Some(1.0 / f64::from_bits(bits)),
        }
    }

    /// The window a read of `len` bytes may occupy: it starts no earlier than the first instant
    /// and completes no earlier than the second. `None` when not pacing.
    fn reserve(&self, len: usize) -> Option<(Instant, Instant)> {
        let bits = self.ns_per_byte.load(Ordering::Relaxed);
        if bits == 0 {
            return None;
        }
        let span = Duration::from_nanos((len as f64 * f64::from_bits(bits)) as u64);
        let mut next = self.next.lock().unwrap_or_else(|p| p.into_inner());
        let start = (*next).max(Instant::now());
        *next = start + span;
        Some((start, *next))
    }
}

fn sleep_until(deadline: Instant) {
    let now = Instant::now();
    if deadline > now {
        std::thread::sleep(deadline - now);
    }
}

/// Alignment of each worker's scratch buffer: the Apple silicon page size.
const SCRATCH_ALIGN: usize = 16 * 1024;

/// Whether reads go through the OS page cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IoMode {
    /// `F_NOCACHE` and no read-ahead: the bytes bypass the page cache, so a
    /// model far larger than RAM does not push everything else out of it.
    Direct,
    /// Ordinary buffered reads: repeat reads of the same range can be served
    /// from memory. Which is faster depends on how much RAM is left over.
    Buffered,
    /// Buffered while the machine has memory to spare, Direct when it does not
    /// (see [`choose_direct`]). Measured on Flash-Next at a 6.7 GB pool: +11% with
    /// ample free RAM, -8% on a 24 GB-class Mac under memory pressure.
    Auto,
}

/// Available memory above which `Auto` caches reads in the page cache. Measured on a 36 GB
/// Mac with a 6.7 GB expert pool: ~14 GB available while idle (Buffered wins by 11%), ~4 GB
/// after a 12 GiB balloon took the memory a 24 GB-class Mac would not have (Direct wins by 8%).
const BUFFERED_ABOVE: u64 = 12 << 30;
/// Available memory below which `Auto` goes back to bypassing it. The gap is hysteresis, so a
/// reading that hovers around one value does not flip the mode every sample.
const DIRECT_BELOW: u64 = 8 << 30;
/// How often `Auto` looks at free memory.
const SAMPLE_EVERY: Duration = Duration::from_millis(250);

/// The mode `Auto` should be in, given the one it is in and the free memory now.
pub(crate) fn choose_direct(currently_direct: bool, free_bytes: u64) -> bool {
    if currently_direct {
        free_bytes < BUFFERED_ABOVE
    } else {
        free_bytes < DIRECT_BELOW
    }
}

/// Memory that can serve as page cache without squeezing anything else: free and speculative
/// pages plus file-backed pages, which the OS recycles first.
///
/// Free pages alone are the wrong signal: caching reads fills them, so the very mode this is
/// choosing would drive the number down and switch itself off. File-backed pages do not shrink
/// as the cache grows, and wired or anonymous memory (the expert pool, the weights, another
/// app) is what takes them away.
fn free_memory_bytes() -> Option<u64> {
    fn sysctl_u32(name: &str) -> Option<u64> {
        let name = std::ffi::CString::new(name).ok()?;
        let mut value: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        // SAFETY: `value` and `len` are valid for the call; the name is NUL-terminated.
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut u32).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(u64::from(value))
    }
    // SAFETY: a plain query.
    let page = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    let pages = sysctl_u32("vm.page_free_count")?
        + sysctl_u32("vm.page_speculative_count").unwrap_or(0)
        + sysctl_u32("vm.page_pageable_external_count").unwrap_or(0);
    Some(pages * page)
}

/// The state `IoMode::Auto` keeps.
struct AutoMode {
    direct: AtomicBool,
    last_sample: Mutex<Instant>,
    last_free: AtomicU64,
}

/// Where part of a read goes: `len` bytes starting `at` bytes into the read, copied to `dst`.
pub(crate) struct Part {
    pub at: usize,
    pub len: usize,
    pub dst: *mut u8,
}

/// One read: `len` bytes at `offset` of file `file`, scattered to its parts' destinations
/// (usually one part covering the whole read).
pub(crate) struct ReadJob {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
    pub parts: Vec<Part>,
}

impl ReadJob {
    /// A read whose bytes all go to `dst`.
    pub(crate) fn single(file: usize, offset: u64, len: usize, dst: *mut u8) -> Self {
        Self {
            file,
            offset,
            len,
            parts: vec![Part { at: 0, len, dst }],
        }
    }
}

// SAFETY: each destination is only written by the one worker that owns the job,
// and `IoPool::run` is `unsafe` precisely so its caller vouches for the pointers.
unsafe impl Send for ReadJob {}

/// The largest read two or more neighbouring ranges are merged into. A merged read is one
/// `pread` for what used to be several, but each worker's scratch buffer grows to the biggest
/// read it has seen, so the cap bounds that (lanes x cap).
const MAX_MERGED_READ: usize = 4 << 20;

/// Merge ranges that sit back to back in one file into one read that scatters to each range's
/// destination: an expert whose parts the pack stores together becomes a single read, and in
/// the original layout, neighbouring experts' bytes of one tensor do.
fn coalesce(mut jobs: Vec<ReadJob>) -> Vec<ReadJob> {
    if jobs.len() < 2 {
        return jobs;
    }
    jobs.sort_by_key(|j| (j.file, j.offset));
    let mut out: Vec<ReadJob> = Vec::with_capacity(jobs.len());
    for job in jobs {
        if let Some(prev) = out.last_mut()
            && prev.file == job.file
            && prev.offset + prev.len as u64 == job.offset
            && prev.len + job.len <= MAX_MERGED_READ
        {
            let base = prev.len;
            prev.len += job.len;
            prev.parts.extend(job.parts.into_iter().map(|part| Part {
                at: base + part.at,
                ..part
            }));
        } else {
            out.push(job);
        }
    }
    out
}

struct Batch {
    jobs: Vec<ReadJob>,
    done: Arc<Done>,
    sent: Instant,
}

/// The batches waiting for a lane. Reads a layer call waits for go first. Guesses (experts read
/// ahead of the call that may want them) take the lanes left over, one guess's reads at a time:
/// on a Mac's SSD a call's reads slow down with every other read in flight, and a guess still
/// waiting when its call arrives can be moved up or taken back for free.
#[derive(Default)]
struct Queue {
    waiting: Mutex<Waiting>,
    cv: Condvar,
    #[cfg(test)]
    held: Mutex<bool>,
    #[cfg(test)]
    let_go: Condvar,
}

/// Every lane that has taken a batch stands still before reading it until this is dropped, so a
/// test can look at reads that are under way. After [`HELD_AT_MOST`] the lanes go anyway: a call
/// that wrongly waits for held reads then fails its test instead of hanging it.
#[cfg(test)]
pub(crate) struct Held(Arc<Queue>);

#[cfg(test)]
const HELD_AT_MOST: Duration = Duration::from_secs(10);

#[cfg(test)]
impl Drop for Held {
    fn drop(&mut self) {
        *self.0.held.lock().unwrap_or_else(|p| p.into_inner()) = false;
        self.0.let_go.notify_all();
    }
}

#[derive(Default)]
struct Waiting {
    asked: VecDeque<Batch>,
    guessed: VecDeque<Batch>,
    /// Guess batches the lanes are reading now.
    guesses_running: usize,
    closed: bool,
}

impl Waiting {
    /// What a free lane should read now, if anything, and whether it is a guess's.
    fn take(&mut self) -> Option<(Batch, bool)> {
        if let Some(b) = self.asked.pop_front() {
            return Some((b, false));
        }
        if self.guesses_running >= self.guessed.front()?.done.shards {
            return None;
        }
        self.guesses_running += 1;
        Some((self.guessed.pop_front()?, true))
    }
}

impl Queue {
    fn lock(&self) -> std::sync::MutexGuard<'_, Waiting> {
        self.waiting.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn push(&self, batches: impl ExactSizeIterator<Item = Batch>, guess: bool) {
        let n = batches.len();
        {
            let mut w = self.lock();
            let to = if guess { &mut w.guessed } else { &mut w.asked };
            to.extend(batches);
        }
        self.wake(n);
    }

    fn wake(&self, lanes: usize) {
        for _ in 0..lanes {
            self.cv.notify_one();
        }
    }

    /// The next batch for a lane and whether it is a guess's, which the lane reports back with
    /// [`Self::guess_read`]. `None` once the queue is closed and nothing is left to read.
    fn next(&self) -> Option<(Batch, bool)> {
        let mut w = self.lock();
        loop {
            let next = w.take();
            if next.is_some() || (w.closed && w.guessed.is_empty()) {
                return next;
            }
            w = self.cv.wait(w).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn guess_read(&self) {
        let closed = {
            let mut w = self.lock();
            w.guesses_running -= 1;
            w.closed
        };
        if closed {
            // Every lane kept waiting by the limit on guesses has to see the queue run empty.
            self.cv.notify_all();
        } else {
            self.wake(1);
        }
    }

    #[cfg(test)]
    fn stand_still_while_held(&self) {
        let held = self.held.lock().unwrap_or_else(|p| p.into_inner());
        drop(
            self.let_go
                .wait_timeout_while(held, HELD_AT_MOST, |held| *held),
        );
    }

    /// Move what still waits of `done` up to the reads a call waits for.
    fn move_up(&self, done: &Arc<Done>) {
        let moved = {
            let mut w = self.lock();
            let (up, rest): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut w.guessed)
                .into_iter()
                .partition(|b| Arc::ptr_eq(&b.done, done));
            w.guessed = rest;
            let (n, sent) = (up.len(), Instant::now());
            w.asked.extend(up.into_iter().map(|b| Batch { sent, ..b }));
            n
        };
        self.wake(moved);
    }

    /// Drop every batch of `done` if no lane has started one, and say whether it was so.
    fn take_back(&self, done: &Arc<Done>) -> bool {
        let mut w = self.lock();
        let ours = |b: &Batch| Arc::ptr_eq(&b.done, done);
        if w.guessed.iter().filter(|b| ours(b)).count() < done.shards {
            return false;
        }
        w.guessed.retain(|b| !ours(b));
        drop(w);
        for _ in 0..done.shards {
            done.finish_one(None);
        }
        true
    }

    fn close(&self) {
        self.lock().closed = true;
        self.cv.notify_all();
    }
}

/// Where the workers' time goes, summed over every job since the pool opened.
/// Relaxed counters: they are read for a log line, never to decide anything.
#[derive(Default)]
pub(crate) struct IoProfile {
    /// Shards handed to workers, and the time from handing one over until a
    /// worker picked it up (a sleeping worker has to be woken first). Guesses are
    /// left out: they wait for their turn, not for a worker to wake.
    pub shards: AtomicU64,
    pub wake_ns: AtomicU64,
    /// Reads, bytes, and the time inside `pread` / copying into the slot.
    pub jobs: AtomicU64,
    pub bytes: AtomicU64,
    pub read_ns: AtomicU64,
    pub copy_ns: AtomicU64,
}

impl IoProfile {
    /// One log fragment; averages are per shard (wake) and per read (the rest).
    pub(crate) fn summary(&self) -> String {
        let n = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64;
        let (shards, jobs) = (n(&self.shards).max(1.0), n(&self.jobs).max(1.0));
        format!(
            "io: wake {:.0} us/shard, {:.0} KB/read, pread {:.0} us + copy {:.0} us per read",
            n(&self.wake_ns) / shards / 1e3,
            n(&self.bytes) / jobs / 1e3,
            n(&self.read_ns) / jobs / 1e3,
            n(&self.copy_ns) / jobs / 1e3,
        )
    }
}

/// How long the caller of `run` polls before it goes to sleep on the condvar.
///
/// A sleeping thread is slow to come back: measured on an M-series Mac, the same
/// layer call took 2.7x longer (GPU wait 520 -> 1,430 us, host graph building
/// 130 -> 325 us) when the thread slept 850 us in between, and unchanged when it
/// spun for the same 850 us. A miss costs 1-3 ms of reads, so polling for a few
/// milliseconds keeps the thread hot; anything longer is a slow disk and the
/// core is better given back.
const SPIN_LIMIT: Duration = Duration::from_millis(4);

/// Completion latch for one `run`.
struct Done {
    /// How many batches the reads were split into.
    shards: usize,
    remaining: AtomicUsize,
    /// Held while checking `remaining` before sleeping, and by the last finisher
    /// while notifying, so a wakeup can never be lost.
    sleep: Mutex<()>,
    cv: Condvar,
    first_error: Mutex<Option<String>>,
    /// When the last shard finished: how long the reads took, apart from how long anyone
    /// waited for them.
    finished_at: Mutex<Option<Instant>>,
}

impl Done {
    fn new(shards: usize) -> Self {
        Self {
            shards,
            remaining: AtomicUsize::new(shards),
            sleep: Mutex::new(()),
            cv: Condvar::new(),
            first_error: Mutex::new(None),
            finished_at: Mutex::new(None),
        }
    }

    fn finish_one(&self, error: Option<String>) {
        if let Some(e) = error {
            let mut slot = self.first_error.lock().unwrap_or_else(|p| p.into_inner());
            slot.get_or_insert(e);
        }
        {
            // Every finisher stamps before its decrement, so the waiter that sees zero sees the
            // latest stamp: the last shard's.
            let mut at = self.finished_at.lock().unwrap_or_else(|p| p.into_inner());
            let now = Instant::now();
            *at = Some(at.map_or(now, |t| t.max(now)));
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = self.sleep.lock().unwrap_or_else(|p| p.into_inner());
            self.cv.notify_all();
        }
    }

    /// Poll for `SPIN_LIMIT`, then sleep until every shard has finished.
    fn wait(&self) {
        let give_up = Instant::now() + SPIN_LIMIT;
        while self.remaining.load(Ordering::Acquire) > 0 {
            if Instant::now() >= give_up {
                let mut guard = self.sleep.lock().unwrap_or_else(|p| p.into_inner());
                while self.remaining.load(Ordering::Acquire) > 0 {
                    guard = self.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                return;
            }
            std::hint::spin_loop();
        }
    }
}

/// Bypass (or use) the page cache for reads on `f`, and turn read-ahead off alongside it.
fn set_direct_on(f: &File, direct: bool) {
    // SAFETY: plain fcntl calls on an fd we own.
    unsafe {
        libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, i32::from(direct));
        libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, i32::from(!direct));
    }
}

/// A fixed set of reader threads over a fixed set of files.
pub(crate) struct IoPool {
    profile: Arc<IoProfile>,
    files: Arc<Vec<File>>,
    auto: Option<AutoMode>,
    throttle: Arc<Throttle>,
    queue: Arc<Queue>,
    workers: Vec<JoinHandle<()>>,
    lanes: usize,
}

impl IoPool {
    /// Pace every later read to `gbps` GB/s across all lanes, or stop pacing (`None`).
    pub(crate) fn set_throttle(&self, gbps: Option<f64>) {
        self.throttle.set(gbps);
    }

    /// Pace the reads as `LUMEN_MOE_IO_THROTTLE_GBPS` asks, if it does (the expert bank's pool).
    pub(crate) fn throttle_from_env(&self) -> Result<()> {
        if let Some(gbps) = env_throttle_gbps()? {
            self.set_throttle(Some(gbps));
            eprintln!(
                "[offload] expert reads throttled to {gbps} GB/s ({THROTTLE_ENV}, a diagnostic)"
            );
        }
        Ok(())
    }

    /// Open `paths` once, shared by `lanes` worker threads.
    pub(crate) fn new(paths: &[PathBuf], lanes: usize, mode: IoMode) -> Result<Self> {
        let lanes = lanes.max(1);
        let mut files = Vec::with_capacity(paths.len());
        for p in paths {
            let f = File::open(p).with_context(|| format!("io pool: open({})", p.display()))?;
            // `Auto` starts Direct and is moved by the first sample.
            if mode != IoMode::Buffered {
                set_direct_on(&f, true);
            }
            files.push(f);
        }
        let files = Arc::new(files);
        let queue = Arc::new(Queue::default());
        let profile = Arc::new(IoProfile::default());
        let throttle = Arc::new(Throttle::new());
        let auto = (mode == IoMode::Auto).then(|| AutoMode {
            direct: AtomicBool::new(true),
            last_sample: Mutex::new(Instant::now() - SAMPLE_EVERY),
            last_free: AtomicU64::new(0),
        });
        // The pool exists before its lanes, so when one cannot be started, dropping the pool ends
        // those that were.
        let mut pool = Self {
            profile,
            files,
            auto,
            throttle,
            queue,
            workers: Vec::with_capacity(lanes),
            lanes,
        };
        for i in 0..lanes {
            let (files, queue) = (Arc::clone(&pool.files), Arc::clone(&pool.queue));
            let (profile, throttle) = (Arc::clone(&pool.profile), Arc::clone(&pool.throttle));
            pool.workers.push(
                std::thread::Builder::new()
                    .name(format!("lumen-expert-io-{i}"))
                    .spawn(move || worker(files, queue, profile, throttle))
                    .context("io pool: spawn worker")?,
            );
        }
        Ok(pool)
    }

    pub(crate) fn profile(&self) -> &IoProfile {
        &self.profile
    }

    #[cfg(test)]
    pub(crate) fn hold(&self) -> Held {
        *self.queue.held.lock().unwrap_or_else(|p| p.into_inner()) = true;
        Held(Arc::clone(&self.queue))
    }

    /// Whether a lane has taken a guess and not finished it.
    #[cfg(test)]
    pub(crate) fn guess_running(&self) -> bool {
        self.queue.lock().guesses_running > 0
    }

    /// The rate reads are paced to, if any.
    pub(crate) fn throttle_gbps(&self) -> Option<f64> {
        self.throttle.rate_gbps()
    }

    /// For `Auto`: look at free memory (at most every [`SAMPLE_EVERY`]) and move every file
    /// between Direct and Buffered reads. A no-op for the fixed modes.
    fn retune(&self) {
        let Some(auto) = &self.auto else {
            return;
        };
        {
            let mut last = auto.last_sample.lock().unwrap_or_else(|p| p.into_inner());
            if last.elapsed() < SAMPLE_EVERY {
                return;
            }
            *last = Instant::now();
        }
        let Some(free) = free_memory_bytes() else {
            return;
        };
        auto.last_free.store(free, Ordering::Relaxed);
        let was_direct = auto.direct.load(Ordering::Relaxed);
        let direct = choose_direct(was_direct, free);
        if direct != was_direct {
            for f in self.files.iter() {
                set_direct_on(f, direct);
            }
            auto.direct.store(direct, Ordering::Relaxed);
            eprintln!(
                "[offload] expert reads now {} ({:.1} GB of memory available)",
                if direct {
                    "direct (page cache bypassed)"
                } else {
                    "buffered (page cache used)"
                },
                free as f64 / 1e9
            );
        }
    }

    /// What `Auto` is doing now, with the free memory it last saw; `None` for the fixed modes.
    pub(crate) fn auto_state(&self) -> Option<(bool, u64)> {
        self.auto.as_ref().map(|a| {
            (
                a.direct.load(Ordering::Relaxed),
                a.last_free.load(Ordering::Relaxed),
            )
        })
    }

    /// Run every job and wait for all of them.
    ///
    /// Jobs are spread over the lanes so no lane holds much more than the
    /// others. On error, which jobs completed is unspecified: the caller treats
    /// every destination as unwritten.
    ///
    /// # Safety
    /// Every `dst` must be valid for `len` writable bytes until this returns,
    /// destinations must not overlap each other, and nothing else may read or
    /// write them meanwhile.
    pub(crate) unsafe fn run(&self, jobs: Vec<ReadJob>) -> Result<()> {
        // SAFETY: the caller's contract is `submit`'s, and the ticket is waited on right here.
        unsafe { self.submit(jobs)? }.wait()
    }

    /// Start every job and return at once; [`IoTicket::wait`] collects the result.
    ///
    /// # Safety
    /// As [`Self::run`], but the destinations must stay valid and untouched until the
    /// ticket has been waited on (dropping it waits).
    pub(crate) unsafe fn submit(&self, jobs: Vec<ReadJob>) -> Result<IoTicket> {
        // SAFETY: the caller's contract is the same.
        unsafe { self.start(jobs, false) }
    }

    /// [`Self::submit`] for a guess: its reads give way to every submitted read, and until they
    /// start, [`Self::move_up`] ends that and [`Self::take_back`] cancels them.
    ///
    /// # Safety
    /// As [`Self::submit`].
    pub(crate) unsafe fn submit_guess(&self, jobs: Vec<ReadJob>) -> Result<IoTicket> {
        // SAFETY: the caller's contract is the same.
        unsafe { self.start(jobs, true) }
    }

    /// A call now waits for the guess behind `ticket`: stop giving way.
    pub(crate) fn move_up(&self, ticket: &IoTicket) {
        if let Some(done) = &ticket.done {
            self.queue.move_up(done);
        }
    }

    /// Cancel the guess behind `ticket` if none of its reads has started. When this returns true
    /// nothing was and nothing will be written to its destinations.
    pub(crate) fn take_back(&self, ticket: &IoTicket) -> bool {
        ticket
            .done
            .as_ref()
            .is_some_and(|d| self.queue.take_back(d))
    }

    /// # Safety
    /// As [`Self::submit`].
    unsafe fn start(&self, jobs: Vec<ReadJob>, guess: bool) -> Result<IoTicket> {
        if jobs.is_empty() {
            return Ok(IoTicket { done: None });
        }
        self.retune();
        let shards = shard(coalesce(jobs), self.lanes);
        let done = Arc::new(Done::new(shards.len()));
        let sent = Instant::now();
        let batch = |jobs| Batch {
            jobs,
            done: Arc::clone(&done),
            sent,
        };
        self.queue.push(shards.into_iter().map(batch), guess);
        Ok(IoTicket { done: Some(done) })
    }
}

/// A batch of reads in flight.
#[must_use = "the reads are only known to be finished after `wait`"]
pub(crate) struct IoTicket {
    done: Option<Arc<Done>>,
}

impl IoTicket {
    /// Whether every read has finished or failed, so that waiting would return at once.
    pub(crate) fn is_finished(&self) -> bool {
        self.done
            .as_ref()
            .is_none_or(|d| d.remaining.load(Ordering::Acquire) == 0)
    }

    /// Block until every read has finished and report the first error.
    pub(crate) fn wait(mut self) -> Result<()> {
        self.collect().map(|_| ())
    }

    /// [`Self::wait`], also saying when the last read finished (`None` for a ticket with no
    /// reads): that minus the submission is how long the reads took, however late they were
    /// waited for.
    pub(crate) fn wait_finished(mut self) -> Result<Option<Instant>> {
        self.collect()
    }

    fn collect(&mut self) -> Result<Option<Instant>> {
        let Some(done) = self.done.take() else {
            return Ok(None);
        };
        done.wait();
        match done
            .first_error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            Some(e) => Err(anyhow!(e)),
            None => Ok(*done.finished_at.lock().unwrap_or_else(|p| p.into_inner())),
        }
    }
}

impl Drop for IoTicket {
    fn drop(&mut self) {
        // The destinations are only valid until the workers are done with them.
        let _ = self.collect();
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        self.queue.close(); // the lanes finish what is queued and exit
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Split into at most `lanes` shards of similar total bytes: biggest job first,
/// each to the lightest shard so far.
fn shard(mut jobs: Vec<ReadJob>, lanes: usize) -> Vec<Vec<ReadJob>> {
    let n = lanes.min(jobs.len()).max(1);
    jobs.sort_by_key(|j| std::cmp::Reverse(j.len));
    let mut shards: Vec<(usize, Vec<ReadJob>)> = (0..n).map(|_| (0, Vec::new())).collect();
    for job in jobs {
        let lightest = shards
            .iter_mut()
            .min_by_key(|(bytes, _)| *bytes)
            .expect("n >= 1");
        lightest.0 += job.len;
        lightest.1.push(job);
    }
    shards.into_iter().map(|(_, v)| v).collect()
}

/// A 16 KiB-aligned byte buffer that grows on demand.
struct Scratch {
    ptr: *mut u8,
    cap: usize,
}

impl Scratch {
    fn new() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn get(&mut self, len: usize) -> &mut [u8] {
        if len > self.cap {
            self.free();
            let cap = len.next_multiple_of(SCRATCH_ALIGN);
            let layout = std::alloc::Layout::from_size_align(cap, SCRATCH_ALIGN).expect("layout");
            // SAFETY: non-zero size, valid alignment; checked for null below.
            let ptr = unsafe { std::alloc::alloc(layout) };
            assert!(!ptr.is_null(), "scratch allocation of {cap} bytes failed");
            self.ptr = ptr;
            self.cap = cap;
        }
        // SAFETY: `ptr` is valid for `cap >= len` bytes and exclusively ours.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }

    fn free(&mut self) {
        if !self.ptr.is_null() {
            let layout =
                std::alloc::Layout::from_size_align(self.cap, SCRATCH_ALIGN).expect("layout");
            // SAFETY: allocated by `get` with this exact layout.
            unsafe { std::alloc::dealloc(self.ptr, layout) };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        self.free();
    }
}

fn worker(
    files: Arc<Vec<File>>,
    queue: Arc<Queue>,
    profile: Arc<IoProfile>,
    throttle: Arc<Throttle>,
) {
    let mut scratch = Scratch::new();
    while let Some((batch, guess)) = queue.next() {
        #[cfg(test)]
        queue.stand_still_while_held();
        let Batch { jobs, done, sent } = batch;
        if !guess {
            profile.shards.fetch_add(1, Ordering::Relaxed);
            profile
                .wake_ns
                .fetch_add(sent.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for job in &jobs {
                let window = throttle.reserve(job.len);
                if let Some((start, _)) = window {
                    sleep_until(start);
                }
                read_one(&files, &mut scratch, job, &profile)?;
                if let Some((_, end)) = window {
                    sleep_until(end);
                }
            }
            Ok::<(), String>(())
        }));
        let error = match outcome {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e),
            Err(_) => Some("an IO worker panicked".to_string()),
        };
        done.finish_one(error);
        if guess {
            queue.guess_read();
        }
    }
}

fn read_one(
    files: &[File],
    scratch: &mut Scratch,
    job: &ReadJob,
    profile: &IoProfile,
) -> Result<(), String> {
    let file = files
        .get(job.file)
        .ok_or_else(|| format!("read job names file {} of {}", job.file, files.len()))?;
    let buf = scratch.get(job.len);
    let started = Instant::now();
    let mut filled = 0usize;
    while filled < job.len {
        match file.read_at(&mut buf[filled..], job.offset + filled as u64) {
            Ok(0) => {
                return Err(format!(
                    "short read: file {} offset {} wanted {} bytes, hit end of file after {filled}",
                    job.file, job.offset, job.len
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                return Err(format!(
                    "read file {} offset {} len {}: {e}",
                    job.file, job.offset, job.len
                ));
            }
        }
    }
    let read_done = Instant::now();
    for part in &job.parts {
        // SAFETY: the caller of `IoPool::run` guaranteed every `dst` is valid for its `len`
        // bytes, unaliased and unread until the batch completes; `buf` is our own scratch, so
        // the regions cannot overlap, and the parts lie inside the bytes just read.
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr().add(part.at), part.dst, part.len) };
    }
    profile.jobs.fetch_add(1, Ordering::Relaxed);
    profile.bytes.fetch_add(job.len as u64, Ordering::Relaxed);
    profile.read_ns.fetch_add(
        read_done.duration_since(started).as_nanos() as u64,
        Ordering::Relaxed,
    );
    profile
        .copy_ns
        .fetch_add(read_done.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A file of `n` pseudo-random bytes, returned with its contents.
    fn file_with(dir: &std::path::Path, name: &str, n: usize, seed: u64) -> (PathBuf, Vec<u8>) {
        let mut s = seed | 1;
        let data: Vec<u8> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect();
        let p = dir.join(name);
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        (p, data)
    }

    fn job(file: usize, offset: u64, dst: &mut [u8]) -> ReadJob {
        ReadJob::single(file, offset, dst.len(), dst.as_mut_ptr())
    }

    #[test]
    fn many_ranges_from_several_files_land_exactly_where_asked() {
        let dir = tempfile::tempdir().unwrap();
        let (p0, d0) = file_with(dir.path(), "a", 3 << 20, 1);
        let (p1, d1) = file_with(dir.path(), "b", 2 << 20, 2);
        let datas = [&d0, &d1];
        for mode in [IoMode::Direct, IoMode::Buffered] {
            for lanes in [1, 3, 8] {
                let pool = IoPool::new(&[p0.clone(), p1.clone()], lanes, mode).unwrap();
                let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ lanes as u64;
                let mut next = || {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    rng
                };
                let want: Vec<(usize, u64, usize)> = (0..24)
                    .map(|_| {
                        let f = (next() % 2) as usize;
                        let len = 1 + (next() % 200_000) as usize;
                        let off = next() % (datas[f].len() - len) as u64;
                        (f, off, len)
                    })
                    .collect();
                let mut bufs: Vec<Vec<u8>> = want.iter().map(|&(_, _, l)| vec![0u8; l]).collect();
                let jobs: Vec<ReadJob> = want
                    .iter()
                    .zip(bufs.iter_mut())
                    .map(|(&(f, o, _), b)| job(f, o, b))
                    .collect();
                // SAFETY: each destination is its own live Vec, untouched until run returns.
                unsafe { pool.run(jobs) }.expect("run");
                for (&(f, o, l), b) in want.iter().zip(&bufs) {
                    assert_eq!(
                        b.as_slice(),
                        &datas[f][o as usize..o as usize + l],
                        "{mode:?} lanes={lanes}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_pool_is_reusable_across_many_runs_and_with_no_jobs() {
        let dir = tempfile::tempdir().unwrap();
        let (p, d) = file_with(dir.path(), "a", 1 << 20, 7);
        let pool = IoPool::new(&[p], 4, IoMode::Direct).unwrap();
        // SAFETY: no jobs, nothing to vouch for.
        unsafe { pool.run(Vec::new()) }.expect("empty run");
        for i in 0..200usize {
            let mut b = vec![0u8; 4096 + i];
            let off = (i * 1000) as u64;
            // SAFETY: `b` outlives the call.
            unsafe { pool.run(vec![job(0, off, &mut b)]) }.expect("run");
            assert_eq!(
                b.as_slice(),
                &d[off as usize..off as usize + b.len()],
                "run {i}"
            );
        }
    }

    #[test]
    fn reading_past_the_end_of_a_file_is_an_error_not_a_padded_success() {
        let dir = tempfile::tempdir().unwrap();
        let (p, d) = file_with(dir.path(), "a", 10_000, 3);
        let pool = IoPool::new(&[p], 2, IoMode::Direct).unwrap();
        let mut ok = vec![0u8; 100];
        let mut past = vec![0xAAu8; 500];
        let jobs = vec![job(0, 0, &mut ok), job(0, d.len() as u64 - 100, &mut past)];
        // SAFETY: both buffers outlive the call.
        let err = unsafe { pool.run(jobs) }.expect_err("the second job runs off the end");
        assert!(format!("{err:#}").contains("short read"), "got: {err:#}");
        // And the pool is still usable afterwards.
        let mut again = vec![0u8; 64];
        // SAFETY: as above.
        unsafe { pool.run(vec![job(0, 10, &mut again)]) }.expect("pool survives a failed batch");
        assert_eq!(again.as_slice(), &d[10..74]);
    }

    #[test]
    fn a_job_naming_a_missing_file_fails_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let (p, _) = file_with(dir.path(), "a", 1000, 4);
        let pool = IoPool::new(&[p], 2, IoMode::Direct).unwrap();
        let mut b = vec![0u8; 10];
        // SAFETY: `b` outlives the call.
        let err = unsafe { pool.run(vec![job(5, 0, &mut b)]) }.expect_err("bad file index");
        assert!(format!("{err:#}").contains("file 5"), "got: {err:#}");
    }

    fn batches(n: usize) -> (Arc<Done>, Vec<Batch>) {
        let done = Arc::new(Done::new(n));
        let batch = |_| Batch {
            jobs: Vec::new(),
            done: Arc::clone(&done),
            sent: Instant::now(),
        };
        let all = (0..n).map(batch).collect();
        (done, all)
    }

    /// A lane takes a call's reads before any guess, however late they came, and the lanes read
    /// one guess at a time: the next one starts as the reads before it finish.
    #[test]
    fn guesses_wait_for_the_reads_of_calls_and_for_each_other() {
        let q = Queue::default();
        let (g1, b1) = batches(2);
        let (g2, b2) = batches(2);
        let (call, bc) = batches(1);
        q.push(b1.into_iter(), true);
        q.push(b2.into_iter(), true);
        q.push(bc.into_iter(), false);
        let take = || q.lock().take().map(|(b, guess)| (b.done, guess));
        let is = |got: Option<(Arc<Done>, bool)>, want: &Arc<Done>, guess: bool| {
            got.is_some_and(|(d, g)| Arc::ptr_eq(&d, want) && g == guess)
        };
        assert!(is(take(), &call, false), "the call's read first");
        assert!(is(take(), &g1, true));
        assert!(is(take(), &g1, true));
        assert!(take().is_none(), "the second guess waits for the first");
        q.guess_read();
        assert!(is(take(), &g2, true));
        assert!(take().is_none());
    }

    /// A guess no lane has started can be taken back, and then counts as finished; one that has
    /// started cannot. A guess moved up is read as a call's, past the limit on guesses.
    #[test]
    fn a_waiting_guess_can_be_taken_back_or_moved_up() {
        let q = Queue::default();
        let (g1, b1) = batches(2);
        let (g2, b2) = batches(2);
        let (g3, b3) = batches(2);
        for b in [b1, b2, b3] {
            q.push(b.into_iter(), true);
        }
        assert!(q.lock().take().is_some(), "a lane starts the first guess");
        assert!(!q.take_back(&g1), "started");
        assert!(q.take_back(&g2));
        assert_eq!(
            g2.remaining.load(Ordering::Acquire),
            0,
            "nobody waits on it"
        );
        assert!(!q.take_back(&g2), "only once");
        assert!(q.lock().take().is_some(), "the rest of the first guess");
        assert!(q.lock().take().is_none(), "the third waits for the first");
        q.move_up(&g3);
        for _ in 0..2 {
            let (b, guess) = q.lock().take().expect("moved up");
            assert!(Arc::ptr_eq(&b.done, &g3) && !guess);
        }
        assert!(q.lock().take().is_none(), "nothing is left");
    }

    /// Guesses are read like any other reads. A pool closed while one is being read and others
    /// wait finishes them all, and then every lane ends.
    #[test]
    fn a_pool_closed_with_guesses_waiting_reads_them_and_ends() {
        let dir = tempfile::tempdir().unwrap();
        let (p, data) = file_with(dir.path(), "a", 1 << 20, 5);
        let mut bufs = vec![vec![0u8; 64 << 10]; 6];
        let pool = IoPool::new(&[p], 8, IoMode::Direct).unwrap();
        let held = pool.hold();
        let tickets: Vec<IoTicket> = bufs
            .iter_mut()
            .enumerate()
            // SAFETY: distinct buffers that outlive the tickets.
            .map(|(i, b)| unsafe { pool.submit_guess(vec![job(0, (i as u64) << 17, b)]) }.unwrap())
            .collect();
        while !pool.guess_running() {
            std::thread::yield_now();
        }
        let queue = Arc::clone(&pool.queue);
        let (ended, end) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(pool);
            let _ = ended.send(());
        });
        while !queue.lock().closed {
            std::thread::yield_now();
        }
        drop(held);
        for t in tickets {
            t.wait().unwrap();
        }
        end.recv_timeout(Duration::from_secs(20))
            .expect("a lane never ended");
        for (i, b) in bufs.iter().enumerate() {
            assert_eq!(b[..], data[i << 17..(i << 17) + b.len()]);
        }
    }

    #[test]
    fn sharding_balances_bytes_and_keeps_every_job() {
        // The shard test never runs the jobs, so any destination pointer will do.
        let mut dummy = vec![0u8; 1];
        let dst = dummy.as_mut_ptr();
        let mk = move |len| ReadJob::single(0, 0, len, dst);
        let jobs: Vec<ReadJob> = [800, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
            .into_iter()
            .map(&mk)
            .collect();
        let total: usize = jobs.iter().map(|j| j.len).sum();
        let shards = shard(jobs, 3);
        assert_eq!(shards.len(), 3);
        assert_eq!(shards.iter().map(Vec::len).sum::<usize>(), 12);
        let loads: Vec<usize> = shards
            .iter()
            .map(|s| s.iter().map(|j| j.len).sum())
            .collect();
        assert_eq!(loads.iter().sum::<usize>(), total);
        assert!(
            loads.iter().max().unwrap() - loads.iter().min().unwrap() <= 800,
            "{loads:?}"
        );
        // Fewer jobs than lanes: one shard per job, none empty.
        let two: Vec<ReadJob> = [50, 60].into_iter().map(&mk).collect();
        let s = shard(two, 8);
        assert_eq!(s.len(), 2);
        assert!(s.iter().all(|x| x.len() == 1));
    }

    #[test]
    fn scratch_is_page_aligned_and_grows() {
        let mut s = Scratch::new();
        let a = s.get(10).as_ptr() as usize;
        assert_eq!(a % SCRATCH_ALIGN, 0);
        let b = s.get(100_000);
        assert_eq!(b.len(), 100_000);
        assert_eq!(b.as_ptr() as usize % SCRATCH_ALIGN, 0);
    }
    #[test]
    fn neighbouring_ranges_become_one_read_that_scatters_to_each_destination() {
        let dir = tempfile::tempdir().unwrap();
        let (p, data) = file_with(dir.path(), "a", 1 << 20, 7);
        let mut bufs = [vec![0u8; 100], vec![0u8; 300], vec![0u8; 50], vec![0u8; 70]];
        // Ranges 0, 1 and 2 touch; 3 is somewhere else.
        let offs = [1000u64, 1100, 1400, 9000];
        let jobs: Vec<ReadJob> = bufs
            .iter_mut()
            .zip(offs)
            .map(|(b, o)| job(0, o, b))
            .collect();
        let merged = coalesce(jobs);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].len, 450);
        assert_eq!(merged[0].parts.len(), 3);
        let pool = IoPool::new(&[p], 2, IoMode::Direct).unwrap();
        // SAFETY: the destinations are distinct buffers that outlive the call.
        unsafe { pool.run(merged) }.unwrap();
        for (b, o) in bufs.iter().zip(offs) {
            assert_eq!(b[..], data[o as usize..o as usize + b.len()]);
        }
        assert_eq!(pool.profile().jobs.load(Ordering::Relaxed), 2);
    }

    /// The throttle changes when the bytes arrive, never which: the same jobs read the same bytes
    /// at full speed and at two paced rates, and the paced batch takes `bytes / rate` (the halved
    /// rate twice as long), however many lanes share it.
    #[test]
    fn a_throttled_pool_reads_the_same_bytes_at_the_rate_it_was_given() {
        let dir = tempfile::tempdir().unwrap();
        let (p, data) = file_with(dir.path(), "a", 6 << 20, 11);
        let pool = IoPool::new(&[p], 8, IoMode::Direct).unwrap();
        // Twelve 512 KB reads scattered over the file: 6 MB in all.
        let offs: Vec<u64> = (0..12u64).map(|i| (i * 7 % 12) * (512 << 10)).collect();
        let read_all = |gbps: Option<f64>| -> (Vec<Vec<u8>>, Duration) {
            pool.set_throttle(gbps);
            let mut bufs: Vec<Vec<u8>> = offs.iter().map(|_| vec![0u8; 512 << 10]).collect();
            let jobs: Vec<ReadJob> = bufs
                .iter_mut()
                .zip(&offs)
                .map(|(b, &o)| job(0, o, b))
                .collect();
            let t = Instant::now();
            // SAFETY: the destinations are distinct buffers that outlive the call.
            unsafe { pool.run(jobs) }.unwrap();
            (bufs, t.elapsed())
        };
        let (full, unpaced) = read_all(None);
        for (b, &o) in full.iter().zip(&offs) {
            assert_eq!(b[..], data[o as usize..o as usize + b.len()]);
        }
        let bytes = (12 * (512 << 10)) as f64;
        // 0.1 and 0.05 GB/s: 63 and 126 ms for the batch. The pacing is the lower bound, always
        // checked. How far past it the batch ends depends on how late a sleeping thread wakes:
        // with the user away macOS may coalesce timers (a 5 ms sleep measured 200 ms), so the
        // upper bound and the ratio are only checked when this machine's sleeps are precise.
        let oversleep = {
            let mut late: Vec<Duration> = (0..5)
                .map(|_| {
                    let t = Instant::now();
                    std::thread::sleep(Duration::from_millis(1));
                    t.elapsed().saturating_sub(Duration::from_millis(1))
                })
                .collect();
            late.sort();
            late[2]
        };
        let precise = oversleep < Duration::from_millis(3);
        let mut took = Vec::new();
        for gbps in [0.1, 0.05] {
            let (paced, elapsed) = read_all(Some(gbps));
            assert_eq!(paced, full, "pacing at {gbps} GB/s changed the bytes");
            let want = Duration::from_secs_f64(bytes / (gbps * 1e9));
            assert!(elapsed >= want, "{gbps} GB/s: {elapsed:?} < {want:?}");
            if precise {
                assert!(
                    elapsed < want + want / 2 + 2 * unpaced + Duration::from_millis(30),
                    "{gbps} GB/s: {elapsed:?} for a batch the rate allows in {want:?} \
                     (unpaced {unpaced:?})"
                );
            }
            took.push(elapsed.as_secs_f64());
        }
        let ratio = took[1] / took[0];
        if precise {
            assert!(
                (1.7..2.3).contains(&ratio),
                "half the rate took {ratio:.2}x as long"
            );
        } else {
            eprintln!(
                "timers are coarse here (a 1 ms sleep overshoots by {oversleep:?}): checked the lower bound only"
            );
        }
        assert_eq!(pool.throttle_gbps(), Some(0.05));
        pool.set_throttle(None);
        assert_eq!(pool.throttle_gbps(), None);
    }

    #[test]
    fn a_tickets_finish_time_falls_between_submitting_and_waiting() {
        let dir = tempfile::tempdir().unwrap();
        let (p, _) = file_with(dir.path(), "a", 1 << 20, 5);
        let pool = IoPool::new(&[p], 2, IoMode::Direct).unwrap();
        let mut b = vec![0u8; 256 << 10];
        let before = Instant::now();
        // SAFETY: `b` outlives the ticket, which is waited for below.
        let ticket = unsafe { pool.submit(vec![job(0, 0, &mut b)]) }.unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let waited = Instant::now();
        let finished = ticket.wait_finished().unwrap().expect("one read");
        assert!(
            before <= finished && finished <= waited,
            "stamped outside the read"
        );
        // SAFETY: no jobs.
        let empty = unsafe { pool.submit(Vec::new()) }.unwrap();
        assert_eq!(empty.wait_finished().unwrap(), None);
    }

    #[test]
    fn a_merged_read_never_exceeds_the_cap() {
        let mut dummy = vec![0u8; 1];
        let dst = dummy.as_mut_ptr();
        let each = MAX_MERGED_READ / 3 + 1;
        let jobs: Vec<ReadJob> = (0..7)
            .map(|i| ReadJob::single(0, (i * each) as u64, each, dst))
            .collect();
        let merged = coalesce(jobs);
        assert!(merged.iter().all(|j| j.len <= MAX_MERGED_READ));
        assert_eq!(merged.iter().map(|j| j.len).sum::<usize>(), 7 * each);
        assert_eq!(merged.iter().map(|j| j.parts.len()).sum::<usize>(), 7);
    }
}

#[cfg(test)]
mod auto_tests {
    use super::*;

    #[test]
    fn auto_goes_buffered_only_with_plenty_free_and_back_only_when_it_runs_low() {
        // Direct stays Direct until memory is clearly spare...
        assert!(choose_direct(true, 0));
        assert!(choose_direct(true, BUFFERED_ABOVE - 1));
        assert!(!choose_direct(true, BUFFERED_ABOVE));
        // ...and Buffered stays Buffered through a dip, returning only below the lower bound.
        assert!(!choose_direct(false, BUFFERED_ABOVE - 1));
        assert!(!choose_direct(false, DIRECT_BELOW));
        assert!(choose_direct(false, DIRECT_BELOW - 1));
    }

    #[test]
    fn this_machines_free_memory_can_be_read() {
        let free = free_memory_bytes().expect("sysctl vm.page_free_count");
        assert!(free > 0 && free < (1 << 40), "{free}");
    }

    #[test]
    fn an_auto_pool_reads_correctly_whichever_mode_it_is_in() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        let data: Vec<u8> = (0..(1 << 20)).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let pool = IoPool::new(&[path], 4, IoMode::Auto).unwrap();
        for direct in [true, false, true] {
            for f in pool.files.iter() {
                set_direct_on(f, direct);
            }
            let mut out = vec![0u8; 300_000];
            let job = ReadJob::single(0, 12_345, out.len(), out.as_mut_ptr());
            // SAFETY: `out` outlives the call and nothing else touches it.
            unsafe { pool.run(vec![job]) }.unwrap();
            assert_eq!(out[..], data[12_345..12_345 + 300_000], "direct={direct}");
        }
        assert!(pool.auto_state().is_some());
    }
}

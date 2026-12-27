//! Process-lifetime serving counters for the `GET /v1/loads` observability
//! endpoint (WS-F #2). Pure JSON, no Prometheus.
//!
//! The token hot path only increments a relaxed atomic. Admission, retirement
//! and sampling share a short lock, never held over inference, I/O or awaits.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde::Serialize;

#[derive(Clone, Copy, PartialEq)]
struct Live {
    active: usize,
    capacity: usize,
    queued: usize,
    generated: u64,
    tps: f64,
    last: f64,
}

struct Meter {
    live: Live,
    since: Instant,
    // A reply can finish between ticks. Keep a fallback for an entire burst
    // with no positive sample, rather than extrapolating its final few tokens.
    burst: Option<(Instant, u64)>,
}

impl Meter {
    fn membership(&mut self, active: usize, generated: u64, now: Instant) {
        if self.live.active == 0 {
            self.burst = Some((now, generated));
        } else if active == 0
            && let Some((start, initial)) = self.burst.take()
            && generated > initial
            && now > start
        {
            self.live.last = (generated - initial) as f64 / (now - start).as_secs_f64();
        }
        self.live.active = active;
        self.live.tps = 0.0;
        self.live.generated = generated;
        self.since = now;
    }

    fn sample(&mut self, generated: u64, now: Instant) -> Live {
        // A membership change just before a tick would turn a single
        // token into a large spike. Keep the baseline until the next tick.
        if self.live.active > 0 && now.duration_since(self.since) < Duration::from_millis(100) {
            return Live {
                generated,
                ..self.live
            };
        }
        let delta = generated - self.live.generated;
        if self.live.active > 0 && now > self.since {
            self.live.tps = delta as f64 / (now - self.since).as_secs_f64();
            if delta > 0 {
                self.live.last = self.live.tps;
                self.burst = None;
            }
        }
        self.live.generated = generated;
        self.since = now;
        self.live
    }
}

pub(crate) struct ActiveReply(Arc<ServerLoadStats>);

impl Drop for ActiveReply {
    fn drop(&mut self) {
        let mut meter = self.0.meter();
        let active = meter.live.active - 1;
        meter.membership(active, self.0.generated(), Instant::now());
    }
}

pub struct ServerLoadStats {
    /// Process start; `uptime_s` is derived from this on read.
    start_instant: Instant,
    /// Active model id (set once at startup).
    model_id: String,
    meter: Mutex<Meter>,
    pub(crate) output: Arc<AtomicU64>,
    requests_total: AtomicU64,
    lifetime_prompt_tokens: AtomicU64,
    lifetime_gen_tokens: AtomicU64,
    /// Most recent decode throughput, stored as `tok/s * 1000` to keep the
    /// field a plain integer atomic.
    last_tok_per_sec_milli: AtomicU64,
    /// Logical retained attention KV. No process can hold u64::MAX bytes.
    kv_cache_bytes: AtomicU64,
}

impl ServerLoadStats {
    /// Build a fresh shared accumulator anchored at "now".
    pub fn new_arc(model_id: impl Into<String>) -> Arc<Self> {
        eprintln!("[lumen-metrics] v1");
        Arc::new(Self {
            start_instant: Instant::now(),
            model_id: model_id.into(),
            meter: Mutex::new(Meter {
                live: Live {
                    active: 0,
                    capacity: 1,
                    queued: 0,
                    generated: 0,
                    tps: 0.0,
                    last: 0.0,
                },
                since: Instant::now(),
                burst: None,
            }),
            output: Arc::new(AtomicU64::new(0)),
            requests_total: AtomicU64::new(0),
            lifetime_prompt_tokens: AtomicU64::new(0),
            lifetime_gen_tokens: AtomicU64::new(0),
            last_tok_per_sec_milli: AtomicU64::new(0),
            kv_cache_bytes: AtomicU64::new(u64::MAX),
        })
    }

    fn meter(&self) -> MutexGuard<'_, Meter> {
        self.meter.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn generated(&self) -> u64 {
        self.output.load(Ordering::Relaxed)
    }

    pub(crate) fn enqueue(&self) {
        self.meter().live.queued += 1;
    }

    pub(crate) fn admit(self: &Arc<Self>) -> ActiveReply {
        let mut meter = self.meter();
        // An embedded caller can supply its own channel without EngineHandle.
        meter.live.queued = meter.live.queued.saturating_sub(1);
        let active = meter.live.active + 1;
        meter.membership(active, self.generated(), Instant::now());
        ActiveReply(Arc::clone(self))
    }

    #[cfg(feature = "mlx-native")]
    pub(crate) fn set_capacity(&self, capacity: usize) {
        self.meter().live.capacity = capacity;
    }

    /// Run on the HTTP runtime so blocked model calls cannot delay sampling.
    pub fn spawn_sampler(self: &Arc<Self>) {
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut previous = None;
            let mut timer = tokio::time::interval(Duration::from_millis(500));
            timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                timer.tick().await;
                let Some(stats) = weak.upgrade() else { break };
                let sample = stats.meter().sample(stats.generated(), Instant::now());
                if previous != Some(sample) {
                    previous = Some(sample);
                    let Live {
                        active,
                        capacity,
                        queued,
                        generated,
                        tps,
                        last,
                    } = sample;
                    eprintln!(
                        "[lumen-metrics] live active={active} capacity={capacity} queued={queued} generated={generated} tps={tps:.3} last={last:.3}"
                    );
                }
            }
        });
    }

    pub(crate) fn record_elapsed(&self, prompt: u32, generated: u32, started: Instant) {
        let seconds = started.elapsed().as_secs_f64();
        let rate = if seconds > 0.0 {
            f64::from(generated) / seconds
        } else {
            0.0
        };
        self.record(prompt.into(), generated.into(), rate);
    }

    /// Record one completed generation. `tok_per_sec` may be 0.0
    /// when throughput is not measurable.
    pub fn record(&self, prompt_tokens: u64, gen_tokens: u64, tok_per_sec: f64) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.lifetime_prompt_tokens
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        self.lifetime_gen_tokens
            .fetch_add(gen_tokens, Ordering::Relaxed);
        if tok_per_sec > 0.0 {
            let milli = (tok_per_sec * 1000.0).round() as u64;
            self.last_tok_per_sec_milli.store(milli, Ordering::Relaxed);
        }
        eprintln!("[lumen-metrics] completion_tps={tok_per_sec:.3}");
    }

    /// Single engine writer. Emit changes only, independently of decode timings.
    pub(crate) fn publish_kv(&self, bytes: Option<u64>) {
        let value = bytes.unwrap_or(u64::MAX);
        if self.kv_cache_bytes.swap(value, Ordering::Relaxed) != value {
            match bytes {
                Some(n) => eprintln!("[kv-cache] bytes={n}"),
                None => eprintln!("[kv-cache] bytes=unknown"),
            }
        }
    }

    /// Serializable point-in-time view for the `/v1/loads` route.
    pub fn snapshot(&self) -> LoadStatsSnapshot {
        let live = self.meter().live;
        LoadStatsSnapshot {
            model: self.model_id.clone(),
            uptime_s: self.start_instant.elapsed().as_secs_f64(),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            lifetime_prompt_tokens: self.lifetime_prompt_tokens.load(Ordering::Relaxed),
            lifetime_gen_tokens: self.lifetime_gen_tokens.load(Ordering::Relaxed),
            last_tok_per_sec: self.last_tok_per_sec_milli.load(Ordering::Relaxed) as f64 / 1000.0,
            active_seqs: Some(live.active as u64),
            capacity: live.capacity,
            queued_requests: live.queued,
            generated_tokens_total: self.generated(),
            tokens_per_sec: live.tps,
            last_tokens_per_sec: live.last,
            kv_cache_mb: match self.kv_cache_bytes.load(Ordering::Relaxed) {
                u64::MAX => None,
                n => Some(n as f64 / 1_048_576.0),
            },
        }
    }
}

/// JSON body of `GET /v1/loads`.
#[derive(Serialize)]
pub struct LoadStatsSnapshot {
    pub model: String,
    pub uptime_s: f64,
    pub requests_total: u64,
    pub lifetime_prompt_tokens: u64,
    pub lifetime_gen_tokens: u64,
    pub last_tok_per_sec: f64,
    pub active_seqs: Option<u64>,
    pub capacity: usize,
    pub queued_requests: usize,
    /// Committed decode IDs including reasoning and stop tokens, counted as they are decoded: a
    /// reply still running, and one whose client left, are in here and not in `lifetime_gen_tokens`.
    pub generated_tokens_total: u64,
    pub tokens_per_sec: f64,
    pub last_tokens_per_sec: f64,
    pub kv_cache_mb: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_rate_uses_wall_time_and_resets_on_membership_change() {
        let stats = ServerLoadStats::new_arc("two streams");
        let mut meter = stats.meter();
        let now = Instant::now();
        meter.membership(1, 0, now);
        meter.membership(2, 5, now + Duration::from_millis(250));
        let sample = meter.sample(35, now + Duration::from_millis(1000));
        assert_eq!(sample.tps, 40.0);
        meter.membership(1, 40, now + Duration::from_millis(1200));
        assert_eq!(meter.live.tps, 0.0);
        let early = meter.sample(41, now + Duration::from_millis(1201));
        assert_eq!(early.tps, 0.0);
        assert_eq!(early.generated, 41);
        let sample = meter.sample(50, now + Duration::from_millis(1700));
        assert_eq!(sample.tps, 20.0);
        meter.membership(0, 52, now + Duration::from_secs(2));
        assert_eq!(meter.live.tps, 0.0);
        assert_eq!(meter.live.last, 20.0);
        // A short reply entirely between ticks must supersede that last rate.
        meter.membership(1, 52, now + Duration::from_secs(3));
        meter.membership(0, 55, now + Duration::from_millis(3100));
        assert_eq!(meter.live.last, 30.0);
    }

    #[test]
    fn committed_output_is_independent_of_visible_usage_and_reply_cleanup() {
        let stats = ServerLoadStats::new_arc("test");
        stats.enqueue();
        stats.enqueue();
        let first = stats.admit();
        assert_eq!(stats.snapshot().queued_requests, 1);
        {
            let _second = stats.admit();
            assert_eq!(stats.snapshot().active_seqs, Some(2));
            stats.output.fetch_add(20, Ordering::Relaxed);
            stats.record(10, 6, 2.0);
        }
        assert_eq!(stats.snapshot().active_seqs, Some(1));
        drop(first);
        let s = stats.snapshot();
        assert_eq!(s.generated_tokens_total, 20);
        assert_eq!(s.lifetime_gen_tokens, 6);
        assert_eq!(s.active_seqs, Some(0));
        assert_eq!(s.queued_requests, 0);
        assert_eq!(s.tokens_per_sec, 0.0);
    }

    #[test]
    fn retained_kv_distinguishes_unknown_empty_and_fractional_mib() {
        let stats = ServerLoadStats::new_arc("test");
        assert_eq!(stats.snapshot().kv_cache_mb, None);
        stats.publish_kv(Some(524_288));
        assert_eq!(stats.snapshot().kv_cache_mb, Some(0.5));
        stats.publish_kv(Some(0));
        assert_eq!(stats.snapshot().kv_cache_mb, Some(0.0));
        stats.publish_kv(None);
        assert_eq!(stats.snapshot().kv_cache_mb, None);
        assert_eq!(stats.snapshot().requests_total, 0);
    }
}

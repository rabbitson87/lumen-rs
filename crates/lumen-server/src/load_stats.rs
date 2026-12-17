//! Process-lifetime serving counters for the `GET /v1/loads` observability
//! endpoint (WS-F #2). Pure JSON, no Prometheus.
//!
//! All counters are lock-free `AtomicU64`s bumped at the chat
//! generation-completion points in `engine.rs` (both the streaming and
//! non-streaming paths). The route handler reads them via a shared
//! `Arc<ServerLoadStats>` that is created once at startup and cloned into
//! both the `InferenceEngine` (writer) and the `EngineHandle` (reader).
//!
//! `last_tok_per_sec` is stored as `tok/s * 1000` in an integer so the
//! whole struct stays lock-free; the route divides by 1000.0 on read.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::Serialize;

/// Lock-free lifetime accumulators shared between the engine (writer) and
/// the `/v1/loads` route (reader).
pub struct ServerLoadStats {
    /// Process start; `uptime_s` is derived from this on read.
    start_instant: Instant,
    /// Active model id (set once at startup).
    model_id: String,
    active_seqs: AtomicU64,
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
            active_seqs: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            lifetime_prompt_tokens: AtomicU64::new(0),
            lifetime_gen_tokens: AtomicU64::new(0),
            last_tok_per_sec_milli: AtomicU64::new(0),
            kv_cache_bytes: AtomicU64::new(u64::MAX),
        })
    }

    /// Number of streams currently admitted to the batch scheduler.
    #[cfg(feature = "mlx-native")]
    pub(crate) fn set_active_seqs(&self, count: usize) {
        self.active_seqs.store(count as u64, Ordering::Relaxed);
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
    /// when throughput is not measurable (e.g. a stop-sequence early break).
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
        LoadStatsSnapshot {
            model: self.model_id.clone(),
            uptime_s: self.start_instant.elapsed().as_secs_f64(),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            lifetime_prompt_tokens: self.lifetime_prompt_tokens.load(Ordering::Relaxed),
            lifetime_gen_tokens: self.lifetime_gen_tokens.load(Ordering::Relaxed),
            last_tok_per_sec: self.last_tok_per_sec_milli.load(Ordering::Relaxed) as f64 / 1000.0,
            active_seqs: Some(self.active_seqs.load(Ordering::Relaxed)),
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
    pub kv_cache_mb: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::ServerLoadStats;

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

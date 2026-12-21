use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::Serialize;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::config::{
    BackendMode, CorsMode, ExpertMemory, KvQuantNames, PersistentConfig, SpecKind,
};
use crate::flash_next;
use crate::server_exit::{self, ExitCause, StderrTail};
use crate::sysinfo;

/// What the spawned `lumen-server` loads. Mirrors the server-side `ServeMode`
/// and maps 1:1 onto `LUMEN_SERVE` (chat → unset/"chat", image → "image",
/// hybrid → "hybrid"). Hybrid co-resides the LLM + diffusion engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeKind {
    Chat,
    Image,
    Hybrid,
}

impl ServeKind {
    /// True when the diffusion backend is loaded (image or hybrid). Used to
    /// skip the wired-memory ceiling — the ~31 GB diffusion working set exceeds
    /// the LLM-tuned cap and pinning it would OOM the load.
    fn loads_diffusion(self) -> bool {
        matches!(self, ServeKind::Image | ServeKind::Hybrid)
    }
}

/// Tauri event name for streaming server log lines.
pub const EVENT_LOG: &str = "lumen://log";
/// Tauri event name for status transitions (running ↔ stopped).
pub const EVENT_STATUS: &str = "lumen://status";

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum LifecycleState {
    Stopped,
    Starting,
    Running,
    Stopping,
    Crashed,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServerStatus {
    pub state: LifecycleState,
    pub pid: Option<u32>,
    pub port: u16,
    pub host: String,
    pub model_id: Option<String>,
    pub uptime_secs: Option<u64>,
    pub last_error: Option<String>,
}

pub struct ServerSupervisor {
    inner: Mutex<Inner>,
}

struct Inner {
    child: Option<Child>,
    pid: Option<u32>,
    state: LifecycleState,
    started_at: Option<Instant>,
    host: String,
    port: u16,
    model_id: Option<String>,
    last_error: Option<String>,
    metrics: MetricsAccumulator,
    /// The last lines the running server printed on stderr, for the exit log.
    stderr_tail: StderrTail,
}

/// One completion per engine event. Older servers only emit backend/SSE timings.
/// KV accounting is independent of either completion format.
#[derive(Debug, Default)]
struct MetricsAccumulator {
    canonical: bool,
    live: Option<LiveMetrics>,
    kv_cache_bytes: Option<u64>,
    tok_per_sec_ema: Option<f64>,
    ms_per_step_ema: Option<f64>,
    request_times: std::collections::VecDeque<Instant>,
}

const LIVE_PREFIX: &str = "[lumen-metrics] live ";

#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct LiveMetrics {
    pub active: u64,
    pub capacity: u64,
    pub queued: u64,
    pub generated: u64,
    pub tps: f64,
    pub last: f64,
}

impl LiveMetrics {
    fn parse(raw: &str) -> Option<Self> {
        let mut fields = raw.split_ascii_whitespace();
        let mut field = |key: &str| fields.next()?.strip_prefix(key);
        let sample = Self {
            active: field("active=")?.parse().ok()?,
            capacity: field("capacity=")?.parse().ok()?,
            queued: field("queued=")?.parse().ok()?,
            generated: field("generated=")?.parse().ok()?,
            tps: field("tps=")?.parse().ok()?,
            last: field("last=")?.parse().ok()?,
        };
        (fields.next().is_none()
            && sample.capacity > 0
            && [sample.tps, sample.last]
                .iter()
                .all(|n| n.is_finite() && *n >= 0.0))
        .then_some(sample)
    }
}

impl MetricsAccumulator {
    /// EMA smoothing factor — higher = more responsive, lower = more stable.
    const EMA_ALPHA: f64 = 0.3;

    fn observe(&mut self, line: &str) {
        if let Some(raw) = line.strip_prefix(LIVE_PREFIX) {
            // Only replace a complete snapshot. A sampling tick is not a request.
            if let Some(sample) = LiveMetrics::parse(raw) {
                self.live = Some(sample);
            }
            return;
        }
        if let Some(raw) = line.strip_prefix("[kv-cache] bytes=") {
            if raw == "unknown" {
                self.kv_cache_bytes = None;
            } else if raw.bytes().all(|b| b.is_ascii_digit())
                && let Ok(n) = raw.parse()
            {
                self.kv_cache_bytes = Some(n);
            }
            return;
        }
        if line == "[lumen-metrics] v1" {
            self.use_canonical();
            return;
        }
        let tps = if let Some(raw) = line.strip_prefix("[lumen-metrics] completion_tps=") {
            let Ok(tps) = raw.parse::<f64>() else {
                return;
            };
            if !tps.is_finite() || tps < 0.0 {
                return;
            }
            self.use_canonical();
            tps
        } else if !self.canonical {
            let Some(tps) = parse_tok_per_sec(line).filter(|v| (0.1..=1000.0).contains(v)) else {
                return;
            };
            tps
        } else {
            return;
        };
        if tps > 0.0 {
            let next = match self.tok_per_sec_ema {
                Some(prev) => Self::EMA_ALPHA * tps + (1.0 - Self::EMA_ALPHA) * prev,
                None => tps,
            };
            self.tok_per_sec_ema = Some(next);
            self.ms_per_step_ema = Some(1000.0 / next);
        }
        let now = Instant::now();
        self.request_times.push_back(now);
        self.evict_old(now);
    }

    fn use_canonical(&mut self) {
        if !self.canonical {
            self.canonical = true;
            self.request_times.clear();
            self.tok_per_sec_ema = None;
            self.ms_per_step_ema = None;
        }
    }

    fn evict_old(&mut self, now: Instant) {
        let cutoff = Duration::from_secs(60);
        while let Some(&front) = self.request_times.front() {
            if now.duration_since(front) > cutoff {
                self.request_times.pop_front();
            } else {
                break;
            }
        }
    }

    fn snapshot(&mut self) -> ServerMetricsSnapshot {
        self.evict_old(Instant::now());
        ServerMetricsSnapshot {
            live: self.live,
            kv_cache_mb: self.kv_cache_bytes.map(|n| n as f64 / 1_048_576.0),
            tokens_per_sec: self.tok_per_sec_ema,
            ms_per_step: self.ms_per_step_ema,
            requests_per_min: Some(self.request_times.len() as u32),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ServerMetricsSnapshot {
    pub live: Option<LiveMetrics>,
    pub kv_cache_mb: Option<f64>,
    pub tokens_per_sec: Option<f64>,
    pub ms_per_step: Option<f64>,
    pub requests_per_min: Option<u32>,
}

/// Extract a `tok/s` reading from a single log line, if present.
///
/// Recognized formats — see `docs/backend-metrics-convention.md` for the
/// rationale and the rules any new backend must follow:
///
/// 1. `... done: <N> tokens in <T>ms (<R> tok/s)` — decode-finalization
///    emission. The `done:` keyword distinguishes this from prefill /
///    per-step / EOS-mid-decode logs that also carry a `tok/s` reading
///    but are not the canonical end-of-request rate.
/// 2. `steady_rate_recv=<R>tok/s` — SSE stream-timing line (opt-in via
///    `LUMEN_STREAM_TIMING=1`).
///
/// Returns `None` for any other shape so prefill / per-step / aggregate
/// lines don't pollute the EMA.
fn parse_tok_per_sec(line: &str) -> Option<f64> {
    if let Some(rest) = line.split("steady_rate_recv=").nth(1) {
        // "23.45tok/s last_write..." — take up to "tok/s"
        let num = rest.split("tok/s").next()?;
        if let Ok(v) = num.trim().parse::<f64>() {
            return Some(v);
        }
    }
    // Require "done:" before the rate so we only sample the final
    // end-of-decode emission, not prefill / per-step diagnostics that
    // also format their rate as "(N.N tok/s)".
    if !line.contains("done:") {
        return None;
    }
    // Take the LAST " tok/s)" occurrence so a multi-rate done line
    // (`prefill ... (X tok/s) | decode ... (Y tok/s) | e2e ... (Z
    // tok/s)`) reports the end-to-end Z — what the user actually
    // perceives — rather than the prefill X they'd otherwise see.
    if let Some(idx) = line.rfind(" tok/s)") {
        let prefix = &line[..idx];
        let num: String = prefix
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if let Ok(v) = num.parse::<f64>() {
            return Some(v);
        }
    }
    None
}

#[cfg(test)]
mod parse_tests {
    use super::{MetricsAccumulator, parse_tok_per_sec};

    #[test]
    fn live_samples_are_atomic_and_do_not_count_as_completions() {
        let mut metrics = MetricsAccumulator::default();
        assert_eq!(metrics.snapshot().live, None);
        metrics.observe("[kv-cache] bytes=1048576");
        metrics.observe("[lumen-metrics] completion_tps=14");
        metrics.observe(
            "[lumen-metrics] live active=2 capacity=4 queued=1 generated=155 tps=30.5 last=27",
        );
        let sample = metrics.snapshot().live.unwrap();
        assert_eq!(
            (
                sample.active,
                sample.capacity,
                sample.queued,
                sample.generated
            ),
            (2, 4, 1, 155)
        );
        assert_eq!((sample.tps, sample.last), (30.5, 27.0));
        for suffix in ["", "NaN last=3", "-1 last=4", "2 last=inf", "2 last=3 junk"] {
            metrics.observe(&format!(
                "[lumen-metrics] live active=1 capacity=8 queued=0 generated=4 tps={suffix}"
            ));
            assert_eq!(metrics.snapshot().live, Some(sample));
        }
        metrics.observe(
            "[lumen-metrics] live active=0 capacity=4 queued=0 generated=201 tps=0 last=33.5",
        );
        let idle = metrics.snapshot();
        assert_eq!(idle.live.unwrap().last, 33.5);
        assert_eq!(idle.live.unwrap().active, 0);
        assert_eq!(idle.requests_per_min, Some(1));
        assert_eq!(idle.tokens_per_sec, Some(14.0));
        assert_eq!(idle.kv_cache_mb, Some(1.0));
    }

    #[test]
    fn engine_events_replace_legacy_timings_without_losing_kv_or_double_counting() {
        let mut metrics = MetricsAccumulator::default();
        metrics.observe("seq 1 done: 4 tokens in 100 ms (40.0 tok/s)");
        assert_eq!(metrics.snapshot().requests_per_min, Some(1));
        metrics.observe("[kv-cache] bytes=524288");
        metrics.observe("[lumen-metrics] v1");
        metrics.observe("seq 2 done: 4 tokens in 100 ms (40.0 tok/s)");
        metrics.observe("[stream-timing] sse: steady_rate_recv=24.4tok/s");
        assert_eq!(metrics.snapshot().requests_per_min, Some(0));
        assert_eq!(metrics.snapshot().tokens_per_sec, None);
        assert_eq!(metrics.snapshot().kv_cache_mb, Some(0.5));
        metrics.observe("[lumen-metrics] completion_tps=15.125");
        metrics.observe("[lumen-metrics] completion_tps=0.000");
        metrics.observe("[lumen-metrics] v1");
        metrics.observe("[kv-cache] bytes=0");
        assert_eq!(metrics.snapshot().requests_per_min, Some(2));
        assert_eq!(metrics.snapshot().tokens_per_sec, Some(15.125));
        assert_eq!(metrics.snapshot().kv_cache_mb, Some(0.0));
    }

    #[test]
    fn only_valid_completion_rates_switch_the_protocol_without_a_header() {
        let mut metrics = MetricsAccumulator::default();
        for rate in ["-1", "inf", "NaN", "1.0 extra", ""] {
            metrics.observe(&format!("[lumen-metrics] completion_tps={rate}"));
        }
        metrics.observe("[stream-timing] sse: steady_rate_recv=24.4tok/s");
        assert_eq!(metrics.snapshot().requests_per_min, Some(1));
        metrics.observe("[lumen-metrics] completion_tps=0.000");
        metrics.observe("[stream-timing] sse: steady_rate_recv=24.4tok/s");
        assert_eq!(metrics.snapshot().requests_per_min, Some(1));
        assert_eq!(metrics.snapshot().tokens_per_sec, None);
    }

    #[test]
    fn kv_updates_are_exact_and_never_count_as_requests() {
        let mut metrics = MetricsAccumulator::default();
        assert_eq!(metrics.snapshot().kv_cache_mb, None);
        metrics.observe("[kv-cache] bytes=524288");
        for line in [
            "log [kv-cache] bytes=0",
            "[kv-cache] bytes=+1",
            "[kv-cache] bytes=123 bytes",
            "[kv-cache] bytes=18446744073709551616",
        ] {
            metrics.observe(line);
            assert_eq!(metrics.snapshot().kv_cache_mb, Some(0.5));
        }
        metrics.observe("[kv-cache] bytes=0");
        assert_eq!(metrics.snapshot().kv_cache_mb, Some(0.0));
        metrics.observe("[kv-cache] bytes=unknown");
        assert_eq!(metrics.snapshot().kv_cache_mb, None);
        assert_eq!(metrics.snapshot().requests_per_min, Some(0));
        assert_eq!(metrics.snapshot().tokens_per_sec, None);
    }

    #[test]
    fn parses_stream_timing_sse() {
        let line = "[stream-timing] sse: n_deltas=42 first->last_recv=2150.4ms skip2->last_recv=1843.5ms steady_rate_recv=22.78tok/s last_write->DONE_flush=0.4ms";
        assert!((parse_tok_per_sec(line).unwrap() - 22.78).abs() < 1e-6);
    }

    #[test]
    fn parses_mlx_done() {
        let line = "[mlx] seq 7 done: 128 tokens in 2143ms (59.7 tok/s)";
        assert!((parse_tok_per_sec(line).unwrap() - 59.7).abs() < 1e-6);
    }

    #[test]
    fn parses_batched_engine_step() {
        let line = "[batched engine] step: N=4 latency=42.1ms aggregate=15.3 tok/s";
        // No closing paren — current parser only matches "(... tok/s)" form
        // and "steady_rate_recv=...". The aggregate-tok/s log is informational
        // and we don't pull from it. Confirm we don't false-positive.
        assert!(parse_tok_per_sec(line).is_none());
    }

    #[test]
    fn rejects_unrelated_lines() {
        assert!(parse_tok_per_sec("Loading model: foo").is_none());
        assert!(parse_tok_per_sec("Error: tok/s computed wrong").is_none());
    }

    #[test]
    fn rejects_prefill_line() {
        // Prefill lines look almost identical to done lines but represent
        // prompt-processing throughput, not decode rate — must be ignored.
        let line = "[mlx] seq 7 prefill: 4096 tokens in 1500ms (2730.7 tok/s) -> tok=42";
        assert!(parse_tok_per_sec(line).is_none());
    }

    #[test]
    fn rejects_eos_mid_decode() {
        // The mid-decode EOS log carries an instantaneous rate but isn't
        // the canonical end-of-request signal — the trailing "done:" line
        // is what we want to sample.
        let line = "[mlx] seq 7 EOS at step 42 (28.3 tok/s)";
        assert!(parse_tok_per_sec(line).is_none());
    }

    #[test]
    fn parses_gemma4_done() {
        // gemma4_backend emits this format from chat / completion paths.
        let line = "[gemma4] chat done: 42 tokens in 1530ms (27.5 tok/s)";
        assert!((parse_tok_per_sec(line).unwrap() - 27.5).abs() < 1e-6);
    }

    #[test]
    fn parses_gemma4_done_picks_e2e_from_multi_rate_line() {
        // New (post split-prefill-vs-decode) format. Three rates in one
        // line; the parser must surface the LAST one (end-to-end) so the
        // tok/s number the user sees in the UI matches their wall-clock
        // experience, not the prefill burst that always looks faster.
        let line = "[gemma4] chat done: prefill 12tok in 250ms (48.0 tok/s) | decode 100tok in 2000ms (50.0 tok/s) | e2e 112tok in 2250ms (49.8 tok/s)";
        assert!((parse_tok_per_sec(line).unwrap() - 49.8).abs() < 1e-6);
    }
}

#[cfg(test)]
mod resolve_tests {
    use super::{prefer_release_over_dev_debug, use_debug_server};
    use std::path::PathBuf;

    fn tmpdir(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("lumen-resolve-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn prefer_release_when_both_exist() {
        let root = tmpdir("both");
        let debug = root.join("target").join("debug");
        let release = root.join("target").join("release");
        std::fs::create_dir_all(&debug).unwrap();
        std::fs::create_dir_all(&release).unwrap();
        std::fs::write(debug.join("lumen-server"), b"").unwrap();
        std::fs::write(release.join("lumen-server"), b"").unwrap();
        let chosen = prefer_release_over_dev_debug(&debug.join("lumen-server"), false);
        assert_eq!(
            chosen.as_deref(),
            Some(release.join("lumen-server").as_path())
        );
    }

    #[test]
    fn fallback_to_debug_when_no_release() {
        let root = tmpdir("debug-only");
        let debug = root.join("target").join("debug");
        std::fs::create_dir_all(&debug).unwrap();
        std::fs::write(debug.join("lumen-server"), b"").unwrap();
        let chosen = prefer_release_over_dev_debug(&debug.join("lumen-server"), false);
        assert!(
            chosen.is_none(),
            "no release available -> return None so caller keeps debug"
        );
    }

    #[test]
    fn skip_override_for_non_target_paths() {
        // .app bundle sibling: dir != "debug" so override is a no-op.
        let root = tmpdir("bundle");
        let resources = root.join("Contents").join("Resources");
        std::fs::create_dir_all(&resources).unwrap();
        std::fs::write(resources.join("lumen-server"), b"").unwrap();
        let chosen = prefer_release_over_dev_debug(&resources.join("lumen-server"), false);
        assert!(chosen.is_none());
    }

    #[test]
    fn explicit_opt_out_keeps_debug() {
        let root = tmpdir("opt-out");
        let debug = root.join("target").join("debug");
        let release = root.join("target").join("release");
        std::fs::create_dir_all(&debug).unwrap();
        std::fs::create_dir_all(&release).unwrap();
        std::fs::write(debug.join("lumen-server"), b"").unwrap();
        std::fs::write(release.join("lumen-server"), b"").unwrap();
        let chosen = prefer_release_over_dev_debug(&debug.join("lumen-server"), true);
        assert!(chosen.is_none(), "explicit opt-out must short-circuit");
    }

    #[test]
    fn lumen_use_debug_server_is_one_or_true() {
        for on in ["1", "true", "TRUE"] {
            assert!(use_debug_server(Some(on)), "{on}");
        }
        for off in [None, Some(""), Some("0"), Some("yes")] {
            assert!(!use_debug_server(off), "{off:?}");
        }
    }
}

impl ServerSupervisor {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                child: None,
                pid: None,
                state: LifecycleState::Stopped,
                started_at: None,
                host: "127.0.0.1".into(),
                port: 8080,
                model_id: None,
                last_error: None,
                metrics: MetricsAccumulator::default(),
                stderr_tail: StderrTail::default(),
            }),
        })
    }

    /// Live decode metrics aggregated from server stderr. Returns `None`-filled
    /// fields until the first chat request finishes; thereafter EMA-smoothed.
    pub async fn metrics(&self) -> ServerMetricsSnapshot {
        let mut g = self.inner.lock().await;
        g.metrics.snapshot()
    }

    pub async fn status(&self) -> ServerStatus {
        let g = self.inner.lock().await;
        ServerStatus {
            state: g.state.clone(),
            pid: g.pid,
            port: g.port,
            host: g.host.clone(),
            model_id: g.model_id.clone(),
            uptime_secs: g.started_at.map(|t| t.elapsed().as_secs()),
            last_error: g.last_error.clone(),
        }
    }

    pub async fn start(
        self: &Arc<Self>,
        app: AppHandle,
        cfg: &PersistentConfig,
        model_id: &str,
        active_model_bytes: Option<u64>,
        image_model_id: Option<&str>,
        serve: ServeKind,
    ) -> Result<ServerStatus> {
        {
            let g = self.inner.lock().await;
            if !matches!(g.state, LifecycleState::Stopped | LifecycleState::Crashed) {
                anyhow::bail!("server already {:?}", g.state);
            }
        }

        let bin = resolve_binary(cfg.server_binary_path.as_deref())
            .context("resolve lumen-server binary path")?;
        eprintln!("[lumen-app] using lumen-server: {}", bin.display());

        // If a previous app exit (or force-quit / crash) left an orphaned
        // lumen-server holding the configured port, reclaim it before
        // spawning the new one — otherwise bind() fails with EADDRINUSE.
        // Only kills processes whose argv0 name contains "lumen-server" to
        // avoid wiping unrelated services on the same port.
        reclaim_port_if_lumen_server(&cfg.server.host, cfg.server.port);

        let mut cmd = Command::new(&bin);
        cmd.stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        apply_env(
            &mut cmd,
            cfg,
            model_id,
            active_model_bytes,
            image_model_id,
            serve,
            flash_next::DeviceMemory::current(sysinfo::total_ram_bytes().unwrap_or(16 << 30)),
        );

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn lumen-server at {}", bin.display()))?;
        let pid = child.id();

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let started_at = Instant::now();

        {
            let mut g = self.inner.lock().await;
            g.child = Some(child);
            g.pid = pid;
            g.state = LifecycleState::Starting;
            g.started_at = Some(started_at);
            g.metrics = MetricsAccumulator::default();
            g.stderr_tail.clear();
            g.host = cfg.server.host.clone();
            g.port = cfg.server.port;
            // Display id: the LLM when present, else the image model (image-only
            // launches pass an empty `model_id`).
            g.model_id = Some(if model_id.is_empty() {
                image_model_id.unwrap_or(model_id).to_string()
            } else {
                model_id.to_string()
            });
            g.last_error = None;
        }

        // Stream stdout/stderr → frontend. stderr is also tee'd into the
        // metrics accumulator since that's where the engine emits its
        // structured timing lines.
        if let Some(stdout) = stdout {
            let app2 = app.clone();
            let sup2 = Arc::clone(self);
            tokio::spawn(
                async move { pipe_to_event(app2, sup2, stdout, "stdout", started_at).await },
            );
        }
        // The reaper waits for this one: the last lines the server printed are what say why it
        // went, and they can still be in the pipe when the process is already gone.
        let stderr_reader = stderr.map(|stderr| {
            let app2 = app.clone();
            let sup2 = Arc::clone(self);
            tokio::spawn(
                async move { pipe_to_event(app2, sup2, stderr, "stderr", started_at).await },
            )
        });

        // A cold load can exceed a minute. Only the reaper knows that the
        // process exited; until then the user can still stop a slow startup.
        let host = cfg.server.host.clone();
        let port = cfg.server.port;
        // `/v1/models` needs the key once one is configured; without it the
        // probe would read a healthy server as crashed.
        let api_key = cfg.server.api_key.clone().filter(|k| !k.trim().is_empty());
        let app_probe = app.clone();
        let sup = Arc::clone(self);
        tokio::spawn(async move {
            if !probe_until_ready(&sup, started_at, &host, port, api_key.as_deref()).await {
                return;
            }
            let mut g = sup.inner.lock().await;
            if g.started_at != Some(started_at) || g.state != LifecycleState::Starting {
                return;
            }
            g.state = LifecycleState::Running;
            let status = ServerStatus {
                state: g.state.clone(),
                pid: g.pid,
                port: g.port,
                host: g.host.clone(),
                model_id: g.model_id.clone(),
                uptime_secs: g.started_at.map(|t| t.elapsed().as_secs()),
                last_error: g.last_error.clone(),
            };
            let _ = app_probe.emit(EVENT_STATUS, status);
        });

        // Reap child + flip state on exit.
        let sup_reap = Arc::clone(self);
        let app_reap = app.clone();
        tokio::spawn(async move {
            // Take the child out of the lock so we can `.wait()` without
            // holding the mutex.
            let child_opt = {
                let mut g = sup_reap.inner.lock().await;
                if g.started_at != Some(started_at) {
                    return;
                }
                g.child.take()
            };
            if let Some(mut child) = child_opt {
                let status = child.wait().await;
                // Its last words may still be in the pipe; they are the evidence of why it went.
                if let Some(reader) = stderr_reader {
                    let _ = tokio::time::timeout(STDERR_DRAIN, reader).await;
                }
                let mut g = sup_reap.inner.lock().await;
                if g.started_at != Some(started_at) {
                    return;
                }
                g.metrics = MetricsAccumulator::default();
                let mut exit_record = None;
                if g.state != LifecycleState::Stopping {
                    let cause = status.as_ref().map_or(ExitCause::Unknown, ExitCause::of);
                    g.state = LifecycleState::Crashed;
                    g.last_error = Some(cause.crashed_message());
                    exit_record = Some(
                        server_exit::ExitRecord {
                            unix_secs: unix_secs_now(),
                            pid: g.pid,
                            model_id: g.model_id.as_deref(),
                            uptime: Some(started_at.elapsed()),
                            cause,
                            tail: &g.stderr_tail,
                        }
                        .render(),
                    );
                } else {
                    g.state = LifecycleState::Stopped;
                }
                g.pid = None;
                g.started_at = None;
                let status = ServerStatus {
                    state: g.state.clone(),
                    pid: g.pid,
                    port: g.port,
                    host: g.host.clone(),
                    model_id: g.model_id.clone(),
                    uptime_secs: None,
                    last_error: g.last_error.clone(),
                };
                drop(g);
                let _ = app_reap.emit(EVENT_STATUS, status);
                if let Some(text) = exit_record {
                    write_exit_record(text).await;
                }
            }
        });

        Ok(self.status().await)
    }

    /// Synchronous best-effort kill for app-exit cleanup. Tauri's
    /// `RunEvent::ExitRequested` fires on the event-loop thread and may
    /// `std::process::exit()` before any tokio runtime drop, so we can't
    /// rely on `kill_on_drop` or the async `stop()` path — both need a live
    /// runtime. Instead grab the PID via `try_lock` and send signals
    /// directly via `nix::kill`. SIGTERM → 3 s grace → SIGKILL fallback.
    /// Returns silently if no server is running or the lock is contended
    /// (treat both as "nothing to clean up").
    pub fn shutdown_blocking(&self) {
        use nix::sys::signal::{Signal, kill};
        use nix::unistd::Pid;

        let pid = match self.inner.try_lock() {
            Ok(g) => g.pid,
            Err(_) => return,
        };
        let Some(pid) = pid else { return };
        let pid_t = Pid::from_raw(pid as i32);

        if kill(pid_t, Signal::SIGTERM).is_err() {
            return;
        }

        // Poll for exit every 100 ms up to 3 s. `kill(pid, 0)` returns Err
        // (ESRCH) once the process is reaped — that's our exit signal.
        for _ in 0..30 {
            std::thread::sleep(Duration::from_millis(100));
            if kill(pid_t, None).is_err() {
                return;
            }
        }

        let _ = kill(pid_t, Signal::SIGKILL);
    }

    pub async fn stop(&self, app: AppHandle) -> Result<ServerStatus> {
        let pid = {
            let mut g = self.inner.lock().await;
            if !matches!(g.state, LifecycleState::Running | LifecycleState::Starting) {
                return Ok(ServerStatus {
                    state: g.state.clone(),
                    pid: g.pid,
                    port: g.port,
                    host: g.host.clone(),
                    model_id: g.model_id.clone(),
                    uptime_secs: g.started_at.map(|t| t.elapsed().as_secs()),
                    last_error: g.last_error.clone(),
                });
            }
            g.state = LifecycleState::Stopping;
            g.pid
        };

        // Send SIGTERM via nix; fall back to SIGKILL via the Child handle
        // after 5 s if it hasn't exited.
        if let Some(pid) = pid {
            use nix::sys::signal::{Signal, kill};
            use nix::unistd::Pid;
            let _ = kill(Pid::from_raw(pid as i32), Signal::SIGTERM);
        }

        // Watchdog — escalate to SIGKILL if needed.
        let sup_kill = self.inner.lock().await;
        drop(sup_kill);
        tokio::time::sleep(Duration::from_secs(5)).await;
        {
            let mut g = self.inner.lock().await;
            if matches!(g.state, LifecycleState::Stopping) {
                if let Some(child) = g.child.as_mut() {
                    let _ = child.start_kill();
                }
            }
        }
        let _ = app.emit(EVENT_STATUS, self.status().await);
        Ok(self.status().await)
    }
}

/// Max lines coalesced into one `EVENT_LOG` emit, and the idle window after
/// which a partial batch is flushed.
const LOG_BATCH_MAX: usize = 512;
const LOG_FLUSH_INTERVAL: Duration = Duration::from_millis(50);

/// Drain the batch: observe stderr metrics under ONE lock, then emit the whole
/// `Vec<LogLine>` as a single IPC event. `batch` is left empty (capacity reset).
async fn flush_log_batch(
    app: &AppHandle,
    sup: &Arc<ServerSupervisor>,
    is_stderr: bool,
    started_at: Instant,
    batch: &mut Vec<LogLine>,
) {
    if batch.is_empty() {
        return;
    }
    if is_stderr {
        let mut g = sup.inner.lock().await;
        // Readers can drain buffered lines after their process has exited.
        if g.started_at == Some(started_at) {
            for l in batch.iter() {
                g.metrics.observe(&l.line);
                g.stderr_tail.push(&l.line);
            }
        } else if g.started_at.is_some() {
            batch.clear();
            return;
        }
    }
    let _ = app.emit(EVENT_LOG, std::mem::take(batch));
}

/// How long the reaper waits for the stderr reader to reach end of file once the server is gone.
const STDERR_DRAIN: Duration = Duration::from_secs(2);

fn unix_secs_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Append an unexpected exit to `server-exits.log` in the config directory. Failing to write the
/// log must not cost the status update, so it is reported on the app's own stderr and no more.
async fn write_exit_record(text: String) {
    let written = match crate::config::config_dir() {
        Ok(dir) => tokio::task::spawn_blocking(move || server_exit::append(&dir, &text))
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r.map_err(|e| e.to_string())),
        Err(e) => Err(format!("{e:#}")),
    };
    if let Err(e) = written {
        eprintln!("[lumen-app] could not write {}: {e}", server_exit::LOG_FILE);
    }
}

/// Read the child's stdout/stderr line-by-line and forward it to the webview.
///
/// Lines are **batched** (size + time window) into a single `EVENT_LOG` carrying
/// a `Vec<LogLine>` rather than one IPC event per line. Under a log flood (an
/// agentic client with verbose env can emit 10k+ lines/s) per-line emits would
/// saturate the Tauri main loop (which also drives the UI) and, because the read
/// loop and emit shared a task, back-pressure could fill the OS pipe and stall
/// the server's `eprintln!` → freeze the inference engine. Batching cuts IPC
/// events ~512× and collapses the frontend's per-line O(n) state update to one
/// per batch, so the read side keeps draining the pipe and the engine never
/// blocks on logging.
async fn pipe_to_event<R: tokio::io::AsyncRead + Unpin>(
    app: AppHandle,
    sup: Arc<ServerSupervisor>,
    reader: R,
    stream: &str,
    started_at: Instant,
) {
    let mut lines = BufReader::new(reader).lines();
    let is_stderr = stream == "stderr";
    let mut batch: Vec<LogLine> = Vec::with_capacity(LOG_BATCH_MAX);
    loop {
        let mut flush;
        tokio::select! {
            res = lines.next_line() => match res {
                Ok(Some(line)) => {
                    // A continuous stream of logs can starve the idle flush.
                    flush = is_stderr && line.starts_with(LIVE_PREFIX);
                    batch.push(LogLine {
                        stream: stream.into(),
                        line,
                        ts_unix_ms: now_ms(),
                    });
                    if batch.len() >= LOG_BATCH_MAX {
                        flush = true;
                    }
                }
                // EOF or read error — flush what we have and exit.
                _ => {
                    flush_log_batch(&app, &sup, is_stderr, started_at, &mut batch).await;
                    return;
                }
            },
            // Idle flush: the sleep is recreated each iteration, so a sustained
            // flood keeps resetting it and only the size cap fires (max batching);
            // when input goes quiet a partial batch ships within the window.
            _ = tokio::time::sleep(LOG_FLUSH_INTERVAL), if !batch.is_empty() => {
                flush = true;
            }
        }
        if flush {
            flush_log_batch(&app, &sup, is_stderr, started_at, &mut batch).await;
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct LogLine {
    stream: String,
    line: String,
    ts_unix_ms: u128,
}

fn now_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

async fn probe_until_ready(
    supervisor: &ServerSupervisor,
    started_at: Instant,
    host: &str,
    port: u16,
    api_key: Option<&str>,
) -> bool {
    let url = format!("http://{}:{}/v1/models", host, port);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(800))
        .build()
        .expect("reqwest client");
    loop {
        {
            let g = supervisor.inner.lock().await;
            if g.started_at != Some(started_at) || g.state != LifecycleState::Starting {
                return false;
            }
        }
        let mut probe = client.get(&url);
        if let Some(key) = api_key {
            probe = probe.bearer_auth(key.trim());
        }
        if let Ok(r) = probe.send().await {
            if r.status().is_success() {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[cfg(test)]
mod startup_tests {
    use super::*;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn a_failed_probe_can_recover_but_cannot_follow_a_replacement_process() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let sup = ServerSupervisor::new();
        let start = Instant::now();
        {
            let mut g = sup.inner.lock().await;
            g.started_at = Some(start);
            g.state = LifecycleState::Starting;
        }
        let serve = tokio::spawn(async move {
            for status in ["503 Unavailable", "200 OK"] {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut lines = BufReader::new(&mut stream).lines();
                while let Some(line) = lines.next_line().await.unwrap() {
                    if line.is_empty() {
                        break;
                    }
                }
                let response =
                    format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        let probe = || probe_until_ready(&sup, start, "127.0.0.1", port, None);
        assert!(
            tokio::time::timeout(Duration::from_secs(5), probe())
                .await
                .unwrap()
        );
        serve.await.unwrap();
        sup.inner.lock().await.started_at = Some(Instant::now());
        assert!(
            !tokio::time::timeout(Duration::from_secs(2), probe())
                .await
                .unwrap()
        );
    }
}

/// Whether a converted Qwen4's plan holds every expert although the allowance cannot. The plan
/// lets the GPU's share decide that, not the allowance ("beyond the allowance" in the app), but
/// the runner plans within `LUMEN_MEMORY_LIMIT_GB` as a hard cap: sending the allowance would turn
/// the plan into a pool, at half the speed it promised and without a word. The server's own cap
/// applies instead.
fn resident_beyond_allowance(
    cfg: &PersistentConfig,
    qwen4: bool,
    device: flash_next::DeviceMemory,
) -> bool {
    qwen4
        && cfg.context.auto_memory
        && crate::memory_plan::preview_with_ram(cfg, None, device)
            .is_some_and(|plan| plan.resident_experts == Some(true) && plan.exceeds_budget)
}

/// Map `PersistentConfig` → subprocess env. Typed fields are emitted first;
/// `env_overrides` is applied last so it wins on collision (the UI surfaces a
/// "shadowed by override" warning when this happens).
fn apply_env(
    cmd: &mut Command,
    cfg: &PersistentConfig,
    model_id: &str,
    active_model_bytes: Option<u64>,
    image_model_id: Option<&str>,
    serve: ServeKind,
    device: flash_next::DeviceMemory,
) {
    // ── Core ────────────────────────────────────────────────────────
    // An empty id (an image-only launch) would resolve `config.json` against the working directory.
    let qwen4 = !model_id.is_empty()
        && crate::models::qwen4_layout(Path::new(model_id))
            == Some(crate::models::Qwen4Layout::Converted);
    // MODEL_ID selects the LLM; omit it for image-only launches (empty id), which
    // load no LLM. In chat mode the server has no default and asks for one.
    if !model_id.is_empty() {
        cmd.env("MODEL_ID", model_id);
    }
    cmd.env("PORT", cfg.server.port.to_string())
        .env("LUMEN_HOST", &cfg.server.host);

    // IMAGE_MODEL_ID selects the diffusion pipeline (4-bit `flux2-dev` vs the
    // bf16 `black-forest-labs/FLUX.2-dev`). The server reads this — NOT MODEL_ID
    // — for the image backend, so it must be set whenever diffusion is loaded.
    if let Some(im) = image_model_id {
        cmd.env("IMAGE_MODEL_ID", im);
    }

    // Serve mode → LUMEN_SERVE. Chat leaves it unset (server defaults to chat);
    // image / hybrid select the diffusion backend (hybrid keeps the LLM too).
    // Crucially we must NOT pin a wired limit below when diffusion is loaded —
    // the working set (~31 GB) exceeds the device recommended set and pinning it
    // OOM-kills the load (see the memory-caps block).
    match serve {
        ServeKind::Chat => {}
        ServeKind::Image => {
            cmd.env("LUMEN_SERVE", "image");
        }
        ServeKind::Hybrid => {
            cmd.env("LUMEN_SERVE", "hybrid");
        }
    }

    match cfg.server.cors {
        CorsMode::Off => cmd.env("LUMEN_CORS", "off"),
        CorsMode::Localhost => cmd.env("LUMEN_CORS", "localhost"),
        CorsMode::All => cmd.env("LUMEN_CORS", "all"),
    };
    if let Some(k) = &cfg.server.api_key {
        cmd.env("LUMEN_API_KEY", k);
    }

    // ── Metal memory caps ──────────────────────────────────────────
    // Image / hybrid modes manage their own governors server-side (skip the
    // wired ceiling because the ~31 GB diffusion working set exceeds the device
    // recommended set). Pinning a wired/byte limit from here would re-introduce
    // the OOM, so leave all caps unset and let the server pick its defaults.
    if serve.loads_diffusion() {
        // no-op: server-side image/hybrid memory defaults apply.
    } else if !cfg.typed_memory_caps() {
        cmd.env("LUMEN_DISABLE_WIRED_LIMIT", "1");
    } else {
        // Wired limit precedence:
        //   1. User-set `wired_limit_gb` (GB-rounded knob in the SERVER card)
        //   2. Active model byte size — exactly matches the weights file so a
        //      14.45 GB model isn't truncated to a 14 GB ceiling
        //   3. Server-side default (28 GB)
        if let Some(g) = cfg.server.wired_limit_gb {
            cmd.env("LUMEN_WIRED_LIMIT_GB", g.to_string());
        } else if let Some(b) = active_model_bytes
            && !flash_next::is_flash_next_id(model_id)
            && !qwen4
        {
            // Flash-Next and Qwen4 stream experts and embeddings from SSD.
            cmd.env("LUMEN_WIRED_LIMIT_BYTES", b.to_string());
        }
        cmd.env(lumen_core::gpu::CAP_ENV, cfg.gpu_cap_percent().to_string());
        if let Some(g) = cfg.server.cache_limit_gb {
            cmd.env("LUMEN_CACHE_LIMIT_GB", g.to_string());
        }
        if let Some(g) = cfg.server.memory_limit_gb
            && !resident_beyond_allowance(cfg, qwen4, device)
        {
            cmd.env("LUMEN_MEMORY_LIMIT_GB", g.to_string());
        }
    }

    // ── Disk KV cache (persistent prefix-cache tier) ───────────────
    // The server's tier is on unless told otherwise, so "off" has to be sent. Its free-space
    // floor (`LUMEN_KV_DISK_MIN_FREE_GB`) has no control here and keeps the server's default.
    if !cfg.server.kv_disk_enabled {
        cmd.env("LUMEN_KV_DISK", "0");
    } else {
        cmd.env("LUMEN_KV_DISK", "1");
        cmd.env(
            "LUMEN_KV_DISK_MAX_GB",
            cfg.server.kv_disk_max_gb.to_string(),
        );
        cmd.env(
            "LUMEN_KV_DISK_TTL_SECS",
            cfg.server.kv_disk_ttl_secs.to_string(),
        );
    }

    // ── Loader / warmup ────────────────────────────────────────────
    if let Some(eid) = &cfg.server.embedding_model_id {
        if !eid.is_empty() {
            cmd.env("EMBEDDING_MODEL_ID", eid);
        }
    }
    if let Some(p) = &cfg.server.local_model_dir {
        // Only the Gemma 4 loader reads a weights directory apart from
        // MODEL_ID; every other model loads from MODEL_ID alone.
        cmd.env("LUMEN_GEMMA4_DIR", p.to_string_lossy().as_ref());
    }
    if cfg.server.skip_warmup {
        cmd.env("SKIP_WARMUP", "1");
    }

    // ── Quantization ───────────────────────────────────────────────
    // The KV card, under the names the launched model reads (`KvQuantNames`). The TurboQuant
    // lever was retired from the user-facing surface in schema v8 — empirical sweeps
    // (2026-05-26) showed TQ is net-negative on Apple Silicon batch=1 at every context length
    // tested — so no TQ variable is emitted; the kernel code remains in-tree behind dev-only
    // `LUMEN_GEMMA4_TQ_*` variables that can still be set through the Env Overrides tab.
    for (key, value) in cfg.quant.env(KvQuantNames::of_model(model_id)) {
        cmd.env(key, value);
    }

    // ── Context ────────────────────────────────────────────────────
    // Three knobs from the CONTEXT card; each maps to a single env var the
    // server reads at startup. `sliding=0` means "use the model's built-in
    // sliding window from config.json" (i.e. no override).
    cmd.env("LUMEN_MAX_CTX", cfg.context.max.to_string());
    cmd.env("LUMEN_PREFILL_CHUNK", cfg.context.prefill.to_string());
    if cfg.context.sliding > 0 {
        cmd.env("LUMEN_SLIDING_WINDOW", cfg.context.sliding.to_string());
    }
    // Default `max_tokens` budget when the API client omits the field on
    // /v1/chat/completions or /v1/completions. `0` is forwarded as "unbounded
    // — generate until EOS / stop / context budget".
    //
    // The same value is also emitted as `LUMEN_MAX_TOKENS_CAP` so the
    // UI knob acts as a single ceiling: clients that send an explicit
    // `max_tokens` (e.g. Ayla hard-coding the full 256K ctx window) are
    // capped to the same value, instead of falling through to the
    // server's compiled-in 2048 default. `0` keeps the cap disabled,
    // matching the "unbounded" semantics of `LUMEN_DEFAULT_MAX_TOKENS=0`.
    cmd.env(
        "LUMEN_DEFAULT_MAX_TOKENS",
        cfg.context.default_max_tokens.to_string(),
    );
    cmd.env(
        "LUMEN_MAX_TOKENS_CAP",
        cfg.context.default_max_tokens.to_string(),
    );

    // ── Flash-Next settings ────────────────────────────────────────
    // Only a Flash-Next launch carries them: `LUMEN_MOE_EXPERT_CACHE_GB` means something else to
    // the other MoE loader, and `LUMEN_MAX_PROMPT_TOKENS` would change another family's prompt
    // cap. Each is sent only when the user chose a value other than the server's default.
    //
    // Flash-Next plans its expert pool around the longest prompt, which it reads as the server's
    // prompt cap: `LUMEN_MAX_PROMPT_TOKENS`, else the legacy `LUMEN_PREFILL_CHUNK` emitted above
    // (the Prefill card, 40,960 by default: the other families' setting, and far more KV than a
    // 16-36 GB Mac can spare). So unless the settings name a longest prompt, send it the
    // machine's default (16,384 tokens, 8,192 on a tight Mac; the system probe's own fallback is a
    // 16 GB Mac). An env override of the same name is applied below and wins.
    if qwen4 {
        // Resident is the server's own default, so only the pool is sent. Where the experts live
        // is chosen here whatever the memory plan below does with the allowance.
        if cfg.context.expert_memory == ExpertMemory::Pool {
            cmd.env("LUMEN_QWEN4_RESIDENT_EXPERTS", "0");
        }
        // The shared runner plans its expert pool around the longest prompt.
        // Keep manual limits and don't import another model's expert settings.
        if cfg.context.auto_memory && !cfg.env_overrides.contains_key("LUMEN_PREFILL_CHUNK") {
            if let Some(plan) = crate::memory_plan::preview_with_ram(cfg, None, device)
                && let Some(pool) = plan.expert_pool_bytes
            {
                cmd.env("LUMEN_MAX_PROMPT_TOKENS", plan.context_tokens.to_string());
                cmd.env(
                    "LUMEN_MOE_EXPERT_CACHE_GB",
                    format!("{:.9}", pool as f64 / 1e9),
                );
            } else {
                cmd.env(
                    "LUMEN_MAX_PROMPT_TOKENS",
                    flash_next::default_prompt_tokens(cfg, device).to_string(),
                );
            }
        }
    } else if flash_next::is_flash_next_id(model_id) {
        let typed = cfg.flash_next.env();
        if !typed.iter().any(|(k, _)| *k == "LUMEN_MAX_PROMPT_TOKENS") {
            cmd.env(
                "LUMEN_MAX_PROMPT_TOKENS",
                flash_next::default_prompt_tokens(cfg, device).to_string(),
            );
        }
        for (key, value) in typed {
            cmd.env(key, value);
        }
        if let Some((key, value)) = flash_next::copy_env(cfg, Path::new(model_id)) {
            cmd.env(key, value);
        }
    }

    // ── Advanced ───────────────────────────────────────────────────
    match cfg.advanced.backend_mode {
        BackendMode::Auto => {}
        BackendMode::MlxNative => {
            cmd.env("LUMEN_MLX_BACKEND", "mlx-native");
        }
    }
    match cfg.advanced.spec_kind {
        SpecKind::Off => {}
        SpecKind::Lookup => {
            cmd.env("LUMEN_SPEC", "lookup");
        }
        SpecKind::Mtp => {
            cmd.env("LUMEN_SPEC", "mtp");
        }
    }
    if let Some(n) = cfg.advanced.spec_draft_n_max {
        // `LUMEN_SPEC_DRAFT_N_MAX` was never read by anything; the runner's
        // knob is `LUMEN_SPEC_K`.
        cmd.env("LUMEN_SPEC_K", n.to_string());
    }
    if cfg.advanced.batched_engine {
        // `BATCHED_ENGINE` drove the Candle scheduler, which is gone. MLX has
        // its own, behind this flag.
        cmd.env("LUMEN_MLX_BATCH_DECODE", "1");
    }
    // Batch width for the MLX scheduler above. The five other `PAGED_*` vars
    // this used to emit went out with the PagedAttention crate — nothing had
    // read them since the Candle backend was removed, so toggling them in the
    // app silently did nothing.
    if let Some(n) = cfg.advanced.mlx_batch_max {
        cmd.env("LUMEN_MLX_BATCH_MAX", n.to_string());
    }

    // ── Free-form overrides ────────────────────────────────────────
    // Applied last so they override the typed fields above. The UI shows a
    // "shadowing" warning when a key set here is also a typed field.
    for (k, v) in &cfg.env_overrides {
        if k.is_empty() {
            continue;
        }
        cmd.env(k, v);
    }
}

/// The exact environment [`ServerSupervisor::start`] would hand the server for
/// this config, without spawning anything.
///
/// Exposed because "the server behaves the same when the app starts it" is a
/// claim that needs checking, and the launch is two dozen variables wide with
/// several of them changing server decisions — this makes that surface
/// enumerable instead of implied, and reachable from a test or a script.
///
/// The button itself *is* drivable, for the record: AppleScript UI scripting
/// (`System Events … click at`) fails with `-25204` without an Accessibility
/// grant, but posting a `CGEvent` to the HID tap is the same layer a physical
/// mouse feeds and needs no grant. That is the real end-to-end check; this is
/// the one that runs unattended.
pub fn launch_env(
    cfg: &PersistentConfig,
    model_id: &str,
    active_model_bytes: Option<u64>,
    image_model_id: Option<&str>,
    serve: ServeKind,
) -> BTreeMap<String, String> {
    launch_env_for_device(
        cfg,
        model_id,
        active_model_bytes,
        image_model_id,
        serve,
        flash_next::DeviceMemory::current(sysinfo::total_ram_bytes().unwrap_or(16 << 30)),
    )
}

/// [`launch_env`] on a Mac with `ram_bytes` of RAM, for the one value that depends on it.
pub fn launch_env_on(
    cfg: &PersistentConfig,
    model_id: &str,
    active_model_bytes: Option<u64>,
    image_model_id: Option<&str>,
    serve: ServeKind,
    ram_bytes: Option<u64>,
) -> BTreeMap<String, String> {
    launch_env_for_device(
        cfg,
        model_id,
        active_model_bytes,
        image_model_id,
        serve,
        ram_bytes.unwrap_or(16 << 30).into(),
    )
}

fn launch_env_for_device(
    cfg: &PersistentConfig,
    model_id: &str,
    active_model_bytes: Option<u64>,
    image_model_id: Option<&str>,
    serve: ServeKind,
    device: flash_next::DeviceMemory,
) -> BTreeMap<String, String> {
    let mut cmd = Command::new("/usr/bin/true");
    apply_env(
        &mut cmd,
        cfg,
        model_id,
        active_model_bytes,
        image_model_id,
        serve,
        device,
    );
    cmd.as_std()
        .get_envs()
        .filter_map(|(k, v)| {
            Some((
                k.to_string_lossy().into_owned(),
                v?.to_string_lossy().into_owned(),
            ))
        })
        .collect()
}

#[cfg(test)]
mod launch_env_tests {
    use super::*;
    use crate::config::{
        FlashNextConfig, FlashNextCopy, FlashNextDraftHead, FlashNextIoMode, FlashNextPack,
        QuantKvMode,
    };

    #[test]
    fn gpu_cap_round_trips_and_respects_environment_overrides() {
        let mut cfg = PersistentConfig::default();
        let raw = toml::to_string(&cfg.server).unwrap();
        let legacy = raw.replace("gpu_cap_percent = 88", "");
        let old: crate::config::ServerConfig = toml::from_str(&legacy).unwrap();
        assert_eq!(old.gpu_cap_percent, 88);
        for value in [-1, 0, 89, 100, 101, 999] {
            let saved = raw.replace(
                "gpu_cap_percent = 88",
                &format!("gpu_cap_percent = {value}"),
            );
            cfg.server = toml::from_str(&saved).unwrap();
            let env = launch_env_on(&cfg, "model", None, None, ServeKind::Chat, None);
            assert_eq!(
                env[lumen_core::gpu::CAP_ENV],
                lumen_core::gpu::percent(value).to_string()
            );
        }
        cfg.env_overrides
            .insert(lumen_core::gpu::CAP_ENV.into(), "95".into());
        let env = launch_env_on(&cfg, "model", None, None, ServeKind::Chat, None);
        assert_eq!(env[lumen_core::gpu::CAP_ENV], "95");
        assert_eq!(cfg.gpu_cap_percent(), 95);
    }

    #[test]
    fn bypassed_caps_match_the_streamed_models_launch() {
        use lumen_core::gpu::{CAP_ENV, DEFAULT_PERCENT};
        for mode in ["hybrid", "disabled", "override"] {
            let mut cfg = PersistentConfig::default();
            cfg.server.gpu_cap_percent = 100;
            cfg.server.memory_limit_gb = Some(5);
            let mut serve = ServeKind::Chat;
            match mode {
                "hybrid" => {
                    cfg.active_image_model = Some("image".into());
                    serve = ServeKind::Hybrid;
                }
                "disabled" => cfg.server.disable_wired_limit = true,
                _ => {
                    cfg.env_overrides
                        .insert("LUMEN_DISABLE_WIRED_LIMIT".into(), "1".into());
                }
            }
            let launch = |cfg: &PersistentConfig| {
                launch_env_on(
                    cfg,
                    FLASH_NEXT_ID,
                    None,
                    cfg.active_image_model.as_deref(),
                    serve,
                    Some(36 * GIB),
                )
            };
            assert!(!launch(&cfg).contains_key(CAP_ENV));
            assert_eq!(cfg.gpu_cap_percent(), DEFAULT_PERCENT);
            assert_eq!(
                flash_next::launch_plan(&cfg, 36 * GIB, flash_next::Build::UNIFORM).memory_limit,
                None
            );
            cfg.env_overrides.insert(CAP_ENV.into(), "95".into());
            assert_eq!(launch(&cfg)[CAP_ENV], "95");
            assert_eq!(cfg.gpu_cap_percent(), 95);
        }
    }

    /// The env a default-config UI launch hands the server.
    fn ui_launch_env(model_id: &str) -> BTreeMap<String, String> {
        launch_env(
            &PersistentConfig::default(),
            model_id,
            None,
            None,
            ServeKind::Chat,
        )
    }

    /// Starting the server from the desktop app is a materially wider launch
    /// than `MODEL_ID=… lumen-server`: it sets two dozen variables the manual
    /// one never does. Verifying behaviour only through the bare launch and
    /// calling it "verified" would leave the path most users actually take
    /// unexercised — and two of these variables change decisions that a
    /// verification pass would otherwise attribute to the model.
    ///
    /// The load-bearing one is `LUMEN_PREFILL_CHUNK`. Its name says "chunk",
    /// the CONTEXT card presents it as one, and the server *also* reads it as
    /// the legacy fallback for the prompt-size reject cap
    /// (`resolve_prompt_cap`: `LUMEN_MAX_PROMPT_TOKENS` → `LUMEN_PREFILL_CHUNK`
    /// → 16384). The app never sets `LUMEN_MAX_PROMPT_TOKENS`, so the CONTEXT
    /// card silently *is* the reject cap under a UI launch, at a different
    /// value from the bare default. That is exactly the guard the tool-schema
    /// count feeds, so it is pinned here rather than rediscovered.
    #[test]
    fn the_ui_launch_hands_the_server_a_different_prompt_cap_than_a_bare_one() {
        let env = ui_launch_env("/models/Qwen3.8-27B-MTPLX-Speed");

        assert_eq!(
            env.get("MODEL_ID").map(String::as_str),
            Some("/models/Qwen3.8-27B-MTPLX-Speed"),
            "the resolved on-disk path is what reaches the server, not the HF id",
        );

        // The reject cap, arriving under a name that does not say so.
        assert_eq!(
            env.get("LUMEN_PREFILL_CHUNK").map(String::as_str),
            Some("40960")
        );
        assert!(
            !env.contains_key("LUMEN_MAX_PROMPT_TOKENS"),
            "the app has no control for the clear name, which is why the legacy \
             one is load-bearing",
        );

        // Speculative decoding is left OFF by the app at default, which is what
        // lets the server's own MTP auto-enable fire — that auto-enable is
        // gated on `LUMEN_SPEC` being unset, so an app that always set it would
        // silently disable self-speculation for every UI user.
        assert!(
            !env.contains_key("LUMEN_SPEC"),
            "spec_kind: Off must not emit LUMEN_SPEC, or auto-MTP never engages",
        );
        // Same shape: backend_mode Auto must leave the server's own family
        // detection alone.
        assert!(!env.contains_key("LUMEN_MLX_BACKEND"));
    }

    /// Every variable the app emits has to be one the server actually reads.
    /// A typo here is invisible: the subprocess starts, ignores the unknown
    /// name, and the UI control it belongs to does nothing at all — which is
    /// how the `PAGED_*` vars survived the crate they configured being deleted.
    #[test]
    fn every_emitted_variable_is_declared_as_a_typed_key() {
        let env = ui_launch_env("/models/x");
        let typed: std::collections::BTreeSet<&str> = TYPED_ENV_KEYS.iter().copied().collect();
        let stray: Vec<&String> = env.keys().filter(|k| !typed.contains(k.as_str())).collect();
        assert!(
            stray.is_empty(),
            "emitted but not declared in TYPED_ENV_KEYS: {stray:?}",
        );
    }

    const GIB: u64 = 1 << 30;
    const FLASH_NEXT_ID: &str = "/models/pipenetwork--Qwen3.8-Flash-Next-MLX-4bit";
    const GEMMA_ID: &str = "mlx-community/gemma-4-26b-a4b-it-nvfp4";
    const INKLING_ID: &str = "mlx-community/Inkling-2-Mini-oQ4e-mtp";
    const QWEN_IDS: [&str; 3] = [
        "mlx-community/Qwen3.6-35B-A3B-mxfp4",
        "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        FLASH_NEXT_ID,
    ];

    /// Every KV-quantization variable a launch of `model_id` sends, for the KV card set to
    /// `mode` at `bits` (and, in `auto`, from 4,096 prompt tokens).
    fn kv_quant_env(model_id: &str, mode: QuantKvMode, bits: u8) -> BTreeMap<String, String> {
        let env = launch_on(model_id, 36, |c| {
            c.quant.kv_mode = mode;
            c.quant.bits = bits;
            c.quant.kv_auto_threshold_tokens = 4096;
        });
        env.into_iter()
            .filter(|(k, _)| k.contains("QUANT_KV") || k.contains("KV_QUANT"))
            .collect()
    }

    fn pairs(items: &[(&str, &str)]) -> BTreeMap<String, String> {
        items
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    /// Gemma 4 reads the card under its own names, and has since the card was made: a saved cache
    /// is keyed by the launch's environment, so the names and values it gets must not move.
    #[test]
    fn gemma_gets_the_card_under_its_own_names() {
        for id in [GEMMA_ID, "hsng95/gemma-4-26b-a4b-nvfp4-qmax-mlx"] {
            assert_eq!(
                kv_quant_env(id, QuantKvMode::Off, 4),
                pairs(&[
                    ("LUMEN_GEMMA4_QUANT_KV_MODE", "off"),
                    ("LUMEN_GEMMA4_QUANT_KV_BITS", "4"),
                ]),
                "{id}",
            );
            assert_eq!(
                kv_quant_env(id, QuantKvMode::On, 8),
                pairs(&[
                    ("LUMEN_GEMMA4_QUANT_KV_MODE", "on"),
                    ("LUMEN_GEMMA4_QUANT_KV_BITS", "8"),
                ]),
                "{id}",
            );
            assert_eq!(
                kv_quant_env(id, QuantKvMode::Auto, 6),
                pairs(&[
                    ("LUMEN_GEMMA4_QUANT_KV_MODE", "auto"),
                    ("LUMEN_GEMMA4_QUANT_KV_BITS", "6"),
                    ("LUMEN_GEMMA4_QUANT_KV_AUTO_THRESHOLD_TOKENS", "4096"),
                ]),
                "{id}",
            );
        }
    }

    /// A weights folder whose name says nothing (a Gemma 4 fine-tune loaded through
    /// `LUMEN_GEMMA4_DIR`) is still told what it was always told: only an id the app can place as
    /// another family loses the card.
    #[test]
    fn an_id_the_app_cannot_place_keeps_gemmas_names() {
        for id in ["/models/my-finetune", ""] {
            assert_eq!(
                kv_quant_env(id, QuantKvMode::On, 4),
                pairs(&[
                    ("LUMEN_GEMMA4_QUANT_KV_MODE", "on"),
                    ("LUMEN_GEMMA4_QUANT_KV_BITS", "4"),
                ]),
                "{id:?}",
            );
        }
    }

    /// Inkling 2 reads the family-neutral names, and only when the card asks for a quantized
    /// cache: its own default is off, so `off` sends nothing (and a manual
    /// `LUMEN_KV_QUANT_MODE` in the env overrides still decides).
    #[test]
    fn inkling_gets_the_card_under_the_neutral_names_only_when_it_asks() {
        assert_eq!(
            kv_quant_env(INKLING_ID, QuantKvMode::Off, 4),
            BTreeMap::new()
        );
        assert_eq!(
            kv_quant_env(INKLING_ID, QuantKvMode::On, 4),
            pairs(&[("LUMEN_KV_QUANT_MODE", "on"), ("LUMEN_KV_QUANT_BITS", "4")]),
        );
        assert_eq!(
            kv_quant_env(INKLING_ID, QuantKvMode::On, 8),
            pairs(&[("LUMEN_KV_QUANT_MODE", "on"), ("LUMEN_KV_QUANT_BITS", "8")]),
        );
        // `auto` is the server's to refuse (Inkling builds its cache before it knows the
        // prompt): the app sends what the card says, and the server logs that it chose `off`.
        assert_eq!(
            kv_quant_env(INKLING_ID, QuantKvMode::Auto, 4),
            pairs(&[
                ("LUMEN_KV_QUANT_MODE", "auto"),
                ("LUMEN_KV_QUANT_BITS", "4"),
                ("LUMEN_KV_QUANT_AUTO_THRESHOLD_TOKENS", "4096"),
            ]),
        );
    }

    /// Qwen and Flash-Next do not follow the card, so they are sent nothing: the names Gemma
    /// reads mean nothing to them, and being in their saved caches' key they would drop those
    /// caches whenever the card changed.
    #[test]
    fn qwen_and_flash_next_are_sent_no_kv_quant_name() {
        for id in QWEN_IDS {
            for (mode, bits) in [
                (QuantKvMode::Off, 4),
                (QuantKvMode::On, 8),
                (QuantKvMode::Auto, 4),
            ] {
                assert_eq!(
                    kv_quant_env(id, mode, bits),
                    BTreeMap::new(),
                    "{id} {mode:?}"
                );
            }
        }
    }

    /// The card's names are typed keys: an env override of one is flagged as shadowing the card,
    /// and the app cannot send a name it did not declare.
    #[test]
    fn every_kv_quant_name_a_launch_sends_is_declared() {
        let typed: std::collections::BTreeSet<&str> = TYPED_ENV_KEYS.iter().copied().collect();
        for id in [GEMMA_ID, INKLING_ID, "/models/my-finetune"] {
            for mode in [QuantKvMode::Off, QuantKvMode::On, QuantKvMode::Auto] {
                for key in kv_quant_env(id, mode, 4).keys() {
                    assert!(typed.contains(key.as_str()), "{key} ({id}, {mode:?})");
                }
            }
        }
    }

    /// A launch of `model_id` on a Mac with `ram_gib` of RAM. The MLX memory cap is pinned (the
    /// default config probes this machine's RAM for it), so the result does not depend on it.
    fn launch_on(
        model_id: &str,
        ram_gib: u64,
        edit: impl FnOnce(&mut PersistentConfig),
    ) -> BTreeMap<String, String> {
        let mut cfg = PersistentConfig::default();
        cfg.server.memory_limit_gb = Some(64);
        cfg.server.disable_wired_limit = false;
        edit(&mut cfg);
        launch_env_on(
            &cfg,
            model_id,
            None,
            None,
            ServeKind::Chat,
            Some(ram_gib * GIB),
        )
    }

    fn cap(env: &BTreeMap<String, String>) -> Option<&str> {
        env.get("LUMEN_MAX_PROMPT_TOKENS").map(String::as_str)
    }

    /// The server's disk tier is on unless told otherwise, so the launch sends the switch either
    /// way: `1` with the two limits, or `0` alone (sending nothing would leave it on).
    #[test]
    fn the_launch_carries_the_disk_tier_setting_either_way() {
        let tier = |env: &BTreeMap<String, String>| {
            [
                "LUMEN_KV_DISK",
                "LUMEN_KV_DISK_MAX_GB",
                "LUMEN_KV_DISK_TTL_SECS",
            ]
            .map(|k| env.get(k).cloned())
        };
        let some = |v: [&str; 3]| v.map(|s| Some(s.to_string()));

        // The default config: on, 10 GB, 30 days.
        let default = launch_on("/models/x", 36, |_| {});
        assert_eq!(tier(&default), some(["1", "10", "2592000"]));
        // The owner's: on, 100 GB, never expire; an explicit unlimited goes out as 0.
        let owner = launch_on("/models/x", 36, |c| {
            c.server.kv_disk_enabled = true;
            c.server.kv_disk_max_gb = 100;
            c.server.kv_disk_ttl_secs = 0;
        });
        assert_eq!(tier(&owner), some(["1", "100", "0"]));
        let unlimited = launch_on("/models/x", 36, |c| c.server.kv_disk_max_gb = 0);
        assert_eq!(tier(&unlimited), some(["1", "0", "2592000"]));
        // Off: the switch alone.
        let off = launch_on("/models/x", 36, |c| c.server.kv_disk_enabled = false);
        assert_eq!(tier(&off), [Some("0".to_string()), None, None]);
    }

    /// With no wired limit chosen, the app wires as many bytes as the model's files hold: right for a
    /// model loaded into memory, wrong for Flash-Next, whose 100 GB of files stay on the SSD (the OS
    /// refuses a limit bigger than the machine and the server logs a warning).
    #[test]
    fn the_wired_limit_is_the_weights_size_except_for_a_streamed_model() {
        let launch = |model: &str| {
            let mut cfg = PersistentConfig::default();
            cfg.server.memory_limit_gb = Some(64);
            cfg.server.disable_wired_limit = false;
            cfg.server.wired_limit_gb = None;
            launch_env_on(
                &cfg,
                model,
                Some(103_800_000_000),
                None,
                ServeKind::Chat,
                Some(36 * GIB),
            )
        };
        assert_eq!(
            launch("/models/Qwen3.8-27B-MTPLX-Speed")
                .get("LUMEN_WIRED_LIMIT_BYTES")
                .map(String::as_str),
            Some("103800000000")
        );
        assert!(!launch(FLASH_NEXT_ID).contains_key("LUMEN_WIRED_LIMIT_BYTES"));
        assert!(!launch(FLASH_NEXT_ID).contains_key("LUMEN_WIRED_LIMIT_GB"));
    }

    /// Flash-Next reads the server's prompt cap (`LUMEN_MAX_PROMPT_TOKENS`, else the legacy
    /// `LUMEN_PREFILL_CHUNK`) as the longest prompt to plan its expert pool for. The app always
    /// emits the Prefill card as `LUMEN_PREFILL_CHUNK` (40,960), which is the other families'
    /// setting; left alone it would plan a 40K prompt's KV out of a 16-36 GB Mac's pool. So the
    /// app sends the machine's own default.
    #[test]
    fn a_default_flash_next_launch_plans_the_machines_default_prompt() {
        let big = launch_on(FLASH_NEXT_ID, 36, |_| {});
        assert_eq!(cap(&big), Some("16384"));
        let small = launch_on(FLASH_NEXT_ID, 16, |_| {});
        assert_eq!(cap(&small), Some("8192"));
        // The cards the other families use are still emitted, and still not what plans it.
        assert_eq!(
            big.get("LUMEN_PREFILL_CHUNK").map(String::as_str),
            Some("40960")
        );
        assert_eq!(big.get("LUMEN_MAX_CTX").map(String::as_str), Some("81920"));
    }

    #[test]
    fn the_default_follows_the_memory_cap_a_launch_carries() {
        // A 36 GB Mac held to 8 GiB of MLX memory is a tight machine to the server.
        let env = launch_on(FLASH_NEXT_ID, 36, |c| c.server.memory_limit_gb = Some(8));
        assert_eq!(cap(&env), Some("8192"));
        // With no RAM reading the probe's own 16 GB fallback applies.
        let mut cfg = PersistentConfig::default();
        cfg.server.memory_limit_gb = Some(64);
        let env = launch_env_on(&cfg, FLASH_NEXT_ID, None, None, ServeKind::Chat, None);
        assert_eq!(cap(&env), Some("8192"));
    }

    /// A value the user set, as an override or through the calculator's Apply (which writes
    /// one), always wins: `env_overrides` is applied after everything the app derives.
    #[test]
    fn a_prompt_cap_the_user_set_wins() {
        let env = launch_on(FLASH_NEXT_ID, 36, |c| {
            c.env_overrides
                .insert("LUMEN_MAX_PROMPT_TOKENS".into(), "32768".into());
        });
        assert_eq!(cap(&env), Some("32768"));
    }

    #[test]
    fn other_families_and_image_only_launches_are_unchanged() {
        for model in [
            "/models/Qwen3.8-27B-MTPLX-Speed",
            "/models/gemma-4-26b-a4b-4bit",
            "mlx-community/Qwen3.6-35B-A3B-mxfp4",
        ] {
            let env = launch_on(model, 36, |_| {});
            assert_eq!(cap(&env), None, "{model}");
            assert_eq!(
                env.get("LUMEN_PREFILL_CHUNK").map(String::as_str),
                Some("40960")
            );
        }
        // An image-only launch has no LLM, so nothing to plan for.
        let mut cfg = PersistentConfig::default();
        cfg.server.memory_limit_gb = Some(64);
        let env = launch_env_on(
            &cfg,
            "",
            None,
            Some("flux2-dev"),
            ServeKind::Image,
            Some(36 * GIB),
        );
        assert_eq!(cap(&env), None);
    }

    /// Every Flash-Next setting, chosen away from the server's default.
    fn every_flash_next_option_chosen(c: &mut PersistentConfig) {
        c.flash_next = FlashNextConfig {
            expert_cache_gb: Some(8.0),
            max_prompt_tokens: Some(32_768),
            prefill_chunk: Some(512),
            pack: FlashNextPack::Build,
            draft_head: FlashNextDraftHead::Auto,
            io_mode: FlashNextIoMode::Direct,
            io_lanes: Some(16),
            expert_copy: FlashNextCopy::Off,
        };
    }

    /// A Flash-Next weights folder, with the 3-bit copy as a sparse file of `copy_len` bytes
    /// (none when `None`).
    fn flash_next_folder(name: &str, copy_len: Option<u64>) -> PathBuf {
        let dir = std::env::temp_dir()
            .join(format!("lumen-copy-{name}-{}", std::process::id()))
            .join("pipenetwork--Qwen3.8-Flash-Next-MLX-mixed-4_8bit");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();
        if let Some(len) = copy_len {
            let f = std::fs::File::create(dir.join(flash_next::COPY_FILE)).unwrap();
            f.set_len(len).unwrap();
        }
        dir
    }

    /// The copy is served once it is built and the setting allows it; an unfinished copy, which
    /// the server would refuse to load, is not named, and nor is any copy when it is off.
    #[test]
    fn the_3_bit_copy_is_served_only_when_it_is_built_and_allowed() {
        let copy = |name: &str, len: Option<u64>, setting: FlashNextCopy| {
            let dir = flash_next_folder(name, len);
            let env = launch_on(dir.to_str().unwrap(), 36, |c| {
                c.flash_next.expert_copy = setting
            });
            let _ = std::fs::remove_dir_all(dir.parent().unwrap());
            env.get("LUMEN_QWEN4_EXPERT_COPY").cloned()
        };
        let built = Some(flash_next::COPY_BYTES);
        assert_eq!(
            copy("auto", built, FlashNextCopy::Auto).as_deref(),
            Some("3,64,top")
        );
        assert_eq!(copy("off", built, FlashNextCopy::Off), None);
        assert_eq!(copy("none", None, FlashNextCopy::Auto), None);
        let unfinished = copy("part", Some(5_000_000_000), FlashNextCopy::Auto);
        assert_eq!(unfinished, None, "an unfinished copy");
    }

    /// The Flash-Next card's settings reach the child as exactly the values chosen (a plain
    /// number of GB, not `8g`), and the server's defaults are never sent in their place.
    #[test]
    fn the_flash_next_options_reach_the_child_exactly_as_set() {
        let env = launch_on(FLASH_NEXT_ID, 36, every_flash_next_option_chosen);
        for (key, value) in [
            ("LUMEN_MOE_EXPERT_CACHE_GB", "8"),
            ("LUMEN_MAX_PROMPT_TOKENS", "32768"),
            ("LUMEN_QWEN35_PREFILL_CHUNK", "512"),
            ("LUMEN_MOE_PACK", "build"),
            ("LUMEN_QWEN4_MTP", "auto"),
            ("LUMEN_MOE_IO_MODE", "direct"),
            ("LUMEN_MOE_IO_LANES", "16"),
        ] {
            assert_eq!(env.get(key).map(String::as_str), Some(value), "{key}");
        }
        // `auto` is a value only where the setting is the draft head's opt-in; no other option
        // gets its "automatic" default written down.
        assert!(
            env.iter()
                .all(|(k, v)| v != "auto" || k == "LUMEN_QWEN4_MTP"),
            "an `auto` default was sent: {env:?}"
        );
        // A fractional pool and the other spellings of the choices.
        let env = launch_on(FLASH_NEXT_ID, 36, |c| {
            c.flash_next.expert_cache_gb = Some(12.5);
            c.flash_next.pack = FlashNextPack::Off;
            c.flash_next.draft_head = FlashNextDraftHead::On;
            c.flash_next.io_mode = FlashNextIoMode::Buffered;
        });
        let get = |k: &str| env.get(k).map(String::as_str);
        assert_eq!(get("LUMEN_MOE_EXPERT_CACHE_GB"), Some("12.5"));
        assert_eq!(get("LUMEN_MOE_PACK"), Some("off"));
        assert_eq!(get("LUMEN_QWEN4_MTP"), Some("on"));
        assert_eq!(get("LUMEN_MOE_IO_MODE"), Some("buffered"));
    }

    /// With nothing chosen the app sends none of the options: an unset option is the server's own
    /// default, not a written-down copy of it. Only the prompt cap is derived (see above).
    #[test]
    fn with_nothing_chosen_none_of_the_flash_next_options_is_sent() {
        let flash_next_keys = [
            "LUMEN_MOE_EXPERT_CACHE_GB",
            "LUMEN_QWEN35_PREFILL_CHUNK",
            "LUMEN_MOE_PACK",
            "LUMEN_QWEN4_MTP",
            "LUMEN_MOE_IO_MODE",
            "LUMEN_MOE_IO_LANES",
        ];
        let env = launch_on(FLASH_NEXT_ID, 36, |_| {});
        for key in flash_next_keys {
            assert!(!env.contains_key(key), "{key} was sent");
        }
        assert_eq!(cap(&env), Some("16384"));
        // Choosing the default (32 reader threads) is not choosing: still nothing sent.
        let env = launch_on(FLASH_NEXT_ID, 36, |c| c.flash_next.io_lanes = Some(32));
        assert!(!env.contains_key("LUMEN_MOE_IO_LANES"));
    }

    /// The draft head is off unless chosen: off (the default) sends nothing, `auto` and `on` are
    /// sent as such, and no other model ever gets the variable.
    #[test]
    fn the_draft_head_is_sent_only_when_chosen_and_only_to_flash_next() {
        let mtp = |model: &str, head: FlashNextDraftHead| {
            launch_on(model, 36, |c| c.flash_next.draft_head = head)
                .get("LUMEN_QWEN4_MTP")
                .cloned()
        };
        assert_eq!(mtp(FLASH_NEXT_ID, FlashNextDraftHead::Off), None);
        assert_eq!(
            mtp(FLASH_NEXT_ID, FlashNextDraftHead::Auto).as_deref(),
            Some("auto")
        );
        assert_eq!(
            mtp(FLASH_NEXT_ID, FlashNextDraftHead::On).as_deref(),
            Some("on")
        );
        // A fresh config sends nothing for it.
        assert!(
            !launch_on(FLASH_NEXT_ID, 36, |_| {}).contains_key("LUMEN_QWEN4_MTP"),
            "the default is off, and off is the server's own default"
        );
        for model in [
            "/models/Qwen3.8-27B-MTPLX-Speed",
            "/models/gemma-4-26b-a4b-4bit",
            "mlx-community/Qwen3.6-35B-A3B-mxfp4",
        ] {
            for head in [FlashNextDraftHead::Auto, FlashNextDraftHead::On] {
                assert_eq!(mtp(model, head), None, "{model} {head:?}");
            }
        }
    }

    /// A longest prompt chosen in the card replaces the machine's default; clearing it brings the
    /// default back.
    #[test]
    fn a_chosen_prompt_cap_replaces_the_machines_default() {
        let env = launch_on(FLASH_NEXT_ID, 36, |c| {
            c.flash_next.max_prompt_tokens = Some(65_536);
        });
        assert_eq!(cap(&env), Some("65536"));
        let env = launch_on(FLASH_NEXT_ID, 36, |c| c.flash_next.max_prompt_tokens = None);
        assert_eq!(cap(&env), Some("16384"));
    }

    /// An env override is the escape hatch: applied last, it beats the card's value.
    #[test]
    fn an_env_override_beats_the_flash_next_setting() {
        let env = launch_on(FLASH_NEXT_ID, 36, |c| {
            every_flash_next_option_chosen(c);
            c.env_overrides
                .insert("LUMEN_MOE_EXPERT_CACHE_GB".into(), "20".into());
            c.env_overrides
                .insert("LUMEN_MAX_PROMPT_TOKENS".into(), "4096".into());
        });
        let get = |k: &str| env.get(k).map(String::as_str);
        assert_eq!(get("LUMEN_MOE_EXPERT_CACHE_GB"), Some("20"));
        assert_eq!(cap(&env), Some("4096"));
        // The settings without an override keep theirs.
        assert_eq!(get("LUMEN_MOE_IO_LANES"), Some("16"));
    }

    /// The settings belong to Flash-Next: whatever is stored in them, any other model's launch
    /// environment is exactly what it is without them, so a value never leaks into another model
    /// (`LUMEN_MOE_EXPERT_CACHE_GB` is read by the other MoE loader, `LUMEN_MAX_PROMPT_TOKENS` by
    /// every family).
    #[test]
    fn the_flash_next_settings_never_reach_another_models_launch() {
        for model in [
            "/models/Qwen3.8-27B-MTPLX-Speed",
            "/models/gemma-4-26b-a4b-4bit",
            "mlx-community/Qwen3.6-35B-A3B-mxfp4",
            "",
        ] {
            let plain = launch_on(model, 36, |_| {});
            let chosen = launch_on(model, 36, every_flash_next_option_chosen);
            assert_eq!(chosen, plain, "{model:?}");
            assert_eq!(cap(&chosen), None, "{model:?}");
        }
        // An image-only launch has no LLM at all.
        let launch = |edit: fn(&mut PersistentConfig)| {
            let mut cfg = PersistentConfig::default();
            cfg.server.memory_limit_gb = Some(64);
            edit(&mut cfg);
            launch_env_on(
                &cfg,
                "",
                None,
                Some("flux2-dev"),
                ServeKind::Image,
                Some(36 * GIB),
            )
        };
        assert_eq!(
            launch(every_flash_next_option_chosen),
            launch(|_| {}),
            "image launch"
        );
    }

    /// Everything a Flash-Next launch emits, with every option chosen, is a variable the app
    /// declares as typed (so an override of it shows the "shadowed" warning).
    #[test]
    fn a_flash_next_launch_emits_only_declared_variables() {
        let env = launch_on(FLASH_NEXT_ID, 36, every_flash_next_option_chosen);
        let known: std::collections::BTreeSet<&str> = TYPED_ENV_KEYS.iter().copied().collect();
        let stray: Vec<&String> = env.keys().filter(|k| !known.contains(k.as_str())).collect();
        assert!(stray.is_empty(), "emitted but not declared: {stray:?}");
        // And the typed fields cannot name a variable that is not declared.
        let mut cfg = PersistentConfig::default();
        every_flash_next_option_chosen(&mut cfg);
        for (key, _) in cfg.flash_next.env() {
            assert!(known.contains(key), "{key} is not in TYPED_ENV_KEYS");
        }
    }
}

/// The set of env var names that have dedicated typed UI controls. Used by
/// the UI to flag `env_overrides` entries that shadow a typed field.
pub const TYPED_ENV_KEYS: &[&str] = &[
    "MODEL_ID",
    "PORT",
    "LUMEN_HOST",
    "LUMEN_CORS",
    "LUMEN_API_KEY",
    "LUMEN_DISABLE_WIRED_LIMIT",
    "LUMEN_WIRED_LIMIT_GB",
    "LUMEN_CACHE_LIMIT_GB",
    "LUMEN_MEMORY_LIMIT_GB",
    lumen_core::gpu::CAP_ENV,
    "EMBEDDING_MODEL_ID",
    "LUMEN_GEMMA4_DIR",
    "SKIP_WARMUP",
    "CANDLE_METAL_COMPUTE_PER_BUFFER",
    "REPEAT_PENALTY",
    // The KV-quant card's two base controls. They were emitted but never
    // declared, so `env_overrides` could shadow them with no warning — and
    // overrides are applied last, so the card would silently stop working
    // while still showing the user's chosen value.
    "LUMEN_GEMMA4_QUANT_KV_MODE",
    "LUMEN_GEMMA4_QUANT_KV_BITS",
    "LUMEN_GEMMA4_QUANT_KV_AUTO_THRESHOLD_TOKENS",
    // The same card under the family-neutral names, sent to a model that reads them
    // (`KvQuantNames::Neutral`).
    "LUMEN_KV_QUANT_MODE",
    "LUMEN_KV_QUANT_BITS",
    "LUMEN_KV_QUANT_AUTO_THRESHOLD_TOKENS",
    "LUMEN_GEMMA4_QUANT_KV_SLIDING_TURBOQUANT",
    "LUMEN_GEMMA4_QUANT_KV_SLIDING_TURBOQUANT_BITS",
    "LUMEN_GEMMA4_QUANT_KV_SLIDING_TURBOQUANT_QJL",
    "LUMEN_GEMMA4_QUANT_KV_SLIDING_TURBOQUANT_QJL_M",
    "LUMEN_KV_DISK",
    "LUMEN_KV_DISK_MAX_GB",
    "LUMEN_KV_DISK_TTL_SECS",
    "LUMEN_MAX_CTX",
    "LUMEN_SLIDING_WINDOW",
    "LUMEN_PREFILL_CHUNK",
    "LUMEN_DEFAULT_MAX_TOKENS",
    "LUMEN_MAX_TOKENS_CAP",
    "LUMEN_WIRED_LIMIT_BYTES",
    "LUMEN_MLX_BACKEND",
    "LUMEN_SPEC",
    "LUMEN_SPEC_K",
    "LUMEN_MLX_BATCH_DECODE",
    "LUMEN_MLX_BATCH_MAX",
    // The Flash-Next card (`config.flash_next`). Only a Flash-Next launch sends them, and an
    // override of one still wins. `LUMEN_MAX_PROMPT_TOKENS` is also sent as the machine's
    // default when the card names no longest prompt.
    "LUMEN_MOE_EXPERT_CACHE_GB",
    "LUMEN_MAX_PROMPT_TOKENS",
    "LUMEN_QWEN35_PREFILL_CHUNK",
    "LUMEN_MOE_PACK",
    "LUMEN_QWEN4_MTP",
    "LUMEN_MOE_IO_MODE",
    "LUMEN_MOE_IO_LANES",
    // Sent only when the 3-bit copy is built and `expert_copy` allows it.
    "LUMEN_QWEN4_EXPERT_COPY",
    // The Qwen4 text model's Expert memory choice (`context.expert_memory`): sent as `0` for Pool.
    "LUMEN_QWEN4_RESIDENT_EXPERTS",
];

/// Public wrapper for `resolve_binary` — used by the doctor module so the
/// "binary located?" check uses the exact same resolution order as start().
pub fn resolve_binary_public(explicit: Option<&Path>) -> Result<PathBuf> {
    resolve_binary(explicit)
}

/// If `host:port` is occupied by a process whose argv0 name contains
/// `lumen-server`, send it SIGTERM (then SIGKILL after a short grace) so
/// `start()` can bind cleanly. No-op when:
/// - nothing is listening on the port
/// - the listener is some other process (we leave it alone; the spawn will
///   fail loudly and surface as a port-collision error to the user)
///
/// macOS-only — uses `lsof` (always present on macOS) + `ps`. On other
/// platforms this would need a different probe; Lumen ships Apple Silicon
/// only so the cross-platform fork can wait.
fn reclaim_port_if_lumen_server(host: &str, port: u16) {
    use std::process::Command as StdCommand;

    let lsof_target = if host == "0.0.0.0" || host.is_empty() {
        format!("-iTCP:{}", port)
    } else {
        format!("-iTCP@{}:{}", host, port)
    };
    let out = match StdCommand::new("lsof")
        .args(["-nP", &lsof_target, "-sTCP:LISTEN", "-t"])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return,
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let pids: Vec<i32> = stdout
        .lines()
        .filter_map(|l| l.trim().parse::<i32>().ok())
        .collect();
    if pids.is_empty() {
        return;
    }

    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    for pid in pids {
        // Confirm it's actually a lumen-server before killing.
        let ps_out = StdCommand::new("ps")
            .args(["-p", &pid.to_string(), "-o", "comm="])
            .output();
        let is_lumen = match ps_out {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout)
                .trim()
                .rsplit('/')
                .next()
                .map(|name| name.contains("lumen-server"))
                .unwrap_or(false),
            _ => false,
        };
        if !is_lumen {
            continue;
        }

        let pid_t = Pid::from_raw(pid);
        let _ = kill(pid_t, Signal::SIGTERM);
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(100));
            if kill(pid_t, None).is_err() {
                break;
            }
        }
        if kill(pid_t, None).is_ok() {
            let _ = kill(pid_t, Signal::SIGKILL);
            // brief settle so the kernel reclaims the socket before bind()
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}

/// Resolution order:
/// 1. Explicit `cfg.server_binary_path` if set
/// 2. Sibling binary in the .app bundle (Resources/lumen-server)
///    — but if the sibling resolves to `target/debug/lumen-server`
///    (i.e. running `cargo tauri dev`), prefer the workspace
///    `target/release/lumen-server` when present, since debug builds
///    are 5-10× slower (~8 tok/s vs ~70 tok/s on Gemma 4 26B).
///    Set `LUMEN_USE_DEBUG_SERVER=1` to bypass this override.
/// 3. `LUMEN_SERVER_BIN` env var
/// 4. `lumen-server` on PATH
/// 5. Workspace target dir (dev fallback): `target/release/lumen-server`,
///    then `target/debug/lumen-server`
fn resolve_binary(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("lumen-server");
            if sibling.exists() {
                // `target/debug/lumen-server` is the `cargo tauri dev`
                // sidecar — fast iteration but 5-10× slower than release
                // (LTO + opt-level=3). Surface release silently if the
                // dev'r has built one, unless explicitly opted out.
                let use_debug =
                    use_debug_server(std::env::var("LUMEN_USE_DEBUG_SERVER").ok().as_deref());
                if let Some(release) = prefer_release_over_dev_debug(&sibling, use_debug) {
                    return Ok(release);
                }
                return Ok(sibling);
            }
            // macOS .app: Resources/ sibling
            let resources = dir.join("../Resources/lumen-server");
            if resources.exists() {
                return Ok(resources);
            }
        }
    }
    if let Ok(p) = std::env::var("LUMEN_SERVER_BIN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Ok(pb);
        }
    }
    if let Ok(p) = which::which("lumen-server") {
        return Ok(p);
    }
    // Dev fallback — walk up from CWD looking for target/{release,debug}.
    let mut cwd = std::env::current_dir()?;
    for _ in 0..5 {
        for profile in ["release", "debug"] {
            let candidate = cwd.join("target").join(profile).join("lumen-server");
            if candidate.exists() {
                return Ok(candidate);
            }
        }
        if !cwd.pop() {
            break;
        }
    }
    anyhow::bail!(
        "lumen-server binary not found — set `server_binary_path` in config.toml or build it via `cargo build -p lumen-server --release`"
    )
}

/// Whether a `LUMEN_USE_DEBUG_SERVER` value asks to keep the debug server, for
/// the rare developer who wants symbols + assertions live.
fn use_debug_server(value: Option<&str>) -> bool {
    value.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// If `sibling` is `<…>/target/debug/lumen-server` AND its sibling
/// `<…>/target/release/lumen-server` exists, return the release path.
/// Returns `None` otherwise — i.e. when the sibling lives in a real
/// bundle (`.app/Contents/Resources/`), a user-customized dir, when no
/// release build is available, or when `use_debug` says to keep debug.
fn prefer_release_over_dev_debug(sibling: &Path, use_debug: bool) -> Option<PathBuf> {
    if use_debug {
        return None;
    }
    let parent = sibling.parent()?;
    if parent.file_name()? != "debug" {
        return None;
    }
    let target_dir = parent.parent()?;
    if target_dir.file_name()? != "target" {
        return None;
    }
    let release = target_dir.join("release").join("lumen-server");
    if release.exists() {
        Some(release)
    } else {
        None
    }
}

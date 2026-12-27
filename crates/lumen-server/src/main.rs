// The modules moved to `lib.rs` so tests and fuzz targets can reach them; see
// the module docs there. This binary is the same code it always was, one
// crate boundary further out.
use atomic_http::external::http::{HeaderValue, Response, StatusCode};
use atomic_http::*;

use lumen_server::access::{self, Access, Cors};
use lumen_server::diffusion_engine::{self, DiffusionHandle};
use lumen_server::embedding::EmbeddingHandle;
#[cfg(feature = "mlx-native")]
use lumen_server::embedding::EmbeddingService;
use lumen_server::engine::{EngineHandle, InferenceEngine};
use lumen_server::types::AnthropicError;
use lumen_server::{catalog, listener, routes};
use std::sync::Arc;

/// Default image model id surfaced in `/v1/models` and image responses.
const DEFAULT_IMAGE_MODEL: &str = "flux2-dev";

/// What the server loads and serves. Resolved from `LUMEN_SERVE` (default
/// `chat`). See `resolve_serve_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServeMode {
    /// LLM only (default, unchanged). `/v1/images/*` → 503.
    Chat,
    /// Diffusion backend only; LLM not loaded. `/v1/chat`, `/v1/completions`,
    /// `/v1/messages` → 503.
    Image,
    /// Both LLM and diffusion loaded (opt-in; co-resides ~22 GB + ~30 GB).
    Hybrid,
}

impl ServeMode {
    fn loads_llm(self) -> bool {
        matches!(self, ServeMode::Chat | ServeMode::Hybrid)
    }
    fn loads_diffusion(self) -> bool {
        matches!(self, ServeMode::Image | ServeMode::Hybrid)
    }
}

/// Resolve the serving mode from `LUMEN_SERVE` (chat|image|hybrid). Defaults to
/// `chat` (the historical behavior — LLM only). Unrecognized values warn and
/// fall back to `chat`.
fn resolve_serve_mode() -> ServeMode {
    match std::env::var("LUMEN_SERVE").ok().as_deref() {
        Some("chat") | None => ServeMode::Chat,
        Some("image") => ServeMode::Image,
        Some("hybrid") => ServeMode::Hybrid,
        Some(other) => {
            eprintln!(
                "[serve] WARN LUMEN_SERVE={other:?} unrecognized (expected chat|image|hybrid); \
                 falling back to chat"
            );
            ServeMode::Chat
        }
    }
}

/// What the server says when it has no chat model to load.
const NO_MODEL: &str = "no chat model: set MODEL_ID to a model directory (for Qwen, a Hugging \
Face repo id works too), e.g. MODEL_ID=~/models/Inkling-2-Mini-oQ4e-mtp. `lumen-server --catalog` \
lists the models lumen serves, as does the README.";

/// The chat model to load: `MODEL_ID`, else a Gemma 4 directory in `LUMEN_GEMMA4_DIR`. There is no
/// default model: any default downloads gigabytes nobody asked for, and the former one
/// (`Qwen/Qwen2.5-0.5B`) is a model the loader cannot read.
fn resolve_model_id(
    model_id: Option<String>,
    gemma4_dir: Option<String>,
) -> Result<String, &'static str> {
    let set = |value: Option<String>| value.filter(|v| !v.trim().is_empty());
    set(model_id).or_else(|| set(gemma4_dir)).ok_or(NO_MODEL)
}
// 41110 picked because: (1) far from common services (8080 collides with web
// dev servers, 11434 collides with Ollama), (2) phonetic "LU-MEN" via leetspeak
// L=1, U=4(rotated), M=1, EN=10. Override with PORT= env var as before.
const DEFAULT_PORT: u16 = 41110;

/// Embedded mlx Metal kernel library. Populated by build.rs from
/// `target/.../out/build/lib/mlx.metallib`. Under non-mlx-native builds
/// this is an empty placeholder (the unpack path below is feature-gated).
#[cfg(feature = "mlx-native")]
static EMBEDDED_MLX_METALLIB: &[u8] = include_bytes!(env!("LUMEN_MLX_METALLIB_PATH"));

/// Make sure MLX finds this binary's kernel library on startup: the copy an
/// app bundle ships in `Contents/Resources`, one already beside the binary, or
/// else the embedded bytes unpacked beside it. See [`lumen_server::metallib`]
/// for why the bundle must not be written to. Errors surface as stderr
/// warnings; mlx then fails with its native error message, which is more
/// actionable than a panic here.
#[cfg(feature = "mlx-native")]
fn ensure_metallib_colocated() {
    use lumen_server::metallib;
    if EMBEDDED_MLX_METALLIB.is_empty() {
        return; // Built without an actual metallib — nothing to unpack.
    }
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[metallib] current_exe failed: {e} — skipping unpack");
            return;
        }
    };
    let Some(dir) = exe.parent() else {
        return;
    };
    let target = metallib::colocated_path(dir);
    let bundled = metallib::bundled_path(dir);
    let len = |p: &std::path::Path| std::fs::metadata(p).ok().map(|m| m.len());
    match metallib::plan(
        len(&target),
        len(&bundled),
        EMBEDDED_MLX_METALLIB.len() as u64,
    ) {
        metallib::Plan::AlreadyColocated => return,
        metallib::Plan::UseBundled => {
            eprintln!("[metallib] using the app bundle's {}", bundled.display());
            return;
        }
        metallib::Plan::Unpack => {}
    }
    match std::fs::write(&target, EMBEDDED_MLX_METALLIB) {
        Ok(_) => eprintln!(
            "[metallib] unpacked {} ({} MB)",
            target.display(),
            EMBEDDED_MLX_METALLIB.len() / (1024 * 1024)
        ),
        Err(e) => eprintln!(
            "[metallib] WARN failed to write {}: {e} — mlx will fall back \
             to its built-in search paths",
            target.display()
        ),
    }
}

#[tokio::main]
async fn main() -> Result<(), SendableError> {
    // ── Early-exit flags ───────────────────────────────────────────
    // Handle before any heavy initialization (env loading, model loading,
    // metallib unpack). These flags exist so external tooling (the lumen-app
    // desktop control plane in particular) can introspect the binary without
    // paying the startup cost.
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--catalog") {
        let cat = catalog::catalog();
        let json = serde_json::to_string_pretty(&cat)
            .map_err(|e| SendableError::from(format!("serialize catalog: {e}")))?;
        println!("{json}");
        return Ok(());
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("lumen-server {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    // `--pack-experts <model dir>`: build the contiguous expert pack of a checkpoint whose
    // routed experts are served from the SSD (Qwen3.8-Flash-Next): one record per expert
    // instead of nine scattered ranges, a few percent faster decode for 68 GB of disk. Used by
    // `LUMEN_MOE_PACK=auto` (the default) once it exists; `LUMEN_MOE_PACK=build` does the same
    // at startup.
    if let Some(i) = args.iter().position(|a| a == "--pack-experts") {
        let dir = args
            .get(i + 1)
            .ok_or_else(|| SendableError::from("--pack-experts needs a model directory"))?;
        #[cfg(feature = "mlx-native")]
        {
            let path = lumen_mlx::build_expert_pack(std::path::Path::new(dir))
                .map_err(|e| SendableError::from(format!("--pack-experts {dir}: {e:#}")))?;
            println!("{}", path.display());
            return Ok(());
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            return Err(SendableError::from(format!(
                "--pack-experts {dir}: built without mlx-native"
            )));
        }
    }
    // `--build-expert-copy <model dir> <bits,group,recipe>`: build the low-bit copy of a
    // Flash-Next checkpoint's routed experts that `LUMEN_QWEN4_EXPERT_COPY=<the same spec>`
    // serves (`3,64,top`: 2.15 MB an expert instead of 2.76, and replies that differ from the
    // checkpoint's), from the shards. A copy already there that reads back is kept.
    if let Some(i) = args.iter().position(|a| a == "--build-expert-copy") {
        let (Some(dir), Some(spec)) = (args.get(i + 1), args.get(i + 2)) else {
            return Err(SendableError::from(
                "--build-expert-copy needs a model directory and a spec like 3,64,top",
            ));
        };
        #[cfg(feature = "mlx-native")]
        {
            let built = lumen_mlx::LowbitSpec::parse(spec).and_then(|spec| {
                lumen_mlx::qwen4_exp::build_expert_copy(std::path::Path::new(dir), spec)
            });
            let path = built.map_err(|e| {
                SendableError::from(format!("--build-expert-copy {dir} {spec}: {e:#}"))
            })?;
            println!("{}", path.display());
            return Ok(());
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            return Err(SendableError::from(format!(
                "--build-expert-copy {dir} {spec}: built without mlx-native"
            )));
        }
    }
    // `--measure-memory-bandwidth`: print one JSON line with how fast this GPU streams memory
    // (about a second). The app combines it with the SSD speed to estimate Flash-Next decode.
    if args.iter().any(|a| a == "--measure-memory-bandwidth") {
        #[cfg(feature = "mlx-native")]
        {
            let m = lumen_mlx::measure_memory_bandwidth()
                .map_err(|e| SendableError::from(format!("--measure-memory-bandwidth: {e:#}")))?;
            println!("{}", m.to_json());
            return Ok(());
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            return Err(SendableError::from(
                "--measure-memory-bandwidth: built without mlx-native",
            ));
        }
    }
    // `--write-metallib <path>`: write the embedded kernel library out, so the
    // release build can ship this binary's exact copy in the app bundle's
    // `Contents/Resources` (see `lumen_server::metallib`).
    if let Some(i) = args.iter().position(|a| a == "--write-metallib") {
        let path = args
            .get(i + 1)
            .ok_or_else(|| SendableError::from("--write-metallib needs a path"))?;
        #[cfg(feature = "mlx-native")]
        {
            if EMBEDDED_MLX_METALLIB.is_empty() {
                return Err(SendableError::from(
                    "this build embeds no metallib (MLX built without Metal)",
                ));
            }
            std::fs::write(path, EMBEDDED_MLX_METALLIB)
                .map_err(|e| SendableError::from(format!("write {path}: {e}")))?;
            println!("{path}");
            return Ok(());
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            return Err(SendableError::from(format!(
                "--write-metallib {path}: built without mlx-native"
            )));
        }
    }

    // Auto-load .env from CWD or binary-adjacent directory so deployments
    // can drop config without exporting every var manually. Errors are
    // silently ignored (missing .env is normal — env vars still take
    // precedence via export / launchd).
    if let Ok(path) = dotenvy::dotenv() {
        eprintln!("[env] loaded {}", path.display());
    } else if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let near = dir.join(".env");
            if dotenvy::from_path(&near).is_ok() {
                eprintln!("[env] loaded {}", near.display());
            }
        }
    }

    // Unpack the embedded mlx.metallib next to the binary BEFORE any mlx
    // code path runs (load happens lazily on first MTL::Device usage).
    #[cfg(feature = "mlx-native")]
    ensure_metallib_colocated();

    // R2: Candle's command buffer dispatch batching defaults to 50 ops/buffer.
    // Empirically on Apple Silicon (M-series) for Qwen3.6-27B Dense decode,
    // a smaller value (~10) yields ~+7% tok/s — smaller buffers commit sooner,
    // letting the GPU pipeline through the 5-buffer pool with less idle gap.
    // Keep as a soft default: respect user override.
    if std::env::var_os("CANDLE_METAL_COMPUTE_PER_BUFFER").is_none() {
        // SAFETY: set before any threads are spawned.
        unsafe {
            std::env::set_var("CANDLE_METAL_COMPUTE_PER_BUFFER", "10");
        }
    }

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(DEFAULT_PORT);

    // Every client connection, mapped shard and pack file takes a file descriptor, and the
    // desktop app starts this process with macOS's default of 256. See `listener`.
    listener::raise_open_file_limit();

    let serve_mode = resolve_serve_mode();
    eprintln!("[serve] mode = {serve_mode:?}");
    if serve_mode == ServeMode::Hybrid {
        eprintln!(
            "[serve] ⚠ HYBRID mode: loading BOTH the LLM (~22 GB) AND the diffusion \
             backend (~30 GB). Combined resident footprint EXCEEDS 36 GB unified memory \
             and WILL likely OOM on a 36 GB Mac — ≥64 GB strongly recommended. This is \
             your explicit opt-in; lower the LLM size / image resolution or use \
             LUMEN_SERVE=chat or LUMEN_SERVE=image if you hit memory pressure."
        );
    }

    // LLM engine — loaded only in chat/hybrid modes. In `image` mode the LLM
    // is left unloaded and the chat/completions/messages routes return 503.
    let engine: Option<InferenceEngine> = if serve_mode.loads_llm() {
        let model_id = resolve_model_id(
            std::env::var("MODEL_ID").ok(),
            std::env::var("LUMEN_GEMMA4_DIR").ok(),
        )
        .map_err(|why| SendableError::from(why.to_string()))?;
        eprintln!("Loading model: {model_id}");
        let e = InferenceEngine::load(&model_id)
            .map_err(|err| SendableError::from(format!("failed to load model: {err:#}")))?;
        Some(e)
    } else {
        eprintln!("[serve] image mode: skipping LLM load (chat endpoints will return 503)");
        None
    };

    // Metal memory limits (wired / cache / soft).
    //
    // Three caps work together to keep MLX from running away on macOS:
    //
    //   wired_limit  — OS page-locked ceiling. Prevents resident weights
    //                  from being paged out mid-decode (2-5× decode regression
    //                  on M-series otherwise). Default 28 GB (safe for both
    //                  36 GB M3 Max and 24 GB M4 Pro; mlx caps to the device's
    //                  actual `max_recommended_working_set_size`).
    //   cache_limit  — buffer pool cap. Without this, MLX retains transient
    //                  attention QK^T peaks across requests and the heap
    //                  grows monotonically until the OS kills the process.
    //   memory_limit — soft total cap. MLX starts evicting cache more
    //                  aggressively above this. Acts as a guard rail before
    //                  the hard wired ceiling. Whatever is asked for, it is
    //                  capped at LUMEN_GPU_CAP_PERCENT of the GPU's recommended
    //                  working set (default 88%). Larger percentages leave less
    //                  headroom for other apps and long prefills.
    //
    // Defaults assume 36 GB M3 Max dev box. For 24 GB Mac Mini, set
    // `LUMEN_WIRED_LIMIT_GB=12 LUMEN_CACHE_LIMIT_GB=4 LUMEN_MEMORY_LIMIT_GB=14`.
    // `LUMEN_DISABLE_WIRED_LIMIT=1` skips all three (mlx defaults — for A/B).
    #[cfg(feature = "mlx-native")]
    if std::env::var("LUMEN_DISABLE_WIRED_LIMIT").unwrap_or_default() != "1" {
        fn env_gb(name: &str, default_gb: usize) -> usize {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_gb)
        }
        // Serve-mode-aware defaults. The LLM defaults (wired 28 GB) are tuned to
        // keep ~22 GB of decode-latency-sensitive weights page-locked. The
        // diffusion pipeline instead needs ~31 GB resident (encoder ~13 GB +
        // DiT+VAE ~18 GB), which EXCEEDS the device's `max_recommended_working_
        // set_size` (~27 GB on a 36 GB Mac) that `set_wired_limit` clamps to —
        // wiring it would force eviction mid-load and OOM-kill the process.
        // Image generation is load-once / compute-bursty (not per-token), so it
        // tolerates OS-managed (unwired) allocation above the recommended set,
        // exactly like the standalone example that runs cleanly at ~31 GB. So in
        // `image` mode we skip the wired ceiling and only keep a soft memory cap
        // + small buffer-pool cap; `hybrid` keeps the LLM-tuned wired limit.
        let image_only = serve_mode == ServeMode::Image;
        let wired_gb = env_gb("LUMEN_WIRED_LIMIT_GB", 28);
        let cache_gb = env_gb("LUMEN_CACHE_LIMIT_GB", if image_only { 4 } else { 8 });
        let memory_gb = env_gb("LUMEN_MEMORY_LIMIT_GB", if image_only { 34 } else { 32 });
        let gb_to_bytes = |gb: usize| gb * 1024 * 1024 * 1024;

        // Byte-precision override for wired_limit — set by the desktop app to
        // exactly match the active model's safetensors size. Takes precedence
        // over the GB-rounded knob so 13.45 GB weights don't get evicted by a
        // 13 GB ceiling.
        let wired_bytes = std::env::var("LUMEN_WIRED_LIMIT_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| gb_to_bytes(wired_gb));

        // In image-only mode, leave ALL of MLX's memory governors at their
        // defaults (no wired / no soft memory cap / no cache cap) — exactly the
        // config under which the standalone example loads the ~31 GB pipeline
        // cleanly on a 36 GB Mac. The LLM-tuned caps (wired 28 / memory 32) each
        // sit BELOW the 31 GB working set and OOM-killed the loader. Honour an
        // explicit user override if any of the three env knobs are set.
        let pinned = std::env::var("LUMEN_WIRED_LIMIT_GB").is_ok()
            || std::env::var("LUMEN_WIRED_LIMIT_BYTES").is_ok()
            || std::env::var("LUMEN_MEMORY_LIMIT_GB").is_ok()
            || std::env::var("LUMEN_CACHE_LIMIT_GB").is_ok();
        if image_only && !pinned {
            eprintln!(
                "[mlx-mem] image mode: leaving MLX memory governors at defaults \
                 (diffusion ~31 GB needs the full working set; LLM caps would OOM the load)"
            );
        } else {
            match lumen_mlx::metal_memory::set_wired_limit(wired_bytes) {
                Ok(prev) => eprintln!(
                    "[mlx-mem] wired_limit raised to {} MB (prev {} MB)",
                    wired_bytes / (1024 * 1024),
                    prev / (1024 * 1024),
                ),
                Err(e) => eprintln!(
                    "[mlx-mem] WARN set_wired_limit={} MB: {e}",
                    wired_bytes / (1024 * 1024),
                ),
            }
            // Never above what the GPU can actually keep resident: past that,
            // MLX does not free its buffer cache in time and a long prefill
            // dies with `Insufficient Memory` (measured: 21 GB of weights plus a
            // cache that grew to 5 GB in 6 chunks, on a 28.1 GiB working set).
            let want_bytes = gb_to_bytes(memory_gb);
            let ws = lumen_mlx::metal_memory::working_set_limit();
            let share_bytes = lumen_mlx::metal_memory::clamp_memory_limit(want_bytes, ws);
            // A model that planned within less (Flash-Next, when other apps held memory at its
            // load) keeps MLX's buffer cache within that too.
            let planned = lumen_mlx::metal_memory::planned_limit().filter(|&p| p < share_bytes);
            let memory_bytes = planned.unwrap_or(share_bytes);
            let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
            match lumen_mlx::metal_memory::set_memory_limit(memory_bytes) {
                Ok(prev) => eprintln!(
                    "[mlx-mem] memory_limit set to {:.1} GB (prev {} GB){}",
                    gib(memory_bytes),
                    prev / (1024 * 1024 * 1024),
                    if planned.is_some() {
                        format!(
                            ", lowered from {:.1} GB to what the model's memory plan was made \
                             within (other apps held memory at load)",
                            gib(share_bytes),
                        )
                    } else if memory_bytes < want_bytes {
                        format!(
                            ", lowered from {memory_gb} GB to {}% of the {:.1} GB GPU working set",
                            lumen_mlx::metal_memory::working_set_percent(),
                            gib(ws.unwrap_or(0)),
                        )
                    } else {
                        String::new()
                    },
                ),
                Err(e) => eprintln!("[mlx-mem] WARN set_memory_limit={memory_gb} GB: {e}"),
            }
            match lumen_mlx::metal_memory::set_cache_limit(gb_to_bytes(cache_gb)) {
                Ok(prev) => eprintln!(
                    "[mlx-mem] cache_limit set to {cache_gb} GB (prev {} GB)",
                    prev / (1024 * 1024 * 1024)
                ),
                Err(e) => eprintln!("[mlx-mem] WARN set_cache_limit={cache_gb} GB: {e}"),
            }
        }
    }

    // Warmup + spawn the LLM engine actor only when it was loaded (chat/hybrid).
    // In image mode `handle` is None and the LLM routes return 503.
    let handle: Option<EngineHandle> = if let Some(mut engine) = engine {
        engine
            .warmup()
            .map_err(|e| SendableError::from(format!("warmup failed: {e:#}")))?;

        // Channel-based engine: no Mutex, requests queue through a channel to
        // the engine's own thread (see `InferenceEngine::start` for why it is
        // not a tokio task).
        let handle = engine
            .start()
            .map_err(|e| SendableError::from(format!("engine thread: {e}")))?;
        handle.load_stats().spawn_sampler();
        Some(handle)
    } else {
        None
    };

    // Diffusion backend — loaded in image/hybrid modes. The worker thread is
    // spawned now (cheap), but the ~30 GB models load lazily on the first
    // `/v1/images/generations` request (see `diffusion_engine`). Only available
    // when compiled with the `mlx-native` feature.
    let diffusion_handle: Option<DiffusionHandle> = if serve_mode.loads_diffusion() {
        #[cfg(feature = "mlx-native")]
        {
            let image_model =
                std::env::var("IMAGE_MODEL_ID").unwrap_or_else(|_| DEFAULT_IMAGE_MODEL.to_string());
            match diffusion_engine::DiffusionService::spawn(image_model) {
                Ok(h) => {
                    eprintln!(
                        "[diffusion] worker ready (models load lazily on first \
                         /v1/images/generations request)"
                    );
                    Some(h)
                }
                Err(e) => {
                    eprintln!(
                        "[diffusion] WARN failed to spawn worker: {e} — /v1/images/* will return 503"
                    );
                    None
                }
            }
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            eprintln!(
                "[diffusion] WARN LUMEN_SERVE requests the image backend but this binary \
                 was built WITHOUT the mlx-native feature — /v1/images/* will return 503. \
                 Rebuild with `--features mlx-native` (or mlx-native-metal)."
            );
            None
        }
    } else {
        None
    };

    // Optional embedding model. Only load when `EMBEDDING_MODEL_ID` is set —
    // otherwise `/v1/embeddings` returns 503 with an actionable message. The
    // service runs on a dedicated blocking thread because the forward pass is
    // synchronous GPU work (blocking_recv inside the loop).
    #[cfg(not(feature = "mlx-native"))]
    let embedding_handle: Option<EmbeddingHandle> = {
        if std::env::var("EMBEDDING_MODEL_ID").is_ok_and(|v| !v.is_empty()) {
            eprintln!(
                "[embedding] EMBEDDING_MODEL_ID is set but this binary was built without \
                 `mlx-native`, which is what runs the embedding model — /v1/embeddings will \
                 return 503."
            );
        }
        None
    };
    #[cfg(feature = "mlx-native")]
    let embedding_handle: Option<EmbeddingHandle> = match std::env::var("EMBEDDING_MODEL_ID") {
        Ok(model_id) if !model_id.is_empty() => {
            eprintln!("Loading embedding model: {model_id}");
            match EmbeddingService::load(&model_id) {
                Ok(service) => {
                    let (etx, erx) = tokio::sync::mpsc::channel(64);
                    // The service owns the loaded embedding model and runs on this one thread.
                    let service = lumen_mlx::Handoff::new(service);
                    std::thread::Builder::new()
                        .name("embedding-service".into())
                        .spawn(move || service.into_inner().run(erx))
                        .map_err(|e| {
                            SendableError::from(format!("failed to spawn embedding thread: {e}"))
                        })?;
                    Some(EmbeddingHandle::new(etx))
                }
                Err(e) => {
                    eprintln!(
                        "[embedding] WARN failed to load {model_id}: {e:#} — /v1/embeddings will return 503"
                    );
                    None
                }
            }
        }
        _ => None,
    };

    let addr = access::listen_addr(
        std::env::var("LUMEN_HOST").ok().as_deref(),
        std::env::var("HOST").ok().as_deref(),
        port,
    );
    let access = Arc::new(Access::from_env());
    let mut server = Server::new(&addr).await?;
    eprintln!("TurboQuant serving on {addr}  (mode={serve_mode:?})");
    eprintln!(
        "[serve] api key {}, cors {:?} (LUMEN_API_KEY / LUMEN_CORS)",
        if access.requires_key() {
            "required"
        } else {
            "not required"
        },
        access.cors()
    );
    let llm_note = if handle.is_some() {
        ""
    } else {
        " — disabled, LUMEN_SERVE=image"
    };
    eprintln!("  POST   /v1/messages          (Anthropic Messages API{llm_note})");
    eprintln!("  POST   /v1/chat/completions  (OpenAI{llm_note})");
    eprintln!("  POST   /v1/completions       (OpenAI{llm_note})");
    eprintln!(
        "  POST   /v1/embeddings        (OpenAI{})",
        if embedding_handle.is_some() {
            ""
        } else {
            " — disabled, set EMBEDDING_MODEL_ID"
        }
    );
    match diffusion_handle.as_ref() {
        Some(h) => eprintln!(
            "  POST   /v1/images/generations (OpenAI, model={})",
            h.model_id()
        ),
        None => eprintln!(
            "  POST   /v1/images/generations (OpenAI — disabled, LUMEN_SERVE=image|hybrid)"
        ),
    }
    eprintln!("  GET    /v1/models");
    eprintln!("  GET    /v1/loads             (live serving stats, JSON)");
    eprintln!("  DELETE /v1/sessions/{{id}}     (drop MLX prompt cache)");
    eprintln!("  DELETE /v1/prefix-cache/{{key}} (drop one A1 master snapshot)");
    eprintln!("  DELETE /v1/prefix-cache        (clear all A1 master snapshots)");

    // SIGTERM/SIGINT used to end the process on the spot, in the middle of a
    // queued disk-cache write: the newest conversation state was lost and left
    // a half-written temp file behind. Give the writer thread its moment first.
    #[cfg(unix)]
    tokio::spawn(async {
        use tokio::signal::unix::{SignalKind, signal};
        let (Ok(mut term), Ok(mut int)) = (
            signal(SignalKind::terminate()),
            signal(SignalKind::interrupt()),
        ) else {
            eprintln!("[serve] could not install the shutdown signal handlers");
            return;
        };
        let code = tokio::select! {
            _ = term.recv() => 128 + 15,
            _ = int.recv() => 128 + 2,
        };
        eprintln!("[serve] shutting down: finishing queued disk-cache writes");
        let drained = tokio::task::spawn_blocking(|| {
            lumen_mlx::kv_disk::drain_writes(std::time::Duration::from_secs(15))
        })
        .await
        .unwrap_or(false);
        if !drained {
            eprintln!("[serve] disk-cache writes still pending after 15 s; exiting anyway");
        }
        std::process::exit(code);
    });

    // A failed accept (a client that left before it was accepted, no free file descriptor) is
    // logged and retried; it used to end `main`, and with it the model. See `listener`.
    let mut accept_failures = 0u32;
    loop {
        let Some(accept) = listener::next_connection(server.accept(), &mut accept_failures).await
        else {
            continue;
        };
        let handle = handle.clone();
        let embedding = embedding_handle.clone();
        let diffusion = diffusion_handle.clone();
        let access = Arc::clone(&access);

        tokio::spawn(async move {
            if let Err(e) = handle_connection(accept, handle, embedding, diffusion, &access).await {
                eprintln!("connection error: {e}");
            }
        });
    }
}

async fn handle_connection(
    accept: Accept,
    handle: Option<EngineHandle>,
    embedding: Option<EmbeddingHandle>,
    diffusion: Option<DiffusionHandle>,
    access: &Access,
) -> Result<(), SendableError> {
    let (request, mut response) = accept.parse_request_arena_writer().await?;

    let method = request.method().as_str();
    let path = request.uri().path();

    eprintln!("{method} {path}");

    // Set before routing so every response carries it, the hand-written SSE
    // heads included (`routes::sse_head`).
    let origin = request
        .headers()
        .get("origin")
        .and_then(|v| v.to_str().ok());
    if let Some(allow) = access.cors().allow_origin(origin) {
        let headers = response.headers_mut();
        headers.insert(
            "access-control-allow-origin",
            HeaderValue::from_str(&allow)?,
        );
        headers.insert("vary", HeaderValue::from_static("Origin"));
    }
    if method == "OPTIONS" && access.cors() != Cors::Off {
        let requested = request
            .headers()
            .get("access-control-request-headers")
            .cloned();
        return preflight(response, requested).await;
    }
    if !access.authorized(method, path, request.headers()) {
        return unauthorized(response, path).await;
    }

    // LLM routes require a loaded engine; in image-only mode they 503.
    // The macro binds the unwrapped `EngineHandle` to the caller-supplied
    // identifier so macro hygiene doesn't hide it from the route call.
    macro_rules! llm {
        ($h:ident => $body:expr) => {
            match handle {
                Some($h) => $body,
                None => llm_not_loaded(response).await,
            }
        };
    }

    match (method, path) {
        ("POST", "/v1/messages") => {
            llm!(h => routes::messages::handle(request, response, h).await)
        }
        ("POST", "/v1/chat/completions") => {
            llm!(h => routes::chat::handle(request, response, h).await)
        }
        ("POST", "/v1/completions") => {
            llm!(h => routes::completions::handle(request, response, h).await)
        }
        ("POST", "/v1/embeddings") => {
            routes::embeddings::handle(request, response, embedding).await
        }
        ("POST", "/v1/images/generations") => {
            routes::images::handle(request, response, diffusion).await
        }
        ("GET", "/health") => routes::health::handle(response).await,
        ("GET", "/v1/loads") => llm!(h => routes::loads::handle(request, response, h).await),
        ("GET", "/v1/models") => llm!(h => routes::models::handle(request, response, h).await),
        ("DELETE", p) if p.starts_with("/v1/sessions/") => {
            llm!(h => routes::sessions::handle(request, response, h).await)
        }
        ("DELETE", "/v1/prefix-cache") => {
            llm!(h => routes::prefix_cache::handle_delete_all(request, response, h).await)
        }
        ("DELETE", p) if p.starts_with("/v1/prefix-cache/") => {
            llm!(h => routes::prefix_cache::handle_delete_one(request, response, h).await)
        }
        _ => handle_not_found(response).await,
    }
}

async fn llm_not_loaded(response: Response<ArenaWriter>) -> Result<(), SendableError> {
    routes::reply_err(
        response,
        "LLM not loaded — server is in image-only mode (LUMEN_SERVE=image). \
         Use LUMEN_SERVE=chat or LUMEN_SERVE=hybrid to enable chat endpoints.",
        503,
    )
    .await
}

/// CORS preflight: the methods the API serves and whatever headers the browser
/// asked to send. The allow-origin header, if any, is already set.
async fn preflight(
    mut response: Response<ArenaWriter>,
    requested_headers: Option<HeaderValue>,
) -> Result<(), SendableError> {
    let headers = response.headers_mut();
    headers.insert(
        "access-control-allow-methods",
        HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
    );
    headers.insert(
        "access-control-allow-headers",
        requested_headers.unwrap_or_else(|| {
            HeaderValue::from_static("authorization, content-type, x-api-key, anthropic-version")
        }),
    );
    headers.insert("access-control-max-age", HeaderValue::from_static("600"));
    *response.status_mut() = StatusCode::from_u16(204)?;
    response.responser_arena().await?;
    Ok(())
}

/// 401 in the error shape the caller's SDK parses: Anthropic's on
/// `/v1/messages`, OpenAI's everywhere else.
async fn unauthorized(response: Response<ArenaWriter>, path: &str) -> Result<(), SendableError> {
    let message = "missing or invalid API key (LUMEN_API_KEY): send it as \
                   `Authorization: Bearer <key>` or `x-api-key: <key>`";
    if path == "/v1/messages" {
        let mut err = AnthropicError::new(message);
        err.error.r#type = "authentication_error".into();
        routes::respond(response, 401, &err).await
    } else {
        routes::reply_err(response, message, 401).await
    }
}

async fn handle_not_found(response: Response<ArenaWriter>) -> Result<(), SendableError> {
    routes::reply_err(response, "not found", 404).await
}

#[cfg(test)]
mod serve_mode_tests {
    use super::{ServeMode, resolve_model_id};

    /// Without a model the server says what to set; it does not fall back to a model of its own.
    #[test]
    fn without_a_model_the_server_names_what_to_set_and_loads_nothing() {
        for (model_id, gemma4_dir) in [(None, None), (Some(String::new()), Some("  ".into()))] {
            let why = resolve_model_id(model_id, gemma4_dir).expect_err("no model was given");
            assert!(why.contains("MODEL_ID"), "{why}");
        }
    }

    #[test]
    fn model_id_wins_and_a_gemma_directory_serves_without_it() {
        let given = |v: &str| Some(v.to_string());
        assert_eq!(
            resolve_model_id(given("a/model"), given("/m/gemma-4")),
            Ok("a/model".to_string())
        );
        assert_eq!(
            resolve_model_id(None, given("/m/gemma-4")),
            Ok("/m/gemma-4".to_string())
        );
        assert_eq!(
            resolve_model_id(Some(String::new()), given("/m/gemma-4")),
            Ok("/m/gemma-4".to_string())
        );
    }

    #[test]
    fn chat_loads_only_llm() {
        assert!(ServeMode::Chat.loads_llm());
        assert!(!ServeMode::Chat.loads_diffusion());
    }

    #[test]
    fn image_loads_only_diffusion() {
        assert!(!ServeMode::Image.loads_llm());
        assert!(ServeMode::Image.loads_diffusion());
    }

    #[test]
    fn hybrid_loads_both() {
        assert!(ServeMode::Hybrid.loads_llm());
        assert!(ServeMode::Hybrid.loads_diffusion());
    }
}

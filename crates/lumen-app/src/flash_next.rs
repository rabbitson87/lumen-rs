//! Qwen3.8-Flash-Next (`qwen4-exp`) on this Mac: what it needs from the machine, what decode
//! speed that buys, and a read-speed probe for the volume that holds its weights.
//!
//! The server keeps 3.0 GB (the uniform 4-bit build) or 5.1 GB (the mixed 4/8-bit build) of the
//! model in memory and serves its routed experts (68 GB of the 104 GB) from the SSD through a pool
//! of memory slots (`docs/flash-next.md`); [`Build`] holds those numbers. The questions that
//! decide whether it runs well are therefore not "does it fit" but "what does a prefill reserve
//! out of the GPU's working set, and how much is left for the pool", and "can the disk feed it".
//!
//! The memory plan mirrors `plan_memory` in the server's `qwen4_exp/runner.rs`, and the numbers
//! mirror `frontend/src/lib/memory-estimate.ts` (the frontend test reads this file and fails when
//! they differ). Change them together.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::catalog::Catalog;
use crate::config::PersistentConfig;
use crate::models;

// ── What the model needs ─────────────────────────────────────────────

/// One routed expert of the checkpoint, as the server reads it on a miss (the SSD probe's read).
pub const EXPERT_BYTES: u64 = 2_760_000;

/// What the memory plan needs to know about the Flash-Next being run: the weights that stay in
/// memory and what one routed expert takes in the pool. The server sizes both from the checkpoint
/// itself (`resident_weight_bytes` in `qwen4_exp/model.rs`, the copy's record); these are its
/// numbers for the two builds the catalog lists, with the token embedding read from disk (its
/// default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Build {
    /// Embeddings, attention, DeltaNet, routers, shared experts.
    pub trunk_bytes: u64,
    pub expert_bytes: u64,
}

impl Build {
    /// `pipenetwork/Qwen3.8-Flash-Next-MLX-4bit`, every matrix at 4 bits.
    pub const UNIFORM: Self = Self {
        trunk_bytes: 3_025_000_000,
        expert_bytes: 2_764_800,
    };
    /// `pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit`, the dense matrices at 8 bits: measured
    /// 5.13 GB (MLX's active memory after the load, less the pool).
    pub const MIXED: Self = Self {
        trunk_bytes: 5_132_000_000,
        expert_bytes: 2_764_800,
    };
    /// One expert of the 3-bit copy ([`COPY_SPEC`]).
    pub const COPY_EXPERT_BYTES: u64 = 2_150_400;

    /// The build at `model_id` (a repo id or a folder): the mixed one when its name says so.
    pub fn of(model_id: &str) -> Self {
        if model_id.to_lowercase().contains("mixed") {
            Self::MIXED
        } else {
            Self::UNIFORM
        }
    }

    /// The same build serving its 3-bit copy of the experts.
    pub fn serving_copy(self) -> Self {
        Self {
            expert_bytes: Self::COPY_EXPERT_BYTES,
            ..self
        }
    }

    /// The build a launch of the installed model at `dir` runs: [`Self::of`] its folder, with
    /// the copy when the launch would serve it ([`copy_env`]).
    pub fn of_installed(cfg: &PersistentConfig, dir: &Path) -> Self {
        let build = Self::of(&dir.to_string_lossy());
        if copy_env(cfg, dir).is_some() {
            build.serving_copy()
        } else {
            build
        }
    }

    /// The smallest expert pool the server runs with: a staging region plus a layer beside it,
    /// 2 x 512 slots.
    pub fn pool_floor(self) -> u64 {
        2 * 512 * self.expert_bytes
    }

    /// With room for three layers (1,536 slots) the pool lends a second staging region, and the
    /// server reads the next layer while it computes the current one. Below it prefill is slower,
    /// nothing fails.
    pub fn pool_prefetch(self) -> u64 {
        3 * 512 * self.expert_bytes
    }
}

/// Tokens per prefill chunk when `LUMEN_QWEN35_PREFILL_CHUNK` is unset; a tight machine takes half.
pub const DEFAULT_CHUNK: u64 = 1024;
pub const TIGHT_CHUNK: u64 = 512;
/// The longest prompt the plan holds KV for when `LUMEN_MAX_PROMPT_TOKENS` / `LUMEN_MAX_CTX` is
/// unset; a tight machine takes half.
pub const DEFAULT_CONTEXT: u64 = 16_384;
pub const TIGHT_CONTEXT: u64 = 8_192;
/// The model's context limit.
pub const MAX_CONTEXT: u64 = 262_144;
/// A GPU that may use less than this is "tight" (a 16 GB Mac): every reserve is trimmed.
pub const TIGHT_BELOW_BYTES: u64 = 11_000_000_000;
/// Most bytes of attention scores a chunk holds at once; longer contexts attend in blocks.
const SCORES_BUDGET_BYTES: u64 = 2_000_000_000;
const TIGHT_SCORES_BUDGET_BYTES: u64 = 800_000_000;
/// Fixed prefill buffers, plus the chunk's activations per token.
const RESERVE_BASE_BYTES: u64 = 600_000_000;
const RESERVE_PER_TOKEN_BYTES: u64 = 1_100_000;
/// KV bytes of one token of context: 13 layers (12 full-attention + the draft head's) x
/// (K and V of 2 heads x 256 dims + the indexer's 128-dim key), in bf16: the server's default
/// (`LUMEN_QWEN4_KV_BF16`; at `=0` it keeps f32, twice this).
pub const KV_BYTES_PER_TOKEN: u64 = 29_952;
const ATTENTION_HEADS: u64 = 24;
/// The GPU working set as a share of RAM (Apple reports about 2/3 up to 32 GiB and 3/4 above;
/// a 36 GB Mac is really ~0.78), and the share of it the server lets itself fill
/// (the default in lumen-core).
const WORKING_SET_SHARE_SMALL: f64 = 2.0 / 3.0;
const WORKING_SET_SHARE_LARGE: f64 = 0.75;
const SMALL_RAM_BYTES: u64 = 32 << 30;
const WORKING_SET_FILLABLE: f64 = 0.88;
/// The server's `LUMEN_MEMORY_LIMIT_GB` default, in GiB.
const MEMORY_LIMIT_DEFAULT_GIB: u64 = 32;

/// `experts.lpack`, as built from the shipped weights (68,048,453,632 bytes).
pub const PACK_BYTES: u64 = 68_100_000_000;
/// A pack smaller than this is an interrupted copy; the server ignores it.
pub const PACK_COMPLETE_MIN_BYTES: u64 = 60_000_000_000;

/// The low-bit copy of the routed experts the app builds and serves (`LUMEN_QWEN4_EXPERT_COPY`):
/// the top 3 bits of every 4-bit code, in groups of 64. An expert takes 2.15 MB instead of 2.76,
/// so the same pool holds more of them. It is another model: about 96% of tokens are the
/// checkpoint's own (`docs/flash-next.md`).
pub const COPY_SPEC: &str = "3,64,top";
/// Its file next to the weights, as `lumen-server --build-expert-copy <dir> 3,64,top` writes it.
pub const COPY_FILE: &str = "experts.3b64.top.lpack";
/// Its size: 48 x 512 experts of 2,207,744 bytes (54,257,582,080 bytes; a draft head adds a layer).
pub const COPY_BYTES: u64 = 54_300_000_000;
/// A copy smaller than this is an interrupted file copy, which the server would refuse to load.
pub const COPY_COMPLETE_MIN_BYTES: u64 = 48_000_000_000;

/// A real device supplies its working set. RAM-only estimates are used for
/// hypothetical machines and when Metal cannot report a value.
#[derive(Clone, Copy)]
pub struct DeviceMemory {
    pub ram: u64,
    working_set: Option<u64>,
}

impl From<u64> for DeviceMemory {
    fn from(ram: u64) -> Self {
        Self {
            ram,
            working_set: None,
        }
    }
}

impl DeviceMemory {
    pub fn current(ram: u64) -> Self {
        Self {
            ram,
            working_set: crate::sysinfo::gpu_working_set_bytes(),
        }
    }

    pub fn cap(self, cfg: &PersistentConfig) -> u64 {
        let percent = cfg.gpu_cap_percent();
        match self.working_set {
            Some(bytes) => lumen_core::gpu::cap_bytes(bytes, percent),
            None => (estimated_working_set(self.ram) * f64::from(percent) / 100.0) as u64,
        }
    }
}

fn estimated_working_set(ram_bytes: u64) -> f64 {
    let share = if ram_bytes <= SMALL_RAM_BYTES {
        WORKING_SET_SHARE_SMALL
    } else {
        WORKING_SET_SHARE_LARGE
    };
    ram_bytes as f64 * share
}

/// Default budget for a hypothetical machine, for catalog sizing.
pub fn usable_bytes(ram_bytes: u64, memory_limit: Option<u64>) -> u64 {
    let usable = (estimated_working_set(ram_bytes) * WORKING_SET_FILLABLE) as u64;
    memory_limit.map_or(usable, |limit| usable.min(limit))
}

/// What the server leaves the rest of the machine when it plans within the memory that is free
/// at its load (`LUMEN_MEMORY_PLAN_RECLAIMABLE`, on by default): 2 GB, or 5% of RAM on a Mac
/// of more than 40 GB (`headroom` in the server's `qwen4_exp/runner.rs`).
pub const LIVE_HEADROOM_BYTES: u64 = 2_000_000_000;
const LIVE_HEADROOM_RAM_SHARE: f64 = 0.05;

pub fn live_headroom(ram_bytes: u64) -> u64 {
    LIVE_HEADROOM_BYTES.max((ram_bytes as f64 * LIVE_HEADROOM_RAM_SHARE) as u64)
}

/// The memory a server started now plans within: `usable`, lowered to what the rest of the
/// machine gives up without being compressed or swapped (`reclaimable`: free, file-backed and
/// purgeable pages) plus what the running server holds (a new one replaces it), less the
/// headroom. The plan's chunk and context stay `usable`'s; only the pool shrinks.
pub fn usable_now(usable: u64, ram_bytes: u64, reclaimable: u64, server_footprint: u64) -> u64 {
    usable.min((reclaimable + server_footprint).saturating_sub(live_headroom(ram_bytes)))
}

/// What the memory is spent on, for a GPU that may use `usable` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    /// The build the plan is for.
    pub build: Build,
    pub chunk: u64,
    /// Longest prompt in tokens the plan holds the KV cache and attention scores for.
    pub ctx_tokens: u64,
    /// Memory a prefill needs beyond the trunk and the expert pool.
    pub reserve: u64,
    /// What `auto` gives the expert pool: the rest. Below [`Build::pool_floor`] the model does
    /// not fit (the server raises the pool to the floor and warns).
    pub pool: u64,
}

impl MemoryPlan {
    /// The pool the server actually runs with.
    pub fn pool_bytes(&self) -> u64 {
        self.pool.max(self.build.pool_floor())
    }

    /// The trunk, the smallest pool and the reserve fit the usable memory.
    pub fn fits(&self) -> bool {
        self.pool >= self.build.pool_floor()
    }

    /// The pool `auto` gives when the server plans within `usable_now` bytes (see
    /// [`usable_now`]): what is left after the trunk and this plan's reserve.
    pub fn pool_within(&self, usable_now: u64) -> u64 {
        usable_now.saturating_sub(self.build.trunk_bytes + self.reserve)
    }
}

/// Memory a prefill needs beyond the trunk and the pool: fixed buffers, the chunk's activations,
/// the KV cache of the longest prompt, and half the attention scores.
fn prefill_reserve(chunk: u64, ctx_tokens: u64, scores_budget: u64) -> u64 {
    let scores = (ATTENTION_HEADS * chunk * ctx_tokens * 4).min(scores_budget);
    RESERVE_BASE_BYTES
        + chunk * RESERVE_PER_TOKEN_BYTES
        + ctx_tokens * KV_BYTES_PER_TOKEN
        + scores / 2
}

/// The prefill chunk the server takes on a GPU that may use `usable` bytes when nothing sets it.
pub fn default_chunk(usable: u64) -> u64 {
    if usable < TIGHT_BELOW_BYTES {
        TIGHT_CHUNK
    } else {
        DEFAULT_CHUNK
    }
}

/// The longest prompt the server plans for on a GPU that may use `usable` bytes when nothing
/// sets it (the same rule as its `plan_memory`): 16,384 tokens, 8,192 on a tight machine.
pub fn default_context(usable: u64) -> u64 {
    if usable < TIGHT_BELOW_BYTES {
        TIGHT_CONTEXT
    } else {
        DEFAULT_CONTEXT
    }
}

/// The server's plan for `build` on a GPU that may use `usable` bytes: `chunk` and `ctx_tokens`
/// are what `LUMEN_QWEN35_PREFILL_CHUNK` and `LUMEN_MAX_PROMPT_TOKENS` / `LUMEN_MAX_CTX` set,
/// else the machine's defaults.
pub fn plan_memory(
    build: Build,
    usable: u64,
    chunk: Option<u64>,
    ctx_tokens: Option<u64>,
) -> MemoryPlan {
    let tight = usable < TIGHT_BELOW_BYTES;
    let chunk = chunk.unwrap_or_else(|| default_chunk(usable));
    let ctx_tokens = ctx_tokens.unwrap_or_else(|| default_context(usable));
    let budget = if tight {
        TIGHT_SCORES_BUDGET_BYTES
    } else {
        SCORES_BUDGET_BYTES
    };
    let reserve = prefill_reserve(chunk, ctx_tokens, budget);
    MemoryPlan {
        build,
        chunk,
        ctx_tokens,
        reserve,
        pool: usable.saturating_sub(build.trunk_bytes + reserve),
    }
}

/// The longest prompt the plan can hold with the pool at its floor, for this chunk (the
/// machine's default when `None`). 0 when not even an empty prompt fits.
pub fn max_fitting_context(build: Build, usable: u64, chunk: Option<u64>) -> u64 {
    if !plan_memory(build, usable, chunk, Some(0)).fits() {
        return 0;
    }
    let (mut lo, mut hi) = (0, MAX_CONTEXT);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if plan_memory(build, usable, chunk, Some(mid)).fits() {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Whether a Mac with `ram_bytes` runs `build` at its default plan.
pub fn fits(build: Build, ram_bytes: u64) -> bool {
    plan_memory(build, usable_bytes(ram_bytes, None), None, None).fits()
}

/// RAM below which `build` cannot run at the default plan, rounded up to whole GiB.
pub fn min_ram_gib(build: Build) -> u64 {
    (1..=1024)
        .find(|gib| fits(build, gib << 30))
        .unwrap_or(1024)
}

/// The longest prompt the server plans memory for, from the two things it reads (`context_override`
/// in the server's `qwen4_exp/runner.rs`): its prompt cap (`LUMEN_MAX_PROMPT_TOKENS`, else the
/// legacy `LUMEN_PREFILL_CHUNK`, in the order its prompt guard reads them), lowered to
/// `LUMEN_MAX_CTX` when that is smaller. `LUMEN_MAX_CTX` alone never raises it: the guard would
/// still reject a prompt over the cap.
pub fn planned_context(prompt_cap: Option<u64>, max_ctx: Option<u64>) -> Option<u64> {
    match (prompt_cap, max_ctx) {
        (Some(cap), Some(ctx)) => Some(cap.min(ctx)),
        (Some(cap), None) => Some(cap),
        (None, Some(ctx)) => Some(ctx.min(DEFAULT_CONTEXT)),
        (None, None) => None,
    }
}

/// What the app's launch hands the server's memory plan: the three things it reads that the
/// app can set. For Flash-Next the app sends `LUMEN_MAX_PROMPT_TOKENS` itself (the machine's
/// default, see [`default_context`]) unless the Flash-Next settings or an env override set it, so
/// the plan is not capped by the Prefill card, which is the other families' setting and which the
/// server would otherwise read as the prompt cap. The Max context card (`LUMEN_MAX_CTX`) only
/// lowers it. And, unless the memory caps are disabled, `LUMEN_MEMORY_LIMIT_GB`. An env override
/// of the same name wins over the typed setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchPlan {
    pub gpu_limit: u64,
    /// The build the launch runs (see [`Build::of_installed`]).
    pub build: Build,
    pub memory_limit: Option<u64>,
    pub chunk: Option<u64>,
    pub ctx_tokens: Option<u64>,
}

/// The Flash-Next variables a launch carries on top of the machine's own defaults: the typed
/// settings, replaced by an env override of the same name (overrides are applied last).
pub fn effective_env(cfg: &PersistentConfig) -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> = cfg
        .flash_next
        .env()
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    env.extend(
        cfg.env_overrides
            .iter()
            .map(|(k, v)| (k.clone(), v.clone())),
    );
    env
}

fn env_value(cfg: &PersistentConfig, key: &str) -> Option<u64> {
    effective_env(cfg)
        .get(key)
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
}

/// The cap on MLX memory (bytes) a launch carries: an override, else the SERVER card's value,
/// else the server's own 32 GiB; `None` when the caps are disabled.
fn memory_limit(cfg: &PersistentConfig) -> Option<u64> {
    let gib = if let Some(raw) = cfg.env_overrides.get("LUMEN_MEMORY_LIMIT_GB") {
        // Overrides replace the typed value. Malformed values fall back to
        // the server's default, never to the shadowed value.
        raw.trim()
            .parse::<u64>()
            .ok()
            .filter(|&n| n > 0)
            .or_else(|| cfg.typed_memory_caps().then_some(MEMORY_LIMIT_DEFAULT_GIB))
    } else {
        cfg.typed_memory_caps().then(|| {
            cfg.server
                .memory_limit_gb
                .map_or(MEMORY_LIMIT_DEFAULT_GIB, |g| g as u64)
        })
    };
    gib.map(|g| g.saturating_mul(1 << 30))
}

/// The `LUMEN_MAX_PROMPT_TOKENS` the app sends a Flash-Next server on a Mac with `ram_bytes`,
/// when the user has not set one: the longest prompt the server plans for by default.
pub fn default_prompt_tokens(cfg: &PersistentConfig, device: impl Into<DeviceMemory>) -> u64 {
    default_context(
        device
            .into()
            .cap(cfg)
            .min(memory_limit(cfg).unwrap_or(u64::MAX)),
    )
}

impl LaunchPlan {
    pub fn usable_bytes(&self) -> u64 {
        self.gpu_limit.min(self.memory_limit.unwrap_or(u64::MAX))
    }
}

pub fn launch_plan(
    cfg: &PersistentConfig,
    device: impl Into<DeviceMemory>,
    build: Build,
) -> LaunchPlan {
    let gpu_limit = device.into().cap(cfg);
    let memory_limit = memory_limit(cfg);
    let prompt_cap = env_value(cfg, "LUMEN_MAX_PROMPT_TOKENS")
        .unwrap_or_else(|| default_context(gpu_limit.min(memory_limit.unwrap_or(u64::MAX))));
    let max_ctx =
        env_value(cfg, "LUMEN_MAX_CTX").or(Some(cfg.context.max as u64).filter(|&c| c > 0));
    LaunchPlan {
        gpu_limit,
        build,
        memory_limit,
        chunk: env_value(cfg, "LUMEN_QWEN35_PREFILL_CHUNK"),
        ctx_tokens: planned_context(Some(prompt_cap), max_ctx),
    }
}

// ── What speed that buys ─────────────────────────────────────────────
//
// Decode runs a token at a time. For each, the GPU streams the resident trunk and the ~1.3 GB of
// experts the router picked through memory, and every expert that is not in the pool is read from
// the SSD first. So the speed is set by two numbers of the Mac itself, its memory bandwidth and
// its SSD's random-read speed, and by how often the pool already holds the expert:
//
//   time_per_token_ms = fixed_ms + miss_gb / ssd_effective_gbps * 1000
//   fixed_ms          = STREAM_GB / memory_gbps * 1000 + OTHER_MS
//   miss_gb           = (1 - hit_rate(pool_gb)) * EXPERT_GB_PER_TOKEN
//   ssd_effective     = ssd_random_gbps * SSD_EFFICIENCY_SHARDS (or _PACK)
//   tokens/s          = 1000 / time_per_token_ms
//
// `memory_gbps` and `ssd_random_gbps` are what this Mac measured (`hardware.rs`; the SSD one by
// [`probe_read_speed`]). The constants were calibrated on one machine, the reference below, and
// `frontend/src/lib/memory-estimate.ts` mirrors them (its test reads this file). Reading the
// shards or the pack, they are the uniform build's, measured before read-ahead; serving the 3-bit
// copy, they are the mixed build's with its copy, measured with read-ahead on ([`copy_decode_tps`]).

/// Bytes the GPU streams per token: the 1.325 GB of experts a token routes to (48 layers x 10
/// experts x 2.76 MB) plus the 3.6 GB trunk.
pub const STREAM_GB: f64 = 4.925;
/// Per-token time that does not scale with memory bandwidth: dispatch and synchronisation.
/// Calibrated on the reference Mac at [`REFERENCE_MEMORY_GBPS`], where `fixed_ms` is 41.2 ms.
pub const OTHER_MS: f64 = 23.7;
/// Expert bytes one token touches (GB), all of which come from the SSD when the pool misses.
pub const EXPERT_GB_PER_TOKEN: f64 = 1.325;
/// Share of the experts a token routes to that the pool already holds, by pool size (GB, then
/// hit rate), as the engine measured it over a 300-token window with direct reads. 2.83 GB is the
/// engine's floor (1,024 slots): it runs no smaller pool. Between points it is linear, below the
/// first the first segment's slope continues (never under 0), past the last it is held.
pub const HIT_RATE_POINTS: [(f64, f64); 6] = [
    (2.83, 0.477),
    (4.2, 0.554),
    (6.7, 0.664),
    (10.0, 0.750),
    (15.0, 0.826),
    (19.8, 0.867),
];
/// How much of the measured random-read speed decode actually gets when it reads the shipped
/// shards, and with the expert pack (one contiguous file).
pub const SSD_EFFICIENCY_SHARDS: f64 = 0.63;
pub const SSD_EFFICIENCY_PACK: f64 = 0.72;

/// The machine the constants and the reference table below were measured on: an M3 Max with 36
/// GB, memory reading at 281 GB/s and an SSD at [`REFERENCE_READ_GBPS`].
pub const REFERENCE_MEMORY_GBPS: f64 = 281.0;
/// Random-read speed of that SSD: four threads, `F_NOCACHE`, reads of 1 MB and up
/// (`lumen-mlx/src/offload/io.rs`).
pub const REFERENCE_READ_GBPS: f64 = 6.57;
/// Decode speed (tokens/s) by expert-pool size (GB) on that Mac, reading the shipped shards:
/// the pool set explicitly, direct reads (the page cache is not counted), the engine's default
/// eviction, no draft head, 300 tokens of prose, medians of three runs. Shown as reference
/// material until this Mac is measured, and the anchors the model is tested against. A real 16
/// or 24 GB Mac's own memory pressure is not measured here. Prefill (~230 tokens/s) does not
/// depend on the pool.
pub const DECODE_TPS_SHARDS: [(f64, f64); 6] = [
    (2.83, 4.72),
    (4.2, 5.58),
    (6.7, 6.69),
    (10.0, 8.06),
    (15.0, 10.39),
    (19.8, 11.96),
];
/// The same with the expert pack.
pub const DECODE_TPS_PACK: [(f64, f64); 6] = [
    (2.83, 5.44),
    (4.2, 6.14),
    (6.7, 7.15),
    (10.0, 8.96),
    (15.0, 11.15),
    (19.8, 12.95),
];

// Serving the 3-bit copy (`3,64,top`, the catalog's recommendation on the mixed build): a token
// streams the mixed trunk and 480 copy experts, and the hit rate counts the experts read ahead
// (read-ahead is on by default, and the shards and pack numbers above predate it).
// `COPY_OTHER_MS` and `COPY_SSD_EFFICIENCY` are a straight-line fit of the measured ms per token
// against the measured miss bytes; the fit lands within 3.1% of five points and 6.3% of the
// sixth (4.2 GB, whose three servers spread 8.62-9.32 tok/s).

/// Bytes the GPU streams per token serving the copy: the mixed build's 5.132 GB trunk plus 48
/// layers x 10 experts x 2.1504 MB.
pub const COPY_STREAM_GB: f64 = 6.164;
/// Per-token time that does not scale with memory bandwidth, serving the copy.
pub const COPY_OTHER_MS: f64 = 32.91;
/// Copy expert bytes one token touches (GB).
pub const COPY_EXPERT_GB_PER_TOKEN: f64 = 1.0322;
/// Share of the measured random-read speed decode gets reading the copy, read-ahead included.
pub const COPY_SSD_EFFICIENCY: f64 = 0.61;
/// Hit rate by pool (GB, then share) serving the copy, over each server's second round of three
/// prompts; the same at every server, the prompts being the same and greedy. 2.21 GB is that
/// build's floor (1,024 slots).
pub const COPY_HIT_RATE_POINTS: [(f64, f64); 6] = [
    (2.21, 0.735),
    (4.2, 0.800),
    (6.7, 0.844),
    (10.0, 0.883),
    (15.0, 0.918),
    (18.0, 0.933),
];
/// Decode speed (tokens/s) by pool (GB) serving the copy on the reference Mac: the second round
/// of three prompts x 160 tokens (code, math, a Korean agent turn) on a fresh server, medians of
/// three servers (two at 18 GB, where one grew swap), the pool set explicitly, read-ahead on, no
/// draft head. The first round, with the pool still filling, ran 1-9% slower.
pub const DECODE_TPS_COPY: [(f64, f64); 6] = [
    (2.21, 8.39),
    (4.2, 8.84),
    (6.7, 10.77),
    (10.0, 11.63),
    (15.0, 13.30),
    (18.0, 14.08),
];
/// Below this the SSD, not the GPU, sets a decode speed worth warning about.
pub const SLOW_READ_GBPS: f64 = 2.0;

/// Linear interpolation over `points` (sorted by x). Above the last point the value is held
/// (nothing is measured past it); below the first the first segment's slope continues, which
/// is an extrapolation. Never negative.
fn interpolate(points: &[(f64, f64)], x: f64) -> f64 {
    let last = points[points.len() - 1];
    if x >= last.0 {
        return last.1;
    }
    let (lo, hi) = points
        .windows(2)
        .find(|w| x < w[1].0)
        .map_or((points[0], points[1]), |w| (w[0], w[1]));
    let slope = (hi.1 - lo.1) / (hi.0 - lo.0);
    (lo.1 + (x - lo.0) * slope).max(0.0)
}

/// Share of a token's experts a pool of `pool_gb` already holds ([`HIT_RATE_POINTS`]).
pub fn hit_rate(pool_gb: f64) -> f64 {
    interpolate(&HIT_RATE_POINTS, pool_gb).min(1.0)
}

/// One way of reading the experts, in the model's terms.
struct SpeedModel {
    stream_gb: f64,
    other_ms: f64,
    expert_gb_per_token: f64,
    hit_points: &'static [(f64, f64)],
    ssd_efficiency: f64,
    /// The engine runs no pool under its floor (1,024 slots): a smaller one is that floor.
    floor_gb: f64,
}

impl SpeedModel {
    fn tps(&self, pool_gb: f64, memory_gbps: f64, ssd_random_gbps: f64) -> Option<f64> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !(positive(pool_gb) && positive(memory_gbps) && positive(ssd_random_gbps)) {
            return None;
        }
        let pool_gb = pool_gb.max(self.floor_gb);
        let fixed_ms = self.stream_gb / memory_gbps * 1000.0 + self.other_ms;
        let hit = interpolate(self.hit_points, pool_gb).min(1.0);
        let miss_gb = (1.0 - hit) * self.expert_gb_per_token;
        let ms = fixed_ms + miss_gb / (ssd_random_gbps * self.ssd_efficiency) * 1000.0;
        (ms.is_finite() && ms > 0.0).then(|| 1000.0 / ms)
    }
}

/// Decode speed (tokens/s) for a pool of `pool_gb` on a Mac whose memory streams at `memory_gbps`
/// and whose SSD serves random expert-sized reads at `ssd_random_gbps`; `pack` reads the expert
/// pack instead of the shipped shards. A pool under the engine's floor counts as the floor. A
/// faster Mac is not clamped to the reference one. `None`
/// when an input is missing, zero or negative, never a 0 or an infinity.
pub fn decode_tps(pool_gb: f64, memory_gbps: f64, ssd_random_gbps: f64, pack: bool) -> Option<f64> {
    SpeedModel {
        stream_gb: STREAM_GB,
        other_ms: OTHER_MS,
        expert_gb_per_token: EXPERT_GB_PER_TOKEN,
        hit_points: &HIT_RATE_POINTS,
        ssd_efficiency: if pack {
            SSD_EFFICIENCY_PACK
        } else {
            SSD_EFFICIENCY_SHARDS
        },
        floor_gb: Build::UNIFORM.pool_floor() as f64 / 1e9,
    }
    .tps(pool_gb, memory_gbps, ssd_random_gbps)
}

/// [`decode_tps`] serving the mixed build's 3-bit copy, from its own constants
/// ([`COPY_HIT_RATE_POINTS`] and the rest) and its floor.
pub fn copy_decode_tps(pool_gb: f64, memory_gbps: f64, ssd_random_gbps: f64) -> Option<f64> {
    SpeedModel {
        stream_gb: COPY_STREAM_GB,
        other_ms: COPY_OTHER_MS,
        expert_gb_per_token: COPY_EXPERT_GB_PER_TOKEN,
        hit_points: &COPY_HIT_RATE_POINTS,
        ssd_efficiency: COPY_SSD_EFFICIENCY,
        floor_gb: Build::MIXED.serving_copy().pool_floor() as f64 / 1e9,
    }
    .tps(pool_gb, memory_gbps, ssd_random_gbps)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadVerdict {
    Fast,
    Slow,
}

pub fn read_verdict(random_gbps: f64) -> ReadVerdict {
    if random_gbps < SLOW_READ_GBPS {
        ReadVerdict::Slow
    } else {
        ReadVerdict::Fast
    }
}

// ── The weights on disk ──────────────────────────────────────────────

/// Same rule as `family_of` in `lumen-server/src/catalog.rs`.
pub fn is_flash_next_id(id: &str) -> bool {
    let lower = id.to_lowercase();
    lower.contains("flash-next") || lower.contains("qwen4_exp") || lower.contains("qwen4-exp")
}

/// The weights directory of an installed Flash-Next, the active model first. `None` when no
/// complete copy is on disk.
pub fn find_model_dir(cfg: &PersistentConfig) -> Option<PathBuf> {
    let entries = models::scan_local(&cfg.models_dir, &Catalog::default()).ok()?;
    let mut found: Vec<_> = entries
        .iter()
        .filter(|e| e.ready && is_flash_next_id(&e.id))
        .collect();
    found.sort_by_key(|e| cfg.active_model.as_deref() != Some(e.id.as_str()));
    weights_dir(&found.first()?.path)
}

/// The folder that holds a model's weights: `path` itself, or the snapshot inside a Hugging Face
/// cache folder.
pub fn weights_dir(path: &Path) -> Option<PathBuf> {
    if path.join("config.json").is_file() {
        return Some(path.to_path_buf());
    }
    models::resolve_hf_snapshot(path)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackState {
    Absent,
    /// An interrupted copy: the server ignores it and reads the shards.
    Incomplete(u64),
    Complete(u64),
}

pub fn pack_state(dir: &Path) -> PackState {
    file_state(&dir.join("experts.lpack"), PACK_COMPLETE_MIN_BYTES)
}

/// The 3-bit copy ([`COPY_FILE`]) in `dir`, by the same rule as the pack.
pub fn copy_state(dir: &Path) -> PackState {
    file_state(&dir.join(COPY_FILE), COPY_COMPLETE_MIN_BYTES)
}

fn file_state(path: &Path, complete_from: u64) -> PackState {
    match std::fs::metadata(path) {
        Ok(m) if m.len() >= complete_from => PackState::Complete(m.len()),
        Ok(m) => PackState::Incomplete(m.len()),
        Err(_) => PackState::Absent,
    }
}

/// The variable that makes a launch of the model at `model_path` serve the 3-bit copy: only when
/// the setting allows it and the copy in its weights folder is complete. The server refuses to
/// load a copy it was told to serve and cannot read, so an unfinished one is not named.
pub fn copy_env(cfg: &PersistentConfig, model_path: &Path) -> Option<(&'static str, String)> {
    if cfg.flash_next.expert_copy == crate::config::FlashNextCopy::Off {
        return None;
    }
    let dir = weights_dir(model_path)?;
    matches!(copy_state(&dir), PackState::Complete(_))
        .then(|| ("LUMEN_QWEN4_EXPERT_COPY", COPY_SPEC.to_string()))
}

pub fn has_mtp_head(dir: &Path) -> bool {
    dir.join("mtp.safetensors").is_file()
}

/// The shard the probe reads: the largest `.safetensors` file in `dir`.
pub fn probe_shard(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .filter(|p| p.file_name().is_some_and(|n| n != "mtp.safetensors"))
        .filter_map(|p| Some((std::fs::metadata(&p).ok()?.len(), p)))
        .max_by_key(|(len, _)| *len)
        .map(|(_, p)| p)
}

// ── Read-speed probe ─────────────────────────────────────────────────

/// Alignment of the read buffers: the Apple silicon page size, as the server's reader uses.
const ALIGN: usize = 16 * 1024;
/// Size of each read of the sequential phase.
const SEQ_CHUNK: usize = 8 << 20;
/// An expert, rounded up to whole pages: what one miss reads.
const RECORD_BYTES: usize = (EXPERT_BYTES as usize).div_ceil(ALIGN) * ALIGN;

/// What the probe reads and how long it may take.
#[derive(Debug, Clone, Copy)]
pub struct ProbePlan {
    /// Bytes read front to back, in `SEQ_CHUNK` reads on one thread.
    pub seq_bytes: u64,
    /// Bytes read as random `record_bytes` reads spread over `threads` threads.
    pub rand_bytes: u64,
    pub record_bytes: usize,
    pub threads: usize,
    /// The probe stops by then with whatever it has measured. The sequential phase gets at most
    /// two fifths of it.
    pub budget: Duration,
}

impl ProbePlan {
    /// ~1 GiB: half front to back, half the way the server fetches experts (four threads, one
    /// expert per read). A fast SSD finishes in well under a second.
    pub const DEFAULT: ProbePlan = ProbePlan {
        seq_bytes: 512 << 20,
        rand_bytes: 512 << 20,
        record_bytes: RECORD_BYTES,
        threads: 4,
        budget: Duration::from_secs(7),
    };
}

/// Why a probe stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeEnd {
    Finished,
    TimedOut,
    Cancelled,
}

#[derive(Debug, Clone, Copy)]
pub struct ProbeResult {
    pub seq_bytes: u64,
    pub seq_secs: f64,
    pub rand_bytes: u64,
    pub rand_secs: f64,
    pub rand_reads: u64,
    pub end: ProbeEnd,
}

fn gbps(bytes: u64, secs: f64) -> Option<f64> {
    (bytes > 0 && secs > 0.0).then(|| bytes as f64 / secs / 1e9)
}

impl ProbeResult {
    pub fn seq_gbps(&self) -> Option<f64> {
        gbps(self.seq_bytes, self.seq_secs)
    }
    pub fn rand_gbps(&self) -> Option<f64> {
        gbps(self.rand_bytes, self.rand_secs)
    }
}

/// Read `plan.seq_bytes` front to back, then `plan.rand_bytes` at random offsets of `path`, with
/// the page cache bypassed, and report GB/s for each. Checks `cancel` and the deadline between
/// reads, so it ends within one read of either.
pub fn probe_read_speed(
    path: &Path,
    plan: &ProbePlan,
    cancel: &AtomicBool,
) -> io::Result<ProbeResult> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    if size == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty file"));
    }
    bypass_page_cache(&file);

    let seed = clock_seed();
    let started = Instant::now();
    let mut res = ProbeResult {
        seq_bytes: 0,
        seq_secs: 0.0,
        rand_bytes: 0,
        rand_secs: 0.0,
        rand_reads: 0,
        end: ProbeEnd::Finished,
    };

    let seq_stop = Stop {
        cancel,
        deadline: started + plan.budget.mul_f64(0.4),
    };
    let (bytes, secs, end) = read_sequential(&file, size, plan, &seq_stop, seed)?;
    res.seq_bytes = bytes;
    res.seq_secs = secs;
    // Running out of the sequential phase's share is not the end of the probe.
    if end == Some(ProbeEnd::Cancelled) {
        res.end = ProbeEnd::Cancelled;
        return Ok(res);
    }

    let stop = Stop {
        cancel,
        deadline: started + plan.budget,
    };
    let (bytes, reads, secs, end) = read_random(&file, size, plan, &stop, seed)?;
    res.rand_bytes = bytes;
    res.rand_reads = reads;
    res.rand_secs = secs;
    if let Some(e) = end {
        res.end = e;
    }
    Ok(res)
}

struct Stop<'a> {
    cancel: &'a AtomicBool,
    deadline: Instant,
}

impl Stop<'_> {
    fn reason(&self) -> Option<ProbeEnd> {
        if self.cancel.load(Ordering::Relaxed) {
            Some(ProbeEnd::Cancelled)
        } else if Instant::now() >= self.deadline {
            Some(ProbeEnd::TimedOut)
        } else {
            None
        }
    }
}

fn read_sequential(
    file: &File,
    size: u64,
    plan: &ProbePlan,
    stop: &Stop,
    seed: u64,
) -> io::Result<(u64, f64, Option<ProbeEnd>)> {
    let want = plan.seq_bytes.min(size);
    let slack = size - want;
    let mut off = if slack == 0 {
        0
    } else {
        (seed % slack) & !(ALIGN as u64 - 1)
    };
    let mut buf = AlignedBuf::new(SEQ_CHUNK);
    let (mut done, mut end) = (0u64, None);
    let t0 = Instant::now();
    while done < want {
        end = stop.reason();
        if end.is_some() {
            break;
        }
        let take = SEQ_CHUNK.min((want - done) as usize);
        let n = read_full_at(file, &mut buf.bytes()[..take], off)?;
        done += n as u64;
        off += n as u64;
        if n < take {
            break;
        }
    }
    Ok((done, t0.elapsed().as_secs_f64(), end))
}

fn read_random(
    file: &File,
    size: u64,
    plan: &ProbePlan,
    stop: &Stop,
    seed: u64,
) -> io::Result<(u64, u64, f64, Option<ProbeEnd>)> {
    let rec = plan.record_bytes as u64;
    if size < rec {
        return Ok((0, 0, 0.0, None));
    }
    // Every 16 KiB-aligned start that leaves room for a whole record.
    let starts = (size - rec) / ALIGN as u64 + 1;
    let claimed = AtomicU64::new(0);
    let (bytes, reads) = (AtomicU64::new(0), AtomicU64::new(0));
    let t0 = Instant::now();
    let ends: Vec<io::Result<Option<ProbeEnd>>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..plan.threads.max(1) as u64)
            .map(|i| {
                let (claimed, bytes, reads) = (&claimed, &bytes, &reads);
                s.spawn(move || -> io::Result<Option<ProbeEnd>> {
                    let mut rng = XorShift::new(seed ^ (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut buf = AlignedBuf::new(plan.record_bytes);
                    loop {
                        if let Some(e) = stop.reason() {
                            return Ok(Some(e));
                        }
                        if claimed.fetch_add(rec, Ordering::Relaxed) >= plan.rand_bytes {
                            return Ok(None);
                        }
                        let off = (rng.next_u64() % starts) * ALIGN as u64;
                        let n = read_full_at(file, buf.bytes(), off)?;
                        bytes.fetch_add(n as u64, Ordering::Relaxed);
                        reads.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| {
                w.join()
                    .unwrap_or_else(|_| Err(io::Error::other("probe thread panicked")))
            })
            .collect()
    });
    let secs = t0.elapsed().as_secs_f64();

    let mut end = None;
    for e in ends {
        match e? {
            Some(ProbeEnd::Cancelled) => end = Some(ProbeEnd::Cancelled),
            Some(other) if end.is_none() => end = Some(other),
            _ => {}
        }
    }
    Ok((
        bytes.load(Ordering::Relaxed),
        reads.load(Ordering::Relaxed),
        secs,
        end,
    ))
}

/// Fill `buf` from `off`, looping over short reads. Returns fewer bytes than `buf.len()` only
/// at end of file.
fn read_full_at(file: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        match file.read_at(&mut buf[done..], off + done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// `F_NOCACHE` and no read-ahead, the way the server's direct mode reads: the bytes come from
/// the disk, not from pages an earlier read left in memory.
#[cfg(target_os = "macos")]
fn bypass_page_cache(file: &File) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: plain fcntl calls on an fd we own.
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
    }
}

#[cfg(not(target_os = "macos"))]
fn bypass_page_cache(_file: &File) {}

/// A read buffer whose start is 16 KiB-aligned.
struct AlignedBuf {
    raw: Vec<u8>,
    start: usize,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let raw = vec![0u8; len + ALIGN];
        let start = raw.as_ptr().align_offset(ALIGN);
        Self { raw, start, len }
    }

    fn bytes(&mut self) -> &mut [u8] {
        &mut self.raw[self.start..self.start + self.len]
    }
}

struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

/// Different offsets on every probe, so a repeat does not read what the last one cached.
fn clock_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x5EED, |d| d.as_nanos() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const GIB: u64 = 1 << 30;

    fn temp_file(name: &str, len: usize) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("lumen-flash-next-{name}-{}", std::process::id()));
        // A counter pattern, so a read at the wrong offset is visible.
        let data: Vec<u8> = (0..len).map(|i| (i / 4096 % 251) as u8).collect();
        File::create(&path).unwrap().write_all(&data).unwrap();
        path
    }

    fn small_plan() -> ProbePlan {
        ProbePlan {
            seq_bytes: 2 << 20,
            rand_bytes: 4 << 20,
            record_bytes: 3 * ALIGN,
            threads: 3,
            budget: Duration::from_secs(5),
        }
    }

    #[test]
    fn device_working_set_drives_launch_and_respects_a_lower_allowance() {
        let mut cfg = PersistentConfig::default();
        cfg.server.memory_limit_gb = Some(32);
        let ws = 30_150_672_384;
        let device = DeviceMemory {
            ram: 36 * GIB,
            working_set: Some(ws),
        };
        assert_eq!(
            DeviceMemory::from(36 * GIB).cap(&cfg),
            usable_bytes(36 * GIB, None)
        );
        for percent in [1, 88, 89, 100] {
            cfg.server.gpu_cap_percent = percent;
            let plan = launch_plan(&cfg, device, Build::UNIFORM);
            assert_eq!(plan.usable_bytes(), ws * u64::from(percent) / 100);
            assert_eq!(
                default_prompt_tokens(&cfg, device),
                default_context(plan.usable_bytes())
            );
        }
        cfg.server.memory_limit_gb = Some(22);
        assert_eq!(
            launch_plan(&cfg, device, Build::UNIFORM).usable_bytes(),
            22 * GIB
        );
    }

    #[test]
    fn the_record_is_one_expert_rounded_up_to_whole_pages() {
        assert_eq!(RECORD_BYTES % ALIGN, 0);
        assert!(RECORD_BYTES as u64 >= EXPERT_BYTES);
        assert!((RECORD_BYTES as u64) < EXPERT_BYTES + ALIGN as u64);
    }

    #[test]
    fn the_buffer_start_is_page_aligned() {
        for len in [1, ALIGN, RECORD_BYTES] {
            let mut buf = AlignedBuf::new(len);
            assert_eq!(buf.bytes().len(), len);
            assert_eq!(buf.bytes().as_ptr() as usize % ALIGN, 0);
        }
    }

    #[test]
    fn a_full_read_returns_the_bytes_at_the_offset() {
        let path = temp_file("full-read", 3 * ALIGN + 100);
        let file = File::open(&path).unwrap();
        let mut buf = AlignedBuf::new(ALIGN);
        assert_eq!(
            read_full_at(&file, buf.bytes(), 2 * ALIGN as u64).unwrap(),
            ALIGN
        );
        let expected = (2 * ALIGN / 4096 % 251) as u8;
        assert_eq!(buf.bytes()[0], expected);
        // Past the end the read is short, never padded.
        assert_eq!(
            read_full_at(&file, buf.bytes(), 3 * ALIGN as u64).unwrap(),
            100
        );
        assert_eq!(
            read_full_at(&file, buf.bytes(), 4 * ALIGN as u64).unwrap(),
            0
        );
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn the_probe_reads_what_it_was_asked_to_and_reports_both_speeds() {
        let path = temp_file("probe", 8 << 20);
        let r = probe_read_speed(&path, &small_plan(), &AtomicBool::new(false)).unwrap();
        assert_eq!(r.end, ProbeEnd::Finished);
        assert_eq!(r.seq_bytes, 2 << 20);
        // Reads are claimed a record at a time, so the total lands on a record boundary
        // at or past the target.
        let rec = (3 * ALIGN) as u64;
        assert!(r.rand_bytes >= 4 << 20, "{}", r.rand_bytes);
        assert_eq!(r.rand_bytes, r.rand_reads * rec);
        assert!(r.seq_gbps().unwrap() > 0.0);
        assert!(r.rand_gbps().unwrap() > 0.0);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn a_file_smaller_than_the_plan_is_read_to_its_end() {
        let path = temp_file("tiny", 5 * ALIGN);
        let r = probe_read_speed(&path, &small_plan(), &AtomicBool::new(false)).unwrap();
        assert_eq!(r.seq_bytes, (5 * ALIGN) as u64);
        // Three pages of record in five pages of file: room for a few start offsets.
        assert!(r.rand_reads > 0);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn a_file_smaller_than_one_record_has_no_random_phase() {
        let path = temp_file("sub-record", ALIGN);
        let r = probe_read_speed(&path, &small_plan(), &AtomicBool::new(false)).unwrap();
        assert_eq!(r.seq_bytes, ALIGN as u64);
        assert_eq!(r.rand_bytes, 0);
        assert!(r.rand_gbps().is_none());
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn a_cancelled_probe_stops_without_reading() {
        let path = temp_file("cancel", 8 << 20);
        let r = probe_read_speed(&path, &small_plan(), &AtomicBool::new(true)).unwrap();
        assert_eq!(r.end, ProbeEnd::Cancelled);
        assert_eq!((r.seq_bytes, r.rand_bytes), (0, 0));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn an_expired_budget_ends_the_probe_with_what_it_has() {
        let path = temp_file("budget", 8 << 20);
        let plan = ProbePlan {
            budget: Duration::ZERO,
            ..small_plan()
        };
        let r = probe_read_speed(&path, &plan, &AtomicBool::new(false)).unwrap();
        assert_eq!(r.end, ProbeEnd::TimedOut);
        assert_eq!((r.seq_bytes, r.rand_bytes), (0, 0));
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn an_empty_or_missing_file_is_an_error_not_a_speed() {
        let path = temp_file("empty", 0);
        let none = AtomicBool::new(false);
        assert!(probe_read_speed(&path, &small_plan(), &none).is_err());
        std::fs::remove_file(&path).ok();
        assert!(probe_read_speed(&path, &small_plan(), &none).is_err());
    }

    #[test]
    fn the_default_plan_stays_inside_the_ten_second_limit() {
        let p = ProbePlan::DEFAULT;
        assert!(p.budget < Duration::from_secs(10));
        assert_eq!(p.seq_bytes + p.rand_bytes, 1 << 30);
        assert_eq!(p.threads, 4);
    }

    /// The same number written out step by step from the constants, without `decode_tps`'s
    /// helpers: what the model is, so a change to the constants moves both sides together.
    fn by_hand(pool: f64, memory: f64, ssd: f64, pack: bool) -> f64 {
        let pool = pool.max(Build::UNIFORM.pool_floor() as f64 / 1e9);
        let p = HIT_RATE_POINTS;
        let hit = if pool >= p[p.len() - 1].0 {
            p[p.len() - 1].1
        } else {
            let i = (1..p.len()).find(|&i| pool < p[i].0).unwrap_or(1);
            let (a, b) = (p[i - 1], p[i]);
            (a.1 + (pool - a.0) * (b.1 - a.1) / (b.0 - a.0)).max(0.0)
        };
        let eff = if pack {
            SSD_EFFICIENCY_PACK
        } else {
            SSD_EFFICIENCY_SHARDS
        };
        let ms = STREAM_GB / memory * 1000.0
            + OTHER_MS
            + (1.0 - hit) * EXPERT_GB_PER_TOKEN / (ssd * eff) * 1000.0;
        1000.0 / ms
    }

    #[test]
    fn the_model_is_the_formula_over_the_constants() {
        for pool in [0.5, 2.3, 4.2, 6.7, 8.0, 12.5, 19.8, 40.0] {
            for memory in [100.0, REFERENCE_MEMORY_GBPS, 400.0] {
                for ssd in [0.5, 3.1, REFERENCE_READ_GBPS, 14.0] {
                    for pack in [false, true] {
                        let got = decode_tps(pool, memory, ssd, pack).expect("an estimate");
                        let want = by_hand(pool, memory, ssd, pack);
                        assert!(
                            (got - want).abs() < 1e-9,
                            "{pool} GB {memory} GB/s {ssd} GB/s pack={pack}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    /// The constants describe what a token streams: 48 layers x 10 experts x 2.76 MB of experts,
    /// plus the trunk; and the fixed time at the reference memory speed is the calibrated 41.2 ms.
    #[test]
    fn the_constants_agree_with_the_geometry_and_the_calibration_machine() {
        assert!((EXPERT_GB_PER_TOKEN - 48.0 * 10.0 * EXPERT_BYTES as f64 / 1e9).abs() < 1e-3);
        // Fitted with the 3.6 GB trunk the plan assumed before the server sized it from the
        // checkpoint: the split between it and `OTHER_MS` is the fit's, not a measurement.
        assert!((STREAM_GB - (EXPERT_GB_PER_TOKEN + 3.6)).abs() < 1e-9);
        let fixed = STREAM_GB / REFERENCE_MEMORY_GBPS * 1000.0 + OTHER_MS;
        assert!((fixed - 41.2).abs() < 0.1, "{fixed}");
        assert!(
            HIT_RATE_POINTS
                .windows(2)
                .all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1)
        );
        // The pack is one contiguous file: it keeps more of the SSD's speed than the shards.
        const { assert!(SSD_EFFICIENCY_PACK > SSD_EFFICIENCY_SHARDS) };
    }

    /// On the machine it was calibrated on, the model lands on every measured point (the
    /// reference tables, twelve cells) within 4%.
    #[test]
    fn at_the_reference_hardware_the_model_reproduces_the_measured_points() {
        for (table, pack) in [
            (&DECODE_TPS_SHARDS[..], false),
            (&DECODE_TPS_PACK[..], true),
        ] {
            for &(pool, measured) in table {
                let got = decode_tps(pool, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, pack)
                    .expect("an estimate");
                let off = (got - measured).abs() / measured;
                assert!(
                    off <= 0.04,
                    "{pool} GB pack={pack}: model {got:.2} vs measured {measured} ({:.1}%)",
                    off * 100.0
                );
            }
        }
    }

    /// The copy's model written out from its constants, like [`by_hand`].
    fn copy_by_hand(pool: f64, memory: f64, ssd: f64) -> f64 {
        let pool = pool.max(Build::MIXED.serving_copy().pool_floor() as f64 / 1e9);
        let p = COPY_HIT_RATE_POINTS;
        let hit = if pool >= p[p.len() - 1].0 {
            p[p.len() - 1].1
        } else {
            let i = (1..p.len()).find(|&i| pool < p[i].0).unwrap_or(1);
            let (a, b) = (p[i - 1], p[i]);
            (a.1 + (pool - a.0) * (b.1 - a.1) / (b.0 - a.0)).max(0.0)
        };
        let ms = COPY_STREAM_GB / memory * 1000.0
            + COPY_OTHER_MS
            + (1.0 - hit) * COPY_EXPERT_GB_PER_TOKEN / (ssd * COPY_SSD_EFFICIENCY) * 1000.0;
        1000.0 / ms
    }

    #[test]
    fn the_copy_model_is_the_formula_over_its_constants() {
        for pool in [0.5, 2.21, 3.0, 6.7, 12.5, 18.0, 40.0] {
            for memory in [100.0, REFERENCE_MEMORY_GBPS, 400.0] {
                for ssd in [0.5, 3.1, REFERENCE_READ_GBPS, 14.0] {
                    let got = copy_decode_tps(pool, memory, ssd).expect("an estimate");
                    let want = copy_by_hand(pool, memory, ssd);
                    assert!(
                        (got - want).abs() < 1e-9,
                        "{pool} {memory} {ssd}: {got} vs {want}"
                    );
                }
            }
        }
        assert_eq!(copy_decode_tps(0.0, REFERENCE_MEMORY_GBPS, 6.0), None);
        assert_eq!(copy_decode_tps(8.0, f64::NAN, 6.0), None);
        assert_eq!(copy_decode_tps(8.0, REFERENCE_MEMORY_GBPS, -1.0), None);
    }

    /// What a token streams serving the copy: the mixed trunk and 480 experts of the copy's size.
    #[test]
    fn the_copy_constants_agree_with_its_geometry() {
        let experts = 48.0 * 10.0 * Build::COPY_EXPERT_BYTES as f64 / 1e9;
        assert!((COPY_EXPERT_GB_PER_TOKEN - experts).abs() < 1e-3);
        let trunk = Build::MIXED.trunk_bytes as f64 / 1e9;
        assert!((COPY_STREAM_GB - (trunk + COPY_EXPERT_GB_PER_TOKEN)).abs() < 1e-3);
        assert!(
            COPY_HIT_RATE_POINTS
                .windows(2)
                .all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1)
        );
        let pools = |t: &[(f64, f64)]| t.iter().map(|p| p.0).collect::<Vec<_>>();
        assert_eq!(pools(&COPY_HIT_RATE_POINTS), pools(&DECODE_TPS_COPY));
        // The first point is the copy build's floor.
        let floor = Build::MIXED.serving_copy().pool_floor() as f64 / 1e9;
        assert!((COPY_HIT_RATE_POINTS[0].0 - floor).abs() < 0.01, "{floor}");
    }

    /// The copy's fit lands on each of its measured points within 7% (6.3% at 4.2 GB, the
    /// noisiest; the others within 3.1%).
    #[test]
    fn at_the_reference_hardware_the_copy_model_reproduces_its_measured_points() {
        for (pool, measured) in DECODE_TPS_COPY {
            let got = copy_decode_tps(pool, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS).unwrap();
            let off = (got - measured).abs() / measured;
            assert!(
                off <= 0.07,
                "{pool} GB: model {got:.2} vs measured {measured}"
            );
        }
    }

    #[test]
    fn serving_the_copy_a_bigger_pool_faster_memory_or_a_faster_disk_is_never_slower() {
        let tps = |pool: f64, mem: f64, ssd: f64| copy_decode_tps(pool, mem, ssd).unwrap();
        let (m, d) = (REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS);
        for w in [2.21, 3.0, 4.2, 6.7, 10.0, 15.0, 18.0].windows(2) {
            assert!(tps(w[1], m, d) > tps(w[0], m, d), "{w:?}");
        }
        assert_eq!(tps(30.0, m, d), tps(18.0, m, d));
        assert_eq!(tps(1.0, m, d), tps(2.0, m, d), "under the floor");
        for w in [100.0, 200.0, m, 400.0].windows(2) {
            assert!(tps(8.0, w[1], d) > tps(8.0, w[0], d), "{w:?}");
        }
        for w in [0.5, 1.0, 3.1, d, 12.0].windows(2) {
            assert!(tps(8.0, m, w[1]) > tps(8.0, m, w[0]), "{w:?}");
        }
    }

    #[test]
    fn the_hit_rate_follows_its_points_holds_past_the_last_and_never_goes_below_zero() {
        for (pool, hit) in HIT_RATE_POINTS {
            assert!((hit_rate(pool) - hit).abs() < 1e-12, "{pool}");
        }
        // Halfway between the first two points.
        let (a, b) = (HIT_RATE_POINTS[0], HIT_RATE_POINTS[1]);
        assert!((hit_rate((a.0 + b.0) / 2.0) - (a.1 + b.1) / 2.0).abs() < 1e-12);
        // Held, not extrapolated, past the last point.
        let last = HIT_RATE_POINTS[HIT_RATE_POINTS.len() - 1];
        assert_eq!(hit_rate(last.0 + 50.0), last.1);
        // Below the first point the first segment's slope continues, and 0 is the floor.
        let slope = (b.1 - a.1) / (b.0 - a.0);
        assert!((hit_rate(a.0 - 1.0) - (a.1 - slope)).abs() < 1e-12);
        assert!(hit_rate(0.0) >= 0.0 && hit_rate(-100.0) >= 0.0);
    }

    /// The engine clamps a smaller pool to its 1,024-slot floor, so that is what is estimated.
    #[test]
    fn a_pool_under_the_engines_floor_is_estimated_at_the_floor() {
        let floor = Build::UNIFORM.pool_floor() as f64 / 1e9;
        for pack in [false, true] {
            let at_floor = decode_tps(floor, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, pack);
            assert!(at_floor.is_some());
            for pool in [0.1, 1.0, 2.5, floor - 1e-6] {
                assert_eq!(
                    decode_tps(pool, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, pack),
                    at_floor,
                    "{pool} GB"
                );
            }
            assert!(
                decode_tps(
                    floor + 0.5,
                    REFERENCE_MEMORY_GBPS,
                    REFERENCE_READ_GBPS,
                    pack
                ) > at_floor
            );
        }
    }

    #[test]
    fn a_bigger_pool_a_faster_memory_or_a_faster_disk_is_never_slower() {
        let tps =
            |pool: f64, mem: f64, ssd: f64, pack: bool| decode_tps(pool, mem, ssd, pack).unwrap();
        for pack in [false, true] {
            let pools = [3.0, 4.2, 6.7, 8.0, 10.0, 15.0, 19.8];
            for w in pools.windows(2) {
                assert!(
                    tps(w[1], REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, pack)
                        > tps(w[0], REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, pack),
                    "{w:?}"
                );
            }
            // Past the last hit-rate point the pool buys nothing more.
            assert_eq!(
                tps(30.0, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, pack),
                tps(19.8, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, pack)
            );
            for w in [100.0, 200.0, REFERENCE_MEMORY_GBPS, 400.0, 800.0].windows(2) {
                assert!(
                    tps(8.0, w[1], 6.5, pack) > tps(8.0, w[0], 6.5, pack),
                    "{w:?}"
                );
            }
            for w in [0.5, 1.0, 3.1, REFERENCE_READ_GBPS, 12.0, 25.0].windows(2) {
                assert!(
                    tps(8.0, REFERENCE_MEMORY_GBPS, w[1], pack)
                        > tps(8.0, REFERENCE_MEMORY_GBPS, w[0], pack),
                    "{w:?}"
                );
            }
        }
    }

    /// The reference Mac is where the model was calibrated, not a ceiling.
    #[test]
    fn a_faster_machine_is_promised_more_than_the_reference_one() {
        let at_ref = decode_tps(10.0, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, false).unwrap();
        assert!(
            decode_tps(
                10.0,
                2.0 * REFERENCE_MEMORY_GBPS,
                REFERENCE_READ_GBPS,
                false
            )
            .unwrap()
                > at_ref
        );
        assert!(
            decode_tps(
                10.0,
                REFERENCE_MEMORY_GBPS,
                3.0 * REFERENCE_READ_GBPS,
                false
            )
            .unwrap()
                > at_ref
        );
        // And a slower SSD is slower in proportion to what it reads, not by a fixed factor.
        assert!(decode_tps(10.0, REFERENCE_MEMORY_GBPS, 0.5, false).unwrap() < 1.0);
    }

    #[test]
    fn the_pack_is_faster_than_the_shards_at_the_same_inputs() {
        for pool in [2.9, 4.2, 8.0, 15.0] {
            for (mem, ssd) in [
                (REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS),
                (150.0, 2.0),
                (500.0, 12.0),
            ] {
                assert!(
                    decode_tps(pool, mem, ssd, true).unwrap()
                        > decode_tps(pool, mem, ssd, false).unwrap(),
                    "{pool} {mem} {ssd}"
                );
            }
        }
    }

    #[test]
    fn a_missing_or_non_positive_input_gives_no_estimate_never_zero_or_infinity() {
        let bad = [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for b in bad {
            assert_eq!(
                decode_tps(b, REFERENCE_MEMORY_GBPS, REFERENCE_READ_GBPS, false),
                None,
                "pool {b}"
            );
            assert_eq!(
                decode_tps(8.0, b, REFERENCE_READ_GBPS, false),
                None,
                "memory {b}"
            );
            assert_eq!(
                decode_tps(8.0, REFERENCE_MEMORY_GBPS, b, true),
                None,
                "ssd {b}"
            );
        }
        // A crawl is still a finite positive number.
        let crawl = decode_tps(2.9, 1e-3, 1e-3, false).unwrap();
        assert!(crawl.is_finite() && crawl > 0.0);
    }

    #[test]
    fn two_gb_per_second_is_the_line_between_slow_and_fast() {
        assert_eq!(read_verdict(1.99), ReadVerdict::Slow);
        assert_eq!(read_verdict(SLOW_READ_GBPS), ReadVerdict::Fast);
        assert_eq!(read_verdict(6.5), ReadVerdict::Fast);
        assert_eq!(read_verdict(0.0), ReadVerdict::Slow);
    }

    #[test]
    fn the_pool_sizes_are_the_slot_counts_of_the_servers_pool() {
        // The server's floor: 2 x 512 experts of the build's own size (`pool_floor_bytes`).
        assert_eq!(Build::UNIFORM.pool_floor(), 2 * 512 * 2_764_800);
        assert_eq!(Build::UNIFORM.pool_prefetch(), 3 * 512 * 2_764_800);
        assert_eq!(Build::MIXED.pool_floor(), Build::UNIFORM.pool_floor());
        assert_eq!(
            Build::MIXED.serving_copy().pool_floor(),
            2 * 512 * 2_150_400
        );
        // 13 layers (12 full-attention and the draft head's) x (K,V + the indexer key), bf16.
        assert_eq!(KV_BYTES_PER_TOKEN, 13 * (2 * 2 * 256 * 2 + 128 * 2));
    }

    #[test]
    fn usable_memory_is_two_thirds_up_to_32_gib_and_three_quarters_above() {
        let at = |gib: u64| usable_bytes(gib * GIB, None);
        assert_eq!(at(16), (16.0 * GIB as f64 * 2.0 / 3.0 * 0.88) as u64);
        assert_eq!(at(32), (32.0 * GIB as f64 * 2.0 / 3.0 * 0.88) as u64);
        assert_eq!(at(36), (36.0 * GIB as f64 * 0.75 * 0.88) as u64);
        // A memory limit only ever lowers it.
        assert_eq!(usable_bytes(36 * GIB, Some(9 * GIB)), 9 * GIB);
        assert_eq!(usable_bytes(16 * GIB, Some(64 * GIB)), at(16));
    }

    #[test]
    fn the_reserve_adds_buffers_chunk_kv_and_half_the_scores() {
        let usable = usable_bytes(36 * GIB, None);
        let p = plan_memory(Build::UNIFORM, usable, None, None);
        assert_eq!((p.chunk, p.ctx_tokens), (1024, 16_384));
        let scores = 24 * 1024 * 16_384 * 4; // 1.61 GB, under the 2 GB budget
        assert_eq!(
            p.reserve,
            600_000_000 + 1024 * 1_100_000 + 16_384 * 29_952 + scores / 2
        );
        assert_eq!(p.pool, usable - Build::UNIFORM.trunk_bytes - p.reserve);
        assert!(p.fits());
        // Past the budget the scores stop growing.
        let long = plan_memory(Build::UNIFORM, usable, None, Some(65_536));
        assert_eq!(
            long.reserve,
            600_000_000 + 1024 * 1_100_000 + 65_536 * 29_952 + 2_000_000_000 / 2
        );
    }

    #[test]
    fn a_server_started_now_plans_within_what_other_apps_leave() {
        let ram = 36 * GIB;
        assert_eq!(live_headroom(ram), LIVE_HEADROOM_BYTES);
        assert_eq!(live_headroom(64 * GIB), 3_435_973_836);
        assert_eq!(live_headroom(16 * GIB), LIVE_HEADROOM_BYTES);
        assert_eq!(live_headroom(24 * GIB), LIVE_HEADROOM_BYTES);
        let usable = usable_bytes(ram, None);
        let plan = plan_memory(Build::UNIFORM, usable, None, None);
        // Idle: more free than the GPU may use, so the plan is the usual one.
        assert_eq!(usable_now(usable, ram, 30_000_000_000, 0), usable);
        assert_eq!(plan.pool_within(usable), plan.pool);
        // An editor, a browser and chat apps open (the server's own `free now` line on that
        // Mac): 17.7 GB reclaimable, so 15.7 GB to plan within and a 9.6 GB pool, not 19.4.
        let now = usable_now(usable, ram, 17_707_089_920, 0);
        assert_eq!(now, 15_707_089_920);
        assert_eq!(
            plan.pool_within(now),
            now - Build::UNIFORM.trunk_bytes - plan.reserve
        );
        assert_eq!(
            (plan.pool_within(now) / 100_000_000, plan.pool / 100_000_000),
            (96, 194)
        );
        // A running server's memory is a restarted one's too.
        assert_eq!(
            usable_now(usable, ram, 7_000_000_000, 10_000_000_000),
            15_000_000_000
        );
        // Less than the headroom free is nothing.
        assert_eq!(usable_now(usable, 16 * GIB, 1_000_000_000, 0), 0);
        assert_eq!(plan.pool_within(0), 0);
    }

    #[test]
    fn a_tight_machine_takes_the_smaller_chunk_context_and_scores_budget() {
        let p = plan_memory(Build::UNIFORM, usable_bytes(16 * GIB, None), None, None);
        assert_eq!((p.chunk, p.ctx_tokens), (512, 8192));
        assert_eq!(p.reserve, 1_609_893_376);
        assert_eq!(p.pool, 5_443_963_211);
        // The mixed build holds 2.1 GB more: that much less pool.
        let mixed = plan_memory(Build::MIXED, usable_bytes(16 * GIB, None), None, None);
        assert_eq!(mixed.pool, 3_336_963_211);
        assert_eq!(mixed.reserve, p.reserve);
        // 24 GB is not tight: 1,024-token chunks, 16K prompts, a ~9 GB pool.
        let p = plan_memory(Build::UNIFORM, usable_bytes(24 * GIB, None), None, None);
        assert_eq!((p.chunk, p.ctx_tokens), (1024, 16_384));
        assert_eq!(p.pool, 9_070_844_945);
    }

    #[test]
    fn an_override_replaces_the_default_it_names_and_nothing_else() {
        let usable = usable_bytes(16 * GIB, None);
        let p = plan_memory(Build::UNIFORM, usable, Some(2048), None);
        assert_eq!((p.chunk, p.ctx_tokens), (2048, 8192));
        let p = plan_memory(Build::UNIFORM, usable, None, Some(32_768));
        assert_eq!((p.chunk, p.ctx_tokens), (512, 32_768));
    }

    #[test]
    fn the_context_a_user_picks_comes_out_of_the_pool() {
        let usable = usable_bytes(36 * GIB, None);
        let small = plan_memory(Build::UNIFORM, usable, None, Some(16_384));
        let big = plan_memory(Build::UNIFORM, usable, None, Some(81_920));
        assert!(big.pool < small.pool);
        assert_eq!(big.pool, 17_307_037_898);
        // On a 16 GB Mac a 98,304-token context leaves no room at all (88,792 is the most).
        let tight = plan_memory(
            Build::UNIFORM,
            usable_bytes(16 * GIB, None),
            None,
            Some(98_304),
        );
        assert!(!tight.fits());
        assert_eq!(tight.pool_bytes(), Build::UNIFORM.pool_floor());
    }

    #[test]
    fn the_longest_prompt_that_fits_is_found_by_search() {
        let usable = usable_bytes(16 * GIB, None);
        assert_eq!(max_fitting_context(Build::UNIFORM, usable, None), 88_792);
        let n = max_fitting_context(Build::UNIFORM, usable, None);
        assert!(plan_memory(Build::UNIFORM, usable, None, Some(n)).fits());
        assert!(!plan_memory(Build::UNIFORM, usable, None, Some(n + 1)).fits());
        assert_eq!(
            max_fitting_context(Build::UNIFORM, usable_bytes(36 * GIB, None), None),
            MAX_CONTEXT
        );
        assert_eq!(
            max_fitting_context(Build::UNIFORM, usable_bytes(8 * GIB, None), None),
            0
        );
    }

    #[test]
    fn the_smallest_mac_that_runs_each_build() {
        assert!(!fits(Build::UNIFORM, 11 * GIB));
        assert!(fits(Build::UNIFORM, 12 * GIB));
        assert!(!fits(Build::UNIFORM, 8 * GIB));
        assert_eq!(min_ram_gib(Build::UNIFORM), 12);
        // The mixed build's 2.1 GB more stays in memory; its copy's floor is 0.6 GB lower.
        assert_eq!(min_ram_gib(Build::MIXED), 16);
        assert!(fits(Build::MIXED, 16 * GIB));
        assert_eq!(min_ram_gib(Build::MIXED.serving_copy()), 15);
    }

    #[test]
    fn a_folder_name_says_which_build_and_the_copy_only_shrinks_the_expert() {
        assert_eq!(
            Build::of("pipenetwork/Qwen3.8-Flash-Next-MLX-4bit"),
            Build::UNIFORM
        );
        assert_eq!(
            Build::of("/m/models--pipenetwork--Qwen3.8-Flash-Next-MLX-mixed-4_8bit/snapshots/b2c4"),
            Build::MIXED
        );
        assert_eq!(Build::of("qwen38-flash-next-MIXED48"), Build::MIXED);
        let copy = Build::MIXED.serving_copy();
        assert_eq!(copy.trunk_bytes, Build::MIXED.trunk_bytes);
        assert_eq!(copy.expert_bytes, Build::COPY_EXPERT_BYTES);
    }

    #[test]
    fn the_prompt_cap_sets_the_planned_context_and_max_ctx_only_lowers_it() {
        assert_eq!(planned_context(Some(16_384), Some(81_920)), Some(16_384));
        assert_eq!(planned_context(Some(100_000), Some(81_920)), Some(81_920));
        assert_eq!(planned_context(Some(5_000), None), Some(5_000));
        // LUMEN_MAX_CTX alone cannot raise it past the default.
        assert_eq!(planned_context(None, Some(81_920)), Some(DEFAULT_CONTEXT));
        assert_eq!(planned_context(None, Some(4_096)), Some(4_096));
        assert_eq!(planned_context(None, None), None);
    }

    fn app_config() -> PersistentConfig {
        let mut cfg = PersistentConfig::default();
        cfg.context.max = 81_920;
        cfg.context.prefill = 40_960;
        cfg.server.memory_limit_gb = Some(64);
        cfg.server.disable_wired_limit = false;
        cfg
    }

    /// The app sends a Flash-Next server `LUMEN_MAX_PROMPT_TOKENS` = the machine's default, so
    /// the Prefill card (40,960, the other families' setting) and the Max context card (81,920)
    /// do not decide what the plan is held to.
    #[test]
    fn a_default_launch_plans_the_machines_default_prompt_not_the_prefill_cards() {
        let cfg = app_config();
        assert_eq!(default_prompt_tokens(&cfg, 36 * GIB), 16_384);
        assert_eq!(default_prompt_tokens(&cfg, 16 * GIB), 8_192);
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(16_384)
        );
        assert_eq!(
            launch_plan(&cfg, 16 * GIB, Build::UNIFORM).ctx_tokens,
            Some(8_192)
        );
        assert_eq!(launch_plan(&cfg, 36 * GIB, Build::UNIFORM).chunk, None);
    }

    #[test]
    fn the_machines_default_follows_the_memory_limit_it_is_tight_under() {
        let mut cfg = app_config();
        // A big Mac held to 8 GiB of MLX memory is a tight machine to the server.
        cfg.server.memory_limit_gb = Some(8);
        assert_eq!(default_prompt_tokens(&cfg, 36 * GIB), 8_192);
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).memory_limit,
            Some(8 << 30)
        );
    }

    #[test]
    fn the_defaults_are_the_ones_the_plan_uses() {
        for gib in [8, 16, 24, 36, 64] {
            let usable = usable_bytes(gib * GIB, None);
            let p = plan_memory(Build::UNIFORM, usable, None, None);
            assert_eq!(p.chunk, default_chunk(usable), "{gib}");
            assert_eq!(p.ctx_tokens, default_context(usable), "{gib}");
        }
    }

    #[test]
    fn the_overrides_the_server_reads_win_over_the_default_and_the_cards() {
        let mut cfg = app_config();
        // An override of the clear name beats the machine's default ...
        cfg.env_overrides
            .insert("LUMEN_MAX_PROMPT_TOKENS".into(), "32768".into());
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(32_768)
        );
        // ... a smaller Max context lowers it; a larger one does not raise it.
        cfg.env_overrides
            .insert("LUMEN_MAX_CTX".into(), "8000".into());
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(8_000)
        );
        cfg.env_overrides
            .insert("LUMEN_MAX_CTX".into(), "200000".into());
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(32_768)
        );
        // The Max context card alone also only lowers the machine's default.
        cfg.env_overrides.clear();
        cfg.context.max = 4_096;
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(4_096)
        );
        cfg.context.max = 81_920;
        cfg.env_overrides
            .insert("LUMEN_QWEN35_PREFILL_CHUNK".into(), "512".into());
        cfg.env_overrides
            .insert("LUMEN_MEMORY_LIMIT_GB".into(), "9".into());
        let plan = launch_plan(&cfg, 36 * GIB, Build::UNIFORM);
        assert_eq!((plan.chunk, plan.memory_limit), (Some(512), Some(9 << 30)));
        // A garbled value is ignored, as the server's parser would: the 9 GiB limit makes
        // this a tight machine, so the default is 8,192.
        cfg.env_overrides
            .insert("LUMEN_MAX_PROMPT_TOKENS".into(), "lots".into());
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(8_192)
        );
    }

    #[test]
    fn invalid_memory_override_never_reinstates_a_shadowed_allowance() {
        let mut cfg = app_config();
        cfg.server.memory_limit_gb = Some(5);
        cfg.env_overrides
            .insert("LUMEN_MEMORY_LIMIT_GB".into(), "bad".into());
        assert_eq!(memory_limit(&cfg), Some(32 * GIB));
        cfg.server.disable_wired_limit = true;
        assert_eq!(memory_limit(&cfg), None);
    }

    /// The settings card's typed fields plan the launch exactly as the overrides above do, and
    /// an override of the same name still wins (it is applied last, as the escape hatch).
    #[test]
    fn the_typed_settings_plan_the_launch_and_an_override_beats_them() {
        let mut cfg = app_config();
        cfg.flash_next.max_prompt_tokens = Some(32_768);
        cfg.flash_next.prefill_chunk = Some(512);
        let plan = launch_plan(&cfg, 36 * GIB, Build::UNIFORM);
        assert_eq!((plan.ctx_tokens, plan.chunk), (Some(32_768), Some(512)));
        // Unset again: the machine's default.
        cfg.flash_next.max_prompt_tokens = None;
        cfg.flash_next.prefill_chunk = None;
        let plan = launch_plan(&cfg, 36 * GIB, Build::UNIFORM);
        assert_eq!((plan.ctx_tokens, plan.chunk), (Some(16_384), None));
        // The Max context card still only lowers a typed prompt cap.
        cfg.flash_next.max_prompt_tokens = Some(65_536);
        cfg.context.max = 40_000;
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(40_000)
        );
        cfg.context.max = 81_920;
        cfg.env_overrides
            .insert("LUMEN_MAX_PROMPT_TOKENS".into(), "8192".into());
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).ctx_tokens,
            Some(8_192)
        );
    }

    #[test]
    fn the_effective_environment_is_the_typed_settings_with_the_overrides_on_top() {
        let mut cfg = app_config();
        assert!(effective_env(&cfg).is_empty());
        cfg.flash_next.pack = crate::config::FlashNextPack::Off;
        cfg.flash_next.draft_head = crate::config::FlashNextDraftHead::On;
        cfg.env_overrides
            .insert("LUMEN_QWEN4_MTP".into(), "off".into());
        let env = effective_env(&cfg);
        assert_eq!(env.get("LUMEN_MOE_PACK").map(String::as_str), Some("off"));
        assert_eq!(env.get("LUMEN_QWEN4_MTP").map(String::as_str), Some("off"));
    }

    #[test]
    fn without_a_memory_cap_in_the_config_the_servers_default_of_32_gib_applies() {
        let mut cfg = PersistentConfig::default();
        cfg.server.memory_limit_gb = None;
        cfg.server.disable_wired_limit = false;
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).memory_limit,
            Some(32 << 30)
        );
        // "Disable caps" leaves MLX's own limit, which the plan does not lower itself to.
        cfg.server.disable_wired_limit = true;
        assert_eq!(
            launch_plan(&cfg, 36 * GIB, Build::UNIFORM).memory_limit,
            None
        );
    }

    #[test]
    fn the_family_is_recognised_by_the_servers_rule() {
        assert!(is_flash_next_id("pipenetwork/Qwen3.8-Flash-Next-MLX-4bit"));
        assert!(is_flash_next_id("pipenetwork--Qwen3.8-Flash-Next-MLX-4bit"));
        assert!(is_flash_next_id("qwen4_exp-local"));
        assert!(!is_flash_next_id("mlx-community/Qwen3.6-35B-A3B-mxfp4"));
    }

    #[test]
    fn the_pack_is_complete_only_above_sixty_gb() {
        let dir =
            std::env::temp_dir().join(format!("lumen-flash-next-pack-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(pack_state(&dir), PackState::Absent);
        // Sparse files: the size is real, the disk use is not.
        let pack = File::create(dir.join("experts.lpack")).unwrap();
        pack.set_len(PACK_COMPLETE_MIN_BYTES - 1).unwrap();
        assert_eq!(
            pack_state(&dir),
            PackState::Incomplete(PACK_COMPLETE_MIN_BYTES - 1)
        );
        pack.set_len(PACK_BYTES).unwrap();
        assert_eq!(pack_state(&dir), PackState::Complete(PACK_BYTES));
        assert!(!has_mtp_head(&dir));
        File::create(dir.join("mtp.safetensors")).unwrap();
        assert!(has_mtp_head(&dir));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn the_probe_reads_a_trunk_shard_not_the_draft_head() {
        let dir =
            std::env::temp_dir().join(format!("lumen-flash-next-shard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model-00001.safetensors"), vec![0u8; 1000]).unwrap();
        std::fs::write(dir.join("model-00002.safetensors"), vec![0u8; 3000]).unwrap();
        std::fs::write(dir.join("mtp.safetensors"), vec![0u8; 9000]).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        assert_eq!(
            probe_shard(&dir).unwrap().file_name().unwrap(),
            "model-00002.safetensors"
        );
        std::fs::remove_dir_all(dir).ok();
    }
}

//! One model-specific budget for the preview, saved configuration and server launch.
use crate::config::{ManualContext, PersistentConfig, QuantKvMode};
use crate::flash_next::DeviceMemory;
use crate::{catalog::ModelFamily, flash_next, models, sysinfo};
use lumen_core::context::ContextWindow;
use serde::Serialize;
use serde_json::Value;
use std::fs;

const GIB: u64 = 1 << 30;
const CACHE_GB: usize = 2;
mod qwen4;

#[derive(Debug, Default, Serialize)]
pub struct MemoryPlan {
    #[serde(skip)]
    pub(crate) expert_pool_bytes: Option<u64>,
    pub supports_batch: bool,
    pub output_uses_remaining_context: bool,
    /// A dedicated planner already owns the budget and context at launch.
    pub dedicated: bool,
    pub exceeds_budget: bool,
    /// Whether the server holds every routed expert in memory (`true`) or serves them from a pool
    /// (`false`); `None` for a model with no expert pool. The Resident choice lands on `false`
    /// when the machine's GPU cannot hold them, or when the draft head is on.
    pub resident_experts: Option<bool>,
    /// The draft head's weights, counted in the plan because it is on; `None` when it is off or
    /// not installed. Only a Qwen4 text model has one.
    pub draft_head_bytes: Option<u64>,
    pub budget_gb: usize,
    pub effective_budget_bytes: u64,
    pub cache_bytes: u64,
    pub weights_bytes: u64,
    pub overhead_bytes: u64,
    pub kv_bytes: u64,
    pub bytes_per_token: u64,
    pub sessions: u64,
    pub context_tokens: usize,
    pub prompt_tokens: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Qwen35,
    Gemma4,
    Inkling2,
    Qwen4,
    FlashNext,
}

impl Family {
    fn resident(model_type: &str) -> Option<Self> {
        match model_type {
            t if t.starts_with("qwen3_5") => Some(Self::Qwen35),
            t if t.starts_with("gemma4") => Some(Self::Gemma4),
            t if t.starts_with("inkling2") => Some(Self::Inkling2),
            _ => None,
        }
    }

    fn supports_batch(self) -> bool {
        self != Self::Inkling2
    }

    fn snapshots(self) -> bool {
        matches!(self, Self::Qwen35 | Self::Gemma4)
    }
}

/// Manual settings and overrides bypass the budget preview, but not the
/// backend's scheduling constraints. Prefer catalog data when available.
pub(crate) fn supports_batch(dir: &std::path::Path, catalog: Option<ModelFamily>) -> Option<bool> {
    let family = match catalog {
        Some(ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe) => Family::Qwen35,
        Some(ModelFamily::Gemma4) => Family::Gemma4,
        Some(ModelFamily::Inkling2) => Family::Inkling2,
        Some(ModelFamily::Qwen4Exp) => Family::FlashNext,
        Some(ModelFamily::Qwen4Moe) => Family::Qwen4,
        Some(ModelFamily::Qwen25) => return None,
        None => {
            let config: Value =
                serde_json::from_slice(&fs::read(dir.join("config.json")).ok()?).ok()?;
            let text = config.get("text_config").unwrap_or(&config);
            Family::resident(text["model_type"].as_str()?)?
        }
    };
    Some(family.supports_batch())
}

enum ModelProfile {
    Resident(Geometry),
    Streamed(flash_next::Build),
}

impl ModelProfile {
    fn preview(
        self,
        cfg: &PersistentConfig,
        budget_gb: usize,
        ram: impl Into<DeviceMemory>,
    ) -> MemoryPlan {
        match self {
            Self::Resident(g) => plan(cfg, g, budget_gb, ram),
            Self::Streamed(build) => streamed_plan(cfg, build, ram),
        }
    }
}

impl MemoryPlan {
    fn with_window(mut self, cfg: &PersistentConfig, family: Family, tokens: u64) -> Self {
        let output = cfg.context.default_max_tokens as usize;
        let context = if tokens >= 512 || family == Family::FlashNext {
            tokens as usize
        } else {
            0
        };
        self.context_tokens = context;
        self.prompt_tokens = ContextWindow::new(context).prompt_capacity(output);
        self.output_uses_remaining_context = context > 0 && (output == 0 || output >= context);
        self.supports_batch = family.supports_batch();
        self.dedicated = family == Family::FlashNext;
        self
    }
}

struct Geometry {
    weights: u64,
    limit: u64,
    kv: u64,
    sliding: u64,
    window: u64,
    heads: u64,
    chunk: u64,
    family: Family,
}

fn positive(v: &Value) -> Option<u64> {
    v.as_u64().filter(|&n| n > 0 && n <= u32::MAX as u64)
}

fn default_on(cfg: &PersistentConfig, key: &str) -> bool {
    cfg.env_overrides.get(key).is_none_or(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

fn geometry(cfg: &PersistentConfig, id: &str, text: &Value, disk: u64) -> Option<Geometry> {
    let layers = positive(&text["num_hidden_layers"])?;
    let heads = positive(&text["num_attention_heads"])?;
    let dim = positive(&text["head_dim"])?;
    let kv_heads = positive(&text["num_key_value_heads"])?;
    let family = Family::resident(text["model_type"].as_str()?)?;
    let inkling = family == Family::Inkling2;
    let gemma = family == Family::Gemma4;
    let mut global_dim = dim;
    let mut global_heads = kv_heads;
    let mut local_dim = dim;
    let mut local_heads = kv_heads;
    let mut window = 0;
    let (full, local) = if inkling {
        // Inkling retains a separate KV for each visit to its recurrent core.
        let core = &text["loop_config"];
        let start = positive(&core["core_start"])?;
        let end = positive(&core["core_end"])?;
        let repeat = positive(&core["num_passes"])? - 1;
        if end <= start || end > layers {
            return None;
        }
        let mut local = 0u64;
        for layer in text["local_layer_ids"].as_array()? {
            let visits = if (start..end).contains(&layer.as_u64()?) {
                1 + repeat
            } else {
                1
            };
            local = local.checked_add(visits)?;
        }
        local_dim = positive(&text["swa_head_dim"])?;
        local_heads = positive(&text["swa_num_key_value_heads"])?;
        window = positive(&text["sliding_window_size"])?;
        ((layers + (end - start) * repeat).checked_sub(local)?, local)
    } else {
        let full = if let Some(types) = text["layer_types"].as_array() {
            if types.len() as u64 != layers {
                return None;
            }
            types.iter().filter(|t| *t == "full_attention").count() as u64
        } else {
            layers / positive(&text["full_attention_interval"])?
        };
        if gemma {
            global_dim = positive(&text["global_head_dim"]).unwrap_or(dim);
            if text["attention_k_eq_v"] == true {
                global_heads = positive(&text["num_global_key_value_heads"]).unwrap_or(kv_heads);
            }
            window = positive(&text["sliding_window"])?;
            window = window.max(cfg.context.sliding as u64);
        }
        (full, if gemma { layers - full } else { 0 })
    };
    let env = &cfg.env_overrides;
    // Auto can take the dense path. Only credit explicitly enabled affine storage.
    let bits = u64::from(cfg.quant.bits);
    let group = if inkling { 32 } else { 64 };
    let quant = cfg.quant.kv_mode == QuantKvMode::On
        && ((gemma && matches!(bits, 3 | 4 | 6 | 8)) || (inkling && matches!(bits, 4 | 8)))
        && global_dim.is_multiple_of(group)
        && !env
            .keys()
            .any(|k| k.contains("QUANT_KV") || k.contains("KV_QUANT") || k.contains("_TQ_"));
    let elems = global_dim.checked_mul(global_heads)?;
    let row = if quant {
        elems.checked_mul(bits)?.div_ceil(8) + 4 * (elems / group)
    } else if family == Family::Qwen35 && !default_on(cfg, "LUMEN_MLX_KV_BF16") {
        elems.checked_mul(4)?
    } else {
        elems.checked_mul(2)?
    };
    let kv = full.checked_mul(2)?.checked_mul(row)?;
    if kv == 0 || disk == 0 {
        return None;
    }
    let sliding = local
        .checked_mul(local_heads)?
        .checked_mul(local_dim)?
        .checked_mul(4)?;
    let chunk_key = if gemma {
        "LUMEN_GEMMA4_PREFILL_CHUNK"
    } else {
        "LUMEN_QWEN35_PREFILL_CHUNK"
    };
    let chunk = if inkling {
        512
    } else {
        env.get(chunk_key)
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(2048)
    };
    // Calibrated resident floors from the memory calculator. An unmeasured
    // variant uses its actual checkpoint size, never a different build's size.
    let name = id.to_ascii_lowercase();
    let floor = if name.contains("qwen3.6-35b") {
        21_900_000_000
    } else if name.contains("qwen3.6-27b") {
        18_400_000_000
    } else if name.contains("gemma-4-26b") {
        15_800_000_000
    } else {
        0
    };
    Some(Geometry {
        weights: disk.max(floor),
        limit: positive(
            &text[if inkling {
                "model_max_length"
            } else {
                "max_position_embeddings"
            }],
        )?,
        kv,
        sliding,
        window,
        heads,
        chunk,
        family,
    })
}

fn sessions(cfg: &PersistentConfig, family: Family) -> u64 {
    let env = &cfg.env_overrides;
    let enabled = |s: &String| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    };
    let batch = env.get("LUMEN_MLX_BATCH_DECODE").map_or_else(
        || cfg.advanced.batched_engine || env.get("LUMEN_MLX_SERVER_MODE").is_some_and(enabled),
        enabled,
    );
    if !family.supports_batch() || !batch {
        return 1;
    }
    env.get("LUMEN_MLX_BATCH_MAX")
        .map(|s| s.parse().ok())
        .unwrap_or_else(|| {
            cfg.advanced
                .mlx_batch_max
                .or_else(|| env.get("PAGED_MAX_BATCH")?.parse().ok())
        })
        .unwrap_or(8)
        .max(1)
        .into()
}

fn plan(
    cfg: &PersistentConfig,
    g: Geometry,
    budget_gb: usize,
    ram: impl Into<DeviceMemory>,
) -> MemoryPlan {
    let effective = ram
        .into()
        .cap(cfg)
        .min((budget_gb as u64).saturating_mul(GIB));
    let cache = CACHE_GB as u64 * GIB;
    let free = effective.saturating_sub(g.weights).saturating_sub(cache);
    let sessions = sessions(cfg, g.family);
    let snapshot = g.family.snapshots() && default_on(cfg, "LUMEN_MLX_PREFIX_CACHE");
    let copies = sessions * if snapshot { 2 } else { 1 };
    // One prefill at a time, but each concurrent decode owns its own KV.
    // Reserve the score matrix and bounded windows before sizing full attention.
    let overhead = |tokens: u64| {
        let scores = g
            .heads
            .saturating_mul(g.chunk.min(tokens))
            .saturating_mul(tokens);
        if g.family == Family::Inkling2 {
            scores.min(1 << 29) * 2 + 1_350_000_000
        } else {
            scores.saturating_mul(4)
        }
    };
    let needed = |n: u64| {
        let sliding = g.sliding.saturating_mul(n.min(g.window));
        g.kv.saturating_mul(n)
            .saturating_add(sliding)
            .saturating_mul(copies)
            .saturating_add(overhead(n))
    };
    let (mut low, mut high) = (0, g.limit);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if needed(mid) <= free {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    MemoryPlan {
        budget_gb,
        effective_budget_bytes: effective,
        cache_bytes: cache,
        weights_bytes: g.weights,
        overhead_bytes: overhead(low),
        kv_bytes: free.saturating_sub(overhead(low)),
        bytes_per_token: g.kv,
        sessions,
        ..Default::default()
    }
    .with_window(cfg, g.family, low)
}

fn streamed_plan(
    cfg: &PersistentConfig,
    build: flash_next::Build,
    ram: impl Into<DeviceMemory>,
) -> MemoryPlan {
    let launch = flash_next::launch_plan(cfg, ram, build);
    let budget_gb = cfg.server.memory_limit_gb.unwrap_or(32);
    let effective = launch.usable_bytes();
    let p = flash_next::plan_memory(build, effective, launch.chunk, launch.ctx_tokens);
    let overhead = p
        .reserve
        .saturating_sub(p.ctx_tokens * flash_next::KV_BYTES_PER_TOKEN);
    let bytes = flash_next::KV_BYTES_PER_TOKEN
        * if default_on(cfg, "LUMEN_QWEN4_KV_BF16") {
            1
        } else {
            2
        };
    // The runner lowers an explicit pool to what fits, tolerating half a
    // decimal GB of rounding. The streamed weights themselves stay on disk.
    let fit = effective
        .saturating_sub(build.trunk_bytes)
        .saturating_sub(overhead)
        .saturating_sub(p.ctx_tokens * bytes);
    let pool = cfg
        .flash_next
        .expert_cache_gb
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|gb| ((gb * 100.0).round() * 10_000_000.0) as u64)
        .filter(|&n| n <= fit.saturating_add(500_000_000))
        .unwrap_or(fit)
        .max(build.pool_floor());
    let available = effective
        .saturating_sub(build.trunk_bytes)
        .saturating_sub(pool)
        .saturating_sub(overhead);
    let sessions = sessions(cfg, Family::FlashNext);
    MemoryPlan {
        exceeds_budget: p.ctx_tokens > available / bytes / sessions,
        budget_gb,
        effective_budget_bytes: effective,
        cache_bytes: pool,
        weights_bytes: build.trunk_bytes,
        overhead_bytes: overhead,
        kv_bytes: available,
        bytes_per_token: bytes,
        sessions,
        ..Default::default()
    }
    .with_window(cfg, Family::FlashNext, p.ctx_tokens)
}

/// None means an unsupported model or explicit controls own these settings.
pub fn preview(cfg: &PersistentConfig, budget: Option<usize>) -> Option<MemoryPlan> {
    // Installed RAM is invariant across slider input events.
    static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    preview_with_ram(
        cfg,
        budget,
        DeviceMemory::current((*RAM.get_or_init(sysinfo::total_ram_bytes))?),
    )
}

pub(crate) fn preview_with_ram(
    cfg: &PersistentConfig,
    budget: Option<usize>,
    device: impl Into<DeviceMemory>,
) -> Option<MemoryPlan> {
    let ram = device.into();
    let id = cfg.active_model.as_deref()?;
    if cfg.active_image_model.is_some()
        || cfg.server.disable_wired_limit
        || cfg.server.local_model_dir.is_some()
        || [
            "LUMEN_DISABLE_WIRED_LIMIT",
            "LUMEN_MEMORY_LIMIT_GB",
            "LUMEN_CACHE_LIMIT_GB",
            "LUMEN_MAX_CTX",
            "LUMEN_MAX_PROMPT_TOKENS",
            "LUMEN_PREFILL_CHUNK",
            "LUMEN_SLIDING_WINDOW",
            "LUMEN_DEFAULT_MAX_TOKENS",
            "LUMEN_MAX_TOKENS_CAP",
            "LUMEN_GEMMA4_DIR",
        ]
        .iter()
        .any(|k| cfg.env_overrides.contains_key(*k))
    {
        return None;
    }
    let dir = models::selected_weights_dir(&cfg.models_dir, id)?;
    let budget = budget
        .or(cfg.server.memory_limit_gb)
        .unwrap_or_else(|| sysinfo::ram_defaults((ram.ram / GIB) as usize).memory_limit_gb);
    // Flash-Next's plan never read config.json, so a missing or malformed one costs it nothing.
    let config: Option<Value> = fs::read(dir.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    if let Some(config) = &config
        && models::qwen4_config_layout(config) == Some(models::Qwen4Layout::Converted)
    {
        return qwen4::plan(cfg, &dir, &config["text_config"], budget, ram);
    }
    if flash_next::is_flash_next_id(id) {
        if cfg.env_overrides.contains_key("LUMEN_MOE_EXPERT_CACHE_GB")
            || cfg.env_overrides.contains_key("LUMEN_QWEN35_PREFILL_CHUNK")
            || cfg
                .flash_next
                .prefill_chunk
                .is_some_and(|n| u64::from(n) > flash_next::MAX_CONTEXT)
            || cfg
                .flash_next
                .max_prompt_tokens
                .is_some_and(|n| u64::from(n) > flash_next::MAX_CONTEXT)
        {
            return None;
        }
        let build = flash_next::Build::of_installed(cfg, &dir);
        return Some(ModelProfile::Streamed(build).preview(cfg, budget, ram));
    }
    // Follow individual HF shard links, never walk other snapshots or count blobs twice.
    let mut disk = 0u64;
    for entry in fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            disk = disk.checked_add(path.metadata().ok()?.len())?;
        }
    }
    let config = config?;
    let g = geometry(cfg, id, config.get("text_config").unwrap_or(&config), disk)?;
    Some(ModelProfile::Resident(g).preview(cfg, budget, ram))
}

pub fn sync(cfg: &mut PersistentConfig) -> Option<MemoryPlan> {
    let plan = if cfg.context.auto_memory {
        preview(cfg, None)
    } else {
        None
    };
    apply(cfg, plan)
}

fn apply(cfg: &mut PersistentConfig, plan: Option<MemoryPlan>) -> Option<MemoryPlan> {
    let Some(p) = plan.filter(|p| !p.dedicated) else {
        if let Some(manual) = cfg.manual_context.take() {
            cfg.context.max = manual.max;
            cfg.context.prefill = manual.prefill;
            cfg.server.wired_limit_gb = manual.wired_limit_gb;
            cfg.server.cache_limit_gb = manual.cache_limit_gb;
        }
        return None;
    };
    cfg.manual_context.get_or_insert(ManualContext {
        max: cfg.context.max,
        prefill: cfg.context.prefill,
        wired_limit_gb: cfg.server.wired_limit_gb,
        cache_limit_gb: cfg.server.cache_limit_gb,
    });
    cfg.server.memory_limit_gb = Some(p.budget_gb);
    cfg.server.wired_limit_gb = None;
    cfg.server.cache_limit_gb = Some(CACHE_GB);
    if p.context_tokens > 0 {
        cfg.context.max = p.context_tokens;
        cfg.context.prefill = p.prompt_tokens;
    }
    Some(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::{Path, PathBuf};

    fn gemma(cfg: &PersistentConfig) -> Geometry {
        let text = json!({
            "model_type":"gemma4_text", "num_hidden_layers":2, "num_attention_heads":16,
            "num_key_value_heads":8, "num_global_key_value_heads":2,
            "head_dim":256, "global_head_dim":512, "attention_k_eq_v":true,
            "layer_types":["full_attention","sliding_attention"],
            "sliding_window":1024, "max_position_embeddings":262144
        });
        geometry(cfg, "test", &text, 10 * GIB).unwrap()
    }

    /// A converted Qwen4 folder of four layers whose experts are one 4 GiB sparse tensor.
    fn qwen4_fixture(name: &str) -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!("lumen-4-{name}-{}", std::process::id()));
        let dir = root.join("local-q4");
        fs::create_dir_all(&dir).unwrap();
        let config = json!({
            "model_type":"qwen4_moe", "language_model_only":true, "lumen_layout":"qwen4_moe_affine_v1",
            "quantization":{"mode":"affine","bits":4,"group_size":64},
            "text_config":{"model_type":"qwen4_moe_text","output_gate_type":"sigmoid","eos_token_id":7,
                "num_hidden_layers":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
                "num_key_value_heads":2,"head_dim":256,"indexer_head_dim":128,"num_attention_heads":16,
                "linear_num_value_heads":32,"linear_num_key_heads":16,"linear_key_head_dim":128,
                "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"max_position_embeddings":1048576}
        });
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        sparse_safetensors(
            &dir.join("model.safetensors"),
            &json!({
                "language_model.model.embed_tokens.weight":{"dtype":"U32","data_offsets":[0,64]},
                "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight":{"dtype":"U32","data_offsets":[64,128]},
                "language_model.lm_head.scales":{"dtype":"BF16","data_offsets":[128,160]},
                "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight":{"dtype":"U32","data_offsets":[160,160+4*GIB]}
            }),
            160 + 4 * GIB,
        );
        (root, dir)
    }

    /// A safetensors file of `header`'s tensors whose body is `body` sparse bytes, so a bank
    /// larger than the spare budget costs no disk.
    fn sparse_safetensors(path: &Path, header: &Value, body: u64) {
        let header = header.to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        fs::write(path, &bytes).unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(bytes.len() as u64 + body)
            .unwrap();
    }

    #[test]
    fn qwen4_budget_counts_only_resident_weights_and_drives_launch() {
        use crate::server::{ServeKind, launch_env_on};
        let (root, dir) = qwen4_fixture("plan");
        let mut cfg = PersistentConfig {
            models_dir: root.clone(),
            active_model: Some("local-q4".into()),
            ..Default::default()
        };
        cfg.context.default_max_tokens = 0;
        cfg.advanced.batched_engine = false;
        // The pool-first rule below is the Pool choice's; Resident is checked after it.
        cfg.context.expert_memory = crate::config::ExpertMemory::Pool;
        let calculate = |c: &PersistentConfig, b| preview_with_ram(c, Some(b), 36 * GIB).unwrap();
        let p = calculate(&cfg, 8);
        assert!(p.context_tokens > calculate(&cfg, 7).context_tokens);
        // The pool comes first: every expert fits at 8 GB, and at 7 GB the pool takes all but the
        // default prompt's KV (8,192 tokens on a tight Mac), well above its two-layer floor,
        // where a plan that held the model's whole 1M-token context first would leave it at the
        // floor.
        assert_eq!(p.expert_pool_bytes, Some(4 * GIB));
        let seven = calculate(&cfg, 7);
        assert_eq!(seven.context_tokens, 8_192);
        assert!(seven.expert_pool_bytes.unwrap() > 3 * GIB);
        assert_eq!(p.weights_bytes, 4 * GIB + 64);
        assert_eq!(p.cache_bytes, 2 * GIB);
        assert_eq!(p.bytes_per_token, 2 * (2 * 2 * 256 + 128) * 2);
        assert_eq!(calculate(&cfg, 1).context_tokens, 0);
        assert!(calculate(&cfg, 6).context_tokens < p.context_tokens);
        assert_eq!(p.resident_experts, Some(false));

        // Resident, the default, holds every expert whatever the allowance: at 6 GB the pool
        // choice would have shrunk the pool, and this keeps all 4 GB and the default prompt.
        let mut resident = cfg.clone();
        resident.context.expert_memory = crate::config::ExpertMemory::Resident;
        let held = calculate(&resident, 8);
        assert_eq!(held.expert_pool_bytes, Some(4 * GIB));
        assert_eq!(held.resident_experts, Some(true));
        assert!(!held.exceeds_budget && held.context_tokens > 8_192);
        let short = calculate(&resident, 6);
        assert_eq!(short.expert_pool_bytes, Some(4 * GIB));
        assert_eq!(short.resident_experts, Some(true));
        assert!(
            short.exceeds_budget,
            "it is beyond the allowance, and says so"
        );
        assert_eq!(short.context_tokens, 8_192, "the default prompt, not none");
        assert_eq!(
            calculate(&resident, 1).context_tokens,
            0,
            "an allowance below the trunk and the cache is still refused"
        );
        // A Mac whose GPU cannot hold them serves the pool, and an override of the variable
        // wins over the choice.
        let small = preview_with_ram(&resident, Some(8), 8 * GIB).unwrap();
        assert_eq!(small.resident_experts, Some(false));
        resident
            .env_overrides
            .insert("LUMEN_QWEN4_RESIDENT_EXPERTS".into(), "0".into());
        assert_eq!(calculate(&resident, 8).resident_experts, Some(false));
        let context = p.context_tokens;
        cfg.env_overrides
            .insert("LUMEN_QWEN35_PREFILL_CHUNK".into(), "256".into());
        assert!(calculate(&cfg, 8).context_tokens > context);
        cfg.env_overrides.remove("LUMEN_QWEN35_PREFILL_CHUNK");
        apply(&mut cfg, Some(p));
        let env = launch_env_on(
            &cfg,
            &dir.to_string_lossy(),
            Some(100 * GIB),
            None,
            ServeKind::Chat,
            Some(36 * GIB),
        );
        assert_eq!(env["LUMEN_MAX_PROMPT_TOKENS"], context.to_string());
        assert_eq!(env["LUMEN_MAX_CTX"], context.to_string());
        assert!(env.contains_key("LUMEN_MOE_EXPERT_CACHE_GB"));
        assert_eq!(env["LUMEN_QWEN4_RESIDENT_EXPERTS"], "0", "Pool is sent");
        let mut chosen = cfg.clone();
        chosen.context.expert_memory = crate::config::ExpertMemory::Resident;
        let env = launch_env_on(
            &chosen,
            &dir.to_string_lossy(),
            Some(100 * GIB),
            None,
            ServeKind::Chat,
            Some(36 * GIB),
        );
        assert!(
            !env.contains_key("LUMEN_QWEN4_RESIDENT_EXPERTS"),
            "Resident is the server's own default, so nothing is sent"
        );
        assert!(env.contains_key("LUMEN_MOE_EXPERT_CACHE_GB"));
        // The runner reads LUMEN_MEMORY_LIMIT_GB as a hard cap on what it plans within. An
        // allowance that holds every expert goes through; one that cannot is not sent for a plan
        // that holds them beyond it (it would come back as a pool), and a Pool choice, which
        // stays inside the allowance, keeps it.
        assert_eq!(env["LUMEN_MEMORY_LIMIT_GB"], "8");
        let mut short_allowance = chosen.clone();
        apply(&mut short_allowance, Some(calculate(&chosen, 6)));
        let launch = |c: &PersistentConfig| {
            launch_env_on(
                c,
                &dir.to_string_lossy(),
                Some(100 * GIB),
                None,
                ServeKind::Chat,
                Some(36 * GIB),
            )
        };
        assert!(!launch(&short_allowance).contains_key("LUMEN_MEMORY_LIMIT_GB"));
        short_allowance.context.expert_memory = crate::config::ExpertMemory::Pool;
        assert_eq!(launch(&short_allowance)["LUMEN_MEMORY_LIMIT_GB"], "6");
        cfg.advanced.batched_engine = true;
        cfg.advanced.mlx_batch_max = Some(4);
        assert!(calculate(&cfg, 8).context_tokens < context);
        cfg.env_overrides
            .insert("LUMEN_MOE_EXPERT_CACHE_GB".into(), "5".into());
        assert!(preview_with_ram(&cfg, Some(8), 36 * GIB).is_none());
        fs::remove_dir_all(root).unwrap();
    }

    /// The draft head's file sits in the model folder whether or not it is used. The plan counts
    /// it only while it is on, and a load with a head is served from the pool, never resident.
    #[test]
    fn qwen4_plan_counts_the_draft_head_only_while_it_is_on() {
        use crate::config::{ExpertMemory, FlashNextDraftHead};
        let (root, dir) = qwen4_fixture("head");
        let mut cfg = PersistentConfig {
            models_dir: root.clone(),
            active_model: Some("local-q4".into()),
            ..Default::default()
        };
        cfg.context.default_max_tokens = 0;
        cfg.advanced.batched_engine = false;
        let calculate = |c: &PersistentConfig| preview_with_ram(c, Some(12), 36 * GIB).unwrap();
        let without = calculate(&cfg);
        assert_eq!(without.resident_experts, Some(true));
        assert_eq!(without.draft_head_bytes, None);

        // A 1 GiB bank of experts and a pair of BF16 scales, which the server widens.
        sparse_safetensors(
            &dir.join("mtp.safetensors"),
            &json!({
                "mtp.fc_hidden.scales":{"dtype":"BF16","data_offsets":[0,64]},
                "mtp.layers.0.mlp.switch_mlp.gate_proj.weight":{"dtype":"U32","data_offsets":[64,64+GIB]}
            }),
            64 + GIB,
        );
        let head = GIB + 128;
        let off = calculate(&cfg);
        assert_eq!(off.draft_head_bytes, None, "the file alone costs nothing");
        assert_eq!(off.weights_bytes, without.weights_bytes);
        assert_eq!(off.expert_pool_bytes, without.expert_pool_bytes);
        assert_eq!(off.resident_experts, Some(true));

        // The Flash-Next card is that model's: a converted Qwen4 launch never sends it, so the
        // server leaves the head off and the plan must not count it.
        for chosen in [FlashNextDraftHead::Auto, FlashNextDraftHead::On] {
            cfg.flash_next.draft_head = chosen;
            let card = calculate(&cfg);
            assert_eq!(card.draft_head_bytes, None);
            assert_eq!(card.weights_bytes, without.weights_bytes);
            assert_eq!(card.resident_experts, Some(true));
        }
        cfg.flash_next.draft_head = FlashNextDraftHead::Off;

        // The env override the launch does send turns it on, and the server reads it as
        // `auto` or `on`.
        for value in ["auto", "on"] {
            cfg.env_overrides
                .insert("LUMEN_QWEN4_MTP".into(), value.into());
            let on = calculate(&cfg);
            assert_eq!(on.draft_head_bytes, Some(head), "{value}");
            assert_eq!(
                on.expert_pool_bytes,
                Some(5 * GIB),
                "the head's experts join the pool"
            );
            assert_eq!(on.weights_bytes, without.weights_bytes + head);
            assert_eq!(
                on.resident_experts,
                Some(false),
                "the server never holds every expert beside a draft head"
            );
            assert!(!on.exceeds_budget);
        }
        cfg.env_overrides
            .insert("LUMEN_QWEN4_MTP".into(), "off".into());
        assert_eq!(calculate(&cfg).draft_head_bytes, None);

        // The Pool choice plans the same bytes; only the claim of holding them changes.
        cfg.env_overrides
            .insert("LUMEN_QWEN4_MTP".into(), "on".into());
        cfg.context.expert_memory = ExpertMemory::Pool;
        let pooled = calculate(&cfg);
        assert_eq!(pooled.draft_head_bytes, Some(head));
        assert_eq!(pooled.expert_pool_bytes, Some(5 * GIB));
        fs::remove_dir_all(root).unwrap();
    }

    /// The image tower's file sits in the model folder whether or not images are served. The plan
    /// counts it once, and only while `LUMEN_VISION` is on the way the server reads it.
    #[test]
    fn qwen4_plan_counts_the_image_tower_only_while_it_is_on() {
        let (root, dir) = qwen4_fixture("vision");
        let mut cfg = PersistentConfig {
            models_dir: root.clone(),
            active_model: Some("local-q4".into()),
            ..Default::default()
        };
        cfg.context.default_max_tokens = 0;
        cfg.advanced.batched_engine = false;
        let calculate = |c: &PersistentConfig| preview_with_ram(c, Some(12), 36 * GIB).unwrap();
        let without = calculate(&cfg);

        // A 1 GiB BF16 tower, named as the converter writes it.
        sparse_safetensors(
            &dir.join("vision.safetensors"),
            &json!({
                "vision_tower.blocks.0.attn.qkv.weight":{"dtype":"BF16","data_offsets":[0,GIB]}
            }),
            GIB,
        );
        let off = calculate(&cfg);
        assert_eq!(
            off.weights_bytes, without.weights_bytes,
            "the file alone costs nothing"
        );
        assert_eq!(off.expert_pool_bytes, without.expert_pool_bytes);
        assert_eq!(off.resident_experts, Some(true));

        // Only the spellings the server accepts count, and the tower is not widened like the
        // trunk's BF16 scales.
        for value in ["0", "off", " 1", "True", ""] {
            cfg.env_overrides
                .insert("LUMEN_VISION".into(), value.into());
            assert_eq!(
                calculate(&cfg).weights_bytes,
                without.weights_bytes,
                "{value:?}"
            );
        }
        for value in ["1", "true", "TRUE", "yes"] {
            cfg.env_overrides
                .insert("LUMEN_VISION".into(), value.into());
            let on = calculate(&cfg);
            assert_eq!(on.weights_bytes, without.weights_bytes + GIB, "{value}");
            assert_eq!(on.expert_pool_bytes, without.expert_pool_bytes, "{value}");
            assert_eq!(on.resident_experts, Some(true), "{value}");
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn auto_memory_defaults_on_for_existing_profiles_and_preserves_opt_out() {
        let old = "max = 32000\nsliding = 1024\nprefill = 4096\n";
        let mut c: crate::config::ContextConfig = toml::from_str(old).unwrap();
        assert!(c.auto_memory);
        c.auto_memory = false;
        let manual: crate::config::ContextConfig =
            toml::from_str(&toml::to_string(&c).unwrap()).unwrap();
        assert!(!manual.auto_memory);
        assert_eq!(manual.max, 32000);
    }

    #[test]
    fn expert_memory_defaults_to_resident_for_existing_profiles_and_keeps_a_pool_choice() {
        use crate::config::{ContextConfig, ExpertMemory};
        let old = "max = 32000\nsliding = 1024\nprefill = 4096\n";
        let mut c: ContextConfig = toml::from_str(old).unwrap();
        assert_eq!(c.expert_memory, ExpertMemory::Resident);
        c.expert_memory = ExpertMemory::Pool;
        let saved = toml::to_string(&c).unwrap();
        assert!(saved.contains("expert_memory = \"pool\""), "{saved}");
        let back: ContextConfig = toml::from_str(&saved).unwrap();
        assert_eq!(back.expert_memory, ExpertMemory::Pool);
    }

    #[test]
    fn memory_and_parallelism_drive_the_same_fitting_context() {
        let mut cfg = PersistentConfig::default();
        let calc = |cfg: &PersistentConfig, budget| plan(cfg, gemma(cfg), budget, 64 * GIB);
        let p = calc(&cfg, 16);
        assert_eq!(p.cache_bytes, 2 * GIB);
        assert_eq!(p.bytes_per_token, 2 * 512 * 2 * 2);
        assert_eq!(
            p.kv_bytes + p.overhead_bytes + p.weights_bytes + p.cache_bytes,
            16 * GIB
        );
        assert_eq!(
            p.prompt_tokens + cfg.context.default_max_tokens as usize,
            p.context_tokens
        );
        assert!(p.context_tokens > calc(&cfg, 15).context_tokens);
        assert_eq!(calc(&cfg, 12).context_tokens, 0);
        assert_eq!(
            plan(&cfg, gemma(&cfg), 64, 128 * GIB).context_tokens,
            262144
        );
        cfg.advanced.batched_engine = true;
        cfg.advanced.mlx_batch_max = Some(4);
        let multi = calc(&cfg, 16);
        assert_eq!(multi.sessions, 4);
        assert!(multi.context_tokens < p.context_tokens);
        cfg.quant.kv_mode = QuantKvMode::On;
        cfg.quant.bits = 4;
        assert!(calc(&cfg, 16).context_tokens > multi.context_tokens);
        cfg.context.default_max_tokens = u32::MAX;
        let whole = calc(&cfg, 16);
        assert!(whole.output_uses_remaining_context);
        assert_eq!(whole.prompt_tokens + 1, whole.context_tokens);
    }

    #[test]
    fn insufficient_first_plan_restores_manual_caps_and_preserves_the_allowance() {
        let mut cfg = PersistentConfig::default();
        cfg.server.cache_limit_gb = Some(5);
        cfg.server.wired_limit_gb = Some(14);
        let original = (cfg.context.max, cfg.context.prefill);
        let p = plan(&cfg, gemma(&cfg), 10, 36 * GIB);
        assert_eq!(apply(&mut cfg, Some(p)).unwrap().context_tokens, 0);
        assert_eq!(cfg.server.cache_limit_gb, Some(2));
        cfg.context.auto_memory = false;
        assert!(sync(&mut cfg).is_none());
        assert_eq!((cfg.context.max, cfg.context.prefill), original);
        assert_eq!(cfg.server.cache_limit_gb, Some(5));
        assert_eq!(cfg.server.wired_limit_gb, Some(14));
        assert_eq!(cfg.server.memory_limit_gb, Some(10));
    }

    #[test]
    fn saved_qwen_budget_survives_reload_and_batch_changes() {
        let root = std::env::temp_dir().join(format!("lumen-memory-plan-{}", std::process::id()));
        let dir = root.join("qwen-test");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            include_bytes!("../../lumen-mlx/tests/fixtures/qwen3_5_moe_config.json"),
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), b"fixture").unwrap();
        let mut cfg = PersistentConfig {
            active_model: Some("qwen-test".into()),
            models_dir: root.clone(),
            ..Default::default()
        };
        let manual = cfg.context.max;
        cfg.server.wired_limit_gb = Some(11);
        cfg.server.cache_limit_gb = Some(3);
        cfg.server.memory_limit_gb = Some(12);
        cfg.server.disable_wired_limit = true;
        assert!(preview_with_ram(&cfg, None, 36 * GIB).is_none());
        cfg.server.disable_wired_limit = false;
        let p = preview_with_ram(&cfg, None, 36 * GIB);
        let first = apply(&mut cfg, p).unwrap();
        assert_eq!(first.context_tokens, cfg.context.max);
        cfg.env_overrides
            .insert("LUMEN_MAX_CTX".into(), "8192".into());
        assert!(preview_with_ram(&cfg, None, 36 * GIB).is_none());
        cfg.env_overrides.clear();
        cfg.env_overrides
            .insert("LUMEN_MLX_KV_BF16".into(), "0".into());
        let full = preview_with_ram(&cfg, None, 36 * GIB).unwrap();
        assert_eq!(full.bytes_per_token, 2 * first.bytes_per_token);
        assert!(full.context_tokens < first.context_tokens);
        cfg.env_overrides.clear();
        let file = root.join("settings.toml");
        fs::write(&file, toml::to_string(&cfg).unwrap()).unwrap();
        let mut cfg: PersistentConfig = toml::from_str(&fs::read_to_string(file).unwrap()).unwrap();
        cfg.advanced.batched_engine = true;
        cfg.advanced.mlx_batch_max = Some(4);
        let p = preview_with_ram(&cfg, None, 36 * GIB);
        let second = apply(&mut cfg, p).unwrap();
        assert!(second.context_tokens < first.context_tokens);
        assert_eq!(cfg.context.max, second.context_tokens);
        assert_eq!(cfg.server.memory_limit_gb, Some(12));
        assert_eq!(cfg.server.cache_limit_gb, Some(2));
        cfg.active_model = Some("flash-next".into());
        let p = preview_with_ram(&cfg, None, 36 * GIB);
        assert!(apply(&mut cfg, p).is_none());
        assert_eq!(cfg.context.max, manual);
        assert_eq!(cfg.server.cache_limit_gb, Some(3));
        assert_eq!(cfg.server.wired_limit_gb, Some(11));
        assert_eq!(cfg.server.memory_limit_gb, Some(12));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn every_profile_shares_the_output_ceiling_and_capability_contract() {
        let mut cfg = PersistentConfig::default();
        let qwen: Value = serde_json::from_str(include_str!(
            "../../lumen-mlx/tests/fixtures/qwen3_5_moe_config.json"
        ))
        .unwrap();
        let inkling: Value = serde_json::from_str(include_str!(
            "../../lumen-mlx/tests/fixtures/inkling2_loop/config.json"
        ))
        .unwrap();
        let dense = json!({
            "model_type": "qwen3_5_text", "num_hidden_layers": 64,
            "num_attention_heads": 24, "num_key_value_heads": 4,
            "head_dim": 256, "full_attention_interval": 4, "max_position_embeddings": 262144
        });
        for output in [0, 2048, u32::MAX] {
            cfg.context.default_max_tokens = output;
            let profiles = [
                (ModelProfile::Resident(gemma(&cfg)), ModelFamily::Gemma4),
                (
                    ModelProfile::Resident(
                        geometry(&cfg, "qwen3.6-35b", &qwen["text_config"], GIB).unwrap(),
                    ),
                    ModelFamily::Qwen35Moe,
                ),
                (
                    ModelProfile::Resident(geometry(&cfg, "qwen3.8-27b", &dense, GIB).unwrap()),
                    ModelFamily::Qwen35Dense,
                ),
                (
                    ModelProfile::Resident(
                        geometry(&cfg, "inkling2", &inkling["text_config"], GIB).unwrap(),
                    ),
                    ModelFamily::Inkling2,
                ),
                (
                    ModelProfile::Streamed(flash_next::Build::MIXED),
                    ModelFamily::Qwen4Exp,
                ),
            ];
            for (profile, family) in profiles {
                let p = profile.preview(&cfg, 36, 64 * GIB);
                assert!(p.context_tokens > 2048);
                assert_eq!(p.output_uses_remaining_context, output != 2048);
                assert_eq!(
                    p.context_tokens - p.prompt_tokens,
                    if output == 2048 { 2048 } else { 1 }
                );
                assert_eq!(
                    Some(p.supports_batch),
                    supports_batch(std::path::Path::new(""), Some(family))
                );
            }
        }
    }

    #[test]
    fn streamed_preview_preserves_launch_controls_and_exposes_shortfall() {
        let mut cfg = PersistentConfig::default();
        cfg.flash_next.expert_cache_gb = Some(6.0);
        cfg.flash_next.max_prompt_tokens = Some(32_768);
        cfg.server.memory_limit_gb = None;
        cfg.context.max = 16_384;
        let before = toml::to_string(&cfg).unwrap();
        let build = flash_next::Build::MIXED;
        let p = ModelProfile::Streamed(build).preview(&cfg, 54, 64 * GIB);
        assert_eq!(p.budget_gb, 32);
        assert_eq!(p.effective_budget_bytes, 32 * GIB);
        assert!(p.dedicated && !p.exceeds_budget);
        assert_eq!(p.weights_bytes, build.trunk_bytes);
        assert_eq!(p.cache_bytes, 6_000_000_000);
        assert_eq!(p.context_tokens, cfg.context.max);
        assert!(apply(&mut cfg, Some(p)).is_none());
        assert_eq!(toml::to_string(&cfg).unwrap(), before);
        cfg.server.memory_limit_gb = Some(2);
        let tight = streamed_plan(&cfg, build, 36 * GIB);
        assert!(tight.exceeds_budget);
        assert_eq!(tight.context_tokens, cfg.context.max);
    }

    #[test]
    fn inkling_whole_window_output_is_a_ceiling_not_a_reservation() {
        let mut cfg = PersistentConfig::default();
        cfg.context.max = 781_000;
        cfg.context.prefill = 781_000;
        cfg.context.default_max_tokens = 781_000;
        cfg.server.memory_limit_gb = Some(113);
        let root: Value = serde_json::from_str(include_str!(
            "../../lumen-mlx/tests/fixtures/inkling2_loop/config.json"
        ))
        .unwrap();
        let make = || geometry(&cfg, "inkling2", &root["text_config"], 16 * GIB).unwrap();
        assert_eq!(plan(&cfg, make(), 18, 36 * GIB).context_tokens, 0);
        let mut tiny = make();
        tiny.limit = 511;
        assert_eq!(plan(&cfg, tiny, 113, 36 * GIB).context_tokens, 0);
        let p = plan(&cfg, make(), 113, 36 * GIB);
        assert!((512..781_000).contains(&p.context_tokens));
        assert_eq!(p.prompt_tokens + 1, p.context_tokens);
        apply(&mut cfg, Some(p));
        assert_eq!(cfg.context.default_max_tokens, 781_000);
        apply(&mut cfg, None);
        assert_eq!(cfg.context.max, 781_000);
        assert_eq!(cfg.context.prefill, 781_000);
    }

    #[test]
    fn inkling_counts_revisited_layers_and_cannot_batch() {
        let mut cfg = PersistentConfig::default();
        cfg.advanced.batched_engine = true;
        let root: Value = serde_json::from_str(include_str!(
            "../../lumen-mlx/tests/fixtures/inkling2_loop/config.json"
        ))
        .unwrap();
        let g = geometry(&cfg, "inkling2", &root["text_config"], GIB).unwrap();
        assert_eq!(g.kv, 8 * 2 * 8 * 128 * 2);
        assert_eq!(g.limit, 1_048_576);
        assert_eq!(plan(&cfg, g, 24, 36 * GIB).sessions, 1);
    }
}

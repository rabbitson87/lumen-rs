//! One model-specific budget for the preview, saved configuration and server launch.
use crate::config::{ManualContext, PersistentConfig, QuantKvMode};
use crate::{flash_next, models, sysinfo};
use serde::Serialize;
use serde_json::Value;
use std::fs;

const GIB: u64 = 1 << 30;
const CACHE_GB: usize = 2;

#[derive(Debug, Serialize)]
pub struct MemoryPlan {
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

struct Geometry {
    weights: u64,
    limit: u64,
    kv: u64,
    sliding: u64,
    window: u64,
    heads: u64,
    chunk: u64,
    inkling: bool,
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
    let family = text["model_type"].as_str()?;
    let inkling = family.starts_with("inkling2");
    let gemma = family.starts_with("gemma4");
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
    } else if gemma || family.starts_with("qwen3_5") {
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
    } else {
        return None;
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
    } else if family.starts_with("qwen3_5") && !default_on(cfg, "LUMEN_MLX_KV_BF16") {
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
        inkling,
    })
}

fn sessions(cfg: &PersistentConfig, inkling: bool) -> u64 {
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
    if inkling || !batch {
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

fn plan(cfg: &PersistentConfig, g: Geometry, budget_gb: usize, ram: u64) -> MemoryPlan {
    let effective = flash_next::usable_bytes(ram, Some((budget_gb as u64).saturating_mul(GIB)));
    let cache = CACHE_GB as u64 * GIB;
    let free = effective.saturating_sub(g.weights).saturating_sub(cache);
    let sessions = sessions(cfg, g.inkling);
    let snapshot = !g.inkling && default_on(cfg, "LUMEN_MLX_PREFIX_CACHE");
    let copies = sessions * if snapshot { 2 } else { 1 };
    // One prefill at a time, but each concurrent decode owns its own KV.
    // Reserve the score matrix and bounded windows before sizing full attention.
    let overhead = |tokens: u64| {
        let scores = g
            .heads
            .saturating_mul(g.chunk.min(tokens))
            .saturating_mul(tokens);
        if g.inkling {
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
    let output = u64::from(cfg.context.default_max_tokens).max(1);
    // Inkling's reply_budget clamps the requested output to the space after
    // the prompt. A saved whole-window ceiling leaves one token at maximum
    // input, provided the window meets the UI's minimum usable context.
    let output = if g.inkling && low >= 512 && output >= low {
        1
    } else {
        output
    };
    let context = if low > output { low } else { 0 };
    let prompt = context.saturating_sub(output);
    MemoryPlan {
        budget_gb,
        effective_budget_bytes: effective,
        cache_bytes: cache,
        weights_bytes: g.weights,
        overhead_bytes: overhead(context),
        kv_bytes: free.saturating_sub(overhead(context)),
        bytes_per_token: g.kv,
        sessions,
        context_tokens: context as usize,
        prompt_tokens: prompt as usize,
    }
}

/// None means that a different planner or explicit controls own these settings.
pub fn preview(cfg: &PersistentConfig, budget: Option<usize>) -> Option<MemoryPlan> {
    // Installed RAM is invariant across slider input events.
    static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    preview_with_ram(cfg, budget, (*RAM.get_or_init(sysinfo::total_ram_bytes))?)
}

fn preview_with_ram(cfg: &PersistentConfig, budget: Option<usize>, ram: u64) -> Option<MemoryPlan> {
    let id = cfg.active_model.as_deref()?;
    if cfg.active_image_model.is_some()
        || cfg.server.disable_wired_limit
        || flash_next::is_flash_next_id(id)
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
    let config: Value = serde_json::from_slice(&fs::read(dir.join("config.json")).ok()?).ok()?;
    // Follow individual HF shard links, never walk other snapshots or count blobs twice.
    let mut disk = 0u64;
    for entry in fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            disk = disk.checked_add(path.metadata().ok()?.len())?;
        }
    }
    let g = geometry(cfg, id, config.get("text_config").unwrap_or(&config), disk)?;
    let budget = budget
        .or(cfg.server.memory_limit_gb)
        .unwrap_or_else(|| sysinfo::ram_defaults((ram / GIB) as usize).memory_limit_gb);
    Some(plan(cfg, g, budget, ram))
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
    let Some(p) = plan else {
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
        assert_eq!(calc(&cfg, 16).context_tokens, 0);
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

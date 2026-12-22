//! The converted text model keeps its trunk and an expert pool in memory.
//! The n-gram table and token embeddings are read from disk on demand.
use super::{
    CACHE_GB, DeviceMemory, Family, GIB, MemoryPlan, PersistentConfig, default_on, flash_next,
    models, positive, sessions,
};
use crate::config::ExpertMemory;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// The draft head's file: the server reads it only when speculation is on.
const HEAD_FILE: &str = "mtp.safetensors";
/// The image tower's file: the server reads it only under `LUMEN_VISION=1`.
const VISION_FILE: &str = "vision.safetensors";

#[derive(Clone, Copy, Default)]
struct Weights {
    trunk: u64,
    experts: u64,
    /// What the head adds to each, kept apart because it counts only while it is on.
    head_trunk: u64,
    head_experts: u64,
    /// The image tower, kept apart for the same reason. It is loaded as stored, BF16 and all, so
    /// unlike the trunk's scales it is not widened.
    vision: u64,
}

impl Weights {
    fn head(self) -> u64 {
        self.head_trunk.saturating_add(self.head_experts)
    }

    /// The head's tensors count like the trunk's: its experts live in the pool, which holds them
    /// beside the trunk's or among them, and the rest is resident.
    fn with_head(self) -> Self {
        Self {
            trunk: self.trunk.saturating_add(self.head_trunk),
            experts: self.experts.saturating_add(self.head_experts),
            ..self
        }
    }
}

/// Whether the launch turns the draft head on: `LUMEN_QWEN4_MTP` as the server reads it. Only an
/// override sets it for a converted Qwen4: the Flash-Next card's choice belongs to that model and
/// is never sent here, so the server leaves the head off (its default) whatever the card says.
fn draft_head_on(cfg: &PersistentConfig) -> bool {
    cfg.env_overrides
        .get("LUMEN_QWEN4_MTP")
        .is_some_and(|v| matches!(v.trim(), "auto" | "on" | "1" | "true"))
}

/// Whether the launch turns the image tower on: `LUMEN_VISION` as the server reads it, exactly (no
/// trimming, no other spelling), so the plan never counts a tower the server does not load.
fn vision_on(cfg: &PersistentConfig) -> bool {
    cfg.env_overrides
        .get("LUMEN_VISION")
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
}

// Slider updates change the budget, not the checkpoint. Keep just the most
// recent set of headers' totals and invalidate on replacement of any shard.
type Shards = Vec<(PathBuf, u64, SystemTime)>;
fn weights(dir: &Path) -> Option<Weights> {
    static LAST: Mutex<Option<(Shards, Weights)>> = Mutex::new(None);
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            let meta = path.metadata().ok()?;
            files.push((path, meta.len(), meta.modified().ok()?));
        }
    }
    files.sort_unstable();
    if let Some((prev, totals)) = LAST.lock().ok()?.as_ref()
        && *prev == files
    {
        return Some(*totals);
    }
    let mut total = Weights::default();
    for (path, len, _) in &files {
        let file = path.file_name();
        let is_head = file.is_some_and(|name| name == HEAD_FILE);
        let is_vision = file.is_some_and(|name| name == VISION_FILE);
        let (header, tensors) = models::safetensors_header(path)?;
        let body = len.checked_sub(header + 8)?;
        for (name, t) in tensors.as_object()? {
            if name == "__metadata__"
                || name.contains(".ngram_embedding.")
                || name.starts_with("language_model.model.embed_tokens.")
            {
                continue;
            }
            let offsets = &t["data_offsets"];
            let end = offsets[1].as_u64().filter(|&n| n <= body)?;
            let bytes = end.checked_sub(offsets[0].as_u64()?)?;
            if is_vision {
                total.vision = total.vision.checked_add(bytes)?;
            } else if name.contains(".switch_mlp.") {
                let sum = if is_head {
                    &mut total.head_experts
                } else {
                    &mut total.experts
                };
                *sum = sum.checked_add(bytes)?;
            } else {
                // resident_weight_bytes widens the trunk's BF16 scales and biases.
                let wide = matches!(t["dtype"].as_str()?, "BF16" | "F16");
                let sum = if is_head {
                    &mut total.head_trunk
                } else {
                    &mut total.trunk
                };
                *sum = sum.checked_add(bytes.checked_mul(if wide { 2 } else { 1 })?)?;
            }
        }
    }
    if total.trunk == 0 || total.experts == 0 {
        return None;
    }
    *LAST.lock().ok()? = Some((files, total));
    Some(total)
}

pub(super) fn plan(
    cfg: &PersistentConfig,
    dir: &Path,
    text: &Value,
    budget_gb: usize,
    device: DeviceMemory,
) -> Option<MemoryPlan> {
    if ["LUMEN_MOE_EXPERT_CACHE_GB", "LUMEN_QWEN4_EXPERT_COPY"]
        .iter()
        .any(|k| cfg.env_overrides.contains_key(*k))
        || !default_on(cfg, "LUMEN_QWEN4_WIDEN_SCALES")
        || !default_on(cfg, "LUMEN_QWEN4_EMBED_DISK")
    {
        return None;
    }
    let w = weights(dir)?;
    // A head that is on counts like the trunk; one that is off stays on disk, unread. The server
    // serves a load with a head from the pool, never with every expert held.
    let head = (draft_head_on(cfg) && w.head() > 0).then(|| w.head());
    let w = if head.is_some() { w.with_head() } else { w };
    // The tower counts like the trunk while it is on; with it off the file is never read.
    let w = Weights {
        trunk: w
            .trunk
            .saturating_add(if vision_on(cfg) { w.vision } else { 0 }),
        ..w
    };
    let effective = device.cap(cfg).min((budget_gb as u64).saturating_mul(GIB));
    let sessions = sessions(cfg, Family::Qwen4);
    // Each live sequence can also hold one rollback point.
    let copies = sessions.checked_mul(2)?;
    let dim = |key: &str| positive(&text[key]).filter(|&n| n <= 65536);
    let layers = dim("num_hidden_layers")?;
    let types = text["layer_types"].as_array()?;
    if types.len() as u64 != layers {
        return None;
    }
    let full = types.iter().filter(|s| **s == "full_attention").count() as u64;
    let elem = if default_on(cfg, "LUMEN_QWEN4_KV_BF16") {
        2
    } else {
        4
    };
    // Match Qwen4ExpConfig::kv_bytes_per_token, including its extra layer.
    let kv = (full + 1)
        * (2 * dim("num_key_value_heads")? * dim("head_dim")? + dim("indexer_head_dim")?)
        * elem;
    let keys = dim("linear_num_key_heads")?;
    let values = dim("linear_num_value_heads")?;
    let k = dim("linear_key_head_dim")?;
    let v = dim("linear_value_head_dim")?;
    let state = values * k * v + (dim("linear_conv_kernel_dim")? - 1) * (2 * keys * k + values * v);
    let state_bytes = state
        .checked_mul(4 * (layers - full))?
        .checked_mul(copies)?;
    let chunk = cfg
        .env_overrides
        .get("LUMEN_QWEN35_PREFILL_CHUNK")
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| flash_next::default_chunk(effective));
    let fixed = chunk
        .checked_mul(1_100_000)?
        .checked_add(600_000_000)?
        .checked_add(state_bytes)?;
    let heads = dim("num_attention_heads")?;
    let overhead = |n: u64| {
        let row = heads * n * 4;
        // The blocked attention kernel retains at least 64 score rows.
        let scores = row.saturating_mul(chunk).min((row * 64).max(2_000_000_000));
        fixed.saturating_add(scores)
    };
    let needed = |n: u64| overhead(n).saturating_add(kv.saturating_mul(n).saturating_mul(copies));
    let cache = CACHE_GB as u64 * GIB;
    let free = effective.saturating_sub(cache).saturating_sub(w.trunk);
    // The pool comes before the context. A missing expert is an SSD read on every token it
    // routes to, while KV reserved for a prompt that is never sent costs no speed: measured on
    // the 36 GB M3 Max, decode ran 8.6-9.1 tok/s at a 0.9 GB pool and 14.7-15.8 at 3.5 GB.
    // So the plan keeps KV for the machine's default prompt (the Flash-Next rule), gives the
    // pool everything beyond that up to every expert, and spends only what the pool cannot
    // use on a longer context.
    let limit = positive(&text["max_position_embeddings"])?;
    let floor = w.experts.div_ceil(layers).saturating_mul(2).min(w.experts);
    let reserved = flash_next::default_context(effective).min(limit);
    // Resident comes first when the user chose it (the default) and the machine can hold it: every
    // expert in memory is about twice the speed of any pool, so a short allowance does not
    // turn it into one. The GPU's share, not the allowance, says whether the machine can: the
    // system compresses or swaps other apps to make room, and the plan then keeps the default
    // prompt's context rather than none. With the draft head on the server serves a pool
    // whatever was chosen, so the plan does not promise otherwise.
    let can_hold = device
        .cap(cfg)
        .saturating_sub(cache)
        .saturating_sub(w.trunk)
        >= w.experts.saturating_add(needed(reserved));
    let resident = cfg.context.expert_memory == ExpertMemory::Resident
        && default_on(cfg, "LUMEN_QWEN4_RESIDENT_EXPERTS")
        && head.is_none()
        && can_hold;
    let pool = if resident {
        w.experts
    } else {
        free.saturating_sub(needed(reserved))
            .clamp(floor, w.experts)
    };
    let available = free.saturating_sub(pool);
    let (mut low, mut high) = (0, limit);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if needed(mid) <= available {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    // An allowance that does not cover even the trunk and the cache is still refused.
    let beyond_allowance = resident && free > 0 && low < reserved;
    let low = if beyond_allowance { reserved } else { low };
    Some(
        MemoryPlan {
            budget_gb,
            effective_budget_bytes: effective,
            sessions,
            cache_bytes: cache,
            weights_bytes: w.trunk.checked_add(pool)?,
            expert_pool_bytes: Some(pool),
            resident_experts: Some(resident),
            draft_head_bytes: head,
            exceeds_budget: beyond_allowance,
            overhead_bytes: overhead(low),
            kv_bytes: available.saturating_sub(overhead(low)),
            bytes_per_token: kv,
            ..Default::default()
        }
        .with_window(cfg, Family::Qwen4, low),
    )
}

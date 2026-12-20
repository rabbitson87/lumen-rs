//! Qwen3.8-Flash-Next and converted Qwen4 MoE text checkpoints on MLX.
//!
//! Flash-Next is a 48-layer hybrid: three Gated-DeltaNet layers for every full-attention layer
//! (which adds a block-sparse "QSA" indexer once the context outgrows its
//! budget), a sparse MoE block after each (512 routed experts, top 10, plus a
//! shared expert), a residual stream that is `hc_count` parallel streams mixed
//! by learned gates ("hyper-connections"), and an n-gram embedding injected
//! before one early layer.
//!
//! The routed experts are 70% of the file and the n-gram table is another 30%;
//! neither has to be resident. Experts go through [`crate::offload`], the table
//! through [`ngram_table`].
//!
//! The reference implementation this follows is the MLX port vendored by
//! Slotstream (`Tools/reference/qwen4_exp.py`); `tests/` checks the port against
//! it on a small random-weights replica of the checkpoint.

pub mod config;
pub mod model;
pub mod ngram;
pub mod ngram_table;
pub(crate) mod runner;

pub use config::{LayerKind, Qwen4ExpConfig};

/// Build the low-bit copy `spec` of the routed experts of the Flash-Next checkpoint in `dir`,
/// the one `LUMEN_QWEN4_EXPERT_COPY` serves (`lumen-server --build-expert-copy`), from the
/// checkpoint's own experts at their own width. A copy already there that reads back is kept.
pub fn build_expert_copy(
    dir: &std::path::Path,
    spec: crate::offload::lowbit::LowbitSpec,
) -> anyhow::Result<std::path::PathBuf> {
    let cfg = Qwen4ExpConfig::load(dir)?;
    let src_bits = cfg
        .quant
        .for_base("language_model.model.layers.0.mlp.switch_mlp")
        .bits as u32;
    crate::offload::ensure_lowbit_pack(dir, src_bits, spec)
}

/// Route raw checkpoints here too, so the config parser can explain how to convert them.
pub(crate) fn runner_name(dir: &std::path::Path) -> Option<&'static str> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&text).ok()?;
    match config["model_type"].as_str()? {
        "qwen4_exp" => Some("qwen4_exp (Qwen3.8-Flash-Next)"),
        "qwen4_moe" => Some("qwen4_moe (Qwen4 MoE)"),
        _ => None,
    }
}
pub use model::{
    ExpertTier, LoadOptions, LowExpertOptions, NgramSource, Qwen4ExpCache, Qwen4ExpModel,
};

#[cfg(test)]
mod tests;

//! KV-cache quantization shared by every model that stores its attention KV affine-quantized.
//!
//! What is shared is what does not depend on a model: how the settings resolve from the
//! environment ([`config`]) and what a cache costs in bytes ([`estimate`]). The caches
//! themselves stay in `native_cache`, and a model decides where it uses one.
//!
//! Ungated: nothing here touches MLX, so the settings can be tested and read by the app's
//! tooling without a GPU.

pub mod config;
pub mod estimate;

pub use config::{
    EnvSource, KvFamily, KvQuantConfig, KvQuantMode, ProcessEnv, gate_is_one,
    resolve_auto_threshold, resolve_bits, resolve_group_size, resolve_mode, warn_once,
};
pub use estimate::{KvRepr, fused_decode_fits, row_bytes};

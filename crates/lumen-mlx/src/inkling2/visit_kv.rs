//! What one layer visit keeps of its keys and values: bfloat16 rows, or, on a global layer
//! with KV quantization on, the same rows affine-quantized.
//!
//! Only the global layers' visits can be quantized: the sliding-window visits hold about a
//! thousand rows each, so there is little to save there, and their caches are cut and restored
//! by row ([`NativeKvCache::windowed`]), which a quantized cache does not do. The settings are
//! the shared module's (`kv_quant`, family [`KvFamily::Inkling2`]): off unless
//! `LUMEN_KV_QUANT_MODE` says `on`.

use anyhow::{Result, ensure};
use mlx_rs::Array;

use crate::kv_quant::{KvFamily, KvQuantConfig, KvQuantMode, ProcessEnv, warn_once};
use crate::native_cache::{KvWindow, NativeKvCache, NativeKvCacheQuantized};

/// How a quantized visit stores its rows: `bits` per element, one scale and bias per `group_size`
/// elements along the head dimension. Keys and values share both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct QuantSpec {
    pub bits: i32,
    pub group_size: i32,
}

impl QuantSpec {
    /// What `config` asks for on a model whose heads are `head_dim` wide: `None` when it is off,
    /// or (with a line to the operator) when a head does not divide into whole groups.
    pub(super) fn from_config(config: &KvQuantConfig, head_dim: usize) -> Option<Self> {
        if config.mode != KvQuantMode::On {
            return None;
        }
        if let Err(why) = config.validate(head_dim) {
            warn_once(&format!(
                "[inkling2] KV quantization is off: {why}; the global layers keep bfloat16"
            ));
            return None;
        }
        Some(Self {
            bits: config.bits as i32,
            group_size: config.group_size,
        })
    }

    /// [`Self::from_config`] over the process environment (`LUMEN_KV_QUANT_*`). Whatever the
    /// resolver has to say about the values is printed once.
    pub(super) fn from_env(head_dim: usize) -> Option<Self> {
        let (config, notes) = KvQuantConfig::resolve(KvFamily::Inkling2, &ProcessEnv, || false);
        for note in notes {
            warn_once(&format!("[inkling2] KV quantization: {note}"));
        }
        let spec = Self::from_config(&config, head_dim);
        if let Some(spec) = spec {
            warn_once(&format!(
                "[inkling2] the global layers' KV cache is quantized: {} bits, groups of {}",
                spec.bits, spec.group_size
            ));
        }
        spec
    }
}

/// A layer visit's keys and values.
pub(super) enum VisitKv {
    /// bfloat16 rows; a sliding-window visit keeps only the rows a later query can read.
    Dense(NativeKvCache),
    /// A global visit's rows, quantized as they are appended.
    Quant(NativeKvCacheQuantized),
}

impl VisitKv {
    /// The cache of a visit whose layer attends over `window` keys (0 for a global layer):
    /// quantized when `quant` is given and the layer is global, bounded to the window when
    /// `windowed` is on and the layer has one, every row otherwise.
    pub(super) fn new(window: usize, windowed: bool, quant: Option<QuantSpec>) -> Self {
        match quant {
            Some(spec) if window == 0 => {
                Self::Quant(NativeKvCacheQuantized::new(spec.group_size, spec.bits))
            }
            _ if windowed && window > 0 => Self::Dense(NativeKvCache::windowed(window - 1)),
            _ => Self::Dense(NativeKvCache::new()),
        }
    }

    /// Absolute position just past the last token fed.
    pub(super) fn offset(&self) -> usize {
        match self {
            Self::Dense(kv) => kv.offset(),
            Self::Quant(kv) => kv.offset(),
        }
    }

    /// Absolute position of the first row held: past 0 on a window cache that has let go of the
    /// oldest.
    pub(super) fn base_offset(&self) -> usize {
        match self {
            Self::Dense(kv) => kv.base_offset(),
            Self::Quant(_) => 0,
        }
    }

    /// Rows held right now.
    #[cfg(test)]
    pub(super) fn rows(&self) -> Result<usize> {
        Ok(match self {
            Self::Dense(kv) => kv.keys_view()?.map_or(0, |k| k.shape()[2] as usize),
            Self::Quant(kv) => kv.offset(),
        })
    }

    /// What a rewind point has to carry for this visit: the rows of a window cache that a later
    /// query can still read (the cache lets go of the rest as it goes on). `None` for a visit
    /// that keeps every token, which only appends and is cut back to any length.
    pub(super) fn window(&self) -> Result<Option<KvWindow>> {
        match self {
            Self::Dense(kv) => kv
                .window_keep()
                .map_or(Ok(None), |keep| kv.window_view(keep)),
            Self::Quant(_) => Ok(None),
        }
    }

    /// Goes back to `len` tokens: a window cache takes the rows `window` kept (which must end at
    /// `len`), a cache that keeps every token drops what is past `len`.
    pub(super) fn rewind_to(&mut self, len: usize, window: Option<&KvWindow>) -> Result<()> {
        match self {
            Self::Dense(kv) if kv.window_keep().is_some() => {
                ensure!(
                    window.map_or(len == 0, |w| w.end() == len),
                    "the rewind point's window does not end at {len} tokens"
                );
                kv.restore_window(window);
                Ok(())
            }
            Self::Dense(kv) => kv.truncate_abs(len),
            Self::Quant(kv) => kv.truncate_to(len),
        }
    }

    /// Drops everything past the absolute position `len`.
    pub(super) fn truncate_abs(&mut self, len: usize) -> Result<()> {
        match self {
            Self::Dense(kv) => kv.truncate_abs(len),
            Self::Quant(kv) => kv.truncate_to(len),
        }
    }

    /// The arrays holding the rows, to evaluate so a chunk's graph is not carried into the next.
    pub(super) fn arrays(&self) -> Vec<&Array> {
        match self {
            Self::Dense(kv) => kv.keys().into_iter().chain(kv.values()).collect(),
            Self::Quant(kv) => [kv.keys(), kv.values()]
                .into_iter()
                .flatten()
                .flat_map(|(packed, scales, biases)| [packed, scales, biases])
                .collect(),
        }
    }

    /// Bytes the rows held take, not the room the buffers keep for growth.
    pub(super) fn bytes(&self) -> Result<usize> {
        match self {
            Self::Dense(kv) => Ok([kv.keys_view()?, kv.values_view()?]
                .into_iter()
                .flatten()
                .map(|view| view.nbytes())
                .sum()),
            Self::Quant(kv) => {
                let held = kv.offset();
                Ok([kv.keys(), kv.values()]
                    .into_iter()
                    .flatten()
                    .flat_map(|(packed, scales, biases)| [packed, scales, biases])
                    .map(|a| a.nbytes() / a.shape()[2].max(1) as usize * held)
                    .sum())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on(bits: u32, group_size: i32) -> KvQuantConfig {
        KvQuantConfig {
            mode: KvQuantMode::On,
            bits,
            group_size,
            auto_threshold_tokens: 1,
        }
    }

    #[test]
    fn only_a_config_that_is_on_and_fits_the_head_gives_a_spec() {
        assert_eq!(
            QuantSpec::from_config(&on(4, 32), 128),
            Some(QuantSpec {
                bits: 4,
                group_size: 32
            })
        );
        let off = KvQuantConfig {
            mode: KvQuantMode::Off,
            ..on(4, 32)
        };
        assert_eq!(QuantSpec::from_config(&off, 128), None);
        // A head of 96 does not divide into groups of 64: dense, not a crash inside MLX.
        assert_eq!(QuantSpec::from_config(&on(4, 64), 96), None);
    }

    #[test]
    fn a_global_visit_is_quantized_and_a_sliding_one_never_is() {
        let spec = Some(QuantSpec {
            bits: 4,
            group_size: 32,
        });
        assert!(matches!(VisitKv::new(0, true, spec), VisitKv::Quant(_)));
        assert!(matches!(VisitKv::new(0, true, None), VisitKv::Dense(_)));
        let sliding = VisitKv::new(1024, true, spec);
        assert!(matches!(&sliding, VisitKv::Dense(kv) if kv.window_keep() == Some(1023)));
        // With the window cache off a sliding visit keeps every token.
        let sliding = VisitKv::new(1024, false, spec);
        assert!(matches!(&sliding, VisitKv::Dense(kv) if kv.window_keep().is_none()));
    }
}

//! What a prefill adds to the memory in use, from the model's own dimensions and one measured
//! constant, so the server can refuse a prompt the GPU cannot hold before feeding its first
//! token (the same `PROMPT_REJECTED` the Qwen path answers with) instead of failing inside a
//! command buffer.
//!
//! With the sliding-window layers' caches bounded (`window_kv`), what grows with the prompt is
//! the global layers' KV (their visits' keys and values of every token) and the additive mask of
//! one block of a global layer's queries, `[heads, rows, keys + 1]` in the query's dtype. The
//! rest is constant: one chunk's activations and the sliding-window caches' buffers.
//!
//! The constant is the prefill's peak over the weights at a short prompt, less what the terms
//! above account for there; `examples/inkling2_window_probe.rs` measures it (and the totals
//! this model is checked against) with MLX's own high-water mark.

use super::backend::PREFILL_CHUNK;
use super::text_config::TextArgs;
use crate::kv_quant::{KvRepr, row_bytes};

/// How the cache stores a K or V element: bfloat16.
const KV_REPR: KvRepr = KvRepr::Dense { elem_bytes: 2 };

/// Bytes per mask element: the mask is in the query's dtype, bfloat16 in serving.
const MASK_ELEM_BYTES: u64 = 2;

/// The mask's size cap in elements (`_MASK_BUDGET` of the reference, `ops.rs`): a block of
/// queries is cut so that its mask stays under it.
const MASK_BUDGET_ELEMS: u64 = 1 << 29;

/// A chunk's activations: the expert intermediates, the loop's message banks, the logits of
/// the last row and the allocator's slack, which do not depend on the prompt's length. What the
/// peaks measured at 4K to 65K tokens (M3 Max, `inkling2_window_probe`) leave when the other
/// terms of this model are taken off: 1.23 to 1.29 GB, and this is the most of them with 5 %
/// over, so the prediction is never under a peak measured.
const CHUNK_ACTIVATION_BYTES: u64 = 1_350_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PrefillPeakModel {
    /// What a token adds to the global layers' caches, over all their visits.
    global_kv_per_token: u64,
    /// Query heads of a global layer: its mask has a row of keys for each.
    global_heads: u64,
    /// The sliding-window visits' buffers at their largest: the window, a chunk and a growth
    /// step of rows, twice (the buffer a growth builds and the one it came from).
    window_buffers: u64,
}

impl PrefillPeakModel {
    pub(super) fn new(args: &TextArgs) -> Self {
        let schedule = args.layer_schedule().unwrap_or_default();
        let (mut global_kv_per_token, mut window_buffers) = (0, 0);
        for &(layer, _) in &schedule {
            let dims = args.dims(args.is_sliding(layer));
            // Keys and values of every KV head of one position, as the cache stores them.
            let per_row = 2 * row_bytes(KV_REPR, (dims.kv_heads * dims.head_dim) as u64);
            if dims.window == 0 {
                global_kv_per_token += per_row;
            } else {
                let rows = dims.window + PREFILL_CHUNK + crate::native_cache::KV_CACHE_STEP;
                window_buffers += 2 * rows as u64 * per_row;
            }
        }
        Self {
            global_kv_per_token,
            global_heads: args.dims(false).heads as u64,
            window_buffers,
        }
    }

    /// The mask of the block of queries the attention of a pass of `chunk` rows over `keys`
    /// keys builds first: `chunk` rows at most, fewer when the budget cuts the block.
    fn mask_bytes(&self, keys: u64) -> u64 {
        let width = self.global_heads * (keys + 1);
        let rows = (MASK_BUDGET_ELEMS / width.max(1)).clamp(16, PREFILL_CHUNK as u64);
        MASK_ELEM_BYTES * width * rows.min(keys.max(1))
    }

    /// What a prefill of `prompt_tokens` adds to the memory in use at its peak.
    pub(super) fn transient_bytes(&self, prompt_tokens: usize) -> u64 {
        let n = prompt_tokens as u64;
        CHUNK_ACTIVATION_BYTES
            + self.window_buffers
            + self.global_kv_per_token.saturating_mul(n)
            + self.mask_bytes(n)
    }
}

#[cfg(all(test, feature = "mlx-native"))]
mod tests {
    use super::*;

    /// The shipped checkpoint's dimensions (`config.json` of Inkling-2-Mini): 24 layers with the
    /// loop core 6..18 run three times, global layers 5, 11, 17 and 23, a window of 1,024, and
    /// 8 KV heads of 128 on both kinds of layer.
    fn mini() -> PrefillPeakModel {
        PrefillPeakModel {
            global_kv_per_token: 8 * 4096,
            global_heads: 24,
            window_buffers: 40 * 2 * (1024 + 512 + 256) * 4096,
        }
    }

    #[test]
    fn the_model_follows_the_dimensions_of_the_replica_config() {
        let args = TextArgs::load(&super::super::tests::fixture_dir()).unwrap();
        let model = PrefillPeakModel::new(&args);
        // Eight global visits (layers 5 and 23 once; 11 and 17 three times each) of 2 KV heads of
        // 32 dims in bfloat16, keys and values.
        assert_eq!(model.global_kv_per_token, 8 * 2 * (2 * 32) * 2);
        assert_eq!(model.global_heads, 4);
        // Forty sliding-window visits, each with a window of 16, a chunk and a growth step.
        let rows = (16 + PREFILL_CHUNK + crate::native_cache::KV_CACHE_STEP) as u64;
        assert_eq!(model.window_buffers, 40 * 2 * rows * (2 * (2 * 32) * 2));
    }

    /// The peak of a prefill over the weights as `inkling2_window_probe` measured it on an
    /// M3 Max with the window cache (MLX's high-water mark, in 10 MB steps), in chunks of 512:
    /// the prediction is never under it and at most 6 % over.
    #[test]
    fn the_prediction_is_never_under_the_peaks_measured_and_at_most_six_percent_over() {
        let measured: [(usize, f64); 5] = [
            (4_000, 2.11),
            (12_000, 2.55),
            (24_000, 3.22),
            (41_000, 4.19),
            (65_000, 5.02),
        ];
        for (tokens, gb) in measured {
            let predicted = mini().transient_bytes(tokens) as f64 / 1e9;
            assert!(
                predicted >= gb - 0.005,
                "{tokens} tokens: predicted {predicted:.2} GB under the {gb} GB measured"
            );
            assert!(
                predicted <= gb * 1.06,
                "{tokens} tokens: predicted {predicted:.2} GB, more than 6 % over the {gb} GB measured"
            );
        }
    }

    #[test]
    fn what_grows_with_the_prompt_is_the_global_kv_and_the_mask() {
        let m = mini();
        let (a, b) = (m.transient_bytes(8_000), m.transient_bytes(16_000));
        let kv = 8 * 4096 * 8_000;
        let mask = m.mask_bytes(16_000) - m.mask_bytes(8_000);
        assert_eq!(b - a, kv + mask);
        assert!(m.transient_bytes(1) < m.transient_bytes(100));
    }

    #[test]
    fn the_mask_stops_growing_where_the_budget_cuts_the_block() {
        let m = mini();
        // 24 heads x 512 rows x (keys + 1) elements reach the budget at 43,690 keys: from there
        // the block shrinks and the mask stays at the budget (to the rounding of whole rows).
        let budget = MASK_BUDGET_ELEMS * MASK_ELEM_BYTES;
        assert!(m.mask_bytes(40_000) < m.mask_bytes(43_000));
        for keys in [44_000, 52_000, 65_536] {
            let bytes = m.mask_bytes(keys);
            assert!(
                bytes <= budget && bytes > budget * 95 / 100,
                "{keys}: {bytes}"
            );
        }
    }

    #[test]
    fn a_full_context_prefill_of_the_shipped_checkpoint_leaves_most_of_a_machine_free() {
        // 64K tokens: 1.35 GB of activations, 2.1 GB of global KV, 1.1 GB of mask, 0.6 GB of
        // buffers: about 5.2 GB over the weights, where the full cache needed 12 GB for its KV
        // alone.
        let bytes = mini().transient_bytes(65_536);
        assert!(bytes > 5_000_000_000 && bytes < 5_400_000_000, "{bytes}");
    }
}

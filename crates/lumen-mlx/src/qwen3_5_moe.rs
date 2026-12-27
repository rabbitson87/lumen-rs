//! Native MLX Qwen3.5-MoE model assembly.
//!
//! This module owns the **whole-model glue** between the Phase 3b validated
//! primitives (embedding, RMSNorm, RoPE, SDPA, Conv1d, SSM kernel, router,
//! lm_head) and the Phase 3c per-sequence cache (`NativePromptCache`).
//!
//! ## Landed
//!
//! * `NativeModelConfig` / `NativeTextConfig` — full config.json parser.
//! * `NativeWeights` — multi-shard safetensors loader + `sanitize()` mirror
//!   of `qwen3_5_moe.Model.sanitize` (drop vision tower, rewrite prefixes).
//! * `NativeQwen3_5MoeModel::load / make_cache / eos_tokens / vocab_size /
//!   forward / argmax_last_token`.
//! * **Phase 3d.2** — `layer_full_attn_forward()` body: q/k/v MXFP4 matmul +
//!   q_norm/k_norm RMSNorm + GPT-NeoX RoPE (partial rotary, offset from KV
//!   cache) + KV-cache update + GQA SDPA + sigmoid gate × output + o_proj.
//!   Mirrors `qwen3_next.Qwen3NextAttention.__call__`.
//! * **Phase 3d.3** — `layer_linear_attn_forward()` body: in_proj_qkv /
//!   in_proj_z / in_proj_b / in_proj_a 4-way MXFP4 matmuls + reshape
//!   + Conv1d depthwise (kernel=4) over the persistent conv_state cache slot
//!   + SiLU + per-head q/k RMSNorm with `inv_scale^{1,2}` rescaling +
//!     `gated_delta_step_kernel` Metal SSM update + RMSNormGated output gate +
//!     out_proj MXFP4 matmul. Mirrors `qwen3_next.Qwen3NextGatedDeltaNet.__call__`.
//! * **Phase 3d.4** — `layer_moe_forward()` wiring of `Qwen3NextSparseMoeBlock`
//!   (8-bit affine `gate` → softmax(precise) → top-k argpartition → mxfp4
//!   `switch_mlp` swiglu via `gather_qmm_with_mode` (mirroring `SwitchGLU`'s
//!   `do_sort` branch) → `(y * scores).sum(-2)` + shared expert gated by
//!   `sigmoid(shared_expert_gate(x))`). `forward()` now runs the full
//!   `input_layernorm → attn → +residual → post_attention_layernorm → MoE
//!   → +residual` decoder block per layer, then applies the final
//!   `model.norm` and `lm_head` projection (with `tie_word_embeddings`
//!   support) so it returns real `[B, L, vocab]` logits.
//!
//! ## Pending
//!
//! * **3d.5** — end-to-end parity gate against PyO3 golden transcript.
//!
//! See `.ai/memory/active/mlx-rs-native-port/CONTEXT.md` Session 25+ for the
//! incremental roll-out plan.

// FineTimings + per-layer-kind bumpers moved to `crate::native_runtime` so
// that future model files (Llama, Mistral, …) can share the instrumentation
// primitives without depending on Qwen3.5-MoE assembly.

#[cfg(feature = "mlx-native")]
mod imp {
    use anyhow::{Context, Result, anyhow};
    use mlx_rs::Array;

    use std::collections::HashMap;
    use std::ffi::CStr;
    use std::path::Path;
    use std::time::Instant;

    pub(crate) use crate::native_runtime::FineTimings;
    use crate::native_runtime::{
        bump_linear_conv_ms, bump_linear_in_proj_ms, bump_linear_norm_qk_ms,
        bump_linear_out_proj_ms, bump_linear_ssm_ms, drain_layer_sub_timings, fine_timing_active,
        reset_layer_sub_timings, store_fine_timings,
    };

    use crate::kv_quant::{self, KvFamily, KvQuantConfig, KvQuantMode, ProcessEnv};
    use crate::native_attention::{
        SPARSE_DECODE_MIN_KEYS, quantized_kv_attention, sdpa, sdpa_page_sparse, sdpa_split,
        sparse_decode, sparse_keep_pages,
    };
    use crate::native_cache::{
        NativeArraysCache, NativeKvCache, NativeKvCacheQuantized, NativeLayerCache,
        NativePromptCache, NativeRotatingKvCacheTurboQuant, SharedPrefixKv,
    };
    use crate::native_conv1d::conv1d;
    use crate::native_embedding::quantized_embedding_lookup_with_mode;
    use crate::native_kernels::{sigmoid_mul_fuse_enabled, sigmoid_mul_fused};
    use crate::native_moe::{
        AffineGateWeights, GateProj, GateUpWeights, MoeBlockWeights, SharedMlpWeights,
        SwitchExpertWeights, SwitchGluWeights, moe_block_forward, swiglu_fuse_enabled,
        swiglu_fused,
    };
    use crate::native_moe_decode::ExpertViews;
    use crate::native_norm::rms_norm;
    use crate::native_quant::{
        MODE_AFFINE, MODE_MXFP4, MODE_NVFP4, dequantize_with_mode, quantize_with_mode,
        quantized_matmul_with_mode,
    };
    use crate::native_rope::{precompute_rope_freqs, rope, rope_with_freqs};
    use crate::native_snapshot::PromptCacheSnapshot;
    use crate::native_ssm::{
        compute_g, gated_delta_step_kernel, gated_delta_step_kernel_capture, rms_norm_gated,
    };
    use crate::qwen3_5_mtp::Qwen35MtpBlock;
    use lumen_core::sampling::{
        SamplingConfig, Xorshift64, sample_distribution, sampling_distribution, speculative_accept,
    };
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// The random stream an MTP cycle draws its drafts and acceptances from,
    /// keyed with the request's seed and the cycle's cache offset.
    const MTP_RNG_STREAM: u64 = 0xA5;

    pub(crate) fn sigmoid_mul_fuse_enabled_pub() -> bool {
        sigmoid_mul_fuse_enabled()
    }

    lumen_flags::flag! {
        /// Time, in a greedy one-forward MTP cycle, the host's construction of the verify graph
        /// (from the verify forward's first op to the accept argmax), the wait for the GPU
        /// that follows it, and the gap from that wait's end to the next cycle's drafter
        /// submit, and print them per request on the `[mlx-mtp] ... done` line. The drafter is
        /// already running when the build starts, so a build longer than the drafter's GPU time
        /// is GPU idle; in the gap nothing is queued at all, so all of it is.
        ///
        /// Reads `Instant` around calls that only build lazy graphs: nothing is evaluated
        /// earlier than without it, so tokens and timing are unchanged.
        pub(crate) mtp_host_timing {
            env: "LUMEN_MTP_HOST_TIMING",
            default: false,
            kind: Diagnostic,
        }
    }

    /// [`mtp_host_timing`]'s sums since the last [`take_mtp_host_timing`]: build and wait in
    /// nanoseconds, and the cycles they cover.
    static HOST_BUILD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static HOST_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static HOST_CYCLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// The gap's sum and how many cycles had one (every cycle after a request's first).
    static HOST_GAP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static HOST_GAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    thread_local! {
        /// When the last cycle's accept wait ended: the GPU has had nothing queued since.
        static ACCEPTED_AT: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    }

    /// Per cycle since the last call, in milliseconds: the mean verify-graph build, GPU wait and
    /// gap to the next drafter, and the cycle count; `None` when no cycle was timed.
    pub fn take_mtp_host_timing() -> Option<(f64, f64, f64, u64)> {
        use std::sync::atomic::Ordering::Relaxed;
        ACCEPTED_AT.set(None);
        let n = HOST_CYCLES.swap(0, Relaxed);
        let (b, w) = (
            HOST_BUILD_NS.swap(0, Relaxed),
            HOST_WAIT_NS.swap(0, Relaxed),
        );
        let (g, gaps) = (HOST_GAP_NS.swap(0, Relaxed), HOST_GAPS.swap(0, Relaxed));
        let gap = if gaps > 0 {
            g as f64 / gaps as f64 / 1e6
        } else {
            0.0
        };
        (n > 0).then(|| (b as f64 / n as f64 / 1e6, w as f64 / n as f64 / 1e6, gap, n))
    }

    lumen_flags::flag! {
        /// Keep the MTP head's own attention cache across draft cycles and prime it with the
        /// prompt ([`MtpHistory`]): every committed pair (trunk hidden, next token) enters it,
        /// as MTPLX and oMLX run the head. With it off the cache is emptied every cycle and the
        /// head attends to the current cycle's drafts only.
        ///
        /// Output-identical: the head only proposes drafts, the trunk's verify decides every
        /// token. MTPLX measured depth-1 acceptance 0.90 with the history against 0.26 without
        /// on code; numbers for this repo in the commit that added it.
        pub(crate) mtp_history {
            env: "LUMEN_MTP_HISTORY",
            default: true,
            kind: Optimization,
        }
    }

    lumen_flags::flag! {
        /// Store the full-attention KV cache in bf16 rather than f32.
        ///
        /// Task 007 measured the cache at ~67 KB per allocated slot on
        /// Qwen3.5-9B, which matches the f32 arithmetic exactly (8 full-attn
        /// layers × 4 KV heads × 256 head_dim × 2 for K+V × 4 bytes =
        /// 64.0 KB). Halving it is the largest memory lever left after that
        /// task ruled out PagedAttention — worth ~1.5 GB at eight concurrent
        /// long-context sequences, against paging's 35 MB — and decode gets
        /// +1.6–4.1% faster because attention reads half the bytes.
        ///
        /// **`Behavior`, not `Optimization`: this is a numerics change.** The
        /// cast lands after k_norm and RoPE, so attention runs in bf16
        /// end-to-end and greedy output may differ from f32 — the equivalence
        /// matrix must never flip it expecting identical output. Default ON
        /// since the quality pass: 6,300 teacher-forced positions across two
        /// models, 99.73–99.83% top-1 agreement against an f32-vs-f32 control
        /// of exactly 100.000%, flat across context depth, every disagreement
        /// below the 1.5th percentile of the top1−top2 logit gap. `=0`
        /// restores f32. Harnesses: `examples/kv_bf16_ab.rs`,
        /// `examples/kv_bf16_quality.rs`.
        pub(crate) kv_bf16 {
            env: "LUMEN_MLX_KV_BF16",
            default: true,
            kind: Behavior,
        }
    }

    lumen_flags::flag! {
        /// Keep the affine projections' scales and biases in f32 so a matmul on the f32 residual
        /// stream stops re-casting them on every call.
        ///
        /// MLX gives `quantized_matmul` the common dtype of the activations and the scales and
        /// biases and casts whichever differs on every call. The trunk's activations are f32 and
        /// the checkpoint's scales bf16, so each of a decode step's ~500 matmuls re-widened its
        /// scales and biases before reading the weights. On stock MLX 0.32.3 (M3 Max, 17408x5120
        /// 4-bit group 64) that is 187 GB/s against 276 GB/s with bf16 activations; pre-widened
        /// scales recover most of it (237-250 GB/s). The widening is exact (bf16 -> f32), so the
        /// output is bit-identical; the cost is the f32 copy minus the bf16 original the model
        /// drops (`NativeWeights::release_scales_and_biases`): +1.45 GB of GPU memory on the 27B
        /// (16.0 -> 17.5 GB footprint, `footprint`; `ps` RSS does not see GPU buffers).
        /// Affine projections only (mxfp4/nvfp4 scales are integer exponents). Applies to
        /// `resolve_linear`, i.e. the Qwen 3.5/3.6 trunk and lm_head. Measured on Qwen3.6-27B
        /// (4-bit group 64, M3 Max): decode 84.3 -> 67.1 ms/step, 192 greedy tokens identical.
        /// `=0` restores the per-call cast.
        ///
        /// A projection whose matvecs `LUMEN_NATIVE_DECODE_QMV` runs (4-bit group 64, inputs a
        /// multiple of 512, outputs a multiple of 8) keeps its bf16 scales instead: those
        /// kernels read them as they are, faster than MLX reads the f32 copy, and only a
        /// prefill-sized matmul still casts them. On the 4-bit Qwen checkpoints that is every
        /// trunk projection, so the copy, and its memory, is gone there.
        pub(crate) widen_scales {
            env: "LUMEN_NATIVE_WIDEN_SCALES",
            default: true,
            kind: Optimization,
        }
    }

    lumen_flags::flag! {
        /// Run each quantized projection on a bf16 activation (cast back to f32 after) when the
        /// activation is f32 and the scales are bf16/f16, so MLX takes its fast path (276 GB/s on
        /// M3 Max against 187 GB/s with an f32 activation, stock MLX 0.32.3, 17408x5120 4-bit).
        ///
        /// **`Behavior`, not `Optimization`: this is a numerics change.** The activation is
        /// rounded to bf16 before the matmul (the accumulation stays f32), as mlx-lm does
        /// throughout. Applies to every `ResolvedLinear::apply` -- the Qwen trunk and MTP head
        /// and Gemma 4 -- whose activation is f32 and scales are bf16/f16. A no-op on scales
        /// `LUMEN_NATIVE_WIDEN_SCALES` widened; it does act on the projections that keep bf16
        /// scales for `LUMEN_NATIVE_DECODE_QMV` (every trunk projection of a 4-bit group-64
        /// checkpoint), where it replaces those kernels.
        ///
        /// Measured on Qwen3.6-27B (M3 Max): 65.9 -> 62.0 ms/step against the widened default,
        /// with a cast before and after every matmul eating part of the gain. Teacher-forced
        /// top-1 agreement with the f32 activation over 6 seeds x ~675 positions
        /// (`examples/kv_bf16_quality.rs --act-bf16`; the f32-vs-f32 control is 100.000%): 27B
        /// 99.31%, 9B 99.09%. Every flip is a near-tie (the largest top1-top2 gap sits at the
        /// 3.4th / 3.9th percentile) and agreement does not fall with context depth, but it is
        /// below the 99.73% that the bf16 KV cache cleared before it became the default.
        /// Default off.
        pub(crate) act_bf16 {
            env: "LUMEN_NATIVE_ACT_BF16",
            default: false,
            kind: Behavior,
        }
    }

    lumen_flags::flag! {
        /// Store the full-attention KV cache affine-quantized (8-bit, group
        /// 64): half the bytes of bf16. Decode reads it through the fused
        /// kernel in `native_quant_attention`; prefill dequantizes each chunk
        /// and takes the bf16 SDPA path. On an M3 Max at 64K keys (task 021)
        /// decode attention is ~7% faster than bf16 at GQA 4 (9B) and 15-20%
        /// slower at GQA 6-8 (27B, 35B-A3B), so this is a memory lever. Disk
        /// persistence of these caches is not supported yet. Default off.
        pub(crate) quant_kv {
            env: "LUMEN_QWEN35_QUANT_KV",
            default: false,
            kind: Behavior,
        }
    }

    /// How a Qwen 3.5 prompt cache stores the full-attention layers' KV.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum KvPlan {
        /// bf16.
        Dense,
        /// Affine-quantized (`LUMEN_QWEN35_QUANT_KV`, or `LUMEN_KV_QUANT_MODE=on`). The bits are
        /// eight: at four, attention output drifts to cos ≈ 0.991 against bf16 on random data,
        /// against 0.99994 at eight; the shared settings hold Qwen to it.
        Quant { bits: i32, group_size: i32 },
        /// TurboQuant Stage 1 at `bits` (`LUMEN_QWEN35_TQ_KV`).
        Turbo { bits: u32 },
    }

    /// The plan for the env values `tq` (`LUMEN_QWEN35_TQ_KV`), `quant` (the affine settings,
    /// asked only when TurboQuant is off) and `tq_bits` (`LUMEN_QWEN35_TQ_KV_BITS`). TurboQuant
    /// wins over the affine cache; its switch takes exactly `1`, `true`, `on` or `yes`; its bits
    /// are 2 to 8 and 8 when missing or out of range.
    fn kv_plan_from(
        tq: Option<&str>,
        quant: impl FnOnce() -> KvQuantConfig,
        tq_bits: Option<&str>,
    ) -> KvPlan {
        if !tq.is_some_and(|v| matches!(v, "1" | "true" | "on" | "yes")) {
            let quant = quant();
            return if quant.mode == KvQuantMode::Off {
                KvPlan::Dense
            } else {
                KvPlan::Quant {
                    bits: quant.bits as i32,
                    group_size: quant.group_size,
                }
            };
        }
        let bits = tq_bits
            .and_then(|v| v.parse().ok())
            .filter(|&b| (2..=8).contains(&b))
            .unwrap_or(8);
        KvPlan::Turbo { bits }
    }

    /// The affine KV settings of the full-attention layers: the shared resolver over the process
    /// environment, with the `LUMEN_QWEN35_QUANT_KV` flag as the on/off gate. Whatever it has to
    /// say about the values is printed once.
    fn qwen35_quant_kv_config() -> KvQuantConfig {
        let (config, notes) = KvQuantConfig::resolve(KvFamily::Qwen35, &ProcessEnv, quant_kv::get);
        for note in notes {
            kv_quant::warn_once(&format!("[mlx] Qwen35 KV quantization: {note}"));
        }
        config
    }

    lumen_flags::flag! {
        /// Fuse `gate_proj` + `up_proj` into one QMV when their quant params
        /// match. Default OFF and **tested negative**: an A/B on 27B / M3 Max
        /// showed no win (separate 85.7 ms vs fused 89.2 ms/tok). Real decode
        /// pipelines the matmuls and is bandwidth-bound, so fusing same-byte
        /// matmuls saves nothing and the extra split op costs a little. The
        /// isolation bench overstated dispatch overhead because it `eval()`s
        /// every call, which defeats pipelining.
        ///
        /// Kept as a future-hardware lever. Row-concat is bit-identical, which
        /// is why this is an `Optimization` rather than a `Behavior` flag.
        pub(crate) fuse_gate_up_flag {
            env: "LUMEN_NATIVE_FUSE_GATE_UP",
            default: false,
            kind: Optimization,
        }
    }

    lumen_flags::flag! {
        /// Stack each MoE layer's routed-expert `gate_proj` and `up_proj` along the output axis
        /// at load, so the experts' gate and up outputs come from one `gather_qmm` (split in
        /// half afterwards) instead of two.
        ///
        /// Every output row is the same reduction either way, so the result is bit-identical.
        /// It saves one gather launch per MoE layer per step. The stacked copy replaces the
        /// separate tensors (the model drops them), so memory does not grow (footprint 19 GB
        /// either way; the load takes ~4 s longer). Not used with SSD expert offload, whose pool
        /// serves gate and up as separate roles, nor by the MTP block.
        ///
        /// Default OFF and **tested null**: Qwen3.6-35B-A3B affine, M3 Max, pipelined greedy
        /// decode, ABBA over four server runs: 12.0 / 11.8 ms/token off against 11.9 / 11.9 on,
        /// 819 generated bytes identical in all four. Decode is GPU-bound, so a launch saved
        /// between matmuls that already queue behind each other buys nothing. Kept as the layout a
        /// fused gate+up+SwiGLU routed-expert kernel would read.
        pub(crate) fuse_moe_gate_up {
            env: "LUMEN_NATIVE_FUSE_MOE_GATE_UP",
            default: false,
            kind: Optimization,
        }
    }

    lumen_flags::flag! {
        /// Run a single-token decode step's routed and shared experts in two Metal kernels
        /// (`native_moe_decode`) instead of about twenty-five MLX ops. Implies the stacked
        /// gate/up layout of `LUMEN_NATIVE_FUSE_MOE_GATE_UP`. Applies to affine 4-bit group-64
        /// layers with a top-8 router whose hidden and intermediate sizes are multiples of 512,
        /// behind an f32 activation and bf16 expert scales; prefill, SSD expert offload and other
        /// layouts keep the composed ops.
        ///
        /// Bit-identical to the composed ops: the kernels run MLX's own quantized matvec arithmetic
        /// (its lane partition, `load_vector`'s division and quad sum, `qdot`'s expression),
        /// round to bf16 where the composed block does, and add the eight routed outputs in the
        /// composed reduction's order. An `Optimization` flag. Default on; `=0` restores the
        /// composed ops.
        ///
        /// SSD expert offload serves the experts through the composed ops. Because the kernels
        /// equal them in every bit, an offloaded run equals the resident run on an affine
        /// checkpoint too: the weights-gated offload tests pass with the kernels on.
        ///
        /// Qwen3.6-35B-A3B affine, M3 Max, pipelined greedy decode, ABBA: 11.2 ms/token composed
        /// against 9.5 with the kernels (and the router kernels), the generated text identical
        /// byte for byte. Before the kernels were bit-identical they ran at 11.1 ms against 12.0
        /// with 814 of 819 bytes the same.
        pub(crate) fused_moe_decode {
            env: "LUMEN_NATIVE_FUSED_MOE_DECODE",
            default: true,
            kind: Optimization,
        }
    }

    pub(crate) fn kv_store_bf16() -> bool {
        kv_bf16::get()
    }

    /// Pin [`kv_store_bf16`] process-wide for an A/B harness, bypassing the
    /// env read. Thin wrapper over the flag module's `set` so the examples
    /// that predate `lumen_flags` keep their entry point.
    pub fn set_kv_store_bf16(on: bool) {
        kv_bf16::set(on);
    }

    /// Pin `act_bf16` process-wide for an A/B harness, bypassing the env read. It only acts on
    /// scales loaded as bf16/f16, so the model has to be loaded with
    /// `LUMEN_NATIVE_WIDEN_SCALES=0`.
    pub fn set_act_bf16(on: bool) {
        act_bf16::set(on);
    }

    /// Pin `fused_moe_decode` process-wide for an A/B harness, bypassing the env read. The expert
    /// tensors are stacked at load, so the model has to be loaded with
    /// `LUMEN_NATIVE_FUSED_MOE_DECODE=1` (or `LUMEN_NATIVE_FUSE_MOE_GATE_UP=1`) for this to have
    /// anything to switch.
    pub fn set_fused_moe_decode(on: bool) {
        fused_moe_decode::set(on);
    }

    // config.json parsing lives in the ungated `qwen35_config` module so a
    // tier-0 sweep can reach it without the GPU stack; re-exported here so
    // every call site keeps its `imp::` path.
    pub use crate::qwen35_config::*;

    /// Encoded images for one forward pass: where this window starts in the
    /// full prompt, the prompt-global placeholder runs, and each image's
    /// `[run_len, hidden]` block.
    ///
    /// Passed as a unit because the three are only meaningful together — the
    /// runs are addressed against the whole prompt, so a window offset is
    /// required to interpret them.
    pub(crate) type VisionSoft<'a> = Option<(usize, &'a [(usize, usize)], &'a [Array])>;

    // ───────────────────────── safetensors weights ─────────────────────────

    /// Reject a `.safetensors` file whose data section is shorter than its own
    /// header says it should be.
    ///
    /// This is a **silent-corruption** guard, and the silence is the problem.
    /// A file truncated inside its data section — the shape every interrupted
    /// download, full disk and killed `hf download` leaves behind — loads
    /// through `Array::load_safetensors` **without error** and yields wrong
    /// values: measured on a 4x4 f32 tensor missing its last 16 bytes, the
    /// load succeeded and the final element read 3.0 where the file had
    /// written 15.0. Nothing downstream can notice; the model simply serves
    /// plausible, wrong output forever.
    ///
    /// Header truncation, a bad length prefix and a garbled header are all
    /// already clean errors from upstream, so this checks only what upstream
    /// does not: that the bytes the header promises are actually present.
    /// Costs one `metadata()` plus a header parse per shard, once per load.
    pub(crate) fn validate_safetensors_complete(path: &Path) -> Result<()> {
        use std::io::Read;

        let mut f = std::fs::File::open(path)
            .with_context(|| format!("open({}) failed", path.display()))?;
        let file_len = f
            .metadata()
            .with_context(|| format!("metadata({}) failed", path.display()))?
            .len();

        let mut len_buf = [0u8; 8];
        if f.read_exact(&mut len_buf).is_err() {
            // Too short to even hold a header length; upstream reports this
            // clearly, so let it.
            return Ok(());
        }
        let header_len = u64::from_le_bytes(len_buf);
        let Some(data_start) = 8u64.checked_add(header_len) else {
            return Ok(()); // absurd length — upstream rejects it
        };
        if data_start > file_len {
            return Ok(()); // header itself truncated — upstream rejects it
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        if f.read_exact(&mut header_bytes).is_err() {
            return Ok(());
        }

        // A header region that is present but does not parse as exactly one
        // JSON object is itself the corruption signal, and this is NOT
        // deferrable to upstream.
        //
        // Flipping one byte of the length prefix (120 -> 135 on the test
        // fixture) makes the declared region a valid JSON object followed by
        // 15 bytes of the data section. nlohmann — upstream's parser — stops
        // at the closing brace and ignores the trailing bytes, so the load
        // succeeds, but it then computes the data section as starting at
        // `8 + 135` instead of `8 + 120`: every tensor is read 15 bytes off
        // and every value is wrong, silently. serde_json rejects trailing
        // content, which is what makes this check able to see it at all.
        let parsed = serde_json::from_slice::<serde_json::Value>(&header_bytes);
        let Ok(header) = parsed else {
            return Err(anyhow!(
                "{}: the {header_len}-byte header region is not a single JSON object. The \
                 declared header length is wrong, which shifts the data section and makes \
                 every tensor read from the wrong offset. Re-download the shard.",
                path.display(),
            ));
        };
        let Some(entries) = header.as_object() else {
            return Err(anyhow!(
                "{}: safetensors header is not a JSON object",
                path.display()
            ));
        };

        // Largest `data_offsets[1]` across all tensors is the data section's
        // required extent. `__metadata__` carries no offsets and is skipped.
        let mut required_end = 0u64;
        for (name, spec) in entries {
            if name == "__metadata__" {
                continue;
            }
            if let Some(end) = spec
                .get("data_offsets")
                .and_then(|o| o.get(1))
                .and_then(serde_json::Value::as_u64)
            {
                required_end = required_end.max(end);
            }
        }

        let required_len = data_start.saturating_add(required_end);
        if file_len < required_len {
            return Err(anyhow!(
                "{} is truncated: header declares {required_len} bytes ({data_start} header + \
                 {required_end} data) but the file is {file_len} — {} bytes short. A partial \
                 download loads without error and silently yields wrong weights, so it is \
                 rejected here. Re-download the shard.",
                path.display(),
                required_len - file_len,
            ));
        }
        Ok(())
    }

    /// Multi-shard safetensors weight bag, keyed by tensor name.
    /// Mirrors mlx_lm's `weights = mx.load(path)` dict but covers all shards
    /// in a model directory.
    pub struct NativeWeights {
        tensors: HashMap<String, Array>,
    }

    impl NativeWeights {
        /// Walk all `*.safetensors` files in `dir`, load each, and merge into
        /// a single keyed map. Mirrors mlx_lm's `_get_weights(model_path)`.
        pub fn load_dir(dir: &Path) -> Result<Self> {
            let mut shard_paths = std::fs::read_dir(dir)
                .with_context(|| format!("read_dir({}) failed", dir.display()))?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
                .collect::<Vec<_>>();
            shard_paths.sort();
            if shard_paths.is_empty() {
                return Err(anyhow!("no *.safetensors found under {}", dir.display()));
            }
            let mut tensors: HashMap<String, Array> = HashMap::new();
            for shard in shard_paths {
                validate_safetensors_complete(&shard)?;
                let map = Array::load_safetensors(&shard).map_err(|err| {
                    anyhow!("load_safetensors({}) failed: {err}", shard.display())
                })?;
                tensors.reserve(map.len());
                for (k, v) in map {
                    if tensors.insert(k.clone(), v).is_some() {
                        return Err(anyhow!(
                            "duplicate weight key `{k}` across safetensors shards in {}",
                            dir.display()
                        ));
                    }
                }
            }
            Ok(Self { tensors })
        }

        /// In-place key normalization mirroring `qwen3_5_moe.Model.sanitize`:
        /// drops vision-tower keys and rewrites prefixes so all surviving
        /// keys are rooted at `language_model.model.*` (or `language_model.lm_head.*`).
        ///
        /// We do **not** split per-expert `experts.gate_up_proj` here — the
        /// production MXFP4 checkpoint stores already-stacked `switch_mlp.*`
        /// tensors. If we ever encounter the legacy layout we'll surface a
        /// targeted error so the caller can run the upstream sanitizer.
        pub fn sanitize(&mut self) -> Result<()> {
            let raw = std::mem::take(&mut self.tensors);
            let mut out: HashMap<String, Array> = HashMap::with_capacity(raw.len());
            for (key, value) in raw {
                let Some(new_key) = Self::sanitized_key(&key) else {
                    continue;
                };
                if out.insert(new_key.clone(), value).is_some() {
                    return Err(anyhow!("sanitize: duplicate normalized key `{new_key}`"));
                }
            }
            // Detect the unsanitized legacy layout and surface a clear error.
            let legacy = out
                .keys()
                .find(|k| k.contains(".mlp.experts.gate_up_proj"))
                .cloned();
            if let Some(k) = legacy {
                return Err(anyhow!(
                    "weights still in legacy MoE layout (found `{k}`); convert with mlx_lm sanitize first"
                ));
            }
            self.tensors = out;
            Ok(())
        }

        /// The key [`Self::sanitize`] files a checkpoint key under; `None` for a key it drops.
        pub fn sanitized_key(key: &str) -> Option<String> {
            if key.starts_with("vision_tower") || key.starts_with("model.visual") {
                return None;
            }
            Some(
                if let Some(rest) = key.strip_prefix("model.language_model") {
                    format!("language_model.model{rest}")
                } else if key.starts_with("language_model.") {
                    key.to_string()
                } else {
                    format!("language_model.{key}")
                },
            )
        }

        /// A bag over already-loaded tensors.
        pub fn from_tensors(tensors: HashMap<String, Array>) -> Self {
            Self { tensors }
        }

        /// Remove and return the tensors whose names start with `prefix`.
        pub fn take_prefix(&mut self, prefix: &str) -> HashMap<String, Array> {
            let names: Vec<String> = self
                .tensors
                .keys()
                .filter(|k| k.starts_with(prefix))
                .cloned()
                .collect();
            names
                .into_iter()
                .filter_map(|k| self.tensors.remove(&k).map(|v| (k, v)))
                .collect()
        }

        pub fn get(&self, name: &str) -> Option<&Array> {
            self.tensors.get(name)
        }

        /// Raw tensor bag. Read this **before** [`Self::sanitize`] if you need
        /// the `vision_tower.*` / `model.visual.*` entries it drops.
        pub fn tensors(&self) -> &HashMap<String, Array> {
            &self.tensors
        }

        pub fn require(&self, name: &str) -> Result<&Array> {
            self.tensors
                .get(name)
                .ok_or_else(|| anyhow!("required weight `{name}` not found in safetensors"))
        }

        pub fn len(&self) -> usize {
            self.tensors.len()
        }

        pub fn is_empty(&self) -> bool {
            self.tensors.is_empty()
        }

        pub fn keys(&self) -> impl Iterator<Item = &String> {
            self.tensors.keys()
        }

        /// Drop this bag's handles on every scales and biases tensor. What else holds one (the
        /// resolved projections, the embedding) keeps it alive; what nothing else holds -- the
        /// bf16 originals of scales that `widen_scales` replaced -- is freed. Without this the
        /// model holds both copies, +3.2 GB on the 27B instead of +1.6 GB.
        pub(crate) fn release_scales_and_biases(&mut self) {
            self.tensors
                .retain(|k, _| !(k.ends_with(".scales") || k.ends_with(".biases")));
        }

        /// Drop this bag's handles on the routed experts' separate gate and up tensors, once
        /// the loader has stacked them (`fuse_moe_gate_up`). The stacked copy is the only one
        /// the model reads; without this the bag would keep both.
        pub(crate) fn release_expert_gate_up(&mut self) {
            self.tensors.retain(|k, _| {
                !(k.contains(".switch_mlp.gate_proj.") || k.contains(".switch_mlp.up_proj."))
            });
        }
    }

    // ──────────────────── pre-resolved per-layer weights ─────────────────
    //
    // D1 lever — eliminate per-call HashMap+format!() lookup overhead in the
    // hot `linear()` path. `NativeWeights` is keyed by tensor path string;
    // resolving `{base}.weight` / `{base}.scales` / `{base}.biases` at every
    // forward() pass burns ~3 String allocations + 3 HashMap lookups + a
    // config override traversal per matmul. With 120 in_proj calls and 40
    // routing/o_proj/etc. calls per step on Qwen3.5-MoE, that overhead is the
    // dominant slice of the Native↔PyO3 gap (see notes/native_pyo3_root_cause).
    //
    // We resolve every reachable weight once at `load()` time, clone the
    // `Array` handle (mlx-c refcount-bump, no data copy), and store the
    // tuples in per-layer structs. The hot path becomes a direct field
    // access + a single `quantized_matmul_with_mode` call, mirroring how
    // Python's `nn.Linear.__call__` carries pre-bound module attributes.

    /// One quantized linear projection, resolved at load: its `(weight,
    /// scales, biases?)` tensors and the `(group_size, bits, mode)` they are
    /// dispatched with. Qwen's trunk and MTP head and Gemma 4's text and
    /// vision towers all use it.
    #[derive(Clone)]
    pub struct ResolvedLinear {
        pub weight: Array,
        pub scales: Array,
        pub biases: Option<Array>,
        pub group_size: i32,
        pub bits: i32,
        pub mode: &'static CStr,
    }

    /// Per-row argmax over `[N, 1, vocab]` logits → `Vec<u32>` of length N,
    /// the batched decode's pick (Qwen and Gemma 4 alike). One eval, through
    /// `try_as_slice`.
    pub fn argmax_rows(logits: &Array) -> Result<Vec<u32>> {
        if logits.ndim() != 3 {
            return Err(anyhow!(
                "argmax_rows: expected [N, 1, V] logits, got ndim={}",
                logits.ndim()
            ));
        }
        // Drop the L==1 axis → [N, V].
        let idx0 = Array::from_int(0);
        let rows = logits
            .take_axis(&idx0, 1)
            .context("argmax_rows: take_axis(0, axis=1) failed")?;
        // Argmax over vocab, keeping the batch axis → [N].
        let am = mlx_rs::ops::indexing::argmax_axis(&rows, -1, /* keep_dims */ false)
            .context("argmax_rows: argmax_axis(-1) failed")?;
        let slice = am
            .try_as_slice::<u32>()
            .map_err(|err| anyhow!("argmax_rows: read failed: {err}"))?;
        Ok(slice.to_vec())
    }

    impl ResolvedLinear {
        /// `y = x @ deq(W).T` at this projection's own quant params.
        pub fn apply(&self, x: &Array) -> Result<Array> {
            let scales_dtype = self.scales.dtype();
            if act_bf16::get()
                && x.dtype() == mlx_rs::Dtype::Float32
                && matches!(
                    scales_dtype,
                    mlx_rs::Dtype::Bfloat16 | mlx_rs::Dtype::Float16
                )
            {
                let narrow = x
                    .as_dtype(scales_dtype)
                    .context("quantized linear: cast activation to the scales dtype failed")?;
                return self
                    .matmul(&narrow)?
                    .as_dtype(mlx_rs::Dtype::Float32)
                    .context("quantized linear: cast result to f32 failed");
            }
            let weights = self.weights();
            if let Some(plan) = crate::native_qmv::plan(x, &weights) {
                return crate::native_qmv::matvec(&plan, x, &weights);
            }
            if let Some(rows) = crate::native_qmv::rows_on_mlx(x, &weights) {
                return crate::native_qmv::row_by_row(x, rows, |row| self.matmul(row));
            }
            self.matmul(x)
        }

        /// [`Self::apply`] of each projection to the same `x`, in one decode-kernel launch when
        /// the kernels take them all (`native_qmv::matvec_shared`: one f32 row, bf16 scales);
        /// `None` otherwise, and the caller applies them one at a time. Equal in every bit to
        /// `apply`.
        pub fn apply_shared<const P: usize>(
            x: &Array,
            projections: [&ResolvedLinear; P],
        ) -> Result<Option<[Array; P]>> {
            if act_bf16::get() {
                return Ok(None);
            }
            let weights = projections.map(ResolvedLinear::weights);
            let Some(outputs) = crate::native_qmv::matvec_shared(x, &weights)? else {
                return Ok(None);
            };
            Ok(outputs.try_into().ok())
        }

        /// The tensors it holds.
        pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
            [&self.weight, &self.scales].into_iter().chain(&self.biases)
        }

        /// The tensors and parameters the decode kernels read.
        fn weights(&self) -> crate::native_qmv::Weights<'_> {
            crate::native_qmv::Weights {
                weight: &self.weight,
                scales: &self.scales,
                biases: self.biases.as_ref(),
                group_size: self.group_size,
                bits: self.bits,
                mode: self.mode,
            }
        }

        fn matmul(&self, x: &Array) -> Result<Array> {
            quantized_matmul_with_mode(
                x,
                &self.weight,
                &self.scales,
                self.biases.as_ref(),
                /* transpose */ true,
                self.group_size,
                self.bits,
                self.mode,
            )
            .context("quantized linear: matmul failed")
        }
    }

    /// Pre-resolved weights for one linear-attention (GatedDeltaNet) layer.
    pub struct LinearAttnLayerWeights {
        pub input_layernorm: Array,
        pub post_attention_layernorm: Array,
        pub in_proj_qkv: ResolvedLinear,
        pub in_proj_z: ResolvedLinear,
        pub in_proj_b: ResolvedLinear,
        pub in_proj_a: ResolvedLinear,
        pub conv1d_weight: Array,
        pub a_log: Array,
        pub dt_bias: Array,
        pub norm_weight: Array,
        pub out_proj: ResolvedLinear,
    }

    /// Pre-resolved weights for one full-attention layer.
    pub struct FullAttnLayerWeights {
        pub input_layernorm: Array,
        pub post_attention_layernorm: Array,
        pub q_proj: ResolvedLinear,
        pub k_proj: ResolvedLinear,
        pub v_proj: ResolvedLinear,
        pub o_proj: ResolvedLinear,
        pub q_norm_weight: Array,
        pub k_norm_weight: Array,
    }

    pub enum AttnLayerWeights {
        Linear(LinearAttnLayerWeights),
        Full(FullAttnLayerWeights),
    }

    impl AttnLayerWeights {
        /// Adds every array of the layer to `out`. The patterns name each field, so a new weight
        /// does not compile until it is listed here.
        fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
            match self {
                Self::Linear(LinearAttnLayerWeights {
                    input_layernorm,
                    post_attention_layernorm,
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv1d_weight,
                    a_log,
                    dt_bias,
                    norm_weight,
                    out_proj,
                }) => {
                    let linears = [in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj];
                    out.extend(linears.into_iter().flat_map(|l| l.arrays()));
                    out.extend([
                        input_layernorm,
                        post_attention_layernorm,
                        conv1d_weight,
                        a_log,
                        dt_bias,
                        norm_weight,
                    ]);
                }
                Self::Full(FullAttnLayerWeights {
                    input_layernorm,
                    post_attention_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm_weight,
                    k_norm_weight,
                }) => {
                    let linears = [q_proj, k_proj, v_proj, o_proj];
                    out.extend(linears.into_iter().flat_map(|l| l.arrays()));
                    out.extend([
                        input_layernorm,
                        post_attention_layernorm,
                        q_norm_weight,
                        k_norm_weight,
                    ]);
                }
            }
        }
    }

    /// One stacked set of routed-expert tensors (`[E, out, ..]`), owned.
    pub struct ExpertTensors {
        pub weight: Array,
        pub scales: Array,
        /// Affine only: mxfp4/nvfp4 carry no biases, affine carries one next to every scales.
        pub biases: Option<Array>,
    }

    impl ExpertTensors {
        fn arrays(&self) -> impl Iterator<Item = &Array> {
            [&self.weight, &self.scales].into_iter().chain(&self.biases)
        }

        fn view(&self) -> SwitchExpertWeights<'_> {
            SwitchExpertWeights {
                weight: &self.weight,
                scales: &self.scales,
                biases: self.biases.as_ref(),
            }
        }
    }

    /// The routed experts' gate and up tensors as the loader keeps them: two stacked sets, or
    /// the one set holding both (`fuse_moe_gate_up`), never both.
    pub enum ResolvedGateUp {
        Split {
            gate: ExpertTensors,
            up: ExpertTensors,
        },
        Fused(ExpertTensors),
    }

    /// Pre-resolved MoE weights — same shape as the per-call
    /// `MoeBlockWeights<'_>` view but owns the `Array` handles.
    /// `moe_view()` returns the borrowed view that `moe_block_forward`
    /// expects.
    pub struct ResolvedMoeWeights {
        // gate (8-bit affine)
        pub gate_w: Array,
        pub gate_s: Array,
        pub gate_b: Array,
        pub gate_gs: i32,
        pub gate_bits: i32,
        // switch_mlp (mxfp4 by default)
        pub sw_gate_up: ResolvedGateUp,
        pub sw_down_w: Array,
        pub sw_down_s: Array,
        pub sw_down_b: Option<Array>,
        pub sw_gs: i32,
        pub sw_bits: i32,
        pub sw_mode: &'static CStr,
        // shared_expert (mxfp4 by default)
        pub se_gate_w: Array,
        pub se_gate_s: Array,
        pub se_up_w: Array,
        pub se_up_s: Array,
        pub se_down_w: Array,
        pub se_down_s: Array,
        pub se_gate_b: Option<Array>,
        pub se_up_b: Option<Array>,
        pub se_down_b: Option<Array>,
        pub se_gs: i32,
        pub se_bits: i32,
        pub se_mode: &'static CStr,
        // shared_expert_gate (8-bit affine, output dim = 1)
        pub sg_w: Array,
        pub sg_s: Array,
        pub sg_b: Array,
        pub sg_gs: i32,
        pub sg_bits: i32,
        // routing meta
        pub top_k: i32,
        pub norm_topk_prob: bool,
        /// The experts are stacked, so single-token steps may run the decode kernels; whether they
        /// do is `fused_moe_decode`, read at each call so a harness can switch it.
        pub decode_kernels_ready: bool,
        /// One-expert views of the stacks for the decode kernels to bind; `Some` for a stacked
        /// layer whose experts carry biases.
        pub decode_views: Option<ExpertViews>,
    }

    impl ResolvedMoeWeights {
        /// Adds the block's arrays to `out`, the routed experts' only if `with_experts`. The
        /// pattern names each field, so a new weight does not compile until it is listed here.
        fn arrays<'a>(&'a self, with_experts: bool, out: &mut Vec<&'a Array>) {
            let Self {
                gate_w,
                gate_s,
                gate_b,
                gate_gs: _,
                gate_bits: _,
                sw_gate_up,
                sw_down_w,
                sw_down_s,
                sw_down_b,
                sw_gs: _,
                sw_bits: _,
                sw_mode: _,
                se_gate_w,
                se_gate_s,
                se_up_w,
                se_up_s,
                se_down_w,
                se_down_s,
                se_gate_b,
                se_up_b,
                se_down_b,
                se_gs: _,
                se_bits: _,
                se_mode: _,
                sg_w,
                sg_s,
                sg_b,
                sg_gs: _,
                sg_bits: _,
                top_k: _,
                norm_topk_prob: _,
                decode_kernels_ready: _,
                decode_views,
            } = self;
            out.extend([gate_w, gate_s, gate_b, sg_w, sg_s, sg_b]);
            out.extend([se_gate_w, se_gate_s, se_up_w, se_up_s, se_down_w, se_down_s]);
            out.extend([se_gate_b, se_up_b, se_down_b].into_iter().flatten());
            if !with_experts {
                return;
            }
            match sw_gate_up {
                ResolvedGateUp::Split { gate, up } => {
                    out.extend(gate.arrays().chain(up.arrays()));
                }
                ResolvedGateUp::Fused(gate_up) => out.extend(gate_up.arrays()),
            }
            out.extend([sw_down_w, sw_down_s]);
            out.extend(sw_down_b);
            out.extend(decode_views.iter().flat_map(ExpertViews::arrays));
        }

        pub fn view(&self) -> MoeBlockWeights<'_> {
            MoeBlockWeights {
                gate: GateProj::Affine(AffineGateWeights {
                    weight: &self.gate_w,
                    scales: &self.gate_s,
                    biases: &self.gate_b,
                    group_size: self.gate_gs,
                    bits: self.gate_bits,
                }),
                switch_glu: SwitchGluWeights {
                    gate_up: match &self.sw_gate_up {
                        ResolvedGateUp::Split { gate, up } => GateUpWeights::Split {
                            gate: gate.view(),
                            up: up.view(),
                        },
                        ResolvedGateUp::Fused(gate_up) => GateUpWeights::Fused(gate_up.view()),
                    },
                    down_proj: SwitchExpertWeights {
                        weight: &self.sw_down_w,
                        scales: &self.sw_down_s,
                        biases: self.sw_down_b.as_ref(),
                    },
                    group_size: self.sw_gs,
                    bits: self.sw_bits,
                    mode: self.sw_mode,
                    decode_views: self.decode_views.as_ref(),
                },
                shared_expert: SharedMlpWeights {
                    gate_proj_w: &self.se_gate_w,
                    gate_proj_s: &self.se_gate_s,
                    gate_proj_b: self.se_gate_b.as_ref(),
                    up_proj_w: &self.se_up_w,
                    up_proj_s: &self.se_up_s,
                    up_proj_b: self.se_up_b.as_ref(),
                    down_proj_w: &self.se_down_w,
                    down_proj_s: &self.se_down_s,
                    down_proj_b: self.se_down_b.as_ref(),
                    group_size: self.se_gs,
                    bits: self.se_bits,
                    mode: self.se_mode,
                },
                shared_gate: GateProj::Affine(AffineGateWeights {
                    weight: &self.sg_w,
                    scales: &self.sg_s,
                    biases: &self.sg_b,
                    group_size: self.sg_gs,
                    bits: self.sg_bits,
                }),
                top_k: self.top_k,
                norm_topk_prob: self.norm_topk_prob,
                // An affine checkpoint's scales are bf16 and the activations f32, and MLX would
                // cast the experts' whole stacked scales and biases to f32 on every gather;
                // meeting the scales' dtype instead casts only the activations. mxfp4/nvfp4
                // scales are integers, so this changes nothing for them.
                experts_in_scale_dtype: self.sw_mode == MODE_AFFINE,
                fused_decode: self.decode_kernels_ready && fused_moe_decode::get(),
                route_kernels: false,
                gate_rows_exact: false,
                offload: None,
            }
        }
    }

    pub struct LayerWeights {
        pub attn: AttnLayerWeights,
        pub mlp: MlpWeights,
    }

    /// Per-layer MLP variant. MoE (35B-A3B `switch_mlp` + shared expert) or
    /// dense SwiGLU (9B/27B `mlp.{gate,up,down}_proj`).
    pub enum MlpWeights {
        Moe(ResolvedMoeWeights),
        Dense(DenseMlpWeights),
    }

    /// Dense SwiGLU MLP weights (`down(silu(gate(x)) * up(x))`). Each linear is
    /// a quantized (affine/mxfp4) `ResolvedLinear`.
    ///
    /// Gate+up fusion: at decode (matvec) the dense MLP matmuls are
    /// LATENCY/dispatch-bound, not BW-bound (a 50MB affine4 QMV hits only ~44%
    /// of M3 Max peak BW; a 100MB one hits ~59%). Concatenating gate_proj and
    /// up_proj along the OUTPUT axis into ONE `quantized_matmul` (then splitting
    /// the result) removes one dispatch/layer (~0.2ms × n_layers) and amortizes
    /// the kernel better — bit-identical (each output row is independently
    /// packed, so row-concat ≡ two matmuls + output concat). `gate_up_proj` is
    /// `Some` (and gate/up `None`) when fused; `LUMEN_NATIVE_FUSE_GATE_UP=0`
    /// keeps them separate. Exactly one of {(gate,up), gate_up} is populated.
    pub struct DenseMlpWeights {
        pub gate_proj: Option<ResolvedLinear>,
        pub up_proj: Option<ResolvedLinear>,
        pub gate_up_proj: Option<ResolvedLinear>,
        pub down_proj: ResolvedLinear,
    }

    impl MlpWeights {
        /// Adds the block's arrays to `out`, the routed experts' only if `with_experts`.
        fn arrays<'a>(&'a self, with_experts: bool, out: &mut Vec<&'a Array>) {
            match self {
                Self::Moe(moe) => moe.arrays(with_experts, out),
                Self::Dense(DenseMlpWeights {
                    gate_proj,
                    up_proj,
                    gate_up_proj,
                    down_proj,
                }) => {
                    let gate_up = [gate_proj, up_proj, gate_up_proj].into_iter().flatten();
                    out.extend(gate_up.chain([down_proj]).flat_map(|l| l.arrays()));
                }
            }
        }
    }

    /// Resolve `(group_size, bits, mode)` for a quantized layer. A per-tensor
    /// override is **affine** (mlx-lm's `_quantize` calls
    /// `to_quantized(group_size=…, bits=…)` without a `mode=` kwarg, so the
    /// `"affine"` default applies); every other tensor follows the top-level
    /// `quantization_config.mode`.
    fn quant_params_resolve(config: &NativeModelConfig, base: &str) -> (i32, i32, &'static CStr) {
        let cfg = config.quantization_config.as_ref();
        if let Some(q) = cfg
            && let Some(o) = q.overrides.get(base)
        {
            return (o.group_size as i32, o.bits as i32, MODE_AFFINE);
        }
        cfg.map(|q| {
            // Default (non-override) tensors follow the global mode. mxfp4 and
            // nvfp4 are both E2M1 4-bit formats differing only in block-scale
            // precision (E8M0 pow2 group-32 vs E4M3 group-16); the FFI selects
            // the matching Metal kernel from this CStr. affine handled for the
            // 27B-dense MLX-4bit checkpoint that ships a global affine mode.
            let mode = match q.mode.as_str() {
                "nvfp4" => MODE_NVFP4,
                "affine" => MODE_AFFINE,
                _ => MODE_MXFP4,
            };
            (q.group_size as i32, q.bits as i32, mode)
        })
        .unwrap_or((32, 4, MODE_MXFP4))
    }

    /// Build a `ResolvedLinear` by cloning (refcount-bump) the underlying
    /// MXFP4/affine arrays out of the sanitized weight bag.
    fn resolve_linear(
        weights: &NativeWeights,
        config: &NativeModelConfig,
        base: &str,
    ) -> Result<ResolvedLinear> {
        let weight = weights
            .require(&format!("{base}.weight"))
            .with_context(|| format!("resolve_linear({base}): missing .weight"))?
            .clone();
        let scales = weights
            .require(&format!("{base}.scales"))
            .with_context(|| format!("resolve_linear({base}): missing .scales"))?
            .clone();
        let biases = weights.get(&format!("{base}.biases")).cloned();
        let (group_size, bits, mode) = quant_params_resolve(config, base);
        let lin = ResolvedLinear {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
        };
        // Optional weight requant to FEWER bits (the bytes/token BW lever). Decode
        // is BW-bound on weight bytes, so N-bit weights decode ∝ N. `LUMEN_NATIVE_
        // REQUANT_BITS=3` re-affine-quantizes the loaded affine weights to 3-bit
        // at load (4→3 is lossy → quality drops; this is the SPEED proof on the
        // 4-bit checkpoint — a production 3-bit needs a bf16 source). Only affine
        // (mxfp4/nvfp4 are fixed E2M1 4-bit). MLP/attn/lm_head all qualify.
        let lin = match requant_target_bits_for(base) {
            Some(tb) if lin.mode == MODE_AFFINE && lin.bits > tb => requant_linear_affine(&lin, tb)
                .with_context(|| format!("resolve_linear({base}): requant to {tb}-bit"))?,
            _ => lin,
        };
        // The decode kernels read bf16 scales as they are, so a projection they serve keeps them.
        let kernels_read_scales = crate::native_qmv::serves(&lin.weights());
        if widen_scales::get() && lin.mode == MODE_AFFINE && !kernels_read_scales {
            widen_linear_scales(lin)
                .with_context(|| format!("resolve_linear({base}): widen scales"))
        } else {
            Ok(lin)
        }
    }

    /// Widen an affine projection's scales and biases to f32 (exact), evaluated now so the cast
    /// is not rebuilt on every decode step.
    fn widen_linear_scales(lin: ResolvedLinear) -> Result<ResolvedLinear> {
        let widen = |a: Array| -> Result<Array> {
            if a.dtype() == mlx_rs::Dtype::Float32 {
                return Ok(a);
            }
            let wide = a
                .as_dtype(mlx_rs::Dtype::Float32)
                .context("widen: cast to f32")?;
            wide.eval().context("widen: eval")?;
            Ok(wide)
        };
        Ok(ResolvedLinear {
            scales: widen(lin.scales)?,
            biases: lin.biases.map(widen).transpose()?,
            ..lin
        })
    }

    /// `LUMEN_NATIVE_REQUANT_BITS` → target affine bits ∈ {2,3} (else None/off).
    fn requant_target_bits() -> Option<i32> {
        match std::env::var("LUMEN_NATIVE_REQUANT_BITS")
            .ok()?
            .trim()
            .parse::<i32>()
        {
            Ok(b @ (2 | 3)) => Some(b),
            _ => None,
        }
    }

    /// Per-component requant target (MIXED PRECISION lever). MLP linears
    /// (gate/up/down — 63% of weight bytes, OFF the MTP-accept-critical path)
    /// take `LUMEN_NATIVE_REQUANT_MLP_BITS`; everything else (attn / in_proj /
    /// out_proj / lm_head — feeds the MTP draft head, so accept-sensitive) takes
    /// `LUMEN_NATIVE_REQUANT_OTHER_BITS`. Both fall back to the global
    /// `LUMEN_NATIVE_REQUANT_BITS`. Rationale (measured): 2-bit everywhere makes
    /// the baseline fast (15.4 tok/s) but collapses MTP accept 0.85→0.53; keeping
    /// attention at 4-bit preserves accept while 2-bit MLP cuts the bulk of bytes
    /// → fast baseline + high accept → MTP toward ~21. bits∈{2,3,4} (4 = keep).
    fn requant_target_bits_for(base: &str) -> Option<i32> {
        let parse = |s: String| s.trim().parse::<i32>().ok().filter(|b| matches!(b, 2..=4));
        let key = if base.contains(".mlp") {
            "LUMEN_NATIVE_REQUANT_MLP_BITS"
        } else {
            "LUMEN_NATIVE_REQUANT_OTHER_BITS"
        };
        if let Ok(v) = std::env::var(key) {
            return parse(v);
        }
        requant_target_bits()
    }

    /// Dequantize an affine `ResolvedLinear` to bf16, then re-affine-quantize to
    /// `bits` (group 64). Output is a smaller weight that decodes proportionally
    /// faster (BW lever). The bf16 intermediate is per-linear (freed after).
    fn requant_linear_affine(lin: &ResolvedLinear, bits: i32) -> Result<ResolvedLinear> {
        let w = dequantize_with_mode(
            &lin.weight,
            &lin.scales,
            lin.biases.as_ref(),
            lin.group_size,
            lin.bits,
            lin.mode,
        )
        .context("requant: dequantize")?;
        let gs = 64;
        let (weight, scales, biases) =
            quantize_with_mode(&w, gs, bits, MODE_AFFINE).context("requant: quantize")?;
        weight.eval().context("requant: eval weight")?;
        scales.eval().context("requant: eval scales")?;
        if let Some(b) = &biases {
            b.eval().context("requant: eval biases")?;
        }
        Ok(ResolvedLinear {
            weight,
            scales,
            biases,
            group_size: gs,
            bits,
            mode: MODE_AFFINE,
        })
    }

    fn require_clone(weights: &NativeWeights, name: &str) -> Result<Array> {
        Ok(weights.require(name)?.clone())
    }

    fn resolve_full_attn_layer(
        weights: &NativeWeights,
        config: &NativeModelConfig,
        layer_idx: usize,
    ) -> Result<FullAttnLayerWeights> {
        let layer_base = format!("language_model.model.layers.{layer_idx}");
        let prefix = format!("{layer_base}.self_attn");
        Ok(FullAttnLayerWeights {
            input_layernorm: require_clone(
                weights,
                &format!("{layer_base}.input_layernorm.weight"),
            )?,
            post_attention_layernorm: require_clone(
                weights,
                &format!("{layer_base}.post_attention_layernorm.weight"),
            )?,
            q_proj: resolve_linear(weights, config, &format!("{prefix}.q_proj"))?,
            k_proj: resolve_linear(weights, config, &format!("{prefix}.k_proj"))?,
            v_proj: resolve_linear(weights, config, &format!("{prefix}.v_proj"))?,
            o_proj: resolve_linear(weights, config, &format!("{prefix}.o_proj"))?,
            q_norm_weight: require_clone(weights, &format!("{prefix}.q_norm.weight"))?,
            k_norm_weight: require_clone(weights, &format!("{prefix}.k_norm.weight"))?,
        })
    }

    fn resolve_linear_attn_layer(
        weights: &NativeWeights,
        config: &NativeModelConfig,
        layer_idx: usize,
    ) -> Result<LinearAttnLayerWeights> {
        let layer_base = format!("language_model.model.layers.{layer_idx}");
        let prefix = format!("{layer_base}.linear_attn");
        Ok(LinearAttnLayerWeights {
            input_layernorm: require_clone(
                weights,
                &format!("{layer_base}.input_layernorm.weight"),
            )?,
            post_attention_layernorm: require_clone(
                weights,
                &format!("{layer_base}.post_attention_layernorm.weight"),
            )?,
            in_proj_qkv: resolve_linear(weights, config, &format!("{prefix}.in_proj_qkv"))?,
            in_proj_z: resolve_linear(weights, config, &format!("{prefix}.in_proj_z"))?,
            in_proj_b: resolve_linear(weights, config, &format!("{prefix}.in_proj_b"))?,
            in_proj_a: resolve_linear(weights, config, &format!("{prefix}.in_proj_a"))?,
            conv1d_weight: require_clone(weights, &format!("{prefix}.conv1d.weight"))?,
            a_log: require_clone(weights, &format!("{prefix}.A_log"))?,
            dt_bias: require_clone(weights, &format!("{prefix}.dt_bias"))?,
            norm_weight: require_clone(weights, &format!("{prefix}.norm.weight"))?,
            out_proj: resolve_linear(weights, config, &format!("{prefix}.out_proj"))?,
        })
    }

    fn resolve_dense_mlp_layer(
        weights: &NativeWeights,
        config: &NativeModelConfig,
        layer_idx: usize,
    ) -> Result<DenseMlpWeights> {
        let prefix = format!("language_model.model.layers.{layer_idx}.mlp");
        let gate = resolve_linear(weights, config, &format!("{prefix}.gate_proj"))?;
        let up = resolve_linear(weights, config, &format!("{prefix}.up_proj"))?;
        let down_proj = resolve_linear(weights, config, &format!("{prefix}.down_proj"))?;
        // Fuse gate+up into one QMV when their quant params match. Default OFF:
        // A/B on 27B M3 Max showed NO win (separate 85.7ms vs fused 89.2ms/tok) —
        // real decode pipelines the matmuls (BW-bound), so fusing same-byte
        // matmuls saves nothing and the extra split op slightly hurts. The
        // isolation bench (bench_affine4_qmv_decode) overstated dispatch overhead
        // because it eval()s every call (defeats pipelining). Kept env-gated
        // (`LUMEN_NATIVE_FUSE_GATE_UP=1`) as a tested-negative / future-HW lever.
        let fuse = fuse_gate_up_flag::get()
            && gate.group_size == up.group_size
            && gate.bits == up.bits
            && gate.mode == up.mode;
        if fuse {
            Ok(DenseMlpWeights {
                gate_proj: None,
                up_proj: None,
                gate_up_proj: Some(fuse_gate_up(&gate, &up)?),
                down_proj,
            })
        } else {
            Ok(DenseMlpWeights {
                gate_proj: Some(gate),
                up_proj: Some(up),
                gate_up_proj: None,
                down_proj,
            })
        }
    }

    /// Concatenate gate_proj + up_proj along the OUTPUT axis (axis 0) into one
    /// quantized linear. Packed weight `[out, in/8]`, scales/biases `[out,
    /// in/group]` — each output row is packed independently, so row-concat is
    /// exact. The fused QMV output `[.., 2*interm]` splits back to (gate, up).
    fn fuse_gate_up(gate: &ResolvedLinear, up: &ResolvedLinear) -> Result<ResolvedLinear> {
        let weight = mlx_rs::ops::concatenate(&[&gate.weight, &up.weight], 0)
            .context("fuse_gate_up: concat weight")?;
        let scales = mlx_rs::ops::concatenate(&[&gate.scales, &up.scales], 0)
            .context("fuse_gate_up: concat scales")?;
        let biases = match (&gate.biases, &up.biases) {
            (Some(gb), Some(ub)) => Some(
                mlx_rs::ops::concatenate(&[gb, ub], 0).context("fuse_gate_up: concat biases")?,
            ),
            (None, None) => None,
            _ => return Err(anyhow!("fuse_gate_up: gate/up biases presence mismatch")),
        };
        weight.eval().context("fuse_gate_up: eval weight")?;
        scales.eval().context("fuse_gate_up: eval scales")?;
        if let Some(b) = &biases {
            b.eval().context("fuse_gate_up: eval biases")?;
        }
        Ok(ResolvedLinear {
            weight,
            scales,
            biases,
            group_size: gate.group_size,
            bits: gate.bits,
            mode: gate.mode,
        })
    }

    /// Stack the experts' gate and up tensors along each expert's output axis (axis 1 of
    /// `[E, out, ..]`), gate rows first. Every output row is packed and scaled on its own, so
    /// the stacked tensors give each row exactly the bits it had. Evaluated now, so the
    /// separate tensors are free to go once the caller drops them.
    fn fuse_expert_gate_up(gate: &ExpertTensors, up: &ExpertTensors) -> Result<ExpertTensors> {
        let stack = |g: &Array, u: &Array, what: &str| -> Result<Array> {
            let stacked = mlx_rs::ops::concatenate(&[g, u], 1)
                .with_context(|| format!("fuse_expert_gate_up: concat {what}"))?;
            stacked
                .eval()
                .with_context(|| format!("fuse_expert_gate_up: eval {what}"))?;
            Ok(stacked)
        };
        let biases = match (&gate.biases, &up.biases) {
            (Some(g), Some(u)) => Some(stack(g, u, "biases")?),
            (None, None) => None,
            _ => {
                return Err(anyhow!(
                    "fuse_expert_gate_up: gate/up biases presence mismatch"
                ));
            }
        };
        Ok(ExpertTensors {
            weight: stack(&gate.weight, &up.weight, "weight")?,
            scales: stack(&gate.scales, &up.scales, "scales")?,
            biases,
        })
    }

    /// `stack_requested`: the model is resident (not SSD-offloaded) and a flag wants the experts
    /// stacked. The layer is stacked if `LUMEN_NATIVE_FUSE_MOE_GATE_UP` asks for it outright or
    /// the decode kernels can read it (affine 4-bit group 64); an mxfp4 layer would only pay the
    /// load time.
    fn resolve_moe_layer(
        weights: &NativeWeights,
        config: &NativeModelConfig,
        layer_idx: usize,
        stack_requested: bool,
    ) -> Result<ResolvedMoeWeights> {
        let cfg = &config.text_config;
        let prefix = format!("language_model.model.layers.{layer_idx}.mlp");

        let (gate_gs, gate_bits, _) = quant_params_resolve(config, &format!("{prefix}.gate"));
        let gate_w = require_clone(weights, &format!("{prefix}.gate.weight"))?;
        let gate_s = require_clone(weights, &format!("{prefix}.gate.scales"))?;
        let gate_b = require_clone(weights, &format!("{prefix}.gate.biases"))?;

        let (sg_gs, sg_bits, _) =
            quant_params_resolve(config, &format!("{prefix}.shared_expert_gate"));
        let sg_w = require_clone(weights, &format!("{prefix}.shared_expert_gate.weight"))?;
        let sg_s = require_clone(weights, &format!("{prefix}.shared_expert_gate.scales"))?;
        let sg_b = require_clone(weights, &format!("{prefix}.shared_expert_gate.biases"))?;

        let (sw_gs, sw_bits, sw_mode) =
            quant_params_resolve(config, &format!("{prefix}.switch_mlp.gate_proj"));
        let sw_gate_w = require_clone(weights, &format!("{prefix}.switch_mlp.gate_proj.weight"))?;
        let sw_gate_s = require_clone(weights, &format!("{prefix}.switch_mlp.gate_proj.scales"))?;
        let sw_up_w = require_clone(weights, &format!("{prefix}.switch_mlp.up_proj.weight"))?;
        let sw_up_s = require_clone(weights, &format!("{prefix}.switch_mlp.up_proj.scales"))?;
        let sw_down_w = require_clone(weights, &format!("{prefix}.switch_mlp.down_proj.weight"))?;
        let sw_down_s = require_clone(weights, &format!("{prefix}.switch_mlp.down_proj.scales"))?;
        let bias_of = |name: String| weights.get(&name).cloned();
        let sw_gate_b = bias_of(format!("{prefix}.switch_mlp.gate_proj.biases"));
        let sw_up_b = bias_of(format!("{prefix}.switch_mlp.up_proj.biases"));
        let sw_down_b = bias_of(format!("{prefix}.switch_mlp.down_proj.biases"));
        // MLX refuses an affine gather without biases ("Biases must be provided for affine
        // quantization"), and it says so at the first prefill as a bare status code.
        if sw_mode == MODE_AFFINE
            && [&sw_gate_b, &sw_up_b, &sw_down_b]
                .iter()
                .any(|b| b.is_none())
        {
            return Err(anyhow!(
                "{prefix}.switch_mlp is affine-quantized but ships no .biases next to its scales"
            ));
        }

        let (se_gs, se_bits, se_mode) =
            quant_params_resolve(config, &format!("{prefix}.shared_expert.gate_proj"));
        let se_gate_w =
            require_clone(weights, &format!("{prefix}.shared_expert.gate_proj.weight"))?;
        let se_gate_s =
            require_clone(weights, &format!("{prefix}.shared_expert.gate_proj.scales"))?;
        let se_up_w = require_clone(weights, &format!("{prefix}.shared_expert.up_proj.weight"))?;
        let se_up_s = require_clone(weights, &format!("{prefix}.shared_expert.up_proj.scales"))?;
        let se_down_w =
            require_clone(weights, &format!("{prefix}.shared_expert.down_proj.weight"))?;
        let se_down_s =
            require_clone(weights, &format!("{prefix}.shared_expert.down_proj.scales"))?;
        let se_gate_b = bias_of(format!("{prefix}.shared_expert.gate_proj.biases"));
        let se_up_b = bias_of(format!("{prefix}.shared_expert.up_proj.biases"));
        let se_down_b = bias_of(format!("{prefix}.shared_expert.down_proj.biases"));
        if se_mode == MODE_AFFINE
            && [&se_gate_b, &se_up_b, &se_down_b]
                .iter()
                .any(|b| b.is_none())
        {
            return Err(anyhow!(
                "{prefix}.shared_expert is affine-quantized but ships no .biases next to its scales"
            ));
        }

        let sw_gate = ExpertTensors {
            weight: sw_gate_w,
            scales: sw_gate_s,
            biases: sw_gate_b,
        };
        let sw_up = ExpertTensors {
            weight: sw_up_w,
            scales: sw_up_s,
            biases: sw_up_b,
        };
        let stack = stack_requested
            && (fuse_moe_gate_up::get() || (sw_mode == MODE_AFFINE && sw_bits == 4 && sw_gs == 64));
        let sw_gate_up = if stack {
            ResolvedGateUp::Fused(fuse_expert_gate_up(&sw_gate, &sw_up)?)
        } else {
            ResolvedGateUp::Split {
                gate: sw_gate,
                up: sw_up,
            }
        };
        let decode_views = match &sw_gate_up {
            ResolvedGateUp::Fused(gate_up) => ExpertViews::new(
                &gate_up.view(),
                &SwitchExpertWeights {
                    weight: &sw_down_w,
                    scales: &sw_down_s,
                    biases: sw_down_b.as_ref(),
                },
            )
            .with_context(|| format!("{prefix}: expert views for the decode kernels"))?,
            ResolvedGateUp::Split { .. } => None,
        };

        Ok(ResolvedMoeWeights {
            gate_w,
            gate_s,
            gate_b,
            gate_gs,
            gate_bits,
            sw_gate_up,
            sw_down_w,
            sw_down_s,
            sw_down_b,
            sw_gs,
            sw_bits,
            sw_mode,
            se_gate_w,
            se_gate_s,
            se_up_w,
            se_up_s,
            se_down_w,
            se_down_s,
            se_gate_b,
            se_up_b,
            se_down_b,
            se_gs,
            se_bits,
            se_mode,
            sg_w,
            sg_s,
            sg_b,
            sg_gs,
            sg_bits,
            top_k: cfg.num_experts_per_tok as i32,
            norm_topk_prob: cfg.norm_topk_prob,
            decode_kernels_ready: stack,
            decode_views,
        })
    }

    /// An affine checkpoint carries a `.biases` next to every `.scales`, and MLX refuses an
    /// affine `gather_qmm` without them. The loader used to read only `.weight` and `.scales`
    /// and hand `biases: None` to every expert, so an affine MoE died at its first prefill with
    /// a bare status code (`Qwen3.6-35B-A3B-MTPLX-Speed`).
    #[cfg(test)]
    mod affine_moe_loader_tests {
        use super::*;

        const PREFIX: &str = "language_model.model.layers.0.mlp";

        fn config(mode: &str) -> NativeModelConfig {
            let mut raw: serde_json::Value =
                serde_json::from_str(include_str!("../tests/fixtures/qwen3_5_moe_config.json"))
                    .expect("fixture parses");
            raw["quantization_config"] =
                serde_json::json!({ "mode": mode, "bits": 4, "group_size": 64 });
            serde_json::from_value(raw).expect("config parses")
        }

        /// One element per tensor: the loader clones handles and never reads a value. Biases are
        /// present only for the groups named in `biases_for`.
        fn bag(biases_for: &[&str]) -> NativeWeights {
            let mut tensors = HashMap::new();
            let mut put = |name: String| {
                tensors.insert(name, Array::from_slice(&[0.0f32], &[1]));
            };
            for gate in ["gate", "shared_expert_gate"] {
                for part in ["weight", "scales", "biases"] {
                    put(format!("{PREFIX}.{gate}.{part}"));
                }
            }
            for group in ["switch_mlp", "shared_expert"] {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    for part in ["weight", "scales"] {
                        put(format!("{PREFIX}.{group}.{proj}.{part}"));
                    }
                    if biases_for.contains(&group) {
                        put(format!("{PREFIX}.{group}.{proj}.biases"));
                    }
                }
            }
            NativeWeights { tensors }
        }

        #[test]
        fn affine_experts_keep_their_biases_and_meet_the_scales_dtype() {
            let weights = resolve_moe_layer(
                &bag(&["switch_mlp", "shared_expert"]),
                &config("affine"),
                0,
                false,
            )
            .expect("an affine layer with biases resolves");
            let view = weights.view();
            let GateUpWeights::Split { gate, up } = &view.switch_glu.gate_up else {
                panic!("an unfused layer keeps gate and up apart");
            };
            for proj in [gate, up, &view.switch_glu.down_proj] {
                assert!(
                    proj.biases.is_some(),
                    "an affine gather needs the experts' biases"
                );
            }
            assert!(view.shared_expert.gate_proj_b.is_some());
            assert!(view.shared_expert.up_proj_b.is_some());
            assert!(view.shared_expert.down_proj_b.is_some());
            assert!(
                view.experts_in_scale_dtype,
                "bf16 scales against f32 activations would be cast whole on every gather"
            );
        }

        #[test]
        fn affine_experts_without_biases_fail_at_load_not_at_the_first_prefill() {
            for (have, missing) in [
                (&["shared_expert"][..], "switch_mlp"),
                (&["switch_mlp"][..], "shared_expert"),
            ] {
                let err = resolve_moe_layer(&bag(have), &config("affine"), 0, false)
                    .err()
                    .expect("a layer without biases must be rejected");
                assert!(
                    err.to_string().contains(&format!(
                        "{missing} is affine-quantized but ships no .biases"
                    )),
                    "got: {err}"
                );
            }
        }

        #[test]
        fn mxfp4_experts_carry_no_biases_and_keep_the_activation_dtype() {
            let weights = resolve_moe_layer(&bag(&[]), &config("mxfp4"), 0, false)
                .expect("an mxfp4 layer needs no biases");
            let view = weights.view();
            let GateUpWeights::Split { up, .. } = &view.switch_glu.gate_up else {
                panic!("an unfused layer keeps gate and up apart");
            };
            assert!(up.biases.is_none());
            assert!(view.shared_expert.up_proj_b.is_none());
            assert!(!view.experts_in_scale_dtype);
        }

        /// A layer whose experts have real `[E, out, ..]` shapes, so they can be stacked.
        fn stackable_bag(mode: &str, group: i32) -> NativeWeights {
            const E: i32 = 3;
            const HIDDEN: i32 = 64;
            const INTER: i32 = 64;
            let affine = mode == "affine";
            let mut weights = bag(if affine {
                &["switch_mlp", "shared_expert"]
            } else {
                &[]
            });
            for (proj, out, inp) in [
                ("gate_proj", INTER, HIDDEN),
                ("up_proj", INTER, HIDDEN),
                ("down_proj", HIDDEN, INTER),
            ] {
                let values: Vec<f32> = (0..E * out * inp)
                    .map(|i| ((i * 37 + out * 11) % 101) as f32 / 50.0 - 1.0)
                    .collect();
                let w = Array::from_slice(&values, &[E, out, inp])
                    .as_dtype(mlx_rs::Dtype::Bfloat16)
                    .expect("bf16");
                let (wq, sc, bi) =
                    quantize_with_mode(&w, group, 4, if affine { MODE_AFFINE } else { MODE_MXFP4 })
                        .expect("quantize");
                let base = format!("{PREFIX}.switch_mlp.{proj}");
                weights.tensors.insert(format!("{base}.weight"), wq);
                weights.tensors.insert(format!("{base}.scales"), sc);
                if let Some(bi) = bi {
                    weights.tensors.insert(format!("{base}.biases"), bi);
                }
            }
            weights
        }

        fn config_with_group(mode: &str, group: usize) -> NativeModelConfig {
            let mut cfg = config(mode);
            if let Some(q) = cfg.quantization_config.as_mut() {
                q.group_size = group;
            }
            cfg
        }

        /// The stacked tensors hold the gate rows then the up rows of every expert, for
        /// both quantization modes.
        #[test]
        fn stacked_experts_are_the_gate_rows_then_the_up_rows() {
            for mode in ["affine", "mxfp4"] {
                let bag = stackable_bag(mode, 32);
                let cfg = config_with_group(mode, 32);
                let split = resolve_moe_layer(&bag, &cfg, 0, false).expect("split resolves");
                let ResolvedGateUp::Split { gate, up } = &split.sw_gate_up else {
                    panic!("{mode}: stacked without being asked");
                };
                let both = &fuse_expert_gate_up(gate, up).expect("stack");
                // Per expert `e`: the stacked rows are `gate[e]` followed by `up[e]`.
                let expert_rows = |a: &Array, e: usize| -> Vec<u8> {
                    let per_expert = a.shape()[1] as usize * a.shape()[2] as usize;
                    let all = a.as_dtype(mlx_rs::Dtype::Float32).expect("f32");
                    all.eval().expect("eval");
                    all.as_slice::<f32>()[e * per_expert..(e + 1) * per_expert]
                        .iter()
                        .flat_map(|v| v.to_bits().to_le_bytes())
                        .collect()
                };
                let mut tensors = vec![
                    (&both.weight, &gate.weight, &up.weight),
                    (&both.scales, &gate.scales, &up.scales),
                ];
                if let (Some(b), Some(g), Some(u)) = (&both.biases, &gate.biases, &up.biases) {
                    tensors.push((b, g, u));
                }
                for (stacked, g, u) in tensors {
                    assert_eq!(stacked.shape()[1], g.shape()[1] + u.shape()[1], "{mode}");
                    for e in 0..stacked.shape()[0] as usize {
                        let expect: Vec<u8> = [expert_rows(g, e), expert_rows(u, e)].concat();
                        assert_eq!(
                            expert_rows(stacked, e),
                            expect,
                            "{mode}: expert {e} is not [gate rows; up rows]"
                        );
                    }
                }
                assert_eq!(both.biases.is_some(), mode == "affine");
            }
        }

        /// A layer is stacked only when something reads the stack: the decode kernels read affine
        /// 4-bit group-64 experts, so an mxfp4 or group-32 layer would only pay the load time.
        #[test]
        fn only_layers_the_decode_kernels_can_read_are_stacked() {
            // Without the stack-everything flag the equivalence matrix may turn on.
            fuse_moe_gate_up::with(false, || {
                let stacked = |mode: &str, group: i32, requested: bool| {
                    let resolved = resolve_moe_layer(
                        &stackable_bag(mode, group),
                        &config_with_group(mode, group as usize),
                        0,
                        requested,
                    )
                    .expect("resolves");
                    let is_stack = matches!(resolved.sw_gate_up, ResolvedGateUp::Fused(_));
                    assert_eq!(resolved.decode_kernels_ready, is_stack, "{mode} g{group}");
                    is_stack
                };
                assert!(
                    stacked("affine", 64, true),
                    "affine 4-bit group 64 is what the kernels read"
                );
                assert!(!stacked("affine", 64, false), "nothing asked for a stack");
                assert!(
                    !stacked("affine", 32, true),
                    "the kernels are written for group 64"
                );
                assert!(
                    !stacked("mxfp4", 32, true),
                    "the kernels read affine experts"
                );
            });
        }

        #[test]
        fn dropping_the_separate_experts_leaves_the_stacked_ones() {
            let mut bag = stackable_bag("mxfp4", 32);
            let down = format!("{PREFIX}.switch_mlp.down_proj.weight");
            bag.release_expert_gate_up();
            assert!(bag.keys().all(|k| !k.contains("switch_mlp.gate_proj")));
            assert!(bag.keys().all(|k| !k.contains("switch_mlp.up_proj")));
            assert!(bag.get(&down).is_some(), "down_proj must stay");
            assert!(bag.keys().any(|k| k.contains("shared_expert.gate_proj")));
        }
    }

    // ───────────────────────── model handle ─────────────────────────

    /// Fully loaded Qwen3.5-MoE model handle. Holds the validated config and
    /// the sanitized weight bag. Stateless w.r.t. inference — per-sequence
    /// state lives in [`NativePromptCache`].
    /// Layer-A wrapper-alloc reduction (2026-05-03): per-model cache of
    /// constants that the linear-attn forward path was creating per-call,
    /// per-layer, per-step. With 30 linear-attn layers + ~120 quant calls
    /// per step, the per-step heat budget on `MetalAllocator::malloc` and
    /// `BufferCache::release_cached_buffers` was dominant per the prior
    /// session's symbol diff. These four fields short-circuit:
    ///   * `ones_w_dn`     — rms_norm weight ones([dn]), 30 callsites/step
    ///   * `scale_q`       — Array::from_f32(inv_scale^2), 30 callsites/step
    ///   * `scale_k`       — Array::from_f32(inv_scale), 30 callsites/step
    ///   * `keep_indices_decode` — Array::from_slice for s=1 decode regime,
    ///     30 callsites/step (prefill keeps dynamic path since `s` varies)
    ///     Total: ~120 allocs/step → 0 (cached refs).
    ///
    /// **WASH at 35B server long-prompt n=5 A/B (2026-05-03)**: A_off
    /// 169.71 vs B_reuse_on 168.61 tok/s = Δ -0.6% σ -1.35 (within noise).
    /// 32-step PyO3 golden bit-identical PASS both gate states. Apple's
    /// allocator handles ~120 small allocs/step (≈ 2.9 KB) via TLS thread
    /// caches, putting the wallclock cost below noise. The 11.6pp Native
    /// vs PyO3 gap is in LARGER allocations (KV concat, conv_state buffer,
    /// hidden state intermediates) that this lever does not touch.
    /// Infra preserved as **opt-in** for future re-test if the allocator
    /// pattern shifts.
    struct LinearAttnConstants {
        ones_w_dn: Array,
        scale_q: Array,
        scale_k: Array,
        /// Pre-scaled rms_norm weights: `ones([dn]) * scale_q` (resp. scale_k).
        /// Folds the post-rms_norm `multiply(scale_q)` into rms_norm's weight
        /// argument — bit-identical (`(x/rms) * (ones*s) == ((x/rms)*ones) * s`)
        /// — saves 2 multiply ops per linear-attn layer × 21 layers = 42 ops/step.
        /// Identified via op-by-op forward divergence audit 2026-05-11.
        scaled_w_q_dn: Array,
        scaled_w_k_dn: Array,
        keep_indices_decode: Array,
    }

    impl LinearAttnConstants {
        fn arrays(&self) -> [&Array; 6] {
            let Self {
                ones_w_dn,
                scale_q,
                scale_k,
                scaled_w_q_dn,
                scaled_w_k_dn,
                keep_indices_decode,
            } = self;
            [
                ones_w_dn,
                scale_q,
                scale_k,
                scaled_w_q_dn,
                scaled_w_k_dn,
                keep_indices_decode,
            ]
        }

        fn from_config(cfg: &NativeTextConfig) -> Result<Self> {
            let dn = cfg.linear_key_head_dim as i32;
            let kernel_size = cfg.linear_conv_kernel_dim as i32;
            let n_keep = kernel_size - 1;
            if dn <= 0 || n_keep <= 0 {
                return Err(anyhow!(
                    "LinearAttnConstants: invalid dims dn={dn}, n_keep={n_keep}"
                ));
            }
            let inv_scale = (dn as f32).powf(-0.5);
            let ones_w_dn = mlx_rs::ops::ones::<f32>(&[dn])
                .context("LinearAttnConstants: ones([dn]) failed")?;
            let scale_q = Array::from_f32(inv_scale * inv_scale);
            let scale_k = Array::from_f32(inv_scale);
            // Pre-multiply ones × scale to absorb the scale into rms_norm weight.
            // Eval immediately so the constants materialize once and the multiply
            // op does NOT count toward decode_step op count.
            let scaled_w_q_dn = mlx_rs::ops::multiply(&ones_w_dn, &scale_q)
                .context("LinearAttnConstants: ones × scale_q failed")?;
            scaled_w_q_dn
                .eval()
                .context("LinearAttnConstants: eval(scaled_w_q) failed")?;
            let scaled_w_k_dn = mlx_rs::ops::multiply(&ones_w_dn, &scale_k)
                .context("LinearAttnConstants: ones × scale_k failed")?;
            scaled_w_k_dn
                .eval()
                .context("LinearAttnConstants: eval(scaled_w_k) failed")?;
            // Decode regime (s=1, the dominant per-step path):
            // keep_indices = (s..s+n_keep).collect() = [1, 2, ..., n_keep].
            // Prefill (s>>1) needs a dynamic path; this cache only covers
            // the decode hot path.
            let keep_indices: Vec<i32> = (1..=n_keep).collect();
            let keep_indices_decode = Array::from_slice(&keep_indices, &[n_keep]);
            Ok(Self {
                ones_w_dn,
                scale_q,
                scale_k,
                scaled_w_q_dn,
                scaled_w_k_dn,
                keep_indices_decode,
            })
        }
    }

    // Returns true when wrapper-alloc reduction lever is on.
    // **Default ON 2026-05-11** — required by linear_attn_scale_fuse (default ON);
    // pairs with that lever to produce the -0.315ms WIN at t=-3.33σ.
    // Cached LinearAttnConstants (ones_w + scale_q/k + keep_indices + scaled_w_q/k).
    // Bit-identical to per-call construction (same dtype/shape/value).
    // Opt out with `LUMEN_NATIVE_ALLOC_REUSE=0`.
    lumen_flags::flag! {
        /// Reuse per-layer scratch allocations across decode steps instead of
        /// reallocating. Default ON (LANDED 2026-05-11). Prerequisite for
        /// `LUMEN_NATIVE_LINEAR_ATTN_SCALE_FUSE` (the fused-weight constants
        /// live in the reused `LinearAttnConstants`).
        pub(crate) alloc_reuse {
            env: "LUMEN_NATIVE_ALLOC_REUSE",
            default: true,
            kind: Optimization,
        }
    }

    fn alloc_reuse_enabled() -> bool {
        alloc_reuse::get()
    }

    // Linear-attn scale fuse: absorb `scale_q/k` into rms_norm weight.
    // **Default ON 2026-05-11** — thermal-clean A/B (n=10, STEPS=100) confirmed
    // Δ=-0.315ms, Welch t=-3.33σ WIN. Closes 51% of remaining decode gap;
    // Native (14.075ms) vs PyO3 (13.913ms) = 1.16% slower (was 2.4%).
    // Only active when `alloc_reuse_enabled()` is also true (the fused-weight
    // constants live in `LinearAttnConstants`). Opt out with
    // `LUMEN_NATIVE_LINEAR_ATTN_SCALE_FUSE=0`.
    // Identified via op-by-op forward divergence audit 2026-05-11 — 42 ops/step
    // removed (highest single divergence). Bit-identical by linearity of rms_norm
    // weight scaling.
    lumen_flags::flag! {
        /// Absorb `scale_q/k` into the rms_norm weight (bit-identical by
        /// linearity of rms_norm weight scaling). Default ON 2026-05-11:
        /// thermal-clean A/B (n=10, STEPS=100) Δ=−0.315 ms, Welch t=−3.33σ.
        /// Only active when `LUMEN_NATIVE_ALLOC_REUSE` is also on.
        pub(crate) linear_attn_scale_fuse {
            env: "LUMEN_NATIVE_LINEAR_ATTN_SCALE_FUSE",
            default: true,
            kind: Optimization,
        }
    }

    fn linear_attn_scale_fuse_enabled() -> bool {
        linear_attn_scale_fuse::get()
    }

    // Divergence #4: conv-state advance via `slice` (mlx_slice view/copy)
    // instead of `take_axis` (gather kernel). Mirrors Python
    // `mx.contiguous(conv_input[:, -n_keep:, :])`. Bit-identical for s==1
    // decode regime — same indices `[s, s+1, ..., total_len-1]` but cheaper
    // Metal kernel. Opt out with `LUMEN_NATIVE_CONV_SLICE=0`.
    lumen_flags::flag! {
        /// Conv-state advance via `slice` (view/copy) instead of `take_axis`
        /// (gather kernel). Bit-identical for the s==1 decode regime — same
        /// indices, cheaper Metal kernel. Default OFF (A/B WASH).
        pub(crate) conv_slice {
            env: "LUMEN_NATIVE_CONV_SLICE",
            default: false,
            kind: Optimization,
        }
    }

    fn conv_slice_enabled() -> bool {
        conv_slice::get()
    }

    /// PROBE (timing only, NOT correct — `LUMEN_PROBE_SKIP_LINCOMPUTE=1`):
    /// gate-0 of the fused linear-attn kernel build. When set, the decode (s=1)
    /// linear-attn path SKIPS the entire non-matmul chain (conv1d, silu, split,
    /// q/k rms_norm, sigmoid, compute_g, the SSM Metal kernel, rms_norm_gated)
    /// and feeds a cheap value-slice of `mixed_qkv` straight into out_proj.
    /// in_proj + out_proj (the BW-bound matmuls) and the cache `advance` are
    /// kept so step timing stays realistic. Output is garbage — this measures
    /// ONLY how many ms the linear-attn non-matmul compute actually costs in the
    /// real pipeline, i.e. the upper bound on the fused-kernel payoff. If the
    /// step drops a lot → launch-latency bound → fuse. If barely → abort build.
    fn probe_skip_lincompute() -> bool {
        std::env::var("LUMEN_PROBE_SKIP_LINCOMPUTE")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    /// Whether any `LUMEN_PROBE_ABLATE` stage is set (its runs never stop at EOS).
    fn probe_ablate_set() -> bool {
        static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CELL.get_or_init(|| {
            std::env::var("LUMEN_PROBE_ABLATE")
                .is_ok_and(|v| v.split(',').any(|p| !p.trim().is_empty()))
        })
    }

    /// Stages `LUMEN_PROBE_ABLATE` removes from every single-token (decode) forward.
    #[derive(Clone, Copy, Default)]
    struct Ablate {
        gdn: bool,
        attn: bool,
        moe: bool,
        lm_head: bool,
        /// Inside a linear-attention block: the conv + silu + split + q/k norm chain, replaced by
        /// plain slices of the in-projection.
        gdn_conv: bool,
        /// `sigmoid(b)` and `compute_g`, replaced by the raw `b` and `a` projections.
        gdn_gates: bool,
        /// The gated-delta recurrence kernel, replaced by `v` and the unchanged state.
        gdn_ssm: bool,
        /// The gated RMS norm, replaced by `out * z`.
        gdn_norm: bool,
        /// The four in-projections and the out-projection, replaced by the layer input (or the
        /// gated output) cut or tiled to each one's width (a copy for the two wider than it).
        gdn_proj: bool,
        /// Inside a full-attention block: the q/k/v projections, replaced by the layer input cut
        /// or tiled to each projection's width (at most one copy for q).
        attn_proj: bool,
        /// The per-head q and k RMS norms, replaced by the unnormalised views.
        attn_norm: bool,
        /// RoPE on q and k, replaced by the unrotated views.
        attn_rope: bool,
        /// The KV cache append: attention reads only the new token's own K and V.
        attn_cache: bool,
        /// The SDPA kernel, replaced by two tiny adds that still read the last cached K and V (so
        /// the cache append is not pruned from the graph).
        attn_sdpa: bool,
        /// `sigmoid(gate) * attention`, replaced by the attention output.
        attn_gate: bool,
        /// The output projection, replaced by zero times a view of the first `hidden` gated
        /// columns (one elementwise op; unzeroed, the model hits EOS within a few tokens).
        attn_oproj: bool,
    }

    /// PROBE (timing only, NOT correct — `LUMEN_PROBE_ABLATE=gdn,attn,moe,lm_head`, any subset):
    /// replaces a stage of each decode step with a stand-in that costs one elementwise op, so the
    /// step time that remains is the real pipelined decode without that stage. The linear-attention
    /// block (`gdn`), the full-attention block (`attn`) and the MoE block (`moe`) become
    /// `0 * their input` (the layer's norms stay, as does everything that feeds the next stage);
    /// `lm_head` becomes a broadcast of the normed hidden state's sum over the vocabulary, which
    /// still depends on every layer. The output is garbage and prefill is untouched. The drop in
    /// ms/token against the unablated run is that stage's whole cost in the pipeline: bytes,
    /// dispatches and their gaps together, which a per-stage `eval` timing cannot show.
    ///
    /// Inside the linear-attention block, `gdn_conv`, `gdn_gates`, `gdn_ssm` and `gdn_norm` remove
    /// one sub-stage each. Their stand-ins only slice or multiply, so removing one does not prune
    /// the work that feeds another; to price the recurrence kernel alone, remove `gdn_conv` and
    /// `gdn_gates` too (their stand-ins are views) and compare with those two alone.
    ///
    /// Inside the full-attention block, `attn_proj`, `attn_norm`, `attn_rope`, `attn_cache`,
    /// `attn_sdpa`, `attn_gate` and `attn_oproj` do the same for the seven stages between the
    /// layer input and output. Each stand-in is a view, one tiny elementwise op, or (q's tiled
    /// input under `attn_proj`) one copy, so a stage's drop is slightly under its true cost.
    /// `attn_cache` also shortens what the SDPA reads to one key, and `attn_sdpa` keeps the cache
    /// append alive through two adds on the last cached key and value, so price the SDPA kernel
    /// with `attn_sdpa` and the append with `attn_cache` minus the SDPA's length-dependent part.
    fn probe_ablate() -> Ablate {
        static CELL: std::sync::OnceLock<Ablate> = std::sync::OnceLock::new();
        *CELL.get_or_init(|| {
            let v = std::env::var("LUMEN_PROBE_ABLATE").unwrap_or_default();
            let has = |k: &str| v.split(',').any(|p| p.trim() == k);
            Ablate {
                gdn: has("gdn"),
                attn: has("attn"),
                moe: has("moe"),
                lm_head: has("lm_head"),
                gdn_conv: has("gdn_conv"),
                gdn_gates: has("gdn_gates"),
                gdn_ssm: has("gdn_ssm"),
                gdn_norm: has("gdn_norm"),
                gdn_proj: has("gdn_proj"),
                attn_proj: has("attn_proj"),
                attn_norm: has("attn_norm"),
                attn_rope: has("attn_rope"),
                attn_cache: has("attn_cache"),
                attn_sdpa: has("attn_sdpa"),
                attn_gate: has("attn_gate"),
                attn_oproj: has("attn_oproj"),
            }
        })
    }

    /// The `Ablate` for a forward of `tokens` tokens: decode steps only, like every stage probe.
    fn probe_ablate_for(tokens: i32) -> Ablate {
        if tokens == 1 {
            probe_ablate()
        } else {
            Ablate::default()
        }
    }

    /// Stand-in for a projection's output under `attn_proj`: the input `[B, L, hidden]` tiled
    /// along the last axis and cut to `width` columns. A cut is a view; a tile is one copy.
    fn probe_projection_stand_in(x: &Array, width: i32) -> Result<Array> {
        use mlx_rs::ops::indexing::TryIndexOp;
        let hidden = x.shape()[x.ndim() - 1];
        let tiled = if width > hidden {
            let copies = vec![x; ((width + hidden - 1) / hidden) as usize];
            mlx_rs::ops::concatenate(&copies, -1)
                .context("probe attn_proj: tile the layer input")?
        } else {
            x.clone()
        };
        tiled
            .try_index((.., .., 0..width))
            .context("probe attn_proj: cut the layer input")
    }

    /// PROBE (timing only — `LUMEN_PROBE_SKIP_INPROJ_SMALL=1`, requires
    /// LINCOMPUTE skip too): gate-0 of lever A (in_proj concat). Skips the 3
    /// SMALL in_proj matmuls (z/b/a) and keeps only in_proj_qkv. Combined with
    /// the lincompute probe (which returns early using only mixed_qkv), the A/B
    /// delta vs lincompute-alone = the real cost of the 3 small-matmul launches,
    /// i.e. the upper bound on the in_proj-concat payoff.
    fn probe_skip_inproj_small() -> bool {
        std::env::var("LUMEN_PROBE_SKIP_INPROJ_SMALL")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    // Fuse everything a decode or verify linear-attention layer does between its in-projections
    // and the recurrence into ONE Metal kernel (`linattn_prework_fused`): the conv window over the
    // cached state and the new inputs, SiLU, the q/k/v split, the per-head q/k RMSNorm, the next
    // conv state, and the two gates. Only valid on the scale-fused alloc-reuse path (it consumes
    // the pre-scaled rms_norm weights `scaled_w_q_dn`/`scaled_w_k_dn`).
    lumen_flags::flag! {
        /// One kernel for the linear-attention prework of a decode token or an MTP verify: eight
        /// dependent dispatches (concat, slice, conv1d, SiLU, two RMS norms, sigmoid, compiled
        /// `compute_g`) become one.
        ///
        /// Bit-identical to the composed ops in f32, the dtype the model runs this in: the kernel
        /// repeats MLX's own sums in MLX's own order (its `Sigmoid` for SiLU, `rms_single_row`
        /// for the norm, `precise::rsqrt`, `LogAddExp` for the softplus of `compute_g`), and the
        /// tests compare bits at the A3B shape, one token and several. M3 Max, ABBA over four runs
        /// each, generated text byte-identical with the flag on and off: Qwen3.6-35B-A3B affine
        /// 10.5 -> 10.1 ms/token, A3B mxfp4 11.2 -> 10.4, Qwen3.5-9B 27.9 -> 27.3, Qwen3.6-27B
        /// 67 -> 63. Forwards of up to [`PREWORK_MAX_TOKENS`] tokens take it (not prefill, not
        /// under the timing probes). Default on; `=0` restores the composed ops.
        pub(crate) fuse_linattn_in {
            env: "LUMEN_NATIVE_FUSE_LINATTN_IN",
            default: true,
            kind: Optimization,
        }
    }

    fn fuse_linattn_in_enabled() -> bool {
        fuse_linattn_in::get()
    }

    lumen_flags::flag! {
        /// Greedy MTP drafts read a 4-bit copy of an lm_head stored at more bits. A draft reads
        /// the whole lm_head for one row, so at 8 bits it reads twice the bytes it needs: the
        /// head's argmax only proposes, and the trunk's verify, which keeps the stored lm_head,
        /// decides every token. Output-identical; acceptance is the only thing a coarser head
        /// can cost. Costs the copy's memory (half the stored lm_head) while MTP is on.
        ///
        /// Default off: it pays only when cycles draft two or more. Qwen3.8-27B-MTPLX (8-bit
        /// lm_head, +0.72 GB), M3 Max, greedy, text identical: in-process cycles at one draft
        /// 83.7 -> 83.0 ms (one draft runs while the host builds the verify graph, so its lm_head
        /// is hidden), two 107.6 -> 102.5, three 131.5 -> 125.1, acceptance unchanged on that
        /// prompt; server chat at two drafts 44.3 -> 43.3 ms/token with acceptance 0.665 ->
        /// 0.637, but with the draft count chosen per cycle (the default) 44.6 -> 45.3, inside
        /// the runs' spread.
        pub(crate) mtp_coarse_head {
            env: "LUMEN_MTP_COARSE_HEAD",
            default: false,
            kind: Optimization,
        }
    }

    /// A 4-bit copy of `lm` at its group size, built a slab of rows at a time so the
    /// dequantized weights never exist whole. `None` when `lm` is already at 4 bits or fewer, or
    /// not affine.
    fn coarse_lm_head(lm: &ResolvedLinear) -> Result<Option<ResolvedLinear>> {
        use mlx_rs::ops::indexing::TryIndexOp;
        const BITS: i32 = 4;
        // A bf16 slab of this many rows is what building the copy adds to the peak.
        const SLAB: i32 = 16384;
        if lm.bits <= BITS || lm.mode != MODE_AFFINE {
            return Ok(None);
        }
        let rows = lm.weight.shape()[0];
        let (mut ws, mut ss, mut bs) = (Vec::new(), Vec::new(), Vec::new());
        for start in (0..rows).step_by(SLAB as usize) {
            let end = (start + SLAB).min(rows);
            let slab = |a: &Array| a.try_index(start..end);
            let biases = lm.biases.as_ref().map(slab).transpose()?;
            let w = dequantize_with_mode(
                &slab(&lm.weight)?,
                &slab(&lm.scales)?,
                biases.as_ref(),
                lm.group_size,
                lm.bits,
                lm.mode,
            )
            .and_then(|w| Ok(w.as_dtype(mlx_rs::Dtype::Bfloat16)?))
            .context("coarse lm_head: dequantize a slab")?;
            let (w, s, b) = quantize_with_mode(&w, lm.group_size, BITS, MODE_AFFINE)
                .context("coarse lm_head: quantize a slab")?;
            let b = b.ok_or_else(|| anyhow!("coarse lm_head: affine quantize gave no biases"))?;
            mlx_rs::transforms::eval([&w, &s, &b]).context("coarse lm_head: evaluate a slab")?;
            ws.push(w);
            ss.push(s);
            bs.push(b);
        }
        let whole = |parts: &[Array]| mlx_rs::ops::concatenate(parts, 0);
        let (weight, scales, biases) = (whole(&ws)?, whole(&ss)?, whole(&bs)?);
        mlx_rs::transforms::eval([&weight, &scales, &biases])
            .context("coarse lm_head: join the slabs")?;
        Ok(Some(ResolvedLinear {
            weight,
            scales,
            biases: Some(biases),
            group_size: lm.group_size,
            bits: BITS,
            mode: MODE_AFFINE,
        }))
    }

    /// The widest forward the fused prework takes: an MTP verify of the deepest exact draft. The
    /// kernel is measured at these widths only; a prefill chunk keeps the composed ops.
    const PREWORK_MAX_TOKENS: i32 = crate::mtp_depth::MAX_EXACT_DRAFTS as i32 + 1;

    /// Output of one MTP speculative step on the Qwen3.5/3.6 trunk.
    ///
    /// `committed`: tokens the caller should append to its generation stream.
    ///   Layout `[next_token, accepted_drafts.., correction_token]`. Length =
    ///   `1 + n_accepted + 1`. The LAST element is the token that must be
    ///   passed as `committed_token` to the next `mtp_step()` call (the
    ///   correction on partial reject or the bonus on full accept — neither
    ///   is in the trunk cache yet).
    /// `n_attempted = n_draft` (drafter proposals).
    /// `n_accepted` = drafts that matched the trunk's verify prediction.
    #[derive(Debug, Clone)]
    pub struct MtpStepOutput {
        pub committed: Vec<u32>,
        pub n_attempted: usize,
        pub n_accepted: usize,
    }

    /// What the MTP head has seen of one sequence. Its attention cache holds one entry per
    /// committed pair (trunk hidden `h_j`, token `x_{j+1}`) for `j` in `start .. start +
    /// kv.offset()`; `pending` holds the trunk hidden rows after those, whose pairs enter with
    /// the next fold. The 1-forward cycle folds them together with its lead token (the fold's
    /// last row is the first draft), drafts the rest on a tail it then cuts off, and leaves the
    /// verify's accepted rows pending; a prefill folds its prompt chunk by chunk.
    ///
    /// Positions only have to line up: a fold that does not continue the cache restarts it
    /// there, which costs acceptance and nothing else.
    #[derive(Default)]
    pub struct MtpHistory {
        pub(crate) kv: NativeKvCache,
        start: usize,
        pending: Option<MtpPending>,
    }

    /// Trunk hidden rows of positions `pos .. pos + n` (`rows`, `[1, n, hidden]`) and the tokens
    /// at `pos + 1 .. pos + n`: the next token of every row but the last, which is the next lead.
    #[derive(Clone)]
    pub(crate) struct MtpPending {
        rows: Array,
        tokens: Vec<u32>,
        pos: usize,
    }

    impl MtpPending {
        /// The position of the token after the last row.
        fn end(&self) -> usize {
            self.pos + self.tokens.len() + 1
        }

        /// The last row alone.
        fn last(self) -> Result<Self> {
            let n = self.tokens.len() as i32;
            let rows = if n > 0 {
                self.rows
                    .take_axis(Array::from_slice(&[n], &[1]), 1)
                    .context("mtp history: last pending row")?
            } else {
                self.rows
            };
            Ok(Self {
                rows,
                tokens: Vec::new(),
                pos: self.pos + n as usize,
            })
        }
    }

    /// Where an [`MtpHistory`] stood, to return to with a sequence's rollback point.
    #[derive(Clone)]
    pub(crate) struct MtpMark {
        start: usize,
        folded: usize,
        pending: Option<MtpPending>,
    }

    impl MtpHistory {
        pub fn new() -> Self {
            Self::default()
        }

        /// The position whose pair the cache takes next.
        fn frontier(&self) -> usize {
            self.start + self.kv.offset()
        }

        pub(crate) fn clear(&mut self) {
            self.kv.clear();
            self.start = 0;
            self.pending = None;
        }

        /// Make the pair of position `pos` the cache's next entry, emptying it if it is not.
        fn restart_at(&mut self, pos: usize) {
            if self.frontier() != pos || self.kv.offset() == 0 {
                self.kv.clear();
                self.start = pos;
            }
        }

        /// The pending rows whose last is the predecessor of the token at `next`, with the cache
        /// made to continue at their first; `None` if what is pending does not end there.
        fn take_pending_for(&mut self, next: usize) -> Option<MtpPending> {
            let pending = self.pending.take().filter(|p| p.end() == next)?;
            self.restart_at(pending.pos);
            Some(pending)
        }

        pub(crate) fn mark(&self) -> MtpMark {
            MtpMark {
                start: self.start,
                folded: self.kv.offset(),
                pending: self.pending.clone(),
            }
        }

        /// Back to `mark`: the cache keeps what it held then, if it still holds it.
        pub(crate) fn restore(&mut self, mark: &MtpMark) -> Result<()> {
            if self.start != mark.start || self.kv.offset() < mark.folded {
                self.clear();
                return Ok(());
            }
            self.kv.truncate_to(mark.folded)?;
            self.pending = mark.pending.clone();
            Ok(())
        }
    }

    pub struct NativeQwen3_5MoeModel {
        config: NativeModelConfig,
        weights: NativeWeights,
        is_linear_per_layer: Vec<bool>,
        // D1 — pre-resolved per-layer weight handles. Built once at load()
        // time so the forward path skips the HashMap+format!() chain.
        layer_weights: Vec<LayerWeights>,
        // Layer-A — per-model cache of linear-attn forward-path constants.
        // See LinearAttnConstants doc comment.
        linear_attn_constants: LinearAttnConstants,
        embed_weight: Array,
        embed_scales: Array,
        // Affine embed (9B/27B) ships per-row biases; mxfp4 (35B) has none.
        embed_biases: Option<Array>,
        embed_group: i32,
        embed_bits: i32,
        embed_mode: &'static CStr,
        final_norm_weight: Array,
        // None when `tie_word_embeddings = true` — then we fold the embed
        // tensors into the lm_head matmul via the existing tied path.
        lm_head: Option<ResolvedLinear>,
        // precomputed RoPE inverse-frequency table.
        // Same model shares one (head_dim, rope_theta, partial_rotary_factor)
        // tuple across all full-attention layers, so one Array suffices.
        // Forwarded to MLX's `fast::rope(freqs=...)` when
        // `LUMEN_QWEN35_ROPE_PRECOMPUTE_FREQS=1` is set. Default-off opt-in.
        const_rope_freqs: Array,
        // Routed experts served from a slot pool read off SSD instead of held
        // in memory (task 023). `None` is the resident model, unchanged.
        offload: Option<crate::offload::MoeOffload>,
        // MTP (Multi-Token Prediction) speculative-decode head. `None` until
        // `try_enable_mtp(block)` is called post-load. The block exposes
        // `forward()` consuming (embeds, h_pre, mtp_kv, ...) — see
        // `qwen3_5_mtp::Qwen35MtpBlock`.
        mtp: Option<Qwen35MtpBlock>,
        // The lm_head greedy MTP drafts read when it is not the trunk's: a 4-bit copy of a wider
        // one (`mtp_coarse_head`). Built by `try_enable_mtp`.
        mtp_draft_lm_head: Option<ResolvedLinear>,
        // Last-hidden capture slot — written by `forward_impl` at the end of
        // the layer loop (post-MLP residual, pre-final-norm) when
        // `mtp_capture_enabled` is set. Read once per `mtp_step` via
        // `take_captured_h()` and reset to `None`. Shape `[1, L, hidden]`
        // matches the MTP block's `h_pre` input contract.
        mtp_capture_slot: Mutex<Option<Array>>,
        mtp_capture_enabled: AtomicBool,
        // Capture-commit (O(1) speculative rollback): when enabled during the
        // verify forward, each GDN/linear-attn layer pushes
        // (layer_idx, state_per_pos [B,s,nv,dv,dn], conv_input [B,n_keep+s,conv_dim])
        // so Step E can index-select the accepted-prefix SSM+conv state instead
        // of the O(D) full-trunk replay. Drained by `take_ssm_captures()`.
        ssm_capture_slot: Mutex<Vec<(usize, Array, Array)>>,
        ssm_capture_enabled: AtomicBool,
        /// Image encoder. `Some` only when `LUMEN_VISION=1` **and** the
        /// checkpoint still carries `vision_tower.*` weights. `None` leaves the
        /// text path byte-for-byte unchanged, memory footprint included.
        vision: Option<crate::qwen36_vision::NativeQwen36VisionTower>,
    }

    use crate::vision_splice::tower::vision_enabled;

    /// Post-projection / post-RoPE intermediates shared by the plain and
    /// TurboQuant full-attention cores (`full_attn_qkv_rope` output).
    struct FullAttnQkv {
        q_rope: Array,
        k_rope: Array,
        v_t: Array,
        gate: Array,
        scale: f32,
        b: i32,
        l: i32,
        num_heads: i32,
        head_dim: i32,
    }

    /// Pre-RoPE full-attn projection output (Phase 1b Stage 1). Holds the
    /// post-projection, post-per-head-RMSNorm, post-transpose Q/K/V + gate —
    /// everything `full_attn_qkv_rope` produces *before* applying RoPE. The
    /// batched decode path computes this once over `[N,1,hidden]` (amortizing
    /// the weight-bound q/k/v projections) then applies RoPE + SDPA per seq
    /// (each at its own cache offset). `rope_dim`/`base_theta` are carried so the
    /// per-seq RoPE can be applied downstream.
    struct FullAttnProj {
        queries_t: Array,
        k_t: Array,
        v_t: Array,
        gate: Array,
        scale: f32,
        b: i32,
        l: i32,
        num_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        base_theta: f32,
    }

    /// `LUMEN_MOE_EXPERT_CACHE_GB`: unset, empty or `0` keeps every routed
    /// expert in memory (the resident model). A positive number serves them from
    /// an SSD-backed slot pool holding about that many GB (task 023). Anything
    /// else is an error, not a silent fallback to the resident model: a typo
    /// there would load 17 GB the user meant to avoid.
    fn expert_cache_bytes_from_env() -> Result<Option<u64>> {
        let Ok(raw) = std::env::var("LUMEN_MOE_EXPERT_CACHE_GB") else {
            return Ok(None);
        };
        let raw = raw.trim();
        if raw.is_empty() {
            return Ok(None);
        }
        let gb: f64 = raw
            .parse()
            .ok()
            .filter(|g: &f64| g.is_finite() && *g >= 0.0)
            .ok_or_else(|| anyhow!("LUMEN_MOE_EXPERT_CACHE_GB={raw:?} is not a number of GB"))?;
        Ok((gb > 0.0).then_some((gb * 1e9) as u64))
    }

    impl NativeQwen3_5MoeModel {
        /// Load + validate a checkpoint laid out as a directory containing
        /// `config.json` and one or more `*.safetensors` shards.
        pub fn load(model_dir: &Path) -> Result<Self> {
            Self::load_with_offload(model_dir, expert_cache_bytes_from_env()?)
        }

        /// [`Self::load`] with the routed experts served from an SSD-backed slot
        /// pool of about `expert_budget_bytes` instead of held in memory
        /// (`None`: the resident model). Output is the same either way; only
        /// memory and speed differ.
        pub fn load_with_offload(
            model_dir: &Path,
            expert_budget_bytes: Option<u64>,
        ) -> Result<Self> {
            if !model_dir.is_dir() {
                return Err(anyhow!(
                    "model dir {} does not exist or is not a directory",
                    model_dir.display()
                ));
            }
            let config_path = model_dir.join("config.json");
            let config = NativeModelConfig::load(&config_path)?;
            // Family validator: accepts MoE (35B-A3B) and Dense (9B/27B), and
            // affine/mxfp4/nvfp4 quant. Returns which per-layer MLP to build.
            let mlp_kind = config.validate_qwen3_5_family()?;
            if expert_budget_bytes.is_some() && mlp_kind != MlpKind::Moe {
                return Err(anyhow!(
                    "expert offload needs a mixture-of-experts checkpoint; {} is dense",
                    model_dir.display()
                ));
            }

            let mut weights = NativeWeights::load_dir(model_dir)?;

            // Build the image tower from the raw bag — `sanitize()` drops every
            // `vision_tower.*` / `model.visual.*` entry on the next line.
            let vision = if vision_enabled() {
                match config.vision_config.clone() {
                    Some(vcfg) if weights.get("vision_tower.pos_embed.weight").is_some() => {
                        let tower = crate::qwen36_vision::NativeQwen36VisionTower::load(
                            weights.tensors(),
                            vcfg,
                        )
                        .context("load Qwen 3.6 vision tower")?;
                        // Read on the loading thread: a lazy weight carries the loader's CPU
                        // stream, which the thread that serves a request does not have ("There is
                        // no Stream(cpu, 0) in current thread" on the first image). The trunk's
                        // are read at the end of the start-up, by the warm-up or `read_weights`.
                        mlx_rs::transforms::eval(tower.weights())
                            .context("read the Qwen 3.6 vision tower")?;
                        Some(tower)
                    }
                    Some(_) => {
                        eprintln!(
                            "[vision] LUMEN_VISION=1 but {} ships no vision_tower.* weights \
                             (text-only conversion) — image input stays disabled",
                            model_dir.display()
                        );
                        None
                    }
                    None => {
                        eprintln!(
                            "[vision] LUMEN_VISION=1 but config.json has no vision_config \
                             — image input stays disabled"
                        );
                        None
                    }
                }
            } else {
                None
            };

            weights.sanitize()?;

            let is_linear_per_layer = config.text_config.is_linear_per_layer();

            // The bank serves gate and up as separate pools and never loads the stacked
            // tensors, so a stacked copy would only be built to sit unused.
            let fuse_experts = (fuse_moe_gate_up::get() || fused_moe_decode::get())
                && expert_budget_bytes.is_none();

            // D1 — resolve per-layer weight handles once.
            let num_layers = config.text_config.num_hidden_layers;
            let mut layer_weights = Vec::with_capacity(num_layers);
            for (layer_idx, &is_linear) in is_linear_per_layer.iter().enumerate() {
                let attn = if is_linear {
                    AttnLayerWeights::Linear(resolve_linear_attn_layer(
                        &weights, &config, layer_idx,
                    )?)
                } else {
                    AttnLayerWeights::Full(resolve_full_attn_layer(&weights, &config, layer_idx)?)
                };
                let mlp = match mlp_kind {
                    MlpKind::Moe => MlpWeights::Moe(resolve_moe_layer(
                        &weights,
                        &config,
                        layer_idx,
                        fuse_experts,
                    )?),
                    MlpKind::Dense => {
                        MlpWeights::Dense(resolve_dense_mlp_layer(&weights, &config, layer_idx)?)
                    }
                };
                layer_weights.push(LayerWeights { attn, mlp });
            }

            // Embedding (always MXFP4 in production) + final norm + lm_head.
            let embed_base = "language_model.model.embed_tokens";
            let embed_weight = require_clone(&weights, &format!("{embed_base}.weight"))?;
            let embed_scales = require_clone(&weights, &format!("{embed_base}.scales"))?;
            let embed_biases = weights.get(&format!("{embed_base}.biases")).cloned();
            let (embed_group, embed_bits, embed_mode) = quant_params_resolve(&config, embed_base);
            let final_norm_weight = require_clone(&weights, "language_model.model.norm.weight")?;
            let lm_head = if config.text_config.tie_word_embeddings {
                None
            } else {
                Some(resolve_linear(&weights, &config, "language_model.lm_head")?)
            };

            // Layer-A — pre-build linear-attn forward-path constants once.
            let linear_attn_constants = LinearAttnConstants::from_config(&config.text_config)?;

            // RoPE inv-freq table for full-attn
            // layers (linear-attn layers don't use RoPE).
            let rope_dim = config.text_config.rope_dim() as i32;
            let const_rope_freqs = precompute_rope_freqs(rope_dim, config.text_config.rope_theta)
                .context("qwen3_5_moe: precompute rope freqs")?;

            let offload = match expert_budget_bytes {
                Some(bytes) => Some(
                    crate::offload::MoeOffload::open(
                        model_dir,
                        bytes,
                        config.text_config.num_experts_per_tok,
                        crate::offload::IoTuning::from_env()?,
                    )
                    .context("qwen3_5_moe: expert offload")?,
                ),
                None => None,
            };

            if widen_scales::get() {
                weights.release_scales_and_biases();
            }
            let stacked_any = layer_weights.iter().any(|l| {
                matches!(
                    &l.mlp,
                    MlpWeights::Moe(m) if matches!(m.sw_gate_up, ResolvedGateUp::Fused(_))
                )
            });
            if stacked_any {
                weights.release_expert_gate_up();
                // The sources of each stack were read into buffers that are now idle.
                let _ = crate::metal_memory::clear_cache();
            }

            Ok(Self {
                config,
                weights,
                is_linear_per_layer,
                layer_weights,
                linear_attn_constants,
                vision,
                offload,
                mtp: None,
                mtp_draft_lm_head: None,
                mtp_capture_slot: Mutex::new(None),
                mtp_capture_enabled: AtomicBool::new(false),
                ssm_capture_slot: Mutex::new(Vec::new()),
                ssm_capture_enabled: AtomicBool::new(false),
                embed_weight,
                embed_scales,
                embed_biases,
                embed_group,
                embed_bits,
                embed_mode,
                final_norm_weight,
                lm_head,
                const_rope_freqs,
            })
        }

        /// Reads the weights into memory on this thread, which has to be the one that loaded the
        /// model: [`Self::load`] leaves them lazy, a lazy array carries the stream of the thread
        /// that made it, and the server runs the model on another ("There is no Stream(cpu, 0) in
        /// current thread"). Not part of `load`, because MLX's wired limit has to be set by then:
        /// without it macOS takes the pages of a large model back while they are read.
        pub fn read_weights(&self) -> Result<()> {
            for batch in self.weights_to_read().chunks(256) {
                mlx_rs::transforms::eval(batch.iter().copied())
                    .context("read the Qwen 3.5 weights")?;
            }
            Ok(())
        }

        /// Every array the forward pass holds on to, the draft head's included, but the image
        /// tower's, which `load` reads, and the routed experts' when they are served from SSD: the
        /// slot pool reads those off the shards itself, and here they would fill the memory it is
        /// there to save. An array added to this struct belongs here too; the compiler asks for it
        /// only inside the layers and the draft head.
        pub(crate) fn weights_to_read(&self) -> Vec<&Array> {
            let mut out = vec![
                &self.embed_weight,
                &self.embed_scales,
                &self.final_norm_weight,
                &self.const_rope_freqs,
            ];
            out.extend(&self.embed_biases);
            out.extend(self.linear_attn_constants.arrays());
            let heads = [&self.lm_head, &self.mtp_draft_lm_head];
            out.extend(heads.into_iter().flatten().flat_map(|l| l.arrays()));
            for layer in &self.layer_weights {
                layer.attn.arrays(&mut out);
                layer.mlp.arrays(self.offload.is_none(), &mut out);
            }
            if let Some(block) = &self.mtp {
                block.arrays(&mut out);
            }
            out
        }

        pub fn config(&self) -> &NativeModelConfig {
            &self.config
        }

        /// Hit/miss counts of the expert bank, when routed experts are offloaded.
        #[allow(dead_code)] // read by the offload equivalence test and diagnostics
        pub(crate) fn offload_stats(&self) -> Option<crate::offload::slot_map::Stats> {
            self.offload.as_ref().map(|o| o.stats())
        }

        pub fn text_config(&self) -> &NativeTextConfig {
            &self.config.text_config
        }

        #[allow(dead_code)] // reserved for inspection / debugging consumers
        pub fn weights(&self) -> &NativeWeights {
            &self.weights
        }

        /// Prefer the top-level list, fall back to `text_config`.
        ///
        /// Both spellings ship. A checkpoint that declares EOS only in
        /// `text_config` (e.g. `Qwen3.5-9B-MTPLX-Speed`) otherwise gets an
        /// EMPTY stop set — and an empty stop set does not error, it lets
        /// generation run past the turn boundary and emit the next turn's
        /// header into the reply. Found by the by-hand end-to-end check, which
        /// is exactly the failure automation cannot see: the answer is correct,
        /// and then it keeps going.
        ///
        /// Same shape and same preference order as the Gemma 4 path, which had
        /// already met this and grown the fallback.
        pub fn eos_tokens(&self) -> &[u32] {
            // A timing ablation (`LUMEN_PROBE_ABLATE`) turns the output into garbage, which can
            // reach EOS within a few tokens; its benchmark needs every requested token.
            if probe_ablate_set() {
                return &[];
            }
            let top = &self.config.eos_token_ids;
            if !top.is_empty() {
                top
            } else {
                &self.config.text_config.eos_token_ids
            }
        }

        pub fn vocab_size(&self) -> usize {
            self.config.text_config.vocab_size
        }

        pub fn num_layers(&self) -> usize {
            self.config.text_config.num_hidden_layers
        }

        /// Build a fresh per-sequence prompt cache matching this model's
        /// layer layout. SSM slot count for Qwen3.5-MoE is 2 (`[conv_state,
        /// ssm_state]`).
        pub fn make_cache(&self) -> NativePromptCache {
            // Opt-in TurboQuant KV compression for the full-attention layers
            // (`LUMEN_QWEN35_TQ_KV=1`). Bits via `LUMEN_QWEN35_TQ_KV_BITS`
            // (default 8 = near-lossless; 6 = lowest-clean; 4 = aggressive).
            // Linear-attn layers keep their compact SSM state unchanged.
            let plan = kv_plan_from(
                std::env::var("LUMEN_QWEN35_TQ_KV").ok().as_deref(),
                qwen35_quant_kv_config,
                std::env::var("LUMEN_QWEN35_TQ_KV_BITS").ok().as_deref(),
            );
            let bits = match plan {
                KvPlan::Quant { bits, group_size } => {
                    return NativePromptCache::new_with_quant(
                        &self.is_linear_per_layer,
                        /* ssm_slots */ 2,
                        group_size,
                        bits,
                    );
                }
                KvPlan::Dense => {
                    return NativePromptCache::new(
                        &self.is_linear_per_layer,
                        /* ssm_slots */ 2,
                    );
                }
                KvPlan::Turbo { bits } => bits,
            };
            let max_pos = self.text_config().max_position_embeddings;
            eprintln!(
                "[mlx] Qwen35 TurboQuant KV ENABLED (bits={bits}, max_ctx={max_pos}) — \
                 full-attn KV compressed ~{:.1}× vs bf16",
                16.0 / bits as f32
            );
            NativePromptCache::new_with_tq(
                &self.is_linear_per_layer,
                /* ssm_slots */ 2,
                true,
                max_pos,
                bits,
            )
        }

        /// Cast helper — MXFP4 matmul output dtype follows activation dtype,
        /// but `.as_dtype(Float32)` is a no-op when already f32 and a real
        /// cast otherwise. Returning a context'd error makes the call site
        /// readable.
        fn to_f32(arr: Array, what: &str) -> Result<Array> {
            arr.as_dtype(mlx_rs::Dtype::Float32)
                .with_context(|| format!("{what}: cast to f32 failed"))
        }

        /// Cast to the KV-cache storage dtype. A no-op clone (refcount bump)
        /// when bf16 storage is off, so the default path keeps its exact
        /// previous graph.
        ///
        /// Queries go through here too: `NativeKvCache` stores whatever dtype
        /// it is handed, so once K/V are bf16 the queries must match or
        /// `scaled_dot_product_attention` sees mixed dtypes.
        fn to_kv_dtype(arr: &Array, what: &str) -> Result<Array> {
            if !kv_store_bf16() {
                return Ok(arr.clone());
            }
            arr.as_dtype(mlx_rs::Dtype::Bfloat16)
                .with_context(|| format!("{what}: cast to bf16 failed"))
        }

        /// Full-attn layer body. Mirrors
        /// `qwen3_next.Qwen3NextAttention.__call__` for the production
        /// MXFP4-quantized weights:
        ///
        /// 1. q_proj outputs 2× heads → split into `(queries, gate)`.
        /// 2. k_proj / v_proj produce GQA `[B, n_kv, L, head_dim]` after
        ///    reshape + transpose.
        /// 3. q_norm / k_norm (per-head RMSNorm along head_dim).
        /// 4. Partial-rotary GPT-NeoX RoPE on queries + keys (first
        ///    `partial_rotary_factor * head_dim` features rotated, rest
        ///    pass through).
        /// 5. `cache.update_and_fetch(keys, values)` → full KV history.
        /// 6. `sdpa(queries, keys, values, scale, causal=L>1)` returns
        ///    `[B, num_heads, L, head_dim]`.
        /// 7. Reshape to `[B, L, hidden]`, multiply by `sigmoid(gate)`, run
        ///    `o_proj` MXFP4 matmul.
        ///
        /// `causal=true` for prefill (`L > 1`), `false` for single-token decode.
        pub(crate) fn layer_full_attn_forward(
            &self,
            x: &Array,
            layer_idx: usize,
            causal: bool,
            cache: &mut NativeKvCache,
            positions: RopePlan<'_>,
        ) -> Result<Array> {
            let p = self.full_attn_qkv_rope(x, layer_idx, cache.offset() as i32, positions)?;
            let ablate = probe_ablate_for(p.l);
            // (5) Append to KV cache and fetch full history. Under bf16 storage
            // the cast happens here, after k_norm and RoPE, so the cache holds
            // exactly what attention will read.
            let k_store = Self::to_kv_dtype(&p.k_rope, "layer_full_attn_forward: k")?;
            let v_store = Self::to_kv_dtype(&p.v_t, "layer_full_attn_forward: v")?;
            let (k_full, v_full) = if ablate.attn_cache {
                (k_store, v_store)
            } else {
                cache.update_and_fetch(&k_store, &v_store)?
            };
            // (6) GQA SDPA. mlx-rs handles the head broadcast internally.
            let q = Self::to_kv_dtype(&p.q_rope, "layer_full_attn_forward: q")?;
            let kv_len = k_full.shape()[2] as usize;
            let attn_out = if ablate.attn_sdpa {
                use mlx_rs::ops::indexing::TryIndexOp;
                let last = kv_len as i32 - 1;
                let k_last = k_full
                    .try_index((.., 0..1, last..(last + 1), ..))
                    .context("probe attn_sdpa: last key")?;
                let v_last = v_full
                    .try_index((.., 0..1, last..(last + 1), ..))
                    .context("probe attn_sdpa: last value")?;
                mlx_rs::ops::add(&q, &mlx_rs::ops::add(&k_last, &v_last)?)
                    .context("probe attn_sdpa: stand-in")?
            } else if !causal
                && p.l == 1
                && kv_len >= SPARSE_DECODE_MIN_KEYS
                && sparse_decode::get()
                && let Some(digest) = cache.page_digest()?
            {
                // LUMEN_SPARSE_DECODE: attend to the best-bounded pages only.
                let keep = sparse_keep_pages(digest.pages);
                sdpa_page_sparse(&q, &k_full, &v_full, p.scale, &digest, keep)?
            } else {
                sdpa(&q, &k_full, &v_full, p.scale, causal)?
            };
            // Back to f32 before the gate: `full_attn_finish` multiplies by an
            // f32 gate through a fused kernel that expects matching dtypes.
            let attn_out = Self::to_f32(attn_out, "layer_full_attn_forward: attn_out")?;
            self.full_attn_finish(
                &attn_out,
                &p.gate,
                p.b,
                p.l,
                p.num_heads,
                p.head_dim,
                layer_idx,
            )
        }

        /// Affine-quantized variant of [`Self::layer_full_attn_forward`]
        /// (`LUMEN_QWEN35_QUANT_KV`). Projections and RoPE are shared; K/V go
        /// into the cache quantized. A multi-token query dequantizes the cache
        /// and takes causal SDPA; a single-token one reads the packed cache
        /// through the fused kernel, or the three-op path for a layout the
        /// kernel does not read.
        pub(crate) fn layer_full_attn_forward_quant(
            &self,
            x: &Array,
            layer_idx: usize,
            causal: bool,
            cache: &mut NativeKvCacheQuantized,
            positions: RopePlan<'_>,
        ) -> Result<Array> {
            let p = self.full_attn_qkv_rope(x, layer_idx, cache.offset() as i32, positions)?;
            let k_store = Self::to_kv_dtype(&p.k_rope, "layer_full_attn_forward_quant: k")?;
            let v_store = Self::to_kv_dtype(&p.v_t, "layer_full_attn_forward_quant: v")?;
            let (kt, vt) = cache.update_and_fetch(&k_store, &v_store)?;
            let q = Self::to_kv_dtype(&p.q_rope, "layer_full_attn_forward_quant: q")?;
            let (gs, bits) = (cache.group_size(), cache.bits());
            let attn_out = if causal {
                let dequantize = |t: &(Array, Array, Array)| {
                    mlx_rs::ops::dequantize(
                        &t.0,
                        &t.1,
                        &t.2,
                        mlx_rs::ops::DequantizeOptions {
                            group_size: Some(gs),
                            bits: Some(bits),
                            ..Default::default()
                        },
                    )
                    .context("layer_full_attn_forward_quant: dequantize")
                };
                sdpa(&q, &dequantize(&kt)?, &dequantize(&vt)?, p.scale, true)?
            } else {
                let scale = Array::from_f32(p.scale).as_dtype(q.dtype())?;
                let q = mlx_rs::ops::multiply(&q, &scale)?;
                match crate::native_quant_attention::quantized_sdpa_decode(&q, &kt, &vt, gs, bits) {
                    Ok(out) => out,
                    Err(_) => quantized_kv_attention(&q, &kt, &vt, None, gs, bits)?,
                }
            };
            let attn_out = Self::to_f32(attn_out, "layer_full_attn_forward_quant: attn_out")?;
            self.full_attn_finish(
                &attn_out,
                &p.gate,
                p.b,
                p.l,
                p.num_heads,
                p.head_dim,
                layer_idx,
            )
        }

        /// TurboQuant-compressed variant of [`Self::layer_full_attn_forward`].
        /// Projections + RoPE are identical (shared `full_attn_qkv_rope`); only
        /// the KV store + attention core differ: K/Q are rotated by a fixed
        /// Haar-orthogonal R (preserving Q·Kᵀ since R Rᵀ = I), K (rotated) and V
        /// are Lloyd-Max scalar-quantized into the compressed cache, then
        /// dequantized on the fly for a standard SDPA. The cache holds uint8
        /// codes + f32 σ instead of bf16 K/V — ~2-4× smaller for the growing
        /// full-attn history. Stage-1 only (no QJL) for this first cut.
        pub(crate) fn layer_full_attn_forward_tq(
            &self,
            x: &Array,
            layer_idx: usize,
            causal: bool,
            cache: &mut NativeRotatingKvCacheTurboQuant,
            positions: RopePlan<'_>,
        ) -> Result<Array> {
            use crate::turboquant::{
                TURBOQUANT_SEED, lloyd_max_centroids, lloyd_max_dequantize_scaled,
                lloyd_max_quantize_stage1, rotate_last_axis, rotation_matrix_f32,
            };
            let p = self.full_attn_qkv_rope(x, layer_idx, cache.offset() as i32, positions)?;

            let centroids = lloyd_max_centroids(cache.bits())
                .context("layer_full_attn_forward_tq: Lloyd-Max centroids")?;
            let r = rotation_matrix_f32(p.head_dim as usize, TURBOQUANT_SEED)
                .context("layer_full_attn_forward_tq: rotation matrix")?;

            // Rotate K + Q (score-preserving), quantize rotated K. Q stays in
            // the rotated frame to pair with the rotated/dequantized K.
            let k_rot = rotate_last_axis(&p.k_rope, &r)?;
            let q_rot = rotate_last_axis(&p.q_rope, &r)?;
            let (k_codes, k_sigma) = lloyd_max_quantize_stage1(&k_rot, &centroids)
                .context("layer_full_attn_forward_tq: quantize K")?;
            // V is quantized un-rotated: O = S·V is correct with V_dq ≈ V, so no
            // un-rotation step is needed on read.
            let v_bf16 = p
                .v_t
                .as_dtype(mlx_rs::Dtype::Bfloat16)
                .context("layer_full_attn_forward_tq: cast V to bf16")?;
            let (v_codes, v_sigma) = lloyd_max_quantize_stage1(&v_bf16, &centroids)
                .context("layer_full_attn_forward_tq: quantize V")?;

            let ((kc, ks), (vc, vs)) = cache
                .update_and_fetch(&k_codes, &k_sigma, &v_codes, &v_sigma)
                .context("layer_full_attn_forward_tq: cache update_and_fetch")?;

            let k_dq = lloyd_max_dequantize_scaled(&kc, &ks, &centroids)
                .context("layer_full_attn_forward_tq: dequantize K")?;
            let v_dq = lloyd_max_dequantize_scaled(&vc, &vs, &centroids)
                .context("layer_full_attn_forward_tq: dequantize V")?;

            let attn_out = sdpa(&q_rot, &k_dq, &v_dq, p.scale, causal)?;
            self.full_attn_finish(
                &attn_out,
                &p.gate,
                p.b,
                p.l,
                p.num_heads,
                p.head_dim,
                layer_idx,
            )
        }

        /// Shared projections + per-head norm + partial-rotary RoPE for the
        /// full-attention layers. Returns the post-RoPE Q/K, the values, and the
        /// gate — everything the plain and TurboQuant attention cores consume.
        /// `offset` is the cache token offset (RoPE position base).
        fn full_attn_qkv_rope(
            &self,
            x: &Array,
            layer_idx: usize,
            offset: i32,
            positions: RopePlan<'_>,
        ) -> Result<FullAttnQkv> {
            // Projections + per-head norm (batched, weight-bound) then RoPE.
            // Single-seq callers get a thin wrapper over the Stage-1 split, so
            // this path is bit-identical to the pre-split implementation.
            let p = self.full_attn_proj_no_rope(x, layer_idx)?;
            let (q_rope, k_rope) = self.apply_full_attn_rope(
                &p.queries_t,
                &p.k_t,
                p.rope_dim,
                p.base_theta,
                offset,
                positions,
            )?;
            Ok(FullAttnQkv {
                q_rope,
                k_rope,
                v_t: p.v_t,
                gate: p.gate,
                scale: p.scale,
                b: p.b,
                l: p.l,
                num_heads: p.num_heads,
                head_dim: p.head_dim,
            })
        }

        /// Apply partial-rotary GPT-NeoX RoPE to the transposed Q/K at `offset`
        /// (the cache token position). Honors `LUMEN_QWEN35_ROPE_PRECOMPUTE_FREQS`.
        /// Factored out of `full_attn_qkv_rope` so the batched decode path can
        /// apply RoPE per seq at each seq's own offset.
        #[allow(clippy::too_many_arguments)]
        fn apply_full_attn_rope(
            &self,
            queries_t: &Array,
            k_t: &Array,
            rope_dim: i32,
            base_theta: f32,
            offset: i32,
            positions: RopePlan<'_>,
        ) -> Result<(Array, Array)> {
            if probe_ablate_for(queries_t.shape()[2]).attn_rope {
                return Ok((queries_t.clone(), k_t.clone()));
            }
            // Explicit positions mean MRoPE: an image block's tokens share a
            // `t` and spread over an `h`/`w` grid, which no scalar offset can
            // express. Text-only prompts pass `None` and keep the fused kernel
            // — MRoPE would degenerate to the same rotation anyway, just
            // slower.
            // Match on the plan first: this runs per full-attn layer on every
            // decode step, and the text path should not even look at the config.
            let offset = match positions {
                RopePlan::Sequential => offset,
                RopePlan::Shifted(delta) => offset + delta,
                RopePlan::Explicit(pos) => {
                    if let Some((sections, interleaved)) = self.text_config().mrope() {
                        let q = crate::native_rope::mrope(
                            queries_t,
                            rope_dim,
                            pos,
                            sections,
                            interleaved,
                            base_theta,
                        )?;
                        let k = crate::native_rope::mrope(
                            k_t,
                            rope_dim,
                            pos,
                            sections,
                            interleaved,
                            base_theta,
                        )?;
                        return Ok((q, k));
                    }
                    offset
                }
            };
            let use_precomputed_freqs = std::env::var("LUMEN_QWEN35_ROPE_PRECOMPUTE_FREQS")
                .map(|v| v == "1")
                .unwrap_or(false);
            if use_precomputed_freqs {
                let freqs = &self.const_rope_freqs;
                let q = rope_with_freqs(queries_t, rope_dim, false, 1.0, offset, freqs)?;
                let k = rope_with_freqs(k_t, rope_dim, false, 1.0, offset, freqs)?;
                Ok((q, k))
            } else {
                let q = rope(queries_t, rope_dim, false, base_theta, 1.0, offset)?;
                let k = rope(k_t, rope_dim, false, base_theta, 1.0, offset)?;
                Ok((q, k))
            }
        }

        /// Steps (1)-(3) of the full-attn forward: q/k/v projections, gate split,
        /// per-head RMSNorm, transpose — everything *before* RoPE. Batch-generic
        /// (`b` read from `x.shape()[0]`). Returns the pre-RoPE Q/K/V + gate.
        fn full_attn_proj_no_rope(&self, x: &Array, layer_idx: usize) -> Result<FullAttnProj> {
            if x.ndim() != 3 {
                return Err(anyhow!(
                    "layer_full_attn_forward: expected x of rank 3 [B, L, hidden], got ndim={}",
                    x.ndim()
                ));
            }
            let cfg = self.text_config();
            let b = x.shape()[0];
            let l = x.shape()[1];
            let num_heads = cfg.num_attention_heads as i32;
            let num_kv = cfg.num_key_value_heads as i32;
            let head_dim = cfg.head_dim as i32;
            let rope_dim = cfg.rope_dim() as i32;
            let scale = (cfg.head_dim as f32).powf(-0.5);
            let base_theta = cfg.rope_theta;
            let eps = cfg.rms_norm_eps;
            let lw = match &self.layer_weights[layer_idx].attn {
                AttnLayerWeights::Full(f) => f,
                AttnLayerWeights::Linear(_) => {
                    return Err(anyhow!(
                        "layer_full_attn_forward: layer {layer_idx} is linear-attn"
                    ));
                }
            };

            // (1) q/k/v projections. MXFP4 matmul output follows activation
            //     dtype — pass f32 in, get f32 out, but cast unconditionally
            //     to keep the contract resilient if MLX changes defaults.
            let ablate = probe_ablate_for(l);
            let (q_proj, k_proj, v_proj) = if ablate.attn_proj {
                (
                    probe_projection_stand_in(x, num_heads * head_dim * 2)?,
                    probe_projection_stand_in(x, num_kv * head_dim)?,
                    probe_projection_stand_in(x, num_kv * head_dim)?,
                )
            } else {
                let [q_proj_raw, k_proj_raw, v_proj_raw] =
                    match ResolvedLinear::apply_shared(x, [&lw.q_proj, &lw.k_proj, &lw.v_proj])? {
                        Some(qkv) => qkv,
                        None => [
                            lw.q_proj.apply(x)?,
                            lw.k_proj.apply(x)?,
                            lw.v_proj.apply(x)?,
                        ],
                    };
                let q_proj = Self::to_f32(q_proj_raw, &format!("layer{layer_idx}.q_proj"))?;
                let k_proj = Self::to_f32(k_proj_raw, &format!("layer{layer_idx}.k_proj"))?;
                let v_proj = Self::to_f32(v_proj_raw, &format!("layer{layer_idx}.v_proj"))?;
                (q_proj, k_proj, v_proj)
            };

            // (2a) Reshape q_proj to [B, L, num_heads, head_dim*2] and split
            //      the last axis into two halves (queries, gate).
            let q_4d = mlx_rs::ops::reshape(&q_proj, &[b, l, num_heads, head_dim * 2])
                .context("layer_full_attn_forward: reshape q_proj failed")?;
            let parts = mlx_rs::ops::split_equal(&q_4d, 2, -1)
                .context("layer_full_attn_forward: split q_proj failed")?;
            if parts.len() != 2 {
                return Err(anyhow!(
                    "layer_full_attn_forward: split returned {} parts (want 2)",
                    parts.len()
                ));
            }
            // G6-G-1: avoid 2 .clone() ops/layer × 7 full-attn layers = 14
            // mlx-c calls/step. Use `into_iter` to take owned values without
            // clones (Vec<Array> drops as iter yields).
            let mut parts_iter = parts.into_iter();
            let queries = parts_iter
                .next()
                .expect("layer_full_attn_forward: split parts[0] missing");
            let gate_4d = parts_iter
                .next()
                .expect("layer_full_attn_forward: split parts[1] missing");
            let gate = mlx_rs::ops::reshape(&gate_4d, &[b, l, num_heads * head_dim])
                .context("layer_full_attn_forward: reshape gate failed")?;

            // (3) Per-head RMSNorm. weight shapes: [head_dim] for both
            //     q_norm and k_norm.
            let q_norm_w = &lw.q_norm_weight;
            let k_norm_w = &lw.k_norm_weight;
            let queries_n = if ablate.attn_norm {
                queries
            } else {
                rms_norm(&queries, q_norm_w, eps)?
            };
            let queries_t = mlx_rs::ops::transpose_axes(&queries_n, &[0, 2, 1, 3])
                .context("layer_full_attn_forward: transpose queries failed")?;

            // (2b) Reshape k/v to [B, L, num_kv, head_dim] then RMSNorm/transpose.
            let k_4d = mlx_rs::ops::reshape(&k_proj, &[b, l, num_kv, head_dim])
                .context("layer_full_attn_forward: reshape k_proj failed")?;
            let k_n = if ablate.attn_norm {
                k_4d
            } else {
                rms_norm(&k_4d, k_norm_w, eps)?
            };
            let k_t = mlx_rs::ops::transpose_axes(&k_n, &[0, 2, 1, 3])
                .context("layer_full_attn_forward: transpose keys failed")?;

            let v_4d = mlx_rs::ops::reshape(&v_proj, &[b, l, num_kv, head_dim])
                .context("layer_full_attn_forward: reshape v_proj failed")?;
            let v_t = mlx_rs::ops::transpose_axes(&v_4d, &[0, 2, 1, 3])
                .context("layer_full_attn_forward: transpose values failed")?;

            // RoPE (step 4) is applied by the caller via `apply_full_attn_rope`
            // — batched single-seq through `full_attn_qkv_rope`, or per-seq at
            // each seq's own offset in the batched decode path.
            Ok(FullAttnProj {
                queries_t,
                k_t,
                v_t,
                gate,
                scale,
                b,
                l,
                num_heads,
                head_dim,
                rope_dim,
                base_theta,
            })
        }

        /// Tail shared by the plain and TurboQuant full-attn cores: gate the
        /// attention output by the sigmoid gate and project back to hidden size
        /// (steps 7-8 of the original `layer_full_attn_forward`).
        fn full_attn_finish(
            &self,
            attn_out: &Array,
            gate: &Array,
            b: i32,
            l: i32,
            num_heads: i32,
            head_dim: i32,
            layer_idx: usize,
        ) -> Result<Array> {
            let lw = match &self.layer_weights[layer_idx].attn {
                AttnLayerWeights::Full(f) => f,
                AttnLayerWeights::Linear(_) => {
                    return Err(anyhow!(
                        "full_attn_finish: layer {layer_idx} is linear-attn"
                    ));
                }
            };
            // (7) Reshape attention output back to [B, L, hidden] and gate.
            let attn_t = mlx_rs::ops::transpose_axes(attn_out, &[0, 2, 1, 3])
                .context("layer_full_attn_forward: transpose attn_out failed")?;
            let attn_flat = mlx_rs::ops::reshape(&attn_t, &[b, l, num_heads * head_dim])
                .context("layer_full_attn_forward: reshape attn_out failed")?;
            let ablate = probe_ablate_for(l);
            let gated = if ablate.attn_gate {
                attn_flat
            } else if sigmoid_mul_fuse_enabled_pub() {
                sigmoid_mul_fused(gate, &attn_flat)
                    .context("layer_full_attn_forward: fused sigmoid_mul failed")?
            } else {
                let gate_sig = mlx_rs::ops::sigmoid(gate)
                    .context("layer_full_attn_forward: sigmoid(gate) failed")?;
                mlx_rs::ops::multiply(&attn_flat, &gate_sig)
                    .context("layer_full_attn_forward: gated multiply failed")?
            };

            // (8) o_proj: project back to hidden_size.
            let o_proj_raw = if ablate.attn_oproj {
                use mlx_rs::ops::indexing::TryIndexOp;
                let hidden = (self.text_config().hidden_size as i32).min(num_heads * head_dim);
                // Zeroed: the raw cut drives the model to EOS within a few tokens, and the
                // benchmark needs a fixed number of them.
                let cut = gated
                    .try_index((.., .., 0..hidden))
                    .context("probe attn_oproj: cut the gated attention")?;
                mlx_rs::ops::multiply(&cut, Array::from_f32(0.0))
                    .context("probe attn_oproj: zero the cut")?
            } else {
                lw.o_proj.apply(&gated)?
            };
            Self::to_f32(o_proj_raw, &format!("layer{layer_idx}.o_proj"))
        }

        /// Phase 1b Stage 1: batched full-attn over `[N,1,hidden]` with N per-seq
        /// caches. The weight-bound q/k/v/o projections + gate run ONCE over all
        /// N tokens (the throughput lever); only the cheap per-seq RoPE + SDPA
        /// loop (each at its own cache offset / KV history). Bit-identical to the
        /// per-seq single-attn path by construction — same projection math, same
        /// per-seq RoPE/SDPA. Plain (non-TurboQuant) caches only; the caller
        /// routes TurboQuant layers to the per-seq whole-layer fallback.
        fn layer_full_attn_forward_batch(
            &self,
            x: &Array,
            layer_idx: usize,
            caches: &mut [&mut NativeLayerCache],
            shared_layer: Option<&(Array, Array)>,
        ) -> Result<Array> {
            let p = self.full_attn_proj_no_rope(x, layer_idx)?;
            let mut attn_parts: Vec<Array> = Vec::with_capacity(caches.len());
            for (i, c) in caches.iter_mut().enumerate() {
                let idx_i = Array::from_slice(&[i as i32], &[1]);
                let q_i = p
                    .queries_t
                    .take_axis(&idx_i, 0)
                    .context("layer_full_attn_forward_batch: slice queries failed")?;
                let k_i = p
                    .k_t
                    .take_axis(&idx_i, 0)
                    .context("layer_full_attn_forward_batch: slice keys failed")?;
                let v_i = p
                    .v_t
                    .take_axis(&idx_i, 0)
                    .context("layer_full_attn_forward_batch: slice values failed")?;
                let kv = c.as_full_mut()?;
                let offset_i = kv.offset() as i32;
                // A seq is attached to the shared prefix iff its cache was
                // truncated to suffix-only (`base_offset > 0`). This is decided
                // PER SEQ, so a batch may mix attached seqs (sharing the prefix)
                // with fresh full-history seqs — each takes the right path.
                let attached = shared_layer.is_some() && kv.base_offset() > 0;
                // Batched decode is one token per seq, so positions are always
                // the scalar `offset_i` — even under MRoPE, where the three
                // axes have realigned by the time decode starts.
                let (q_rope, k_rope) = self.apply_full_attn_rope(
                    &q_i,
                    &k_i,
                    p.rope_dim,
                    p.base_theta,
                    offset_i,
                    RopePlan::Sequential,
                )?;
                // RoPE used the absolute `offset_i`, so suffix K is positioned
                // consistently with the shared prefix. `update_and_fetch` returns
                // the seq's own buffer view: the suffix only when attached (then
                // `sdpa_split` merges the single shared prefix segment via
                // log-sum-exp), or the full history when unattached (plain SDPA,
                // byte-identical to the pre-dedup path).
                let k_store = Self::to_kv_dtype(&k_rope, "layer_full_attn_forward_batch: k")?;
                let v_store = Self::to_kv_dtype(&v_i, "layer_full_attn_forward_batch: v")?;
                let (k_view, v_view) = kv.update_and_fetch(&k_store, &v_store)?;
                let q_store = Self::to_kv_dtype(&q_rope, "layer_full_attn_forward_batch: q")?;
                let attn_i = match (attached, shared_layer) {
                    // The shared prefix was written through this same cast, so
                    // prefix and suffix agree on dtype and `sdpa_split`'s
                    // log-sum-exp merge sees one dtype throughout.
                    (true, Some((pk, pv))) => {
                        sdpa_split(&q_store, pk, pv, &k_view, &v_view, p.scale)?
                    }
                    _ => sdpa(&q_store, &k_view, &v_view, p.scale, /* causal */ false)?,
                };
                attn_parts.push(Self::to_f32(
                    attn_i,
                    "layer_full_attn_forward_batch: attn_out",
                )?);
            }
            let refs: Vec<&Array> = attn_parts.iter().collect();
            let attn_stacked = mlx_rs::ops::concatenate(&refs, 0)
                .context("layer_full_attn_forward_batch: stack attn outputs failed")?;
            self.full_attn_finish(
                &attn_stacked,
                &p.gate,
                p.b,
                p.l,
                p.num_heads,
                p.head_dim,
                layer_idx,
            )
        }

        /// Linear-attention (`GatedDeltaNet`) layer body.
        /// Mirrors `qwen3_5.GatedDeltaNet.__call__` for the MXFP4 production
        /// checkpoint (mask path is not used because `create_ssm_mask` returns
        /// `None` whenever `cache.lengths` is unset, which is the only regime
        /// lumen-rs exercises today). The 4-way split (`in_proj_qkv` /
        /// `in_proj_z` / `in_proj_b` / `in_proj_a`) is required for bit-
        /// identical parity — the upstream `mlx_lm/models/qwen3_5_moe.py`
        /// sanitizer does not concat these into the fused `qkvz`/`ba` form
        /// (that lives in `qwen3_next.py` for a different model family), so
        /// the safetensors keep the 4-way layout end-to-end:
        ///
        /// 1. `in_proj_qkv` (output_dim = `key_dim*2 + value_dim`) +
        ///    `in_proj_z` (output_dim = `value_dim`) +
        ///    `in_proj_b` / `in_proj_a` (output_dim = `num_v_heads`) —
        ///    four separate MXFP4 matmuls + cast f32.
        /// 2. `z` reshape to `[B, S, num_v_heads, head_v_dim]`; `b`/`a`
        ///    keep `[B, S, num_v_heads]`.
        /// 3. Pull `conv_state` from `cache[0]` (zero-init on first call).
        /// 4. `conv_input = concat([conv_state, qkv], axis=1)` — `qkv` is
        ///    the direct `in_proj_qkv` output (already `[B, S, conv_dim]`).
        /// 5. Update `cache[0]` to the trailing `kernel_size - 1` rows of
        ///    `conv_input` (the post-step convolution carryover).
        /// 6. `conv_out = silu(conv1d(conv_input))` — depthwise Conv1d with
        ///    `groups == conv_dim`.
        /// 7. Re-split the Conv1d output into `(q, k, v)` heads.
        /// 8. Per-head `fast::rms_norm(weight=ones, eps=1e-6)` on q/k, then
        ///    rescale by `inv_scale^2` (q) and `inv_scale` (k) where
        ///    `inv_scale = head_k_dim^-0.5`.
        /// 9. `gated_delta_step_kernel(q, k, v, g, beta, state)` — Metal SSM
        ///    recurrence (Phase 3b.5.d). `g = compute_g(A_log, a, dt_bias)`,
        ///    `beta = sigmoid(b)`, and `state` comes from `cache[1]`
        ///    (zero-init on first call). Updates `cache[1]` and bumps
        ///    `cache.advance(S)`.
        /// 10. `rms_norm_gated(out, z, norm.weight, eps)` — per-head output
        ///     gate (`silu(z) * rms_norm(out)`).
        /// 11. `out_proj` — MXFP4 matmul from `[B, S, value_dim]` back to
        ///     `[B, S, hidden_size]`.
        pub(crate) fn layer_linear_attn_forward(
            &self,
            x: &Array,
            layer_idx: usize,
            cache: &mut NativeArraysCache,
        ) -> Result<Array> {
            if x.ndim() != 3 {
                return Err(anyhow!(
                    "layer_linear_attn_forward: expected x of rank 3 [B, L, hidden], got ndim={}",
                    x.ndim()
                ));
            }
            let cfg = self.text_config();
            let b = x.shape()[0];
            let s = x.shape()[1];
            let nk = cfg.linear_num_key_heads as i32;
            let nv = cfg.linear_num_value_heads as i32;
            let dn = cfg.linear_key_head_dim as i32;
            let dv = cfg.linear_value_head_dim as i32;
            let kernel_size = cfg.linear_conv_kernel_dim as i32;
            let eps = cfg.rms_norm_eps;
            if nk == 0 || nv == 0 || dn == 0 || dv == 0 || kernel_size <= 1 || nv % nk != 0 {
                return Err(anyhow!(
                    "layer_linear_attn_forward: invalid linear-attn dims (nk={nk}, nv={nv}, dn={dn}, dv={dv}, kernel={kernel_size})"
                ));
            }
            let nv_per_nk = nv / nk;
            let key_dim = nk * dn;
            let value_dim = nv * dv;
            let conv_dim = key_dim * 2 + value_dim;
            let n_keep = kernel_size - 1;
            let lw = match &self.layer_weights[layer_idx].attn {
                AttnLayerWeights::Linear(l) => l,
                AttnLayerWeights::Full(_) => {
                    return Err(anyhow!(
                        "layer_linear_attn_forward: layer {layer_idx} is full-attn"
                    ));
                }
            };
            let timing_on = fine_timing_active();
            let ablate = probe_ablate_for(s);

            // (A: in_proj) Four separate in_proj matmuls + reshape z.
            //     The `qwen3_5_moe` checkpoint stores these split (no
            //     `qkvz`/`ba` fusion in the upstream sanitizer), so MXFP4
            //     parity requires 4 distinct matmuls — fusing in activation
            //     space would change the per-tensor quantization boundaries.
            //     Lever A: dropped 4× redundant `to_f32` casts; `mxfp4_linear`
            //     returns the input dtype (f32 here) so the casts were
            //     identity ops adding only graph nodes.
            let t_in_proj = timing_on.then(Instant::now);
            // PROBE lever-A gate-0: skip the 3 small in_proj matmuls (z/b/a).
            // Only valid with LINCOMPUTE skip (which returns early below using
            // only mixed_qkv) — the dummies are never consumed.
            let skip_inproj_small = probe_skip_lincompute() && probe_skip_inproj_small() && s == 1;
            // A decode step runs the four projections in one kernel launch.
            let shared = if ablate.gdn_proj || skip_inproj_small {
                None
            } else {
                ResolvedLinear::apply_shared(
                    x,
                    [&lw.in_proj_qkv, &lw.in_proj_z, &lw.in_proj_b, &lw.in_proj_a],
                )?
            };
            let (mixed_qkv, shared_zba) = match shared {
                Some([qkv, z, b, a]) => (qkv, Some((z, b, a))),
                None if ablate.gdn_proj => (probe_projection_stand_in(x, conv_dim)?, None),
                None => (lw.in_proj_qkv.apply(x)?, None),
            };
            let (z_4d, b_pre, a_pre) = if skip_inproj_small {
                (mixed_qkv.clone(), mixed_qkv.clone(), mixed_qkv.clone())
            } else {
                let (z_flat, b_pre, a_pre) = if let Some(zba) = shared_zba {
                    zba
                } else if ablate.gdn_proj {
                    (
                        probe_projection_stand_in(x, value_dim)?,
                        probe_projection_stand_in(x, nv)?,
                        probe_projection_stand_in(x, nv)?,
                    )
                } else {
                    (
                        lw.in_proj_z.apply(x)?,
                        lw.in_proj_b.apply(x)?,
                        lw.in_proj_a.apply(x)?,
                    )
                };
                let z_4d = mlx_rs::ops::reshape(&z_flat, &[b, s, nv, dv])
                    .context("layer_linear_attn_forward: reshape z failed")?;
                (z_4d, b_pre, a_pre)
            };
            let _ = nv_per_nk; // retained for future fused-mode toggle
            if let Some(t0) = t_in_proj {
                // Batched eval: matches Python `mx.eval(qkv, z, b, a)` —
                // single GPU sync barrier for all 4 outputs vs 4 sequential
                // syncs. Removes instrumentation artifact from per-layer diff.
                mlx_rs::transforms::eval([&z_4d, &mixed_qkv, &b_pre, &a_pre])
                    .context("layer_linear_attn_forward: batched eval(in_proj) failed")?;
                bump_linear_in_proj_ms(t0.elapsed().as_secs_f64() * 1000.0);
            }

            // PROBE gate-0 (LUMEN_PROBE_SKIP_LINCOMPUTE): skip the whole non-matmul
            // chain, feed a value-slice of mixed_qkv straight to out_proj. Garbage
            // output, real step timing. See `probe_skip_lincompute` doc.
            if probe_skip_lincompute() && s == 1 {
                let n_keep = kernel_size - 1;
                let total_len = s + n_keep;
                let _conv_state_owned;
                let conv_state: &Array = match cache.get(0) {
                    Some(arr) => arr,
                    None => {
                        _conv_state_owned = mlx_rs::ops::zeros_dtype(
                            &[b, n_keep, conv_dim],
                            mlx_rs::Dtype::Float32,
                        )
                        .context("probe: zero-init conv_state failed")?;
                        &_conv_state_owned
                    }
                };
                let conv_input = mlx_rs::ops::concatenate(&[conv_state, &mixed_qkv], 1)
                    .context("probe: concat conv_input failed")?;
                let new_conv_state = {
                    use mlx_rs::ops::indexing::TryIndexOp;
                    conv_input
                        .try_index((.., s..total_len, ..))
                        .context("probe: slice conv_state failed")?
                };
                cache.set(0, new_conv_state)?;
                cache.advance(s as usize);
                // value portion of mixed_qkv = [.., 2*key_dim .. conv_dim] = value_dim
                let v_slice = {
                    use mlx_rs::ops::indexing::TryIndexOp;
                    mixed_qkv
                        .try_index((.., .., (2 * key_dim)..(conv_dim)))
                        .context("probe: slice value portion failed")?
                };
                let out_flat = mlx_rs::ops::reshape(&v_slice, &[b, s, value_dim])
                    .context("probe: reshape out_flat failed")?;
                let out_proj_raw = lw.out_proj.apply(&out_flat)?;
                return Self::to_f32(out_proj_raw, &format!("layer{layer_idx}.probe_out_proj"));
            }

            // The whole conv / norm / gate chain of a decode token or a verify in a single kernel
            // (`LUMEN_NATIVE_FUSE_LINATTN_IN`): eight dependent dispatches become one. Anything
            // it does not cover takes the composed ops below.
            let prework = if fuse_linattn_in_enabled()
                && (1..=PREWORK_MAX_TOKENS).contains(&s)
                && b == 1
                && dn <= 128
                && dn % 4 == 0
                && dv <= 1024
                && !timing_on
                && !ablate.gdn_conv
                && !ablate.gdn_gates
                && alloc_reuse_enabled()
                && linear_attn_scale_fuse_enabled()
                && [&mixed_qkv, &b_pre, &a_pre]
                    .iter()
                    .all(|a| a.dtype() == mlx_rs::Dtype::Float32)
            {
                let zero_state;
                let conv_state: &Array = match cache.get(0) {
                    Some(arr) => arr,
                    None => {
                        zero_state = mlx_rs::ops::zeros_dtype(
                            &[b, n_keep, conv_dim],
                            mlx_rs::Dtype::Float32,
                        )
                        .context("layer_linear_attn_forward: zero-init conv_state failed")?;
                        &zero_state
                    }
                };
                if conv_state.dtype() == mlx_rs::Dtype::Float32 {
                    let conv_state_2d = mlx_rs::ops::reshape(conv_state, &[n_keep, conv_dim])
                        .context("prework: reshape conv_state")?;
                    let mixed_2d = mlx_rs::ops::reshape(&mixed_qkv, &[s, conv_dim])
                        .context("prework: reshape mixed_qkv")?;
                    let conv_w_2d =
                        mlx_rs::ops::reshape(&lw.conv1d_weight, &[conv_dim, kernel_size])
                            .context("prework: reshape conv_w")?;
                    // An MTP verify keeps the window for a rollback to any of its positions. The
                    // kernel does not read it, so it is computed only if a rollback asks for it.
                    let window = if self.ssm_capture_enabled() {
                        Some(
                            mlx_rs::ops::concatenate(&[conv_state, &mixed_qkv], 1)
                                .context("prework: the window a rollback reads")?,
                        )
                    } else {
                        None
                    };
                    Some((
                        crate::native_ssm::linattn_prework_fused(
                            &conv_state_2d,
                            &mixed_2d,
                            &conv_w_2d,
                            &self.linear_attn_constants.scaled_w_q_dn,
                            &self.linear_attn_constants.scaled_w_k_dn,
                            1e-6,
                            &b_pre,
                            &a_pre,
                            &lw.a_log,
                            &lw.dt_bias,
                            nk,
                            nv,
                            dn,
                            dv,
                            kernel_size,
                        )?,
                        window,
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            let (q_scaled, k_scaled, v_post, fused_gates, conv_input) = if let Some((p, window)) =
                prework
            {
                cache.set(
                    0,
                    mlx_rs::ops::reshape(&p.new_state, &[b, n_keep, conv_dim])
                        .context("prework: reshape new conv state")?,
                )?;
                let heads = |a: &Array, h: i32, d: i32| mlx_rs::ops::reshape(a, &[b, s, h, d]);
                (
                    heads(&p.q, nk, dn)?,
                    heads(&p.k, nk, dn)?,
                    heads(&p.v, nv, dv)?,
                    Some((
                        mlx_rs::ops::reshape(&p.beta, &[b, s, nv])?,
                        mlx_rs::ops::reshape(&p.g, &[b, s, nv])?,
                    )),
                    window,
                )
            } else {
                // (B: conv) conv_state load → concat → cache update via take_axis →
                //           depthwise conv1d → silu → split → reshape into q/k/v.
                let t_conv = timing_on.then(Instant::now);
                // G6-G-1: borrow conv_state from cache instead of cloning. The
                // owned fallback (zeros_dtype) is stashed in `_conv_state_owned`
                // and a `&Array` is used uniformly downstream. Saves 1 mlx-c
                // entry call (mlx_array_set) per linear-attn layer × 21 layers
                // ≈ 21 ops/step on this model.
                let _conv_state_owned;
                let conv_state: &Array = match cache.get(0) {
                    Some(arr) => arr,
                    None => {
                        _conv_state_owned = mlx_rs::ops::zeros_dtype(
                            &[b, n_keep, conv_dim],
                            mlx_rs::Dtype::Float32,
                        )
                        .context("layer_linear_attn_forward: zero-init conv_state failed")?;
                        &_conv_state_owned
                    }
                };
                let _ = (key_dim, value_dim); // kept for documentation alignment
                let conv_input = mlx_rs::ops::concatenate(&[conv_state, &mixed_qkv], 1)
                    .context("layer_linear_attn_forward: concat conv_input failed")?;
                let total_len = s + n_keep;
                // Layer-A: decode regime (s=1) reuses cached keep_indices_decode.
                // Prefill (s>1) keeps the dynamic path. Bit-identical: same i32
                // values, same shape, same dtype.
                // Divergence #4 fix (2026-05-12): replace `take_axis` (gather kernel)
                // with `try_index` slice (view/copy). Bit-identical to
                // `take_axis(conv_input, [s, s+1, ..., total_len-1], axis=1)` but
                // dispatches to mlx_slice (cheaper than mlx_take_axis on Metal).
                // Mirrors Python's `mx.contiguous(conv_input[:, -n_keep:, :])`.
                let new_conv_state = if conv_slice_enabled() && s == 1 {
                    use mlx_rs::ops::indexing::TryIndexOp;
                    conv_input
                        .try_index((.., s..total_len, ..))
                        .context("layer_linear_attn_forward: slice(conv_state, decode) failed")?
                } else if alloc_reuse_enabled() && s == 1 {
                    mlx_rs::ops::indexing::take_axis(
                        &conv_input,
                        &self.linear_attn_constants.keep_indices_decode,
                        1,
                    )
                    .context("layer_linear_attn_forward: take_axis(conv_state, cached) failed")?
                } else {
                    let keep_indices: Vec<i32> = (s..total_len).collect();
                    let keep_idx_arr = Array::from_slice(&keep_indices, &[n_keep]);
                    mlx_rs::ops::indexing::take_axis(&conv_input, &keep_idx_arr, 1)
                        .context("layer_linear_attn_forward: take_axis(conv_state) failed")?
                };
                cache.set(0, new_conv_state)?;

                // M4 fused input-side path (LUMEN_NATIVE_FUSE_LINATTN_IN): conv+silu
                // +split+q/k-RMSNorm in ONE kernel (parity: examples/m2c_*). Produces
                // q_scaled/k_scaled/v_post directly; bypasses the conv+norm blocks.
                let (q_scaled, k_scaled, v_post) = if ablate.gdn_conv {
                    let parts =
                        mlx_rs::ops::split_at_indices(&mixed_qkv, &[key_dim, 2 * key_dim], -1)?;
                    (
                        mlx_rs::ops::reshape(&parts[0], &[b, s, nk, dn])?,
                        mlx_rs::ops::reshape(&parts[1], &[b, s, nk, dn])?,
                        mlx_rs::ops::reshape(&parts[2], &[b, s, nv, dv])?,
                    )
                } else {
                    let conv_w = &lw.conv1d_weight;
                    // Decode (s=1) depthwise conv as an explicit windowed sum of mlx
                    // elementwise ops instead of the general `conv1d` kernel:
                    //   out[0,c] = Σ_{k} conv_input[k,c] · w[c,0,k]   (cross-correlation)
                    // Folds into the compile graph + skips the general-conv launch.
                    // Bit-identical (same FMA order is not guaranteed, but f32 window=4
                    // sum matches to ~1e-7). `LUMEN_NATIVE_CONV_DECODE_EW=0` reverts.
                    // Default OFF: A/B showed no speedup (mlx conv1d already efficient;
                    // bit-identical, wash). Kept env-gated as a tested-negative.
                    let conv_decode_ew = s == 1
                        && std::env::var("LUMEN_NATIVE_CONV_DECODE_EW")
                            .map(|v| v == "1")
                            .unwrap_or(false);
                    let conv_raw = if conv_decode_ew {
                        let w2 = mlx_rs::ops::reshape(conv_w, &[conv_dim, kernel_size])
                            .context("conv decode-ew: reshape weight")?;
                        let mut acc: Option<Array> = None;
                        for k in 0..kernel_size {
                            use mlx_rs::ops::indexing::TryIndexOp;
                            let xk = conv_input
                                .try_index((.., k..(k + 1), ..))
                                .context("conv decode-ew: slice input tap")?; // [b,1,conv_dim]
                            let wk = w2
                                .try_index((.., k..(k + 1)))
                                .context("conv decode-ew: slice weight tap")?
                                .reshape(&[conv_dim])
                                .context("conv decode-ew: reshape weight tap")?; // [conv_dim]
                            let term = xk.multiply(&wk).context("conv decode-ew: tap multiply")?;
                            acc = Some(match acc {
                                Some(a) => a.add(&term).context("conv decode-ew: tap add")?,
                                None => term,
                            });
                        }
                        acc.expect("conv decode-ew: kernel_size >= 1")
                    } else {
                        conv1d(
                            &conv_input,
                            conv_w,
                            /* stride */ 1,
                            /* padding */ 0,
                            conv_dim,
                        )?
                    };
                    let conv_out = mlx_rs::nn::silu(&conv_raw)
                        .context("layer_linear_attn_forward: silu(conv1d) failed")?;
                    let conv_parts =
                        mlx_rs::ops::split_at_indices(&conv_out, &[key_dim, 2 * key_dim], -1)
                            .context("layer_linear_attn_forward: split conv_out failed")?;
                    if conv_parts.len() != 3 {
                        return Err(anyhow!(
                            "layer_linear_attn_forward: conv split returned {} parts (want 3)",
                            conv_parts.len()
                        ));
                    }
                    let q_post = mlx_rs::ops::reshape(&conv_parts[0], &[b, s, nk, dn])
                        .context("layer_linear_attn_forward: reshape q_post failed")?;
                    let k_post = mlx_rs::ops::reshape(&conv_parts[1], &[b, s, nk, dn])
                        .context("layer_linear_attn_forward: reshape k_post failed")?;
                    let v_post = mlx_rs::ops::reshape(&conv_parts[2], &[b, s, nv, dv])
                        .context("layer_linear_attn_forward: reshape v_post failed")?;
                    if let Some(t0) = t_conv {
                        mlx_rs::transforms::eval([&q_post, &k_post, &v_post])
                            .context("layer_linear_attn_forward: batched eval(conv) failed")?;
                        bump_linear_conv_ms(t0.elapsed().as_secs_f64() * 1000.0);
                    }

                    // (C: norm_qk) ones-weight rms_norm × 2 + scalar broadcast multiplies.
                    let t_norm_qk = timing_on.then(Instant::now);
                    // Layer-A: cached ones_w + scale_q/k vs per-call construction.
                    // Bit-identical replacement (same dtype/shape/value).
                    let (q_n, k_n, q_scaled, k_scaled) = if alloc_reuse_enabled() {
                        if linear_attn_scale_fuse_enabled() {
                            // Fused path (LANDED 2026-05-11): absorb scale_q/k into
                            // rms_norm weight (`scaled_w_q = ones × scale_q`). Saves
                            // 2 multiply ops/linear-attn layer × 21 layers = 42 ops/step.
                            // Bit-identical: rms_norm(x, ones*s) = rms_norm(x, ones) * s.
                            let q_scaled = mlx_rs::fast::rms_norm(
                                &q_post,
                                Some(&self.linear_attn_constants.scaled_w_q_dn),
                                1e-6,
                            )
                            .context("layer_linear_attn_forward: rms_norm(q, scaled_w) failed")?;
                            let k_scaled = mlx_rs::fast::rms_norm(
                                &k_post,
                                Some(&self.linear_attn_constants.scaled_w_k_dn),
                                1e-6,
                            )
                            .context("layer_linear_attn_forward: rms_norm(k, scaled_w) failed")?;
                            // q_n/k_n unused in fused path — fabricate dummy refs to
                            // satisfy the tuple return; the `let _ = (q_n, k_n)`
                            // below silences the unused warning.
                            (q_scaled.clone(), k_scaled.clone(), q_scaled, k_scaled)
                        } else {
                            let ones_w = &self.linear_attn_constants.ones_w_dn;
                            let q_n = mlx_rs::fast::rms_norm(&q_post, Some(ones_w), 1e-6)
                                .context("layer_linear_attn_forward: rms_norm(q, cached) failed")?;
                            let k_n = mlx_rs::fast::rms_norm(&k_post, Some(ones_w), 1e-6)
                                .context("layer_linear_attn_forward: rms_norm(k, cached) failed")?;
                            let q_scaled = mlx_rs::ops::multiply(
                                &q_n,
                                &self.linear_attn_constants.scale_q,
                            )
                            .context(
                                "layer_linear_attn_forward: q_scaled multiply (cached) failed",
                            )?;
                            let k_scaled = mlx_rs::ops::multiply(
                                &k_n,
                                &self.linear_attn_constants.scale_k,
                            )
                            .context(
                                "layer_linear_attn_forward: k_scaled multiply (cached) failed",
                            )?;
                            (q_n, k_n, q_scaled, k_scaled)
                        }
                    } else {
                        let inv_scale = (dn as f32).powf(-0.5);
                        let ones_w = mlx_rs::ops::ones::<f32>(&[dn])
                            .context("layer_linear_attn_forward: ones weight failed")?;
                        let q_n = mlx_rs::fast::rms_norm(&q_post, Some(&ones_w), 1e-6)
                            .context("layer_linear_attn_forward: rms_norm(q) failed")?;
                        let k_n = mlx_rs::fast::rms_norm(&k_post, Some(&ones_w), 1e-6)
                            .context("layer_linear_attn_forward: rms_norm(k) failed")?;
                        let scale_q = Array::from_f32(inv_scale * inv_scale);
                        let scale_k = Array::from_f32(inv_scale);
                        let q_scaled = mlx_rs::ops::multiply(&q_n, &scale_q)
                            .context("layer_linear_attn_forward: q_scaled multiply failed")?;
                        let k_scaled = mlx_rs::ops::multiply(&k_n, &scale_k)
                            .context("layer_linear_attn_forward: k_scaled multiply failed")?;
                        (q_n, k_n, q_scaled, k_scaled)
                    };
                    let _ = (q_n, k_n); // values consumed only via q_scaled/k_scaled
                    if let Some(t0) = t_norm_qk {
                        mlx_rs::transforms::eval([&q_scaled, &k_scaled])
                            .context("layer_linear_attn_forward: batched eval(norm_qk) failed")?;
                        bump_linear_norm_qk_ms(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    (q_scaled, k_scaled, v_post)
                };
                (q_scaled, k_scaled, v_post, None, Some(conv_input))
            };

            // (D: ssm) sigmoid(b) + compute_g + Metal SSM step kernel.
            let t_ssm = timing_on.then(Instant::now);
            let (beta, g) = if let Some(gates) = fused_gates {
                gates
            } else {
                let beta = if ablate.gdn_gates {
                    b_pre.clone()
                } else {
                    mlx_rs::ops::sigmoid(&b_pre)
                        .context("layer_linear_attn_forward: sigmoid(b) failed")?
                };
                let a_log = &lw.a_log;
                let dt_bias = &lw.dt_bias;
                let g = if ablate.gdn_gates {
                    a_pre.clone()
                } else {
                    compute_g(a_log, &a_pre, dt_bias)?
                };
                (beta, g)
            };
            // G6-G-1: borrow state_in from cache (same pattern as conv_state
            // above). Saves another ~21 mlx-c entry calls/step.
            let _state_in_owned;
            let state_in: &Array = match cache.get(1) {
                Some(arr) => arr,
                None => {
                    _state_in_owned =
                        mlx_rs::ops::zeros_dtype(&[b, nv, dv, dn], mlx_rs::Dtype::Float32)
                            .context("layer_linear_attn_forward: zero-init ssm_state failed")?;
                    &_state_in_owned
                }
            };
            let (out_kernel, new_state) = if ablate.gdn_ssm {
                (v_post.clone(), state_in.clone())
            } else if self.ssm_capture_enabled() {
                // Capture-commit: emit per-position SSM state + stash conv_input
                // for O(1) speculative rollback in mtp_step Step E.
                let (y, ns, state_per_pos) = gated_delta_step_kernel_capture(
                    &q_scaled, &k_scaled, &v_post, &g, &beta, state_in,
                )?;
                let conv_input = conv_input.clone().ok_or_else(|| {
                    anyhow!("layer_linear_attn_forward: a capture without its conv window")
                })?;
                self.push_ssm_capture(layer_idx, state_per_pos, conv_input);
                (y, ns)
            } else {
                gated_delta_step_kernel(&q_scaled, &k_scaled, &v_post, &g, &beta, state_in)?
            };
            cache.set(1, new_state)?;
            cache.advance(s as usize);
            if let Some(t0) = t_ssm {
                out_kernel
                    .eval()
                    .context("layer_linear_attn_forward: timing eval(ssm.out_kernel) failed")?;
                bump_linear_ssm_ms(t0.elapsed().as_secs_f64() * 1000.0);
            }

            // (E: out_proj) RMSNormGated → reshape → out_proj matmul → cast.
            let t_out = timing_on.then(Instant::now);
            let norm_w = &lw.norm_weight;
            let out_normed = if ablate.gdn_norm {
                mlx_rs::ops::multiply(&out_kernel, &z_4d)?
            } else {
                rms_norm_gated(&out_kernel, &z_4d, norm_w, eps)?
            };
            let out_flat = mlx_rs::ops::reshape(&out_normed, &[b, s, value_dim])
                .context("layer_linear_attn_forward: reshape out_flat failed")?;
            let out_proj_raw = if ablate.gdn_proj {
                probe_projection_stand_in(&out_flat, x.shape()[2])?
            } else {
                lw.out_proj.apply(&out_flat)?
            };
            let out_final = Self::to_f32(out_proj_raw, &format!("layer{layer_idx}.out_proj"))?;
            if let Some(t0) = t_out {
                out_final
                    .eval()
                    .context("layer_linear_attn_forward: timing eval(out.out_final) failed")?;
                bump_linear_out_proj_ms(t0.elapsed().as_secs_f64() * 1000.0);
            }
            Ok(out_final)
        }

        /// One-layer MoE block dispatch. `x` is the
        /// post-attention-layernorm output of shape `[B, L, hidden]`; the
        /// returned tensor is the additive update to the residual stream
        /// (the caller adds `h + mlp_out`).
        pub(crate) fn layer_moe_forward(&self, x: &Array, layer_idx: usize) -> Result<Array> {
            match &self.layer_weights[layer_idx].mlp {
                MlpWeights::Moe(m) => {
                    let mut weights = m.view();
                    if let Some(off) = &self.offload {
                        weights.offload = Some(crate::native_moe::OffloadLayer {
                            offload: off,
                            layer: layer_idx as u16,
                        });
                    }
                    let raw = moe_block_forward(x, &weights)
                        .with_context(|| format!("layer_moe_forward({layer_idx}) failed"))?;
                    Self::to_f32(raw, &format!("layer{layer_idx}.mlp"))
                }
                MlpWeights::Dense(d) => self
                    .layer_dense_mlp_forward(x, d)
                    .with_context(|| format!("layer_dense_mlp_forward({layer_idx}) failed")),
            }
        }

        /// Dense SwiGLU MLP: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
        /// Mirrors `native_moe`'s shared-expert SwiGLU but as the whole MLP.
        fn layer_dense_mlp_forward(&self, x: &Array, d: &DenseMlpWeights) -> Result<Array> {
            // `ResolvedLinear::apply` carries each linear's affine biases (the 9B/27B dense
            // MLP is affine-quantized WITH biases — unlike the mxfp4 shared
            // expert, so `native_moe::shared_mlp` (biases=None) can't be reused).
            // Gate+up fusion: one QMV `[.., 2*interm]` then split (bit-identical,
            // saves one dispatch/layer — the decode matvec is dispatch-bound).
            let (gate, up) = if let Some(gu) = &d.gate_up_proj {
                let fused = gu.apply(x)?;
                let parts = mlx_rs::ops::split_equal(&fused, 2, -1)
                    .context("dense mlp: split fused gate_up failed")?;
                let mut it = parts.into_iter();
                let gate = it.next().expect("dense mlp: fused split[0] (gate)");
                let up = it.next().expect("dense mlp: fused split[1] (up)");
                (gate, up)
            } else {
                let gate_proj = d.gate_proj.as_ref().expect("dense mlp: gate_proj missing");
                let up_proj = d.up_proj.as_ref().expect("dense mlp: up_proj missing");
                match ResolvedLinear::apply_shared(x, [gate_proj, up_proj])? {
                    Some([gate, up]) => (gate, up),
                    None => (gate_proj.apply(x)?, up_proj.apply(x)?),
                }
            };
            // Reuse the landed mxfp4 SwiGLU fusion (-0.671ms/step, t=-29σ) — the
            // dense path was running raw silu+multiply (2 dispatches). Same
            // env off-switch (LUMEN_NATIVE_FUSE_SWIGLU=0) for A/B / rollback.
            let act = if swiglu_fuse_enabled() {
                swiglu_fused(&gate, &up).context("dense mlp: fused swiglu failed")?
            } else {
                let silu_gate =
                    mlx_rs::nn::silu(&gate).context("dense mlp: silu(gate_proj) failed")?;
                mlx_rs::ops::multiply(&silu_gate, &up)
                    .context("dense mlp: silu(gate) * up failed")?
            };
            let raw = d.down_proj.apply(&act)?;
            Self::to_f32(raw, "dense.mlp")
        }

        /// Forward pass. Phase 3d.4 closes the loop: every layer runs
        /// `input_layernorm → attn → +residual → post_attention_layernorm →
        /// MoE → +residual`, the final `model.norm` is applied, and either
        /// `lm_head` (untied) or the embedding `as_linear` (tied) projects
        /// the hidden states into vocab logits with shape `[B, L, vocab]`.
        pub fn forward(&self, input_ids: &[u32], cache: &mut NativePromptCache) -> Result<Array> {
            let (logits, _) = self.forward_impl(
                input_ids,
                cache,
                /* last_only */ false,
                &[],
                RopePlan::Sequential,
                None,
            )?;
            Ok(logits)
        }

        /// Forward with control over whether the lm_head projection runs over
        /// all `L` token positions or only the last one. Internally hot
        /// callers (prefill / extend / decode_step) only need the last
        /// position's logits to pick the next token; computing lm_head over
        /// all `L` rows wastes ~`(L-1) * hidden * vocab` FMAs per request.
        /// For a 2400-token prefill on the 35B production checkpoint
        /// (vocab=248320, hidden=2048) that is ~12% of measured prefill wall
        /// clock. `forward_probe` keeps the full-row contract by passing
        /// `last_only = false`.
        pub fn forward_with_opts(
            &self,
            input_ids: &[u32],
            cache: &mut NativePromptCache,
            last_only: bool,
        ) -> Result<Array> {
            let (logits, _) =
                self.forward_impl(input_ids, cache, last_only, &[], RopePlan::Sequential, None)?;
            Ok(logits)
        }

        /// [`Self::forward_with_opts`] with the running MRoPE position shifted
        /// by `mrope_delta`.
        ///
        /// After an image block, `cache.offset()` counts tokens but the MRoPE
        /// position counter has advanced more slowly — an image occupies `h·w`
        /// slots and advances by `max(h, w)`. `mrope_delta` is that difference,
        /// so decode keeps using the fused kernel and merely starts from the
        /// right number. `0` is byte-identical to [`Self::forward_with_opts`].
        pub fn forward_decode_shifted(
            &self,
            input_ids: &[u32],
            cache: &mut NativePromptCache,
            last_only: bool,
            mrope_delta: i32,
        ) -> Result<Array> {
            let plan = if mrope_delta == 0 {
                RopePlan::Sequential
            } else {
                RopePlan::Shifted(mrope_delta)
            };
            let (logits, _) = self.forward_impl(input_ids, cache, last_only, &[], plan, None)?;
            Ok(logits)
        }

        /// [`Self::forward_with_opts`] with explicit MRoPE positions.
        ///
        /// `positions[i]` is the `(t, h, w)` triple for `input_ids[i]`. Used by
        /// the image path, where a vision block's tokens share a `t` and spread
        /// over an `h`/`w` grid. Passing text-only positions (all three axes
        /// equal, contiguous from the cache offset) is equivalent to
        /// [`Self::forward_with_opts`] but takes the slower unfused rope, so
        /// callers with no image should keep using that.
        #[allow(dead_code)] // tests only
        pub fn forward_with_positions(
            &self,
            input_ids: &[u32],
            cache: &mut NativePromptCache,
            last_only: bool,
            positions: &[[i32; 3]],
        ) -> Result<Array> {
            let (logits, _) = self.forward_impl(
                input_ids,
                cache,
                last_only,
                &[],
                RopePlan::Explicit(positions),
                None,
            )?;
            Ok(logits)
        }

        /// Forward with optional per-layer hidden-state capture. For each
        /// `layer_idx` in `capture_layer_ids`, the post-MLP residual output of
        /// that layer (i.e., what `_LayerHook` records in the Python
        /// `dflash_runtime.py::patch_model`) is cloned into the returned
        /// `Vec<Array>` in the order the IDs are listed. Each captured tensor
        /// has shape `[1, L, hidden]` matching the layer's running residual.
        ///
        /// Used by D5a (DFlash native port) — the captured hiddens are then
        /// concatenated along the channel axis to form the draft model's
        /// `target_hidden` cross-attn context (matches `fc` weight layout
        /// `[len(target_layer_ids) * hidden, hidden]`).
        ///
        /// `capture_layer_ids` MUST contain valid in-range indices and SHOULD
        /// be small relative to `num_layers()` — duplicate IDs simply produce
        /// duplicate clones; out-of-range IDs are silently ignored (caller
        /// validates).
        pub fn forward_with_capture(
            &self,
            input_ids: &[u32],
            cache: &mut NativePromptCache,
            last_only: bool,
            capture_layer_ids: &[usize],
        ) -> Result<(Array, Vec<Array>)> {
            self.forward_impl(
                input_ids,
                cache,
                last_only,
                capture_layer_ids,
                RopePlan::Sequential,
                None,
            )
        }

        /// Is the image tower loaded and usable?
        #[allow(dead_code)] // tests only
        pub fn vision_available(&self) -> bool {
            self.vision.is_some()
        }

        /// Token id whose embedding rows vision features replace.
        pub fn image_token_id(&self) -> Option<u32> {
            self.config.image_token_id
        }

        /// `spatial_merge_size`, for converting a patch grid to the merged
        /// token grid the MRoPE positions are laid out over.
        pub fn vision_merge_size(&self) -> Option<usize> {
            self.vision.as_ref().map(|v| v.config().spatial_merge_size)
        }

        /// The loaded tower's config, for header-only prompt sizing.
        pub fn vision_config(&self) -> Option<crate::qwen36_vision::NativeQwen36VisionConfig> {
            self.vision.as_ref().map(|v| v.config().clone())
        }

        /// Decode + resize one image onto the patch grid, without running the
        /// tower.
        ///
        /// Callers hold the result: `num_tokens` sizes the prompt's placeholder
        /// run and `grid` drives the MRoPE positions, then the same
        /// [`PreparedImage`] goes into [`Self::encode_prepared_image`].
        /// Re-deriving it at encode time would decode and resize twice.
        ///
        /// [`PreparedImage`]: crate::qwen36_vision::PreparedImage
        pub fn prepare_image(&self, encoded: &[u8]) -> Result<crate::qwen36_vision::PreparedImage> {
            let vision = self.vision.as_ref().ok_or_else(|| {
                anyhow!("image input requires LUMEN_VISION=1 and a vision-capable checkpoint")
            })?;
            // CLIP's constants, not the 0.5 / 0.5 of the checkpoint's `preprocessor_config.json`:
            // on the mlx-community mxfp4 build, 24 generated images of a word or code read back
            // exactly 13 times with CLIP and 0 times with 0.5 / 0.5, and mlx_vlm (which applies the
            // config) reads 0 of the same 24 with the same wrong answers as this path gives at
            // 0.5 / 0.5. Do not switch without repeating that reading test.
            crate::qwen36_vision::prepare_image(encoded, vision.config())
                .map_err(|e| anyhow!("image preprocessing failed: {e}"))
        }

        /// Run the tower on an already-prepared image, returning
        /// `[num_tokens, out_hidden_size]` language-model embeddings.
        pub fn encode_prepared_image(
            &self,
            prepared: &crate::qwen36_vision::PreparedImage,
        ) -> Result<Array> {
            let vision = self.vision.as_ref().ok_or_else(|| {
                anyhow!("image input requires LUMEN_VISION=1 and a vision-capable checkpoint")
            })?;
            let cfg = vision.config();
            let per_patch =
                cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size * cfg.in_channels;
            let n = (prepared.grid.0 * prepared.grid.1) as i32;
            let px = Array::from_slice(&prepared.patches, &[n, per_patch as i32]);
            let soft = vision
                .forward(&px, prepared.grid)
                .context("vision tower forward")?;
            // Materialize now so the tower's intermediates are freed before the
            // text prefill allocates its own working set.
            soft.eval().context("vision: eval soft tokens")?;
            Ok(soft)
        }

        /// Locate each image's placeholder run and encode the matching image,
        /// checking the two agree on length.
        ///
        /// Encoding happens once, before the chunked prefill starts, because
        /// the runs are prompt-global and any chunk may need any of them.
        pub fn encode_images_for_prompt(
            &self,
            prompt_ids: &[u32],
            images: &[crate::qwen36_vision::PreparedImage],
        ) -> Result<(Vec<(usize, usize)>, Vec<Array>)> {
            let image_token = self
                .config
                .image_token_id
                .ok_or_else(|| anyhow!("config.json has no image_token_id"))?;
            let runs = crate::vision_splice::image_token_runs(prompt_ids, image_token);
            if runs.len() != images.len() {
                return Err(anyhow!(
                    "prompt has {} image-token run(s) but {} image(s) were supplied",
                    runs.len(),
                    images.len()
                ));
            }
            let mut soft = Vec::with_capacity(images.len());
            for (idx, (prepared, run)) in images.iter().zip(runs.iter()).enumerate() {
                if prepared.num_tokens != run.1 {
                    return Err(anyhow!(
                        "image {idx} encodes to {} tokens but the prompt reserved {} \
                         image_pad placeholders",
                        prepared.num_tokens,
                        run.1
                    ));
                }
                soft.push(
                    self.encode_prepared_image(prepared)
                        .with_context(|| format!("encoding image {idx}"))?,
                );
            }
            Ok((runs, soft))
        }

        /// [`Self::forward_with_opts`] for one chunk of an image-bearing prompt.
        ///
        /// `positions` covers this chunk's tokens; `span_start` / `runs` /
        /// `soft` stay prompt-global across the whole chunk loop.
        #[allow(clippy::too_many_arguments)]
        pub fn forward_chunk_with_images(
            &self,
            input_ids: &[u32],
            cache: &mut NativePromptCache,
            last_only: bool,
            positions: &[[i32; 3]],
            span_start: usize,
            runs: &[(usize, usize)],
            soft: &[Array],
        ) -> Result<Array> {
            let (logits, _) = self.forward_impl(
                input_ids,
                cache,
                last_only,
                &[],
                RopePlan::Explicit(positions),
                Some((span_start, runs, soft)),
            )?;
            Ok(logits)
        }

        /// Replace the embedding rows covered by each image's placeholder run
        /// with that image's features, for the window
        /// `[span_start, span_start + l)`.
        fn splice_soft_tokens(
            &self,
            h: &Array,
            span_start: i32,
            l: i32,
            runs: &[(usize, usize)],
            soft: &[Array],
        ) -> Result<Array> {
            crate::vision_splice::tower::splice_soft_rows(
                h,
                span_start,
                l,
                runs,
                soft,
                self.text_config().hidden_size as i32,
            )
        }

        /// Inner forward implementation, parameterized by both `last_only`
        /// (lm_head row-trim) and `capture_layer_ids` (per-layer post-MLP
        /// hidden-state capture). Public-facing `forward` /
        /// `forward_with_opts` / `forward_with_capture` are thin wrappers.
        fn forward_impl(
            &self,
            input_ids: &[u32],
            cache: &mut NativePromptCache,
            last_only: bool,
            capture_layer_ids: &[usize],
            positions: RopePlan<'_>,
            soft: VisionSoft<'_>,
        ) -> Result<(Array, Vec<Array>)> {
            if let RopePlan::Explicit(pos) = positions
                && pos.len() != input_ids.len()
            {
                return Err(anyhow!(
                    "forward: {} rope positions for {} tokens",
                    pos.len(),
                    input_ids.len()
                ));
            }
            if input_ids.is_empty() {
                return Err(anyhow!("forward: input_ids is empty"));
            }
            let ids_i32: Vec<i32> = input_ids.iter().map(|&u| u as i32).collect();
            let ids_arr = Array::from_slice(&ids_i32, &[input_ids.len() as i32]);
            self.forward_ids(
                &ids_arr,
                cache,
                last_only,
                capture_layer_ids,
                positions,
                soft,
            )
        }

        /// One decode step whose token is still an unevaluated array — the
        /// argmax of the step before it ([`Self::argmax_last_token_lazy`]).
        ///
        /// This is what lets a decode loop build step N+1 while step N is still
        /// running on the GPU: nothing here reads the previous token on the
        /// host. The graph is the one [`Self::forward_decode_shifted`] builds
        /// for `&[token]`, so the two agree bit for bit.
        pub fn forward_decode_lazy(
            &self,
            token: &Array,
            cache: &mut NativePromptCache,
            mrope_delta: i32,
        ) -> Result<Array> {
            let plan = if mrope_delta == 0 {
                RopePlan::Sequential
            } else {
                RopePlan::Shifted(mrope_delta)
            };
            let ids = mlx_rs::ops::reshape(token, &[1])
                .context("forward_decode_lazy: token to [1]")?
                .as_dtype(mlx_rs::Dtype::Int32)
                .context("forward_decode_lazy: token to int32")?;
            let (logits, _) =
                self.forward_ids(&ids, cache, /* last_only */ true, &[], plan, None)?;
            Ok(logits)
        }

        /// Whether a decode step can be built before the previous one has
        /// finished. It cannot when the graph reads a value back mid-way: SSD
        /// expert offload reads the routing indices on the host to know which
        /// experts to load, and the MTP capture slot would be overwritten by a
        /// step whose result nobody asked for yet.
        pub fn decode_pipelinable(&self) -> bool {
            self.offload.is_none() && !self.mtp_capture_enabled.load(Ordering::Relaxed)
        }

        /// The graph itself, from an already-built `[L]` int32 token array.
        fn forward_ids(
            &self,
            ids_arr: &Array,
            cache: &mut NativePromptCache,
            last_only: bool,
            capture_layer_ids: &[usize],
            positions: RopePlan<'_>,
            soft: VisionSoft<'_>,
        ) -> Result<(Array, Vec<Array>)> {
            if cache.len() != self.num_layers() {
                return Err(anyhow!(
                    "forward: cache.len()={} mismatches num_layers={}",
                    cache.len(),
                    self.num_layers()
                ));
            }
            let cfg = self.text_config();
            let l = ids_arr.shape()[0];
            let ablate = probe_ablate_for(l);

            let timing_on = fine_timing_active();
            let mut fine = FineTimings::default();

            // Embedding lookup. The production checkpoint stores
            // `embed_tokens` as MXFP4-quantized; the lookup returns bf16,
            // which we cast to f32 for downstream determinism.
            let t_embed = timing_on.then(Instant::now);
            let embed_raw = quantized_embedding_lookup_with_mode(
                &self.embed_weight,
                &self.embed_scales,
                self.embed_biases.as_ref(),
                ids_arr,
                self.embed_group,
                self.embed_bits,
                self.embed_mode,
            )
            .context("forward: embed_tokens lookup failed")?;
            let embed_f32 = Self::to_f32(embed_raw, "forward.embed_tokens")?;
            let hidden_dim = cfg.hidden_size as i32;
            let hidden_states = mlx_rs::ops::reshape(&embed_f32, &[1, l, hidden_dim])
                .context("forward: reshape embeddings to [1, L, hidden] failed")?;

            // Vision splice. Unlike Gemma 4 there is no embedding scale to
            // order against — the image features simply replace the
            // placeholder rows' embeddings.
            let hidden_states = match soft {
                None => hidden_states,
                Some((span_start, runs, blocks)) => self
                    .splice_soft_tokens(&hidden_states, span_start as i32, l, runs, blocks)
                    .context("forward: splice vision soft tokens")?,
            };

            if let Some(t0) = t_embed {
                hidden_states
                    .eval()
                    .context("forward: timing eval(embed) failed")?;
                fine.embed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }

            // Mask rule mirrors `create_attention_mask`: L==1 → no mask;
            // L>1 → causal. (cache.offset > 0 with L==1 is the decode regime
            // where SDPA needs no mask because the new query attends across
            // the full history.)
            let causal = l > 1;

            // Per-target-layer capture buffer. Empty when capture_layer_ids
            // is empty (the existing forward / forward_with_opts call paths).
            // For DFlash, the caller passes `target_layer_ids` (typically 5
            // layers on Qwen3.6-A3B-DFlash: [1, 10, 19, 28, 37]) and consumes
            // the resulting `[1, L, hidden]` clones as cross-attn ctx.
            let mut captured: Vec<Array> = Vec::with_capacity(capture_layer_ids.len());

            let mut hidden_states = hidden_states;
            for layer_idx in 0..self.num_layers() {
                let layer_w = &self.layer_weights[layer_idx];
                let input_norm_w = match &layer_w.attn {
                    AttnLayerWeights::Linear(l) => &l.input_layernorm,
                    AttnLayerWeights::Full(f) => &f.input_layernorm,
                };
                let normed = rms_norm(&hidden_states, input_norm_w, cfg.rms_norm_eps)?;

                let layer_cache = cache
                    .layer_mut(layer_idx)
                    .ok_or_else(|| anyhow!("forward: cache layer {layer_idx} missing"))?;
                let is_linear = self.is_linear_per_layer[layer_idx];
                if timing_on {
                    reset_layer_sub_timings();
                }
                let t_attn = timing_on.then(Instant::now);
                let attn = if (is_linear && ablate.gdn) || (!is_linear && ablate.attn) {
                    mlx_rs::ops::multiply(&normed, Array::from_f32(0.0))?
                } else if is_linear {
                    let lin = layer_cache.as_linear_mut()?;
                    self.layer_linear_attn_forward(&normed, layer_idx, lin)?
                } else if matches!(layer_cache, NativeLayerCache::FullTurboquant(_)) {
                    let tq = layer_cache.as_full_turboquant_mut()?;
                    self.layer_full_attn_forward_tq(&normed, layer_idx, causal, tq, positions)?
                } else if matches!(layer_cache, NativeLayerCache::FullQuantized(_)) {
                    let qc = layer_cache.as_full_quantized_mut()?;
                    self.layer_full_attn_forward_quant(&normed, layer_idx, causal, qc, positions)?
                } else {
                    let kv = layer_cache.as_full_mut()?;
                    self.layer_full_attn_forward(&normed, layer_idx, causal, kv, positions)?
                };
                if let Some(t0) = t_attn {
                    attn.eval().context("forward: timing eval(attn) failed")?;
                    let dt = t0.elapsed().as_secs_f64() * 1000.0;
                    if is_linear {
                        fine.linear_attn_ms += dt;
                        fine.linear_attn_count += 1;
                        let sub = drain_layer_sub_timings();
                        fine.linear_in_proj_ms += sub.linear_in_proj_ms;
                        fine.linear_conv_ms += sub.linear_conv_ms;
                        fine.linear_norm_qk_ms += sub.linear_norm_qk_ms;
                        fine.linear_ssm_ms += sub.linear_ssm_ms;
                        fine.linear_out_proj_ms += sub.linear_out_proj_ms;
                    } else {
                        fine.full_attn_ms += dt;
                        fine.full_attn_count += 1;
                    }
                }
                let h = mlx_rs::ops::add(&hidden_states, &attn)
                    .context("forward: residual add (post-attn) failed")?;

                let post_norm_w = match &layer_w.attn {
                    AttnLayerWeights::Linear(l) => &l.post_attention_layernorm,
                    AttnLayerWeights::Full(f) => &f.post_attention_layernorm,
                };
                let h_normed = rms_norm(&h, post_norm_w, cfg.rms_norm_eps)?;
                if timing_on {
                    reset_layer_sub_timings();
                }
                let t_moe = timing_on.then(Instant::now);
                let mlp_out = if ablate.moe {
                    mlx_rs::ops::multiply(&h_normed, Array::from_f32(0.0))?
                } else {
                    self.layer_moe_forward(&h_normed, layer_idx)?
                };
                if let Some(t0) = t_moe {
                    mlp_out.eval().context("forward: timing eval(moe) failed")?;
                    fine.moe_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    fine.moe_count += 1;
                    let sub = drain_layer_sub_timings();
                    fine.moe_routing_ms += sub.moe_routing_ms;
                    fine.moe_switch_glu_ms += sub.moe_switch_glu_ms;
                    fine.moe_shared_expert_ms += sub.moe_shared_expert_ms;
                }
                hidden_states = mlx_rs::ops::add(&h, &mlp_out)
                    .context("forward: residual add (post-mlp) failed")?;

                // DFlash target-hidden capture: record the post-MLP residual
                // (i.e., this layer's output) for any requested target layer.
                // Mirrors `_LayerHook.__call__` in `dflash_runtime.py` which
                // records `out = self._layer(*args, **kwargs)` — that's the
                // DecoderLayer's return, which equals `h + self.mlp(...)` =
                // post-MLP residual. Push order matches `capture_layer_ids`
                // input order so the caller's `concat(axis=-1)` lines up with
                // the draft `fc` weight rows.
                for &cap_id in capture_layer_ids {
                    if cap_id == layer_idx {
                        captured.push(hidden_states.clone());
                    }
                }
            }

            // MTP capture: stash the trunk hidden the head reads (the post-MLP
            // residual, or that after the final norm: `TrunkHidden`) when the MTP
            // path is active. Consumed by `mtp_step` as the MTP block's `h_pre`
            // input; overwritten each forward, drained by `take_captured_h()`.
            if self.mtp_capture_enabled.load(Ordering::Relaxed)
                && let Ok(mut slot) = self.mtp_capture_slot.lock()
            {
                let after_norm = self.mtp.as_ref().is_some_and(|b| {
                    b.trunk_hidden == crate::qwen3_5_mtp::TrunkHidden::AfterFinalNorm
                });
                *slot = Some(if after_norm {
                    rms_norm(&hidden_states, &self.final_norm_weight, cfg.rms_norm_eps)?
                } else {
                    hidden_states.clone()
                });
            }

            // Final RMSNorm + lm_head projection. `tie_word_embeddings = false`
            // for the 35B production checkpoint; we still cover the tied path
            // for forward-compat with smaller variants.
            //
            // last_only short-circuit: when the caller only needs the next
            // token's logits (prefill / extend / decode_step), slice
            // hidden_states to position L-1 BEFORE the lm_head matmul. This
            // collapses lm_head from `[1, L, hidden] @ W^T → [1, L, vocab]`
            // to `[1, 1, hidden] @ W^T → [1, 1, vocab]`, saving
            // `(L-1) * hidden * vocab` FMAs. The next-token argmax sees an
            // identical scalar because we slice before the matmul, which is
            // a row-wise linear op — bit-identical with the old path's
            // `take_axis(L-1)` after the matmul.
            let hidden_for_head = if last_only && l > 1 {
                // 1-element index keeps axis 1 (shape [1, 1, hidden]) so the
                // final lm_head + argmax_last_token contract `ndim == 3` is
                // preserved. `Array::from_int` would drop the axis and
                // produce ndim=2, which the next-token argmax rejects.
                let idx_last = Array::from_slice(&[l - 1], &[1]);
                hidden_states
                    .take_axis(&idx_last, 1)
                    .context("forward: slice hidden_states to last position failed")?
            } else {
                hidden_states.clone()
            };
            let t_lm = timing_on.then(Instant::now);
            let normed_out = rms_norm(&hidden_for_head, &self.final_norm_weight, cfg.rms_norm_eps)?;
            let logits = if ablate.lm_head {
                let total = normed_out.sum_axis(-1, true)?;
                mlx_rs::ops::broadcast_to(&total, &[1, 1, cfg.vocab_size as i32])?
            } else if let Some(lm_head) = &self.lm_head {
                lm_head.apply(&normed_out)?
            } else {
                // Tied path — fold the embed tensors directly.
                quantized_matmul_with_mode(
                    &normed_out,
                    &self.embed_weight,
                    &self.embed_scales,
                    None,
                    true,
                    self.embed_group,
                    self.embed_bits,
                    self.embed_mode,
                )
                .context("forward: tied lm_head matmul failed")?
            };
            let logits_f32 = Self::to_f32(logits, "forward.lm_head")?;
            if let Some(t0) = t_lm {
                logits_f32
                    .eval()
                    .context("forward: timing eval(lm_head) failed")?;
                fine.lm_head_ms = t0.elapsed().as_secs_f64() * 1000.0;
                // Decode-component breakdown (L==1): localizes the non-matmul
                // (SSM/conv/norm) cost vs the matmul (in/out_proj/moe/lm_head) so
                // custom-kernel work targets the right thing. Per-component eval
                // barriers inflate absolute ms but the SPLIT is valid.
                eprintln!(
                    "[native-decode-fine] L={} embed={:.2} full_attn={:.2}/{} lin_attn={:.2}/{} moe={:.2}/{} lm_head={:.2} | lin_sub: in_proj={:.2} conv={:.2} norm_qk={:.2} ssm={:.2} out_proj={:.2}",
                    l,
                    fine.embed_ms,
                    fine.full_attn_ms,
                    fine.full_attn_count,
                    fine.linear_attn_ms,
                    fine.linear_attn_count,
                    fine.moe_ms,
                    fine.moe_count,
                    fine.lm_head_ms,
                    fine.linear_in_proj_ms,
                    fine.linear_conv_ms,
                    fine.linear_norm_qk_ms,
                    fine.linear_ssm_ms,
                    fine.linear_out_proj_ms,
                );
                store_fine_timings(fine);
            }
            Ok((logits_f32, captured))
        }

        /// Phase 1b (Stage 0): one batched decode forward over N single-token
        /// sequences, each with its own per-seq cache. Returns one argmax token
        /// per seq in input order.
        ///
        /// The weight-bound work — embed, RMSNorm, residuals, **MoE**, and
        /// **lm_head** — runs batched over `[N, 1, hidden]`, amortizing the
        /// dominant decode cost (expert/projection weight reads) across N tokens.
        /// **Linear-attn (Mamba) layers** are batched by stacking the N seqs'
        /// conv/ssm states along axis 0 into a transient cache and calling the
        /// existing (batch-native `gated_delta_step_kernel`) forward once, then
        /// splitting the updated states back. **Full-attn layers** run the
        /// existing single-seq `layer_full_attn_forward` per seq in a loop (each
        /// using its own KV cache / offset / RoPE) and stack the outputs — this
        /// is bit-identical to single-seq decode by construction (Stage 1 will
        /// batch the full-attn projections; the per-seq SDPA stays).
        ///
        /// `caches[i]` is sequence `i`'s cache; `caches.len() == tokens.len()`.
        /// N==1 is NOT special-cased here (the runner delegates N==1 to
        /// `decode_step` to keep that path byte-identical).
        pub fn forward_decode_batch(
            &self,
            tokens: &[u32],
            caches: &mut [&mut NativePromptCache],
            shared: Option<&SharedPrefixKv>,
        ) -> Result<Vec<u32>> {
            let n = tokens.len();
            if n == 0 {
                return Ok(Vec::new());
            }
            if caches.len() != n {
                return Err(anyhow!(
                    "forward_decode_batch: caches.len()={} != tokens.len()={n}",
                    caches.len()
                ));
            }
            let num_layers = self.num_layers();
            for (i, c) in caches.iter().enumerate() {
                if c.len() != num_layers {
                    return Err(anyhow!(
                        "forward_decode_batch: cache[{i}].len()={} != num_layers={num_layers}",
                        c.len()
                    ));
                }
            }
            let cfg = self.text_config();
            let hidden_dim = cfg.hidden_size as i32;
            let nn = n as i32;

            // Embedding: one token per seq → [N, hidden] → [N, 1, hidden].
            let ids_i32: Vec<i32> = tokens.iter().map(|&u| u as i32).collect();
            let ids_arr = Array::from_slice(&ids_i32, &[nn]);
            let embed_raw = quantized_embedding_lookup_with_mode(
                &self.embed_weight,
                &self.embed_scales,
                self.embed_biases.as_ref(),
                &ids_arr,
                self.embed_group,
                self.embed_bits,
                self.embed_mode,
            )
            .context("forward_decode_batch: embed lookup failed")?;
            let embed_f32 = Self::to_f32(embed_raw, "forward_decode_batch.embed")?;
            let mut hidden_states = mlx_rs::ops::reshape(&embed_f32, &[nn, 1, hidden_dim])
                .context("forward_decode_batch: reshape embed [N,1,hidden] failed")?;

            for layer_idx in 0..num_layers {
                let layer_w = &self.layer_weights[layer_idx];
                let input_norm_w = match &layer_w.attn {
                    AttnLayerWeights::Linear(l) => &l.input_layernorm,
                    AttnLayerWeights::Full(f) => &f.input_layernorm,
                };
                let normed = rms_norm(&hidden_states, input_norm_w, cfg.rms_norm_eps)?;

                let attn = if self.is_linear_per_layer[layer_idx] {
                    // Mamba: stack N per-seq states → transient → batched kernel → split back.
                    let nslots = caches[0]
                        .layer_mut(layer_idx)
                        .ok_or_else(|| anyhow!("forward_decode_batch: layer {layer_idx} missing"))?
                        .as_linear_mut()?
                        .len();
                    let mut transient = NativeArraysCache::new(nslots);
                    for slot in 0..nslots {
                        let mut parts: Vec<Array> = Vec::with_capacity(n);
                        for c in caches.iter_mut() {
                            let lin = c
                                .layer_mut(layer_idx)
                                .ok_or_else(|| {
                                    anyhow!("forward_decode_batch: layer {layer_idx} missing")
                                })?
                                .as_linear_mut()?;
                            let a = lin.get(slot).ok_or_else(|| {
                                anyhow!(
                                    "forward_decode_batch: linear layer {layer_idx} slot {slot} \
                                     empty (seq not prefilled?)"
                                )
                            })?;
                            parts.push(a.clone());
                        }
                        let refs: Vec<&Array> = parts.iter().collect();
                        let stacked = mlx_rs::ops::concatenate(&refs, 0)
                            .context("forward_decode_batch: stack linear state failed")?;
                        transient.set(slot, stacked)?;
                    }
                    let out = self.layer_linear_attn_forward(&normed, layer_idx, &mut transient)?;
                    for slot in 0..nslots {
                        let updated = transient
                            .get(slot)
                            .ok_or_else(|| {
                                anyhow!("forward_decode_batch: transient slot {slot} empty")
                            })?
                            .clone();
                        for (i, c) in caches.iter_mut().enumerate() {
                            let idx_i = Array::from_slice(&[i as i32], &[1]);
                            let part = updated
                                .take_axis(&idx_i, 0)
                                .context("forward_decode_batch: split linear state failed")?;
                            c.layer_mut(layer_idx)
                                .unwrap()
                                .as_linear_mut()?
                                .set(slot, part)?;
                        }
                    }
                    for c in caches.iter_mut() {
                        c.layer_mut(layer_idx).unwrap().as_linear_mut()?.advance(1);
                    }
                    out
                } else {
                    // Full-attn. Plain (bf16) caches batch the q/k/v/o projections
                    // (Stage 1); compressed caches (TurboQuant, affine-quantized)
                    // fall back to per-seq whole-layer.
                    let is_compressed = matches!(
                        caches[0].layer_mut(layer_idx).ok_or_else(|| anyhow!(
                            "forward_decode_batch: layer {layer_idx} missing"
                        ))?,
                        NativeLayerCache::FullTurboquant(_) | NativeLayerCache::FullQuantized(_)
                    );
                    if is_compressed {
                        let mut parts: Vec<Array> = Vec::with_capacity(n);
                        for (i, c) in caches.iter_mut().enumerate() {
                            let idx_i = Array::from_slice(&[i as i32], &[1]);
                            let normed_i = normed.take_axis(&idx_i, 0).context(
                                "forward_decode_batch: slice seq for compressed full-attn failed",
                            )?;
                            let layer = c.layer_mut(layer_idx).unwrap();
                            parts.push(if let NativeLayerCache::FullQuantized(qc) = layer {
                                self.layer_full_attn_forward_quant(
                                    &normed_i,
                                    layer_idx,
                                    false,
                                    qc,
                                    RopePlan::Sequential,
                                )?
                            } else {
                                self.layer_full_attn_forward_tq(
                                    &normed_i,
                                    layer_idx,
                                    false,
                                    layer.as_full_turboquant_mut()?,
                                    RopePlan::Sequential,
                                )?
                            });
                        }
                        let refs: Vec<&Array> = parts.iter().collect();
                        mlx_rs::ops::concatenate(&refs, 0)
                            .context("forward_decode_batch: stack TQ full-attn outputs failed")?
                    } else {
                        let mut layer_caches: Vec<&mut NativeLayerCache> = caches
                            .iter_mut()
                            .map(|c| {
                                c.layer_mut(layer_idx).ok_or_else(|| {
                                    anyhow!("forward_decode_batch: layer {layer_idx} missing")
                                })
                            })
                            .collect::<Result<_>>()?;
                        let shared_layer =
                            shared.and_then(|s| s.layers.get(layer_idx).and_then(|o| o.as_ref()));
                        self.layer_full_attn_forward_batch(
                            &normed,
                            layer_idx,
                            &mut layer_caches,
                            shared_layer,
                        )?
                    }
                };

                let h = mlx_rs::ops::add(&hidden_states, &attn)
                    .context("forward_decode_batch: residual add (post-attn) failed")?;
                let post_norm_w = match &layer_w.attn {
                    AttnLayerWeights::Linear(l) => &l.post_attention_layernorm,
                    AttnLayerWeights::Full(f) => &f.post_attention_layernorm,
                };
                let h_normed = rms_norm(&h, post_norm_w, cfg.rms_norm_eps)?;
                let mlp_out = self.layer_moe_forward(&h_normed, layer_idx)?;
                hidden_states = mlx_rs::ops::add(&h, &mlp_out)
                    .context("forward_decode_batch: residual add (post-mlp) failed")?;
            }

            // Final norm + lm_head over [N, 1, hidden] → [N, 1, vocab], per-row argmax.
            let normed_out = rms_norm(&hidden_states, &self.final_norm_weight, cfg.rms_norm_eps)?;
            let logits = if let Some(lm_head) = &self.lm_head {
                lm_head.apply(&normed_out)?
            } else {
                quantized_matmul_with_mode(
                    &normed_out,
                    &self.embed_weight,
                    &self.embed_scales,
                    None,
                    true,
                    self.embed_group,
                    self.embed_bits,
                    self.embed_mode,
                )
                .context("forward_decode_batch: tied lm_head matmul failed")?
            };
            let logits_f32 = Self::to_f32(logits, "forward_decode_batch.lm_head")?;
            argmax_rows(&logits_f32)
        }

        // ─────────────────────────────────────────────────────────────────
        // MTP (Multi-Token Prediction) — speculative decode head wiring.
        // Mirrors `gemma4_moe::mtp_step` Steps A-E, retargeted for Qwen3.6's
        // hybrid (linear-attn + full-attn) trunk. The MTP block lives at
        // `qwen3_5_mtp::Qwen35MtpBlock` and is loaded separately (see
        // `qwen3_5_mtp::load_block_from_hf`).
        // ─────────────────────────────────────────────────────────────────

        /// Install a loaded MTP block onto this trunk. Validates that the
        /// block's static dims line up with the trunk's `text_config`. Idempotent
        /// in spirit — re-enabling replaces the prior block.
        pub fn try_enable_mtp(&mut self, block: Qwen35MtpBlock) -> Result<()> {
            if self.offload.is_some() {
                return Err(anyhow!(
                    "MTP is not available while routed experts are offloaded to SSD: \
                     verifying several tokens at once multiplies the expert reads"
                ));
            }
            let cfg = self.text_config();
            if block.dims.hidden_size != cfg.hidden_size {
                return Err(anyhow!(
                    "try_enable_mtp: block.hidden_size {} != trunk.hidden_size {}",
                    block.dims.hidden_size,
                    cfg.hidden_size
                ));
            }
            if block.dims.num_attention_heads != cfg.num_attention_heads {
                return Err(anyhow!(
                    "try_enable_mtp: block.num_attention_heads {} != trunk {}",
                    block.dims.num_attention_heads,
                    cfg.num_attention_heads
                ));
            }
            if block.dims.num_key_value_heads != cfg.num_key_value_heads {
                return Err(anyhow!(
                    "try_enable_mtp: block.num_key_value_heads {} != trunk {}",
                    block.dims.num_key_value_heads,
                    cfg.num_key_value_heads
                ));
            }
            if block.dims.head_dim != cfg.head_dim {
                return Err(anyhow!(
                    "try_enable_mtp: block.head_dim {} != trunk {}",
                    block.dims.head_dim,
                    cfg.head_dim
                ));
            }
            self.mtp_draft_lm_head = if mtp_coarse_head::get() {
                coarse_lm_head(&self.trunk_lm_head_view())?
            } else {
                None
            };
            self.mtp = Some(block);
            Ok(())
        }

        /// True once `try_enable_mtp` has installed a drafter block.
        pub fn mtp_enabled(&self) -> bool {
            self.mtp.is_some()
        }

        fn set_mtp_capture_enabled(&self, on: bool) {
            self.mtp_capture_enabled.store(on, Ordering::Relaxed);
        }

        fn ssm_capture_enabled(&self) -> bool {
            self.ssm_capture_enabled.load(Ordering::Relaxed)
        }
        fn set_ssm_capture_enabled(&self, on: bool) {
            self.ssm_capture_enabled.store(on, Ordering::Relaxed);
            if on && let Ok(mut s) = self.ssm_capture_slot.lock() {
                s.clear();
            }
        }
        fn push_ssm_capture(&self, layer_idx: usize, state_per_pos: Array, conv_input: Array) {
            if let Ok(mut s) = self.ssm_capture_slot.lock() {
                s.push((layer_idx, state_per_pos, conv_input));
            }
        }
        fn take_ssm_captures(&self) -> Vec<(usize, Array, Array)> {
            self.ssm_capture_slot
                .lock()
                .map(|mut s| std::mem::take(&mut *s))
                .unwrap_or_default()
        }

        /// O(1) capture-commit (Step E): install the accepted-prefix SSM+conv
        /// state per linear layer (index-select from the per-position capture)
        /// and truncate full-attn layers — replacing the O(D) replay forward.
        /// `keep` = number of verify tokens to retain (1 next_token + accepted).
        fn commit_captured(
            &self,
            cache: &mut NativePromptCache,
            captures: &[(usize, Array, Array)],
            keep: usize,
            target_offset: usize,
        ) -> Result<()> {
            use std::collections::HashMap;
            let cap: HashMap<usize, (&Array, &Array)> =
                captures.iter().map(|(i, s, c)| (*i, (s, c))).collect();
            // The selected states, evaluated together at the end. An `eval` per state was a
            // blocking round trip each, two per linear layer: ~10 ms of a 27B reject.
            let mut selected: Vec<Array> = Vec::with_capacity(2 * captures.len());
            for (layer_idx, layer) in cache.layers_mut().iter_mut().enumerate() {
                match layer {
                    NativeLayerCache::Full(kv) => {
                        kv.truncate_to(target_offset).with_context(|| {
                            format!("commit_captured: truncate full layer {layer_idx}")
                        })?;
                    }
                    other @ NativeLayerCache::FullTurboquant(_) => {
                        // TurboQuant KV rollback semantics not validated for
                        // capture-commit; fall back is the replay path (caller
                        // only uses capture-commit when dense KV).
                        let _ = other;
                        return Err(anyhow!(
                            "commit_captured: FullTurboquant layer {layer_idx} unsupported (use replay path / dense KV)"
                        ));
                    }
                    NativeLayerCache::FullQuantized(qc) => {
                        qc.truncate_to(target_offset).with_context(|| {
                            format!("commit_captured: truncate quantized layer {layer_idx}")
                        })?;
                    }
                    NativeLayerCache::Linear(arr) => {
                        let (spp, cin) = cap.get(&layer_idx).ok_or_else(|| {
                            anyhow!("commit_captured: missing capture for linear layer {layer_idx}")
                        })?;
                        let s_verify = spp.shape()[1] as usize; // K+1
                        // SSM state after `keep` tokens = spp[:, keep-1].
                        let parts = mlx_rs::ops::split_equal(spp, s_verify as i32, 1)
                            .context("commit_captured: split state_per_pos")?;
                        let sslab = &parts[keep - 1]; // [b,1,nv,dv,dn]
                        let sh = sslab.shape();
                        let ssm = mlx_rs::ops::reshape(sslab, &[sh[0], sh[2], sh[3], sh[4]])
                            .context("commit_captured: reshape ssm state")?;
                        // Conv state after `keep` tokens = cin[:, keep : keep+n_keep].
                        let cols = cin.shape()[1] as usize;
                        let n_keep = cols - s_verify;
                        let idx: Vec<i32> = (keep as i32..(keep as i32 + n_keep as i32)).collect();
                        let idx_arr = Array::from_slice(&idx, &[n_keep as i32]);
                        let conv = mlx_rs::ops::indexing::take_axis(cin, &idx_arr, 1)
                            .context("commit_captured: slice conv state")?;
                        selected.extend([ssm.clone(), conv.clone()]);
                        arr.set_slot(1, Some(ssm))
                            .context("commit_captured: set ssm slot")?;
                        arr.set_slot(0, Some(conv))
                            .context("commit_captured: set conv slot")?;
                        arr.set_offset(target_offset);
                    }
                }
            }
            // Materialized so the per-position captures behind them can go, without waiting.
            mlx_rs::transforms::async_eval(selected.iter())
                .context("commit_captured: evaluate the selected states")?;
            Ok(())
        }

        fn take_captured_h(&self) -> Option<Array> {
            self.mtp_capture_slot.lock().ok().and_then(|mut s| s.take())
        }

        /// The trunk's lm_head as a `ResolvedLinear` — direct reference
        /// (refcount bump) to the same packed/scales/biases tensors. Falls
        /// back to the tied-embed tensors when `lm_head` is None (matches the
        /// trunk forward path's tied lm_head branch).
        fn trunk_lm_head_view(&self) -> ResolvedLinear {
            if let Some(lm) = &self.lm_head {
                lm.clone()
            } else {
                ResolvedLinear {
                    weight: self.embed_weight.clone(),
                    scales: self.embed_scales.clone(),
                    biases: None,
                    group_size: self.embed_group,
                    bits: self.embed_bits,
                    mode: self.embed_mode,
                }
            }
        }

        /// Look up the embedding for a single token id and reshape to
        /// `[1, 1, hidden]`. Mirrors the embed lookup at the head of
        /// `forward_impl` — same quant path, dtype cast, reshape — but as a
        /// standalone helper for the MTP drafter loop (Step B). No embed scale
        /// multiply (Qwen3.6's MTP convention; cf. gemma4 which multiplies by
        /// `sqrt(hidden_size)`).
        fn embed_lookup_single(&self, token_id: u32) -> Result<Array> {
            self.embed_lookup_ids(&Array::from_slice(&[token_id as i32], &[1]))
        }

        /// [`Self::embed_lookup_single`] of a `[n]` int32 token array, `[1, n, hidden]`; it may
        /// still be unevaluated (the drafter's own argmax).
        fn embed_lookup_ids(&self, ids_arr: &Array) -> Result<Array> {
            let raw = quantized_embedding_lookup_with_mode(
                &self.embed_weight,
                &self.embed_scales,
                self.embed_biases.as_ref(),
                ids_arr,
                self.embed_group,
                self.embed_bits,
                self.embed_mode,
            )
            .context("mtp_step: embed_lookup_single failed")?;
            let f32 = Self::to_f32(raw, "mtp_step.embed")?;
            let hidden = self.text_config().hidden_size as i32;
            mlx_rs::ops::reshape(&f32, &[1, ids_arr.size() as i32, hidden])
                .context("mtp_step: embed reshape [1, n, hidden] failed")
        }

        /// Pull one position's logit row from a `[1, L, vocab]` array into a
        /// host `Vec<f32>`. Used by the MTP sampling path to build the
        /// target/draft distributions for Leviathan rejection acceptance.
        /// `pos` is along axis 1 (`-1` = last).
        fn logits_row_to_cpu_f32(&self, logits: &Array, pos: i32) -> Result<Vec<f32>> {
            let l = logits.shape()[1];
            let p = if pos < 0 { l + pos } else { pos };
            let idx = Array::from_slice(&[p], &[1]);
            let row = logits
                .take_axis(&idx, 1)
                .context("mtp sampling: take_axis(pos) failed")?
                .as_dtype(mlx_rs::Dtype::Float32)
                .context("mtp sampling: cast row to f32 failed")?;
            row.eval().context("mtp sampling: eval row failed")?;
            Ok(row.as_slice::<f32>().to_vec())
        }

        /// One MTP speculative step.
        ///
        /// Pre-state contract: `trunk_cache` is positioned at offset `M` —
        /// `committed_token` is NOT yet in the cache. `mtp_kv` is the MTP
        /// block's own KV cache (one full-attention layer); cleared at the
        /// start of every call (fresh K-step extrapolation, no cross-call
        /// drafter context).
        ///
        /// Steps:
        ///   A. Trunk decode `committed_token` (T=1) under `mtp_capture_enabled`.
        ///      Cache offset M → M+1. Captures the trunk's post-MLP residual
        ///      (pre-final-norm hidden) into `mtp_capture_slot`. Argmax of the
        ///      trunk's logits → `next_token`.
        ///   B. Drafter loop k=0..n_draft — `mtp_block.forward(embed(last_tok),
        ///      last_h, mtp_kv, false, trunk_final_norm, trunk_lm_head)`. The
        ///      block's own KV cache advances by 1 per iteration. `last_h`
        ///      threads the post-residual `new_h_pre` into the next iteration.
        ///   C. Trunk verify forward `[next_token, draft_0..draft_{K-1}]` at
        ///      S=K+1. Cache offset M+1 → M+K+2. Returns `[1, K+1, vocab]`
        ///      logits.
        ///   D. Accept-reject: argmax verify_logits per position → `preds`.
        ///      Sequentially accept while `preds[k] == drafts[k]`, break on
        ///      first mismatch.
        ///   E. On partial reject (n_accepted < K): restore the pre-Step-C
        ///      trunk-cache snapshot (back to M+1) and replay
        ///      `[next_token, drafts[..n_accepted]]` at S=1+n_accepted via the
        ///      regular trunk forward to land the cache at
        ///      target = M+1+1+n_accepted. The snapshot+replay path is
        ///      mandatory because the trunk's linear-attention (Mamba) layers
        ///      have non-truncatable SSM state — gemma4's `truncate_to`
        ///      shortcut works only for KV-based caches.
        ///
        /// Returns `MtpStepOutput { committed, n_attempted, n_accepted }`.
        /// The last element of `committed` is `preds[n_accepted]` — the
        /// trunk's prediction at the first non-accepted position, which is
        /// NOT in the cache yet and must be fed as `committed_token` to the
        /// next `mtp_step()` call.
        pub fn mtp_step(
            &self,
            trunk_cache: &mut NativePromptCache,
            history: &mut MtpHistory,
            committed_token: u32,
            n_draft: usize,
            sampling: &SamplingConfig,
        ) -> Result<MtpStepOutput> {
            if n_draft == 0 {
                return Err(anyhow!("mtp_step: n_draft must be >= 1"));
            }
            // Sampling config for Leviathan/Chen rejection acceptance. When
            // `temperature <= 0` the whole path stays GREEDY (argmax exact
            // match) — byte-identical to the pre-sampling behavior. With
            // `temperature > 0`, drafts are SAMPLED from `q` and accepted via
            // `min(1, p/q)` + residual, so accept rate rises toward the
            // sampling regime (MTPLX ~70% @ temp 0.6) instead of greedy ~57%.
            // Penalties are disabled here (per-position window consistency
            // between p and q is hard to guarantee); temp/top_p/top_k drive it.
            // The caller's config, verbatim except for a `top_p` guard.
            //
            // This used to be rebuilt here from a handful of scalars with
            // `..default()`, which silently dropped `top_k`, `min_p` and every
            // penalty: measured on Qwen3.8-27B, `top_k: 1` at temperature 1.5
            // returned 3/3 distinct garbled replies instead of collapsing to
            // the argmax. Taking the whole struct is what stops the next knob
            // from being dropped the same way.
            //
            // History-dependent penalties are the one thing this cannot honour
            // — see `mtp_sampling_is_supported`, which keeps such requests off
            // this path entirely rather than letting them run with the penalty
            // quietly disabled.
            let cfg = SamplingConfig {
                top_p: if sampling.top_p > 0.0 {
                    sampling.top_p
                } else {
                    1.0
                },
                ..*sampling
            };
            // 1-forward restructure (MTPLX-style): drop the per-cycle Step-A
            // trunk forward by carrying the verify hidden across cycles. The
            // committed/correction token is verified as `verify_in[0]` instead
            // of forwarded separately, halving trunk forwards per cycle.
            //
            // Removing Step A also removes a guaranteed token, so this pays only
            // when the verify of K+1 tokens costs little more than one step. A/B:
            // dense 9B (acc 0.63) 32.8->38.1 tok/s +16%, 27B (0.69) 14.8->17.4
            // +18%. MoE 35B-A3B lost 4% once (0.56, 72.5->69.9) and now wins with
            // the row-exact matvecs' cheaper verify: MTPLX head, K=1, acceptance
            // 0.45, 68.4 -> 80.6 tok/s. Default ON; `LUMEN_MTP_ONE_FORWARD=0` keeps
            // the two-forward cycle.
            let one_forward = std::env::var("LUMEN_MTP_ONE_FORWARD").map_or(true, |v| v != "0");
            if one_forward {
                return self.mtp_step_one_forward(
                    trunk_cache,
                    history,
                    committed_token,
                    n_draft,
                    &cfg,
                );
            }
            let block = self
                .mtp
                .as_ref()
                .ok_or_else(|| anyhow!("mtp_step: MTP not enabled (call try_enable_mtp first)"))?;

            let m_pre = trunk_cache.full_attn_offset();

            // Sampling vs greedy. Deterministic per-step RNG (seed + cache
            // offset) so the same prompt reproduces the same draws.
            let sampling = cfg.temperature > 0.0;
            let mut rng = Xorshift64::at_position(cfg.seed, m_pre as u64, MTP_RNG_STREAM);

            // Reset the MTP block's own KV cache — every 2-forward mtp_step is a
            // fresh K-step extrapolation (the head history is the 1-forward
            // cycle's). Cross-call attention context lives in the TRUNK cache.
            history.clear();
            let mtp_kv = &mut history.kv;

            // === Step A: trunk decode `committed_token` + capture last hidden ===
            self.set_mtp_capture_enabled(true);
            let logits_a = self
                .forward_with_opts(&[committed_token], trunk_cache, /* last_only */ true)
                .context("mtp_step: Step A trunk forward")?;
            self.set_mtp_capture_enabled(false);
            let trunk_h = self
                .take_captured_h()
                .ok_or_else(|| anyhow!("mtp_step: Step A failed to capture trunk last hidden"))?;
            // The capture is already the trunk hidden the head reads (`TrunkHidden`).
            // `next_token` is the trunk's guaranteed token. Greedy: argmax.
            // Sampling: a genuine sample from the trunk distribution, so the
            // committed stream is a valid sample at temperature T.
            let next_token = if sampling {
                let mut row = self.logits_row_to_cpu_f32(&logits_a, -1)?;
                let p = sampling_distribution(&mut row, &[], &cfg);
                sample_distribution(&p, &mut rng)
            } else {
                self.argmax_last_token(&logits_a)
                    .context("mtp_step: Step A argmax next_token")?
            };
            // trunk_cache offset is now M+1.

            // === Step B: drafter loop ===
            // Greedy: pick the draft via argmax. Sampling: draw the draft from
            // its distribution `q` and STASH `q` (Leviathan acceptance needs
            // q[draft] and the residual (p-q)+ at the reject position).
            let trunk_final_norm_w = self.final_norm_weight.clone();
            let trunk_lm_head = self.trunk_lm_head_view();
            let mut last_h = trunk_h;
            let mut last_tok = next_token;
            let mut drafts: Vec<u32> = Vec::with_capacity(n_draft);
            let mut draft_qs: Vec<Vec<f32>> = if sampling {
                Vec::with_capacity(n_draft)
            } else {
                Vec::new()
            };
            for k in 0..n_draft {
                let embeds = self
                    .embed_lookup_single(last_tok)
                    .with_context(|| format!("mtp_step: Step B embed k={k}"))?;
                let (logits_b, new_h) = block
                    .forward(
                        &embeds,
                        &last_h,
                        mtp_kv,
                        /* causal */ false,
                        &trunk_final_norm_w,
                        &trunk_lm_head,
                    )
                    .with_context(|| format!("mtp_step: Step B block.forward k={k}"))?;
                let draft_tok = if sampling {
                    let mut row = self.logits_row_to_cpu_f32(&logits_b, -1)?;
                    let q = sampling_distribution(&mut row, &[], &cfg);
                    let d = sample_distribution(&q, &mut rng);
                    draft_qs.push(q);
                    d
                } else {
                    self.argmax_last_token(&logits_b)
                        .with_context(|| format!("mtp_step: Step B argmax k={k}"))?
                };
                drafts.push(draft_tok);
                last_h = new_h;
                last_tok = draft_tok;
            }
            // mtp_kv offset is now n_draft (drafter wrote one slot per draft).

            // Snapshot trunk_cache pre-Step-C. Shallow snapshot is cheap
            // (refcount bump per layer) and consumed once on partial reject.
            // Position recorded is `m_pre + 1` — the offset of the cache
            // RIGHT BEFORE the verify forward.
            let snap = PromptCacheSnapshot::capture_shallow(trunk_cache, m_pre + 1)
                .context("mtp_step: snapshot pre-Step-C failed")?;

            // Capture-commit: O(1) rollback via per-position SSM/conv capture
            // during verify, replacing the O(D) full-trunk replay. Default ON;
            // A/B validated identical accept (28/50) vs replay, speedup
            // 1.000->1.015x. Falls back to snapshot+replay on commit error
            // (e.g. TurboQuant-KV layers). Disable with LUMEN_MTP_CAPTURE_COMMIT=0.
            let use_capture = std::env::var("LUMEN_MTP_CAPTURE_COMMIT")
                .map(|v| v != "0")
                .unwrap_or(true);

            // === Step C: trunk verify [next_token, draft_0..draft_{K-1}] ===
            let mut verify_in: Vec<u32> = Vec::with_capacity(1 + n_draft);
            verify_in.push(next_token);
            verify_in.extend_from_slice(&drafts);
            if use_capture {
                self.set_ssm_capture_enabled(true);
            }
            let verify_logits = self
                .forward(&verify_in, trunk_cache)
                .context("mtp_step: Step C trunk verify forward")?;
            if use_capture {
                self.set_ssm_capture_enabled(false);
            }
            let captures = if use_capture {
                self.take_ssm_captures()
            } else {
                Vec::new()
            };
            // trunk_cache offset is now M + 1 + (K + 1) = M + K + 2.

            // === Step D: accept-reject ===
            // Two regimes producing (n_accepted, correction):
            //   greedy   — argmax per verify position; accept while it equals
            //              the draft; correction = trunk argmax at the first
            //              non-accepted position.
            //   sampling — Leviathan/Chen: accept draft_k with prob
            //              min(1, p_k/q_k); on reject the correction is sampled
            //              from the residual (p-q)+; on full accept the bonus is
            //              sampled from p at the last verify position. p_k is the
            //              verify distribution at position k (target for draft_k).
            let debug = std::env::var("LUMEN_MTP_DEBUG")
                .map(|v| v == "1")
                .unwrap_or(false);
            let (n_accepted, correction) = if sampling {
                let mut acc = 0usize;
                let corr;
                loop {
                    let mut prow = self.logits_row_to_cpu_f32(&verify_logits, acc as i32)?;
                    let p = sampling_distribution(&mut prow, &[], &cfg);
                    if acc == n_draft {
                        // All drafts accepted → bonus sampled from p at the
                        // final verify position (index n_draft).
                        corr = sample_distribution(&p, &mut rng);
                        break;
                    }
                    let out = speculative_accept(&p, &draft_qs[acc], drafts[acc], &mut rng);
                    if out.accepted {
                        acc += 1;
                    } else {
                        corr = out.token;
                        break;
                    }
                }
                if debug {
                    eprintln!(
                        "[qwen3_5 mtp_step(sample) m_pre={m_pre}] next={next_token} drafts={drafts:?} n_acc={acc} corr={corr}"
                    );
                }
                (acc, corr)
            } else {
                let argmax_per_pos = mlx_rs::ops::indexing::argmax_axis(
                    &verify_logits,
                    -1,
                    /* keep_dims */ false,
                )
                .context("mtp_step: Step D argmax")?
                .as_dtype(mlx_rs::Dtype::Int32)
                .context("mtp_step: Step D cast to Int32")?;
                argmax_per_pos
                    .eval()
                    .context("mtp_step: Step D eval argmax")?;
                let preds_i32: &[i32] = argmax_per_pos.as_slice();
                let preds: Vec<u32> = preds_i32.iter().map(|x| *x as u32).collect();
                if debug {
                    eprintln!(
                        "[qwen3_5 mtp_step m_pre={m_pre}] next_token={next_token} drafts={drafts:?} preds={preds:?}"
                    );
                }
                let mut acc = 0usize;
                for k in 0..n_draft {
                    if preds[k] == drafts[k] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                (acc, preds[acc])
            };

            // === Step E: rollback trunk_cache on partial reject ===
            //
            // Snapshot+replay (not gemma4's `truncate_to`) because Qwen3.6's
            // hybrid layer stack includes Mamba-style linear-attention layers
            // whose SSM state cannot be naively truncated after K+1 token
            // advances. Restoring the shallow snapshot reattaches the layers
            // to their pre-verify state; the replay forward feeds only the
            // accepted-trajectory tokens so the SSM state lands on the
            // committed history.
            //
            // Full accept (n_accepted == n_draft) skips both — the verify
            // forward already advanced the cache to the correct offset.
            let target_offset = m_pre + 1 + 1 + n_accepted; // committed + next + accepted drafts
            let cur_offset = trunk_cache.full_attn_offset();
            if cur_offset > target_offset {
                let committed_by_capture = if use_capture && !captures.is_empty() {
                    // O(1) capture-commit: index-select the accepted-prefix
                    // SSM+conv state per linear layer; truncate full-attn layers.
                    // keep = verify tokens to retain = 1 (next_token) + accepted.
                    let keep = 1 + n_accepted;
                    match self.commit_captured(trunk_cache, &captures, keep, target_offset) {
                        Ok(()) => true,
                        Err(e) => {
                            // Cache may be partially modified; restore_into below
                            // rebuilds from the pre-verify snapshot, then replay.
                            eprintln!("[mtp] capture-commit fell back to replay: {e}");
                            false
                        }
                    }
                } else {
                    false
                };
                if !committed_by_capture {
                    snap.restore_into(trunk_cache)
                        .context("mtp_step: Step E snapshot restore failed")?;
                    // After restore, trunk_cache.full_attn_offset() == m_pre + 1.
                    // Replay `[next_token, accepted_drafts..]` (length 1 + n_accepted)
                    // to advance to target_offset = m_pre + 1 + 1 + n_accepted.
                    let mut replay: Vec<u32> = Vec::with_capacity(1 + n_accepted);
                    replay.push(next_token);
                    replay.extend_from_slice(&drafts[..n_accepted]);
                    self.forward_with_opts(&replay, trunk_cache, /* last_only */ true)
                        .context("mtp_step: Step E replay forward failed")?;
                }
            }

            // Commit list — last element is the `correction`/bonus token NOT in
            // the cache. Caller threads it into the next `mtp_step` call as
            // `committed_token`.
            let mut committed = Vec::with_capacity(1 + n_accepted + 1);
            committed.push(next_token);
            committed.extend_from_slice(&drafts[..n_accepted]);
            committed.push(correction);

            Ok(MtpStepOutput {
                committed,
                n_attempted: n_draft,
                n_accepted,
            })
        }

        /// Fold a prefill chunk into the MTP head's history: `rows` the trunk hidden the head
        /// reads at the chunk's positions `pos .. pos + tokens.len()` (the forward's capture),
        /// `tokens` the chunk. Every pair whose next token the chunk holds enters the head
        /// cache; the chunk's last row stays pending for the token after it. A no-op without an
        /// MTP head or with `mtp_history` off.
        pub(crate) fn mtp_fold_prompt(
            &self,
            history: &mut MtpHistory,
            rows: Array,
            tokens: &[u32],
            pos: usize,
        ) -> Result<()> {
            let Some(block) = self.mtp.as_ref() else {
                return Ok(());
            };
            if !mtp_history::get() || tokens.is_empty() {
                return Ok(());
            }
            let (rows, next_tokens) = match history.take_pending_for(pos) {
                Some(p) => {
                    let rows = mlx_rs::ops::concatenate(&[&p.rows, &rows], 1)
                        .context("mtp prime: join the pending rows")?;
                    let mut next = p.tokens;
                    next.extend_from_slice(tokens);
                    (rows, next)
                }
                None => {
                    history.restart_at(pos);
                    (rows, tokens[1..].to_vec())
                }
            };
            let first = history.frontier();
            let n = next_tokens.len() as i32;
            if n > 0 {
                let fold_idx: Vec<i32> = (0..n).collect();
                let fold_rows = rows
                    .take_axis(Array::from_slice(&fold_idx, &[n]), 1)
                    .context("mtp prime: rows to fold")?;
                let ids: Vec<i32> = next_tokens.iter().map(|&x| x as i32).collect();
                let embeds = self.embed_lookup_ids(&Array::from_slice(&ids, &[n]))?;
                block
                    .forward_last(
                        &embeds,
                        &fold_rows,
                        &mut history.kv,
                        /* causal */ n > 1,
                        &self.final_norm_weight,
                        &self.trunk_lm_head_view(),
                        /* head */ false,
                    )
                    .context("mtp prime: fold forward")?;
                // Materialized per chunk, so a long prompt holds one chunk's rows.
                if let (Some(k), Some(v)) = (history.kv.keys(), history.kv.values()) {
                    mlx_rs::transforms::async_eval([k, v]).context("mtp prime: evaluate")?;
                }
            }
            let last = rows
                .take_axis(Array::from_slice(&[n], &[1]), 1)
                .context("mtp prime: last row")?;
            history.pending = Some(MtpPending {
                rows: last,
                tokens: Vec::new(),
                pos: first + n as usize,
            });
            Ok(())
        }

        /// Whether a prefill should capture its hidden for [`Self::mtp_fold_prompt`].
        pub(crate) fn mtp_primes(&self) -> bool {
            self.mtp.is_some() && mtp_history::get()
        }

        /// Capture the trunk hidden the MTP head reads on the forwards that follow (`on`), or
        /// stop.
        pub(crate) fn capture_prompt_rows(&self, on: bool) {
            self.set_mtp_capture_enabled(on);
        }

        /// The rows the last forward captured, taken.
        pub(crate) fn take_prompt_rows(&self) -> Option<Array> {
            self.take_captured_h()
        }

        /// One MTP speculative step, MTPLX-style **single trunk forward** per
        /// cycle (`LUMEN_MTP_ONE_FORWARD=1`).
        ///
        /// The 2-forward `mtp_step` pays a Step-A trunk forward each cycle just
        /// to (a) write `committed_token` into the cache and (b) capture its
        /// hidden to seed the drafter. This path removes (a)+(b) for steady
        /// cycles: the committed/correction token is verified as
        /// `verify_in[0]` (so it lands in the cache for free), and the seed
        /// hidden is *carried* from the previous cycle's verify forward
        /// (`verify_hidden[n_accepted]` = the predecessor hidden of the
        /// correction). Net: 1 trunk forward/cycle instead of 2.
        ///
        /// Bootstrap (`carried_hidden == None`, cycle 0): no carried hidden
        /// exists yet, so we run a one-time Step-A forward to seed it — making
        /// cycle 0 identical to the 2-forward path. Every subsequent cycle is
        /// single-forward.
        ///
        /// State contract (steady): `trunk_cache` at offset `M`,
        /// `committed_token` NOT in cache, `carried_hidden` = its predecessor
        /// hidden. Returns `committed = [accepted_drafts.., correction]`
        /// (the committed/lead token was already emitted last cycle, so it is
        /// NOT re-emitted) and `carried_hidden = Some(verify_hidden[n_accepted])`.
        fn mtp_step_one_forward(
            &self,
            trunk_cache: &mut NativePromptCache,
            history: &mut MtpHistory,
            committed_token: u32,
            n_draft: usize,
            cfg: &SamplingConfig,
        ) -> Result<MtpStepOutput> {
            let block = self
                .mtp
                .as_ref()
                .ok_or_else(|| anyhow!("mtp_step1: MTP not enabled (call try_enable_mtp first)"))?;

            // Sampling vs greedy (see 2-forward `mtp_step` for the rationale).
            let sampling = cfg.temperature > 0.0;
            let entry_off = trunk_cache.full_attn_offset();
            let mut rng = Xorshift64::at_position(cfg.seed, entry_off as u64, MTP_RNG_STREAM);

            // The head keeps its history across cycles (`mtp_history`); without
            // it each cycle drafts from an empty head cache.
            let keep_history = mtp_history::get();

            // Per-stage timing (LUMEN_MTP_STAGE_TIMING=1) — localizes the K>1
            // overhead (drafter head-fwds vs verify forward vs SSM rollback) so
            // the verify-kernel/capture-commit work targets the real cost. eval()
            // at each boundary defeats MLX lazy scheduling (same as fine-timing).
            let st = std::env::var("LUMEN_MTP_STAGE_TIMING")
                .map(|v| v == "1")
                .unwrap_or(false);
            // `t_roll` is the odd one out: every other bucket accumulates with
            // `+=` and needs the zero, while the rollback stage assigns its
            // total once. Declared without an initializer so the compiler keeps
            // proving that — an unread zero here would mean a stage stopped
            // reporting.
            let (mut t_draft, mut t_snap, mut t_verify, mut t_accept, mut t_carry) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let t_roll: f64;
            let mut roll_replay = false;

            // Resolve the drafter seed: (lead_token, h_draft, emit_lead).
            //   - lead_token: the guaranteed-correct token that opens `verify_in`
            //     and gets written to the cache by the verify forward.
            //   - h_draft: trunk pre-final-norm hidden to draft FROM (predecessor
            //     of lead_token).
            //   - emit_lead: whether lead_token is new output this cycle
            //     (bootstrap: next_token is new; steady: committed_token was
            //     already emitted last cycle as that cycle's correction).
            // The rows the first draft folds: the pending verify rows of the last
            // cycle (steady), or a Step-A forward's (bootstrap: no history ends at
            // `committed_token`, e.g. the first cycle after a plain decode).
            let entry = trunk_cache.full_attn_offset();
            let pending = history.take_pending_for(entry);
            let (lead_token, fold, emit_lead) = match pending {
                None => {
                    // BOOTSTRAP: seed the carry with a Step-A forward.
                    self.set_mtp_capture_enabled(true);
                    let logits_a = self
                        .forward_with_opts(
                            &[committed_token],
                            trunk_cache,
                            /* last_only */ true,
                        )
                        .context("mtp_step1: bootstrap Step-A forward")?;
                    self.set_mtp_capture_enabled(false);
                    let h0 = self
                        .take_captured_h()
                        .ok_or_else(|| anyhow!("mtp_step1: bootstrap capture failed"))?;
                    let next_token = if sampling {
                        let mut row = self.logits_row_to_cpu_f32(&logits_a, -1)?;
                        let p = sampling_distribution(&mut row, &[], cfg);
                        sample_distribution(&p, &mut rng)
                    } else {
                        self.argmax_last_token(&logits_a)
                            .context("mtp_step1: bootstrap argmax")?
                    };
                    // cache: M -> M+1 (committed_token now at M).
                    history.restart_at(entry);
                    let fold = MtpPending {
                        rows: h0,
                        tokens: Vec::new(),
                        pos: entry,
                    };
                    (next_token, fold, true)
                }
                // STEADY: committed_token = previous cycle's correction (already
                // emitted). It enters the cache via verify_in[0]; the fold is the
                // verify rows up to its predecessor.
                Some(p) => (committed_token, p, false),
            };
            let fold = if keep_history {
                fold
            } else {
                history.kv.clear();
                fold.last()?
            };

            // Offset where the verify forward will write `lead_token`.
            let verify_base = trunk_cache.full_attn_offset();

            // === Drafter loop: extrapolate K tokens from (lead_token, h_draft) ===
            let trunk_final_norm_w = self.final_norm_weight.clone();
            // Greedy drafts read the coarse copy when there is one; a sampled draft is drawn from
            // the head's own distribution, which the acceptance test then divides by.
            let trunk_lm_head = match (&self.mtp_draft_lm_head, sampling) {
                (Some(coarse), false) => coarse.clone(),
                _ => self.trunk_lm_head_view(),
            };
            let mut last_h: Option<Array> = None;
            let mut last_tok = lead_token;
            let mut fold_end = history.kv.offset();
            let mut drafts: Vec<u32> = Vec::with_capacity(n_draft);
            let mut draft_qs: Vec<Vec<f32>> = if sampling {
                Vec::with_capacity(n_draft)
            } else {
                Vec::new()
            };
            // Greedy drafts stay on the GPU: the verify takes them as unevaluated argmaxes, so the
            // drafter and the verify run back to back and the verify graph is built while the
            // drafter runs. Its tokens are read with the verify's own argmaxes, one wait a cycle
            // instead of two. Sampling picks drafts on the host; the stage timer waits per stage.
            let lazy = !sampling && !st;
            let mut lazy_drafts: Vec<Array> = Vec::with_capacity(if lazy { n_draft } else { 0 });
            let t_draft0 = st.then(Instant::now);
            for k in 0..n_draft {
                let (logits_b, new_h) = match last_h.take() {
                    // The first draft is the fold's last row: every pending pair and
                    // (h, lead) enter the head cache in one forward.
                    None => {
                        let mut ids: Vec<i32> = fold.tokens.iter().map(|&x| x as i32).collect();
                        ids.push(lead_token as i32);
                        let ids = Array::from_slice(&ids, &[ids.len() as i32]);
                        let embeds = self
                            .embed_lookup_ids(&ids)
                            .context("mtp_step1: fold embed")?;
                        let out = block
                            .forward_last(
                                &embeds,
                                &fold.rows,
                                &mut history.kv,
                                /* causal */ !fold.tokens.is_empty(),
                                &trunk_final_norm_w,
                                &trunk_lm_head,
                                /* head */ true,
                            )
                            .context("mtp_step1: fold forward")?
                            .ok_or_else(|| anyhow!("mtp_step1: fold returned no head"))?;
                        fold_end = history.kv.offset();
                        out
                    }
                    // The chained drafts run on a tail of the head cache that is cut
                    // off below: only committed pairs stay.
                    Some(h) => {
                        let embeds = match lazy_drafts.last() {
                            Some(prev) => self.embed_lookup_ids(prev),
                            None => self.embed_lookup_single(last_tok),
                        }
                        .with_context(|| format!("mtp_step1: drafter embed k={k}"))?;
                        block
                            .forward(
                                &embeds,
                                &h,
                                &mut history.kv,
                                /* causal */ false,
                                &trunk_final_norm_w,
                                &trunk_lm_head,
                            )
                            .with_context(|| format!("mtp_step1: drafter block.forward k={k}"))?
                    }
                };
                if lazy {
                    let draft = self
                        .argmax_last_token_lazy(&logits_b)
                        .and_then(|d| {
                            Ok(mlx_rs::ops::reshape(&d, &[1])?.as_dtype(mlx_rs::Dtype::Int32)?)
                        })
                        .with_context(|| format!("mtp_step1: drafter lazy argmax k={k}"))?;
                    lazy_drafts.push(draft);
                    last_h = Some(new_h);
                    continue;
                }
                let draft_tok = if sampling {
                    let mut row = self.logits_row_to_cpu_f32(&logits_b, -1)?;
                    let q = sampling_distribution(&mut row, &[], cfg);
                    let d = sample_distribution(&q, &mut rng);
                    draft_qs.push(q);
                    d
                } else {
                    self.argmax_last_token(&logits_b)
                        .with_context(|| format!("mtp_step1: drafter argmax k={k}"))?
                };
                drafts.push(draft_tok);
                last_h = Some(new_h);
                last_tok = draft_tok;
            }
            if let Some(t) = t_draft0 {
                t_draft = t.elapsed().as_secs_f64() * 1000.0;
            }

            // Snapshot pre-verify for the capture-commit replay fallback.
            let t_snap0 = st.then(Instant::now);
            let snap = PromptCacheSnapshot::capture_shallow(trunk_cache, verify_base)
                .context("mtp_step1: snapshot pre-verify failed")?;
            if let Some(t) = t_snap0 {
                t_snap = t.elapsed().as_secs_f64() * 1000.0;
            }
            let use_capture = std::env::var("LUMEN_MTP_CAPTURE_COMMIT")
                .map(|v| v != "0")
                .unwrap_or(true);

            // === Verify [lead_token, drafts]; capture ALL-position trunk hidden
            //     (for the next cycle's carry) + per-position SSM state. ===
            let lead = Array::from_slice(&[lead_token as i32], &[1]);
            let lazy_ids = if lazy {
                let ids = mlx_rs::ops::concatenate(&lazy_drafts, 0)
                    .context("mtp_step1: gather the lazy drafts")?;
                // Start the drafter now: the GPU runs it while the verify graph is built.
                if mtp_host_timing::get()
                    && let Some(t) = ACCEPTED_AT.take()
                {
                    HOST_GAP_NS.fetch_add(
                        t.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    HOST_GAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                mlx_rs::transforms::async_eval([&ids]).context("mtp_step1: start the drafter")?;
                Some(ids)
            } else {
                None
            };
            let verify_ids = match &lazy_ids {
                Some(d) => {
                    mlx_rs::ops::concatenate(&[&lead, d], 0).context("mtp_step1: verify ids")?
                }
                None => {
                    let mut ids: Vec<i32> = Vec::with_capacity(1 + n_draft);
                    ids.push(lead_token as i32);
                    ids.extend(drafts.iter().map(|&d| d as i32));
                    Array::from_slice(&ids, &[ids.len() as i32])
                }
            };
            if use_capture {
                self.set_ssm_capture_enabled(true);
            }
            // Full (non-last_only) forward stashes hidden BEFORE the lm_head
            // slice, so the capture slot holds [1, K+1, hidden].
            self.set_mtp_capture_enabled(true);
            let t_verify0 = st.then(Instant::now);
            let host_timing = lazy && mtp_host_timing::get();
            let t_build0 = host_timing.then(Instant::now);
            let (verify_logits, _) = self
                .forward_ids(
                    &verify_ids,
                    trunk_cache,
                    /* last_only */ false,
                    &[],
                    RopePlan::Sequential,
                    None,
                )
                .context("mtp_step1: verify forward")?;
            if st {
                // Force the whole verify graph (SSM + capture writes are ancestors
                // of these logits) so the timer captures real GPU work, not queue.
                verify_logits
                    .eval()
                    .context("mtp_step1: verify timing eval")?;
                t_verify = t_verify0.unwrap().elapsed().as_secs_f64() * 1000.0;
            }
            self.set_mtp_capture_enabled(false);
            if use_capture {
                self.set_ssm_capture_enabled(false);
            }
            let verify_hidden_all = self
                .take_captured_h()
                .ok_or_else(|| anyhow!("mtp_step1: verify hidden capture failed"))?;
            let captures = if use_capture {
                self.take_ssm_captures()
            } else {
                Vec::new()
            };
            // cache: verify_base -> verify_base + (K+1).

            // === Accept-reject === (greedy exact-match or Leviathan sampling;
            // see 2-forward `mtp_step` Step D for the regime details).
            let debug = std::env::var("LUMEN_MTP_DEBUG")
                .map(|v| v == "1")
                .unwrap_or(false);
            let t_accept0 = st.then(Instant::now);
            let (n_accepted, correction) = if sampling {
                let mut acc = 0usize;
                let corr;
                loop {
                    let mut prow = self.logits_row_to_cpu_f32(&verify_logits, acc as i32)?;
                    let p = sampling_distribution(&mut prow, &[], cfg);
                    if acc == n_draft {
                        corr = sample_distribution(&p, &mut rng);
                        break;
                    }
                    let out = speculative_accept(&p, &draft_qs[acc], drafts[acc], &mut rng);
                    if out.accepted {
                        acc += 1;
                    } else {
                        corr = out.token;
                        break;
                    }
                }
                if debug {
                    eprintln!(
                        "[qwen3_5 mtp_step1(sample) base={verify_base} boot={emit_lead}] lead={lead_token} drafts={drafts:?} n_acc={acc} corr={corr}"
                    );
                }
                (acc, corr)
            } else {
                let argmax_per_pos = mlx_rs::ops::indexing::argmax_axis(
                    &verify_logits,
                    -1,
                    /* keep_dims */ false,
                )
                .context("mtp_step1: accept argmax")?
                .as_dtype(mlx_rs::Dtype::Int32)
                .context("mtp_step1: accept cast i32")?;
                match &lazy_ids {
                    Some(d) => {
                        let t_wait0 = t_build0.map(|t| {
                            let now = Instant::now();
                            HOST_BUILD_NS.fetch_add(
                                (now - t).as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            now
                        });
                        mlx_rs::transforms::eval([&argmax_per_pos, d])
                            .context("mtp_step1: accept eval")?;
                        if let Some(t) = t_wait0 {
                            HOST_WAIT_NS.fetch_add(
                                t.elapsed().as_nanos() as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            HOST_CYCLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            ACCEPTED_AT.set(Some(Instant::now()));
                        }
                        drafts = d.as_slice::<i32>().iter().map(|&x| x as u32).collect();
                    }
                    None => argmax_per_pos.eval().context("mtp_step1: accept eval")?,
                }
                let preds_i32: &[i32] = argmax_per_pos.as_slice();
                let preds: Vec<u32> = preds_i32.iter().map(|x| *x as u32).collect();
                let mut acc = 0usize;
                for k in 0..n_draft {
                    if preds[k] == drafts[k] {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                if debug {
                    eprintln!(
                        "[qwen3_5 mtp_step1 base={verify_base} boot={emit_lead}] lead={lead_token} drafts={drafts:?} preds={preds:?} n_acc={acc}"
                    );
                }
                (acc, preds[acc])
            };
            if let Some(t) = t_accept0 {
                t_accept = t.elapsed().as_secs_f64() * 1000.0;
            }

            // The drafts' rows leave the head cache only now. `truncate_to` evaluates the
            // cache: cut before the verify was built, that eval held the host until the GPU
            // had written the drafts' keys, and the verify graph was built that much later
            // (with the GPU idle under the part of the build the drafter no longer covered).
            // The drafter has run by now, so the eval waits for nothing; the head cache is
            // not read again before the next cycle's fold.
            history
                .kv
                .truncate_to(fold_end)
                .context("mtp_step1: cut the draft tail off the head cache")?;

            // Next cycle's fold: the verify rows of the lead and the accepted
            // drafts (positions verify_base ..= verify_base + n_accepted), whose
            // last is the correction's predecessor.
            let t_carry0 = st.then(Instant::now);
            let keep: Vec<i32> = (0..=n_accepted as i32).collect();
            let rows = verify_hidden_all
                .take_axis(Array::from_slice(&keep, &[keep.len() as i32]), 1)
                .context("mtp_step1: select the accepted verify rows")?;
            if st {
                rows.eval().context("mtp_step1: carry timing eval")?;
                t_carry = t_carry0.unwrap().elapsed().as_secs_f64() * 1000.0;
            }
            history.pending = Some(MtpPending {
                rows,
                tokens: drafts[..n_accepted].to_vec(),
                pos: verify_base,
            });

            // === Rollback to keep [lead_token, accepted_drafts] ===
            let t_roll0 = st.then(Instant::now);
            let target_offset = verify_base + 1 + n_accepted;
            let cur_offset = trunk_cache.full_attn_offset();
            if cur_offset > target_offset {
                let committed_by_capture = if use_capture && !captures.is_empty() {
                    let keep = 1 + n_accepted;
                    match self.commit_captured(trunk_cache, &captures, keep, target_offset) {
                        Ok(()) => true,
                        Err(e) => {
                            eprintln!("[mtp] capture-commit fell back to replay: {e}");
                            false
                        }
                    }
                } else {
                    false
                };
                if !committed_by_capture {
                    roll_replay = true;
                    snap.restore_into(trunk_cache)
                        .context("mtp_step1: snapshot restore failed")?;
                    let mut replay: Vec<u32> = Vec::with_capacity(1 + n_accepted);
                    replay.push(lead_token);
                    replay.extend_from_slice(&drafts[..n_accepted]);
                    let rlog = self
                        .forward_with_opts(&replay, trunk_cache, /* last_only */ true)
                        .context("mtp_step1: replay forward failed")?;
                    if st {
                        rlog.eval().context("mtp_step1: replay timing eval")?;
                    }
                }
            }
            if let Some(t) = t_roll0 {
                t_roll = t.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[mtp-stage] K={n_draft} acc={n_accepted} draft={t_draft:.2} snap={t_snap:.2} \
                     verify={t_verify:.2} accept={t_accept:.2} carry={t_carry:.2} \
                     roll={t_roll:.2} replay={}",
                    if roll_replay { 1 } else { 0 }
                );
            }

            // === Commit output ===
            // Steady: lead_token was already emitted last cycle (it was that
            // cycle's correction) → emit only [accepted_drafts.., correction].
            // Bootstrap: lead_token (next_token) is new → include it.
            let mut committed = Vec::with_capacity(2 + n_accepted);
            if emit_lead {
                committed.push(lead_token);
            }
            committed.extend_from_slice(&drafts[..n_accepted]);
            committed.push(correction);

            Ok(MtpStepOutput {
                committed,
                n_attempted: n_draft,
                n_accepted,
            })
        }

        /// Argmax of the last token's logits along the vocab axis. Wired for
        /// when `forward` lands; keeps the prefill / decode boundary clean.
        ///
        /// Mirrors `int(mx.argmax(logits[0, -1]).item())` from `mlx_runner.py`
        /// for a `[B=1, L, V]` logits tensor.
        pub fn argmax_last_token(&self, logits: &Array) -> Result<u32> {
            Self::read_token(&self.argmax_last_token_lazy(logits)?)
        }

        /// [`Self::argmax_last_token`] without the read: the 0-d `u32` argmax,
        /// still a graph. Evaluate it with `async_eval` and read it later with
        /// [`Self::read_token`], or feed it to [`Self::forward_decode_lazy`].
        pub fn argmax_last_token_lazy(&self, logits: &Array) -> Result<Array> {
            if logits.ndim() != 3 {
                return Err(anyhow!(
                    "argmax_last_token: expected [B, L, V] logits, got ndim={}",
                    logits.ndim()
                ));
            }
            let l = logits.shape()[1];
            // Mirror PyO3 `int(mx.argmax(logits[0, -1]).item())`: 2-op tail.
            // 1) take last row along axis=1 → [B=1, V]
            let idx_last = Array::from_int(l - 1);
            let last_row = logits
                .take_axis(&idx_last, 1)
                .context("argmax_last_token: take_axis(L-1) failed")?;
            // 2) full-reduce argmax over the [B=1, V] view → 0-d scalar (B=1 in runner)
            mlx_rs::ops::indexing::argmax(&last_row, /* keep_dims */ false)
                .context("argmax_last_token: argmax (full reduce) failed")
        }

        /// Read a 0-d `u32` token array, evaluating it if it is not yet.
        pub fn read_token(scalar: &Array) -> Result<u32> {
            // Read scalar via try_as_slice (single eval). mlx-rs Array::try_item
            // calls eval() twice (mlx-rs-0.25.3/src/array/mod.rs:317-321), which
            // doubles command-buffer submits on every decode step. try_as_slice
            // evals once and returns &[u32] backed by the mapped GPU buffer.
            let slice = scalar
                .try_as_slice::<u32>()
                .map_err(|err| anyhow!("argmax_last_token: scalar read failed: {err}"))?;
            slice
                .first()
                .copied()
                .ok_or_else(|| anyhow!("argmax_last_token: argmax produced empty slice"))
        }
    }

    /// How a prompt cache stores the full-attention KV, from the env values (the switches,
    /// their precedence, the bits' range): what the app and `LUMEN_QWEN35_*` users rely on.
    #[cfg(test)]
    mod kv_plan_tests {
        use super::{KvPlan, kv_plan_from};
        use crate::kv_quant::{KvQuantConfig, KvQuantMode};

        fn cfg(mode: KvQuantMode) -> KvQuantConfig {
            KvQuantConfig {
                mode,
                bits: 8,
                group_size: 64,
                auto_threshold_tokens: 16384,
            }
        }
        fn off() -> KvQuantConfig {
            cfg(KvQuantMode::Off)
        }
        fn on() -> KvQuantConfig {
            cfg(KvQuantMode::On)
        }
        fn never() -> KvQuantConfig {
            panic!("the affine switch was asked while TurboQuant is on")
        }
        const QUANT: KvPlan = KvPlan::Quant {
            bits: 8,
            group_size: 64,
        };

        #[test]
        fn without_a_switch_the_cache_is_dense_and_the_affine_flag_makes_it_quantized() {
            assert_eq!(kv_plan_from(None, off, None), KvPlan::Dense);
            assert_eq!(kv_plan_from(None, on, None), QUANT);
            // A TurboQuant value that is not one of the four spellings is off, whatever its case.
            for v in ["0", "false", "off", "no", "", "TRUE", "On", "2"] {
                assert_eq!(kv_plan_from(Some(v), off, None), KvPlan::Dense, "{v:?}");
                assert_eq!(kv_plan_from(Some(v), on, None), QUANT, "{v:?}");
            }
        }

        #[test]
        fn the_affine_cache_is_built_with_the_bits_and_group_it_was_resolved_to() {
            let wide = || KvQuantConfig {
                group_size: 128,
                ..on()
            };
            assert_eq!(
                kv_plan_from(None, wide, None),
                KvPlan::Quant {
                    bits: 8,
                    group_size: 128
                }
            );
        }

        #[test]
        fn turboquant_takes_four_spellings_and_wins_over_the_affine_cache() {
            for v in ["1", "true", "on", "yes"] {
                assert_eq!(
                    kv_plan_from(Some(v), never, None),
                    KvPlan::Turbo { bits: 8 },
                    "{v:?}"
                );
            }
        }

        #[test]
        fn the_turboquant_bits_are_two_to_eight_and_eight_when_missing_or_outside() {
            let plan = |bits: Option<&str>| kv_plan_from(Some("1"), never, bits);
            for b in 2..=8u32 {
                assert_eq!(plan(Some(&b.to_string())), KvPlan::Turbo { bits: b }, "{b}");
            }
            for v in [None, Some("1"), Some("9"), Some("0"), Some("x"), Some("")] {
                assert_eq!(plan(v), KvPlan::Turbo { bits: 8 }, "{v:?}");
            }
        }
    }

    #[cfg(test)]
    mod coarse_head_tests {
        use super::{MODE_AFFINE, ResolvedLinear, coarse_lm_head, quantize_with_mode};
        use crate::native_quant::dequantize_with_mode;
        use mlx_rs::{Array, Dtype};

        fn bits(a: &Array) -> Vec<u32> {
            let a = a.as_dtype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap();
            a.eval().unwrap();
            a.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
        }

        /// The packed words of quantized weights, as stored.
        fn words(a: &Array) -> Vec<u32> {
            let a = a.reshape(&[-1]).unwrap();
            a.eval().unwrap();
            a.as_slice::<u32>().to_vec()
        }

        /// `rows x 128` weights quantized at `b` bits, group 64.
        fn head(rows: i32, b: i32) -> ResolvedLinear {
            let n = (rows * 128) as usize;
            let w: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + 1.0) * 0.37).sin() * 0.1)
                .collect();
            let w = Array::from_slice(&w, &[rows, 128])
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let (weight, scales, biases) = quantize_with_mode(&w, 64, b, MODE_AFFINE).unwrap();
            ResolvedLinear {
                weight,
                scales,
                biases,
                group_size: 64,
                bits: b,
                mode: MODE_AFFINE,
            }
        }

        /// The copy is what quantizing the whole dequantized head to 4 bits gives, bit for bit,
        /// across a slab boundary: rows quantize on their own, so slabs change nothing.
        #[test]
        fn the_copy_is_the_whole_head_at_four_bits() {
            let lm = head(16384 + 77, 8);
            let copy = coarse_lm_head(&lm)
                .unwrap()
                .expect("an 8-bit head gets a copy");
            let whole = dequantize_with_mode(
                &lm.weight,
                &lm.scales,
                lm.biases.as_ref(),
                64,
                8,
                MODE_AFFINE,
            )
            .unwrap()
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
            let (w, s, b) = quantize_with_mode(&whole, 64, 4, MODE_AFFINE).unwrap();
            assert_eq!((copy.bits, copy.group_size), (4, 64));
            assert_eq!(copy.weight.shape(), w.shape());
            assert_eq!(words(&copy.weight), words(&w), "weights");
            assert_eq!(bits(&copy.scales), bits(&s), "scales");
            assert_eq!(
                bits(copy.biases.as_ref().unwrap()),
                bits(b.as_ref().unwrap()),
                "biases"
            );
        }

        /// A head at 4 bits is what the drafts read already.
        #[test]
        fn a_four_bit_head_gets_no_copy() {
            assert!(coarse_lm_head(&head(64, 4)).unwrap().is_none());
        }
    }

    #[cfg(test)]
    mod mtp_history_tests {
        use super::{MtpHistory, MtpPending};

        /// `n` pairs into the head cache, as a fold would put them.
        fn fold(h: &mut MtpHistory, n: i32) {
            let kv = mlx_rs::ops::zeros::<f32>(&[1, 1, n, 4]).expect("kv");
            h.kv.update_and_fetch(&kv, &kv).expect("append");
        }

        fn pending(pos: usize, rows: usize) -> MtpPending {
            MtpPending {
                rows: mlx_rs::ops::zeros::<f32>(&[1, rows as i32, 4]).expect("rows"),
                tokens: vec![7; rows - 1],
                pos,
            }
        }

        /// A cycle continues the history only from rows that end at its lead and start where
        /// the cache ends; anything else starts the cache over at the rows (acceptance is all
        /// a wrong history costs, but it must never shift positions).
        #[test]
        fn a_fold_continues_the_cache_only_where_it_ends() {
            let mut h = MtpHistory::new();
            h.restart_at(0);
            fold(&mut h, 9);
            h.pending = Some(pending(9, 3));
            // Rows 9, 10, 11: the lead is at 12.
            assert!(
                h.take_pending_for(11).is_none(),
                "a lead before the rows' end"
            );
            h.pending = Some(pending(9, 3));
            let p = h.take_pending_for(12).expect("rows ending at the lead");
            assert_eq!((p.pos, p.tokens.len()), (9, 2));
            assert_eq!((h.start, h.kv.offset()), (0, 9), "the cache continues");
            // Rows after a gap (the cache ends at 9, the rows start at 20) restart it.
            h.pending = Some(pending(20, 2));
            let _ = h.take_pending_for(22).expect("rows ending at the lead");
            assert_eq!(
                (h.start, h.kv.offset()),
                (20, 0),
                "the cache restarts at the rows"
            );
        }

        /// A rollback point brings back what the cache held and what was pending at the mark,
        /// and an empty history when the cache restarted since.
        #[test]
        fn a_rollback_returns_the_history_of_its_mark() {
            let mut h = MtpHistory::new();
            h.restart_at(0);
            fold(&mut h, 5);
            h.pending = Some(pending(5, 1));
            let mark = h.mark();
            fold(&mut h, 4);
            h.pending = Some(pending(9, 2));
            h.restore(&mark).expect("restore");
            assert_eq!(h.kv.offset(), 5);
            let p = h.pending.as_ref().expect("pending at the mark");
            assert_eq!((p.pos, p.end()), (5, 6));
            // Restarted elsewhere after the mark: nothing of it is left to return to.
            h.restart_at(40);
            fold(&mut h, 3);
            h.restore(&mark).expect("restore");
            assert_eq!((h.kv.offset(), h.pending.is_none()), (0, true));
        }

        /// Without history a cycle folds the last pending row alone, at its own position.
        #[test]
        fn the_last_row_of_the_pending_is_the_lead_predecessor() {
            let p = pending(30, 3).last().expect("last");
            assert_eq!((p.pos, p.tokens.len(), p.end()), (32, 0, 33));
            assert_eq!(p.rows.shape(), &[1, 1, 4]);
        }
    }
}

#[cfg(feature = "mlx-native")]
#[allow(unused_imports)] // Consumed by runner_native.rs Phase 3d wiring.
pub(crate) use imp::{NativeQuantizationConfig, NativeQuantizationOverride, NativeQwen3_5MoeModel};

/// Config parsing is pure serde over `config.json` — no MLX, no GPU — and it
/// is the first code a downloaded checkpoint touches, so the Phase 3 fault
/// sweep (`tests/config_faults.rs`) drives it directly.
///
/// Still behind `mlx-native` only because it lives inside this file's gated
/// `mod imp`. Hoisting it out — the way `gemma4_tool_syntax` was hoisted for
/// exactly this reason — would let it be fuzzed and coverage-measured in the
/// default build; that is a follow-up, noted in 005's checklist rather than
/// bundled into the sweep.
#[cfg(feature = "mlx-native")]
pub use imp::{NativeLayerType, NativeModelConfig, NativeTextConfig, NativeWeights};

/// Gemma 4's weight loader runs the same truncation check on each shard: a
/// shard cut inside its data section otherwise loads without error.
#[cfg(feature = "mlx-native")]
pub(crate) use imp::validate_safetensors_complete;

/// The quantized linear projection Gemma 4 (text and vision) and the MTP head
/// resolve their weights into too, and the batched decode's argmax.
#[cfg(feature = "mlx-native")]
pub(crate) use imp::{ResolvedLinear, argmax_rows};

// MTP types are part of the public surface (Phase 2 S3) — re-exported from
// the crate root via `lumen_mlx::MtpStepOutput`.
#[cfg(feature = "mlx-native")]
pub use imp::MtpStepOutput;
#[cfg(feature = "mlx-native")]
pub use imp::take_mtp_host_timing;

/// The MTP head's history of a sequence and a point to return it to (runner seq state).
#[cfg(feature = "mlx-native")]
pub(crate) use imp::{MtpHistory, MtpMark};

#[cfg(feature = "mlx-native")]
pub(crate) use imp::kv_store_bf16;
/// bf16 KV storage toggle. Public so an A/B harness can flip it between runs in
/// one process rather than relying on a per-process env read — see
/// `examples/kv_bf16_ab.rs`.
#[cfg(feature = "mlx-native")]
pub use imp::set_kv_store_bf16;

/// bf16 activation cast toggle, for the same kind of harness — see
/// `examples/kv_bf16_quality.rs --act-bf16`.
#[cfg(feature = "mlx-native")]
pub use imp::set_act_bf16;

/// Decode-kernel toggle for the same kind of harness — see
/// `examples/kv_bf16_quality.rs --fused-moe-decode`.
#[cfg(feature = "mlx-native")]
pub use imp::set_fused_moe_decode;

// ───────────────────────── unit tests ─────────────────────────
//
// Default-feature-build tests exercise pure-Rust paths (config parsing,
// sanitize key rewriting on a fake weight map). MLX FFI tests are gated by
// `feature = "mlx-native"` and `#[ignore]`'d per Issue #5.

/// MRoPE gate: introducing an unfused rope path is only safe if it is a no-op
/// for every text-only prompt, which is all of them until image input lands.
/// The cheap half of that (config parsing, section validation) runs everywhere;
/// the expensive half (identical logits from a real checkpoint) is `#[ignore]`d
/// behind `LUMEN_QWEN35_MODEL_DIR`.
#[cfg(all(test, feature = "mlx-native"))]
mod mrope_tests {
    use super::imp::{NativeModelConfig, NativeQwen3_5MoeModel};

    /// The shipped Qwen3.6 configs put rope settings in a nested block; the
    /// sections have to line up with the rotary span or MRoPE is refused.
    #[test]
    fn parses_qwen36_rope_parameters() {
        let raw = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16, "head_dim": 256,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6, "layer_types": ["full_attention"],
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "rope_theta": 10000000,
                    "rope_type": "default"
                }
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(raw).expect("parse");
        assert_eq!(cfg.text_config.rope_dim(), 64);
        assert_eq!(cfg.text_config.mrope(), Some(([11, 11, 10], true)));
    }

    /// The whole qwen3_5 family declares MRoPE, including the 35B-A3B config
    /// checked in here — they are all `…ForConditionalGeneration` checkpoints.
    /// That is exactly why the identity gate below matters: MRoPE is not an
    /// opt-in for exotic models, it is on for every Qwen3.6 prompt we serve.
    #[test]
    fn shipped_qwen35_config_declares_mrope() {
        let raw = include_str!("../tests/fixtures/qwen3_5_moe_config.json");
        let cfg: NativeModelConfig = serde_json::from_str(raw).expect("parse");
        assert_eq!(cfg.text_config.mrope(), Some(([11, 11, 10], true)));
    }

    /// A config with no `rope_parameters` (older/plain text checkpoints) keeps
    /// the fused kernel unconditionally.
    #[test]
    fn absent_rope_parameters_means_no_mrope() {
        let raw = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16, "head_dim": 256,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6, "layer_types": ["full_attention"],
                "partial_rotary_factor": 0.25
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(raw).expect("parse");
        assert_eq!(cfg.text_config.mrope(), None);
    }

    /// A section list that does not tile the rotary span is ignored rather than
    /// fatal: it only matters for image input, and a text-only deploy should
    /// not fail to load over it.
    #[test]
    fn mismatched_sections_disable_mrope_instead_of_failing() {
        let raw = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16, "head_dim": 256,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6, "layer_types": ["full_attention"],
                "partial_rotary_factor": 0.25,
                "rope_parameters": { "mrope_section": [11, 11], "mrope_interleaved": true }
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(raw).expect("parse");
        assert_eq!(cfg.text_config.mrope(), None);
    }

    /// THE gate for Phase A: feeding identity positions (`t == h == w ==
    /// offset + i`) through the unfused MRoPE path must produce the same tokens
    /// as the fused scalar-offset path. If this drifts, every text prompt on a
    /// Qwen3.6 checkpoint drifts with it.
    ///
    /// ```sh
    /// LUMEN_QWEN35_MODEL_DIR=~/models/Qwen3.6-27B-MTPLX-Speed \
    ///   cargo test -p lumen-mlx --features mlx-native \
    ///   mrope_tests::identity_positions -- --ignored --nocapture --test-threads=1
    /// ```
    #[test]
    #[ignore = "needs a real Qwen3.6 checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn identity_positions_match_the_fused_rope_path() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            eprintln!("skipping: set LUMEN_QWEN35_MODEL_DIR");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let model = NativeQwen3_5MoeModel::load(&dir).expect("load model");
        assert!(
            model.text_config().mrope().is_some(),
            "checkpoint declares no mrope_section — this gate would be vacuous"
        );

        // Real token ids, not a synthetic ramp: routing (MoE) and the linear
        // layers behave differently on out-of-distribution input.
        let prompt: Vec<u32> = vec![
            9707, 11, 4340, 653, 498, 1936, 264, 4285, 1815, 304, 22775, 30,
        ];

        let mut cache_a = model.make_cache();
        let fused = model
            .forward_with_opts(&prompt, &mut cache_a, /* last_only */ true)
            .expect("fused forward");

        let positions: Vec<[i32; 3]> = (0..prompt.len() as i32).map(|i| [i, i, i]).collect();
        let mut cache_b = model.make_cache();
        let manual = model
            .forward_with_positions(&prompt, &mut cache_b, true, &positions)
            .expect("mrope forward");

        let to_vec = |a: &mlx_rs::Array| {
            a.as_dtype(mlx_rs::Dtype::Float32)
                .expect("cast")
                .as_slice::<f32>()
                .to_vec()
        };
        let (a, b) = (to_vec(&fused), to_vec(&manual));
        assert_eq!(a.len(), b.len());

        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };
        assert_eq!(
            argmax(&a),
            argmax(&b),
            "identity-position MRoPE picked a different next token than fused rope"
        );

        // Logits agreeing closely is the stronger statement; the argmax above
        // is the one that actually decides output.
        let max_abs = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        println!("logit max|Δ| = {max_abs:.4e} (peak |logit| = {scale:.3})");
        assert!(
            max_abs < 0.02 * scale,
            "logits diverge by {max_abs} (peak {scale}) — the unfused path is not equivalent"
        );
    }
}

/// End-to-end gate for the Qwen 3.6 image path.
///
/// A vision tower fails silently — a wrong rotary split, norm convention or
/// token order yields confident nonsense, not an error — and with no PyTorch on
/// this machine there is no golden tensor to compare against. So the gate is
/// behavioural: encode a probe image whose content is known, run the real
/// checkpoint, and require the model to describe it. Structural bugs do not
/// survive that; a scrambled tower produces text about something else entirely.
///
/// ```sh
/// LUMEN_VISION=1 LUMEN_QWEN35_MODEL_DIR=~/models/Qwen3.6-27B-MTPLX-Speed \
///   cargo test -p lumen-mlx --features mlx-native --release \
///   qwen36_vision_e2e -- --ignored --nocapture --test-threads=1
/// ```
#[cfg(all(test, feature = "mlx-native"))]
mod qwen36_vision_e2e {
    use super::imp::NativeQwen3_5MoeModel;
    use crate::qwen36_vision;

    /// The same probe the Gemma 4 parity fixture uses: bright rectangles
    /// scattered on black. Distinctive enough that a generic answer cannot pass
    /// for a correct one.
    const PROBE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/gemma4_vision_probe.png"
    );

    #[test]
    #[ignore = "needs LUMEN_VISION=1 and a Qwen3.6 checkpoint with vision weights"]
    fn describes_a_known_image() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            eprintln!("skipping: set LUMEN_QWEN35_MODEL_DIR");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let model = NativeQwen3_5MoeModel::load(&dir).expect("load model");
        assert!(
            model.vision_available(),
            "vision tower not loaded — set LUMEN_VISION=1 and use a checkpoint \
             that still ships vision_tower.* weights"
        );
        let tok =
            tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("load tokenizer");

        let bytes = std::fs::read(PROBE).expect("read probe image");
        let prepared = model.prepare_image(&bytes).expect("prepare image");
        let merge = model.vision_merge_size().expect("merge size");
        println!(
            "probe → {}×{} patches, {} merged tokens",
            prepared.grid.0, prepared.grid.1, prepared.num_tokens
        );

        // One placeholder per image in the rendered text; expanded to one per
        // merged token at the id level.
        let text = format!(
            "<|im_start|>user\n{}Describe this image in one sentence.<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n",
            qwen36_vision::IMAGE_BLOCK
        );
        let ids: Vec<u32> = tok
            .encode(text.as_str(), true)
            .expect("tokenize")
            .get_ids()
            .to_vec();
        let image_token = model.image_token_id().expect("image_token_id");
        assert!(
            ids.contains(&image_token),
            "the tokenizer did not resolve <|image_pad|> to {image_token}"
        );
        let prompt =
            qwen36_vision::expand_image_placeholders(&ids, image_token, &[prepared.num_tokens])
                .expect("expand placeholders");
        println!("prompt = {} tokens", prompt.len());

        // Prefill with the image spliced in, then greedy-decode.
        let (runs, soft) = model
            .encode_images_for_prompt(&prompt, std::slice::from_ref(&prepared))
            .expect("encode image");
        let positions =
            qwen36_vision::mrope_positions(&prompt, image_token, &[prepared.merged_grid(merge)])
                .expect("positions");
        let delta = qwen36_vision::next_position(&positions) - prompt.len() as i32;
        println!("mrope delta = {delta} (positions run shorter than tokens)");

        let mut cache = model.make_cache();
        let logits = model
            .forward_chunk_with_images(&prompt, &mut cache, true, &positions, 0, &runs, &soft)
            .expect("prefill");
        let mut next = model.argmax_last_token(&logits).expect("argmax");

        let eos: Vec<u32> = model.eos_tokens().to_vec();
        let mut generated = Vec::new();
        for _ in 0..48 {
            if eos.contains(&next) {
                break;
            }
            generated.push(next);
            let logits = model
                .forward_decode_shifted(&[next], &mut cache, true, delta)
                .expect("decode");
            next = model.argmax_last_token(&logits).expect("argmax");
        }
        let reply = tok.decode(&generated, true).expect("decode text");
        println!("--- reply ---\n{reply}\n-------------");

        assert!(!reply.trim().is_empty(), "model produced nothing");
        // The probe is unmistakable: coloured rectangles on a black field. A
        // structurally broken tower describes something else, or asks for the
        // image it never received.
        let lower = reply.to_lowercase();
        let hits = [
            "black",
            "dark",
            "color",
            "colour",
            "rectangle",
            "square",
            "shape",
            "block",
        ]
        .iter()
        .filter(|w| lower.contains(*w))
        .count();
        assert!(
            hits >= 2,
            "reply does not describe the probe image (matched {hits} cue words): {reply:?}"
        );
    }
}

#[cfg(all(test, feature = "mlx-native"))]
mod config_tests {
    use super::imp::{MlpKind, NativeLayerType, NativeModelConfig};

    #[test]
    fn parses_checked_in_qwen3_5_moe_config() {
        let raw = include_str!("../tests/fixtures/qwen3_5_moe_config.json");
        let config: NativeModelConfig =
            serde_json::from_str(raw).expect("checked-in config.json must parse");
        config.validate_qwen3_5_moe().expect("contract must hold");
        let text = &config.text_config;
        assert_eq!(text.hidden_size, 2048);
        assert_eq!(text.head_dim, 256);
        assert_eq!(text.num_attention_heads, 16);
        assert_eq!(text.num_key_value_heads, 2);
        assert_eq!(text.num_hidden_layers, 40);
        assert_eq!(text.vocab_size, 248_320);
        assert_eq!(text.num_experts, 256);
        assert_eq!(text.num_experts_per_tok, 8);
        assert_eq!(text.full_attention_interval, 4);
        // 30 linear + 10 full alternating with interval=4
        let n_full = text
            .layer_types
            .iter()
            .filter(|t| matches!(t, NativeLayerType::FullAttention))
            .count();
        let n_linear = text.layer_types.len() - n_full;
        assert_eq!(n_full, 10);
        assert_eq!(n_linear, 30);
        assert_eq!(text.rope_dim(), 64); // 256 * 0.25
        assert_eq!(text.first_full_attn_layer(), Some(3));
    }

    #[test]
    fn rejects_wrong_model_type() {
        let bad = r#"{
            "model_type": "llama",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 16, "head_dim": 8,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6, "layer_types": ["full_attention"]
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(bad).unwrap();
        let err = cfg.validate_qwen3_5_moe().unwrap_err();
        assert!(err.to_string().contains("model_type"));
    }

    #[test]
    fn rejects_layer_type_count_mismatch() {
        let bad = r#"{
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "hidden_size": 16, "head_dim": 8,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 3, "vocab_size": 128,
                "rms_norm_eps": 1e-6, "layer_types": ["full_attention"]
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(bad).unwrap();
        let err = cfg.validate_qwen3_5_moe().unwrap_err();
        assert!(err.to_string().contains("layer_types"));
    }

    #[test]
    fn family_validator_accepts_existing_moe_fixture_as_moe() {
        let raw = include_str!("../tests/fixtures/qwen3_5_moe_config.json");
        let config: NativeModelConfig = serde_json::from_str(raw).unwrap();
        let kind = config
            .validate_qwen3_5_family()
            .expect("MoE fixture should pass family validator");
        assert_eq!(kind, MlpKind::Moe);
    }

    #[test]
    fn family_validator_accepts_dense_27b_style_config() {
        // Mirrors `mlx-community/Qwen3.6-27B-4bit/config.json`: model_type='qwen3_5',
        // text_config.model_type='qwen3_5_text', no MoE fields, dense intermediate_size,
        // affine 4-bit quantization (not mxfp4).
        let raw = r#"{
            "model_type": "qwen3_5",
            "eos_token_id": [248046, 248044],
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120,
                "head_dim": 256,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "num_hidden_layers": 4,
                "vocab_size": 248320,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "max_position_embeddings": 262144,
                "linear_num_value_heads": 48,
                "linear_num_key_heads": 16,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "intermediate_size": 17408
            },
            "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
        }"#;
        let config: NativeModelConfig = serde_json::from_str(raw).unwrap();
        let kind = config
            .validate_qwen3_5_family()
            .expect("dense 27B-style config should pass family validator");
        assert_eq!(kind, MlpKind::Dense);

        let text = &config.text_config;
        assert_eq!(text.intermediate_size, 17408);
        assert_eq!(text.num_experts, 0);
        assert_eq!(text.mlp_kind(), MlpKind::Dense);
    }

    #[test]
    fn family_validator_rejects_dense_with_zero_intermediate() {
        let bad = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16, "head_dim": 8,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                "layer_types": ["full_attention"]
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(bad).unwrap();
        let err = cfg.validate_qwen3_5_family().unwrap_err();
        assert!(
            err.to_string().contains("intermediate_size"),
            "expected error mentioning intermediate_size, got: {err}"
        );
    }

    #[test]
    fn family_validator_rejects_unknown_model_type() {
        let bad = r#"{
            "model_type": "llama",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16, "head_dim": 8,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                "intermediate_size": 32,
                "layer_types": ["full_attention"]
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(bad).unwrap();
        let err = cfg.validate_qwen3_5_family().unwrap_err();
        assert!(err.to_string().contains("model_type"));
    }

    #[test]
    fn family_validator_accepts_affine_quantization() {
        let raw = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16, "head_dim": 8,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                "intermediate_size": 32,
                "layer_types": ["full_attention"]
            },
            "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(raw).unwrap();
        cfg.validate_qwen3_5_family()
            .expect("affine 4-bit quant should be accepted");
    }

    #[test]
    fn strict_moe_validator_still_rejects_dense_config() {
        // Regression: the MoE-only validator must still reject Dense even though
        // the family validator accepts it. Existing call sites depend on this.
        let dense = r#"{
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 16, "head_dim": 8,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "num_hidden_layers": 1, "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                "intermediate_size": 32,
                "layer_types": ["full_attention"]
            }
        }"#;
        let cfg: NativeModelConfig = serde_json::from_str(dense).unwrap();
        let err = cfg.validate_qwen3_5_moe().unwrap_err();
        assert!(err.to_string().contains("qwen3_5_moe"));
    }
}

/// Serving the routed experts from an SSD-backed slot pool must not change a
/// single bit of the model's output (task 023).
///
/// These tests are written for the A3B mxfp4 checkpoint, and hold on the A3B affine one as well.
/// An affine 4-bit group-64 checkpoint's resident decode steps run the MoE decode kernels
/// (`LUMEN_NATIVE_FUSED_MOE_DECODE`), which the offload path cannot (it gathers from the bank's
/// per-role pools, not from stacked tensors); the kernels equal the composed ops in every bit, so
/// the offloaded output still equals the resident one. Run them on the affine checkpoint with
/// `LUMEN_QWEN35_MODEL_DIR` pointing at it.
#[cfg(all(test, feature = "mlx-native"))]
mod offload_tests {
    use super::imp::NativeQwen3_5MoeModel;
    use mlx_rs::Dtype;

    /// Prefill `prompt`, then `steps` greedy decode steps. Returns each step's
    /// next token and the exact bytes of its logits.
    fn run(
        dir: &std::path::Path,
        budget: Option<u64>,
        prompt: &[u32],
        steps: usize,
    ) -> (Vec<u32>, Vec<Vec<u8>>, Option<(u64, u64)>) {
        let model = NativeQwen3_5MoeModel::load_with_offload(dir, budget).expect("load model");
        let mut cache = model.make_cache();
        let mut input: Vec<u32> = prompt.to_vec();
        let (mut tokens, mut logits) = (Vec::new(), Vec::new());
        for _ in 0..=steps {
            let out = model
                .forward_with_opts(&input, &mut cache, /* last_only */ true)
                .expect("forward");
            let f32s = out.as_dtype(Dtype::Float32).expect("f32");
            f32s.eval().expect("eval");
            let v = f32s.as_slice::<f32>();
            let next = v
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap();
            logits.push(v.iter().flat_map(|x| x.to_le_bytes()).collect());
            tokens.push(next);
            input = vec![next];
        }
        let stats = model.offload_stats().map(|s| (s.hits, s.misses));
        (tokens, logits, stats)
    }

    #[test]
    #[ignore = "needs the Qwen3.6-35B-A3B-mxfp4 checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn offloaded_experts_give_bit_identical_logits_at_every_budget() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            eprintln!("skipping: set LUMEN_QWEN35_MODEL_DIR");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        // Real token ids: routing behaves differently on a synthetic ramp. Twelve
        // tokens make the prefill 12 x 8 = 96 routed rows, past the 64 at which
        // the gather sorts by expert, so the sorted path is exercised too.
        let prompt: Vec<u32> = vec![
            9707, 11, 4340, 653, 498, 1936, 264, 4285, 1815, 304, 22775, 30,
        ];
        let steps = 24;

        // The resident model first and then dropped: two copies do not fit.
        let (want_tok, want_logits, none) = run(&dir, None, &prompt, steps);
        assert!(none.is_none());
        let _ = crate::metal_memory::clear_cache();

        // 17 GB: every expert fits. 8 GB: about half. 3 GB: about a sixth, with
        // constant eviction. 0.17 GB: ~100 slots, barely above one prefill
        // layer's needs, so the decode steps evict and reload all the time.
        for budget_gb in [17.5f64, 8.0, 3.0, 0.17] {
            let (tok, logits, stats) = run(&dir, Some((budget_gb * 1e9) as u64), &prompt, steps);
            let (hits, misses) = stats.expect("offload was on");
            eprintln!("budget {budget_gb} GB: hits={hits} misses={misses}");
            assert_eq!(tok, want_tok, "{budget_gb} GB: the generated tokens differ");
            for (i, (a, b)) in logits.iter().zip(&want_logits).enumerate() {
                assert!(a == b, "{budget_gb} GB: logits differ at step {i}");
            }
            assert!(misses > 0, "the bank was never used");
            let _ = crate::metal_memory::clear_cache();
        }
    }

    /// A prompt longer than one prefill chunk: the pool's state changes between
    /// chunks (experts loaded, evicted, reloaded), and every chunk's gather must
    /// still see exactly the weights the resident model would use.
    #[test]
    #[ignore = "needs the Qwen3.6-35B-A3B-mxfp4 checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn a_prompt_spanning_several_prefill_chunks_is_bit_identical_too() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            eprintln!("skipping: set LUMEN_QWEN35_MODEL_DIR");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
        let text = include_str!("../../../docs/maintainer-workflow.md");
        let ids: Vec<u32> = tok
            .encode(&text[..text.len().min(14_000)], false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert!(
            ids.len() > 3_000,
            "need more than one 2048-token chunk, got {}",
            ids.len()
        );
        let prompt = &ids[..ids.len().min(4_200)];

        let (want_tok, want_logits, _) = run(&dir, None, prompt, 4);
        let _ = crate::metal_memory::clear_cache();
        for budget_gb in [8.0f64, 1.0] {
            let (tok, logits, stats) = run(&dir, Some((budget_gb * 1e9) as u64), prompt, 4);
            let (hits, misses) = stats.expect("offload was on");
            eprintln!(
                "{} tokens, budget {budget_gb} GB: hits={hits} misses={misses}",
                prompt.len()
            );
            assert_eq!(tok, want_tok, "{budget_gb} GB: the generated tokens differ");
            for (i, (a, b)) in logits.iter().zip(&want_logits).enumerate() {
                assert!(a == b, "{budget_gb} GB: logits differ at step {i}");
            }
            let _ = crate::metal_memory::clear_cache();
        }
    }
}

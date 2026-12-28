//! MLX backend for the Qwen 3.5/3.6 family and Gemma 4.
//!
//! Qwen runs on `runner_native::NativeMlxRunner`, a pure-Rust port over
//! `mlx-rs` with no Python in the process, and Gemma 4 on its own native
//! backend (`gemma4`). Both are built only when the `mlx-native` Cargo feature
//! is enabled; without it the crate still builds, and loading a model fails
//! with an error naming the feature. The native runner accepts both local
//! model directories and HF Hub repo ids, and its parity harness replays a
//! recorded golden transcript (`LUMEN_MLX_GOLDEN_IN`).
//!
//! `LUMEN_MLX_BACKEND` is still read: unset, `native` and `mlx-native` all
//! select the native runner. The PyO3 and subprocess runners that `pyo3` and
//! `subprocess` used to select have been removed, and naming one is an error
//! (see [`check_backend_env`]).

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, anyhow};
#[cfg(test)]
use tokenizers::Tokenizer;

pub mod chat_io;
/// Serde helpers shared by the per-family `config.json` parsers.
pub mod config_serde;
mod gemma4_backend;
mod gemma4_chat;
/// Gemma 4 `config.json` parsing. Ungated on purpose — see the module docs.
pub mod gemma4_config;
mod gemma4_critical_correction;
#[cfg(feature = "mlx-native")]
mod gemma4_lm_head;
mod gemma4_moe;
mod gemma4_mtp;
#[cfg(feature = "mlx-native")]
mod gemma4_norm_kernels;
#[cfg(feature = "mlx-native")]
mod gemma4_qkv_kernel;
mod gemma4_response;
#[cfg(feature = "mlx-native")]
mod gemma4_route_kernel;
mod gemma4_sampling;
mod gemma4_thinking;
/// Gemma 4's tool-call body grammar. Ungated on purpose — see the module docs.
pub mod gemma4_tool_syntax;
mod gemma4_tools;
pub mod gemma4_vision;
pub mod grammar;
mod handoff;
/// `inkling2_loop` checkpoint parsing: config, shard headers, manifest, quantization. Ungated, no MLX.
pub mod inkling2;
mod jinja_chat;
pub use handoff::Handoff;
mod output_counter;
pub use output_counter::{decoded_tokens, with_output_counter};
#[doc(hidden)]
pub mod parser_contract;
/// Pre-flight prefill allocation budget. Ungated on purpose — see the module
/// docs: it is the OOM guard's arithmetic, and it is only testable at tier 0
/// because it is separated from the backend that consumes it.
pub mod prefill_budget;
/// Every chat-path encode/decode, and what it cost. Ungated: the Qwen backend
/// tokenizes in every build.
pub mod prompt_text;
/// Qwen 3.5/3.6 `config.json` parsing. Ungated on purpose — see the module docs.
pub mod qwen35_config;
/// What a backend keeps between requests and how it is held to the machine: the bound on rewind
/// points, and letting go of retained state for the prefill guard. Ungated: no GPU in it.
pub mod retained;
pub use retained::{Shed, Sheddable};
pub mod qwen36_vision;
pub mod stream_detok;
pub mod text_tokenizer;
pub use text_tokenizer::{TextTokenizer, TokenizeSnapshot, TokenizeStats};
/// Resource-bounded image decoding shared by both image towers.
mod vision_image;
/// Placeholder-run bookkeeping shared by both image towers.
mod vision_splice;
// On-disk KV-cache persistence primitives (P0). Pure format/store layer
// compiles under default features; Array<->record conversion is gated behind
// `mlx-native`. Phase 1 wires this into the prefix-cache disk tier.
/// What other processes leave this one right now (`host_statistics64`), for memory plans made at
/// load. Ungated: plain libc, no MLX.
pub mod host_memory;
pub mod kv_disk;
pub mod kv_quant;

/// Metal memory configuration re-exports. Used by `lumen-server` to
/// raise the wired-memory cap (mirrors mlx-lm's `wired_limit()` context).
#[cfg(feature = "mlx-native")]
pub mod metal_memory {
    pub use mlx_rs::memory::{
        active_memory as get_active_memory, cache_memory as get_cache_memory, clear_cache,
        peak_memory as get_peak_memory, set_cache_limit, set_memory_limit, set_wired_limit,
    };

    /// The MLX memory limit in force (what the server or an embedder last set), read by setting
    /// it and putting it back: the bindings expose no getter.
    pub fn memory_limit() -> Option<usize> {
        let prev = set_memory_limit(usize::MAX).ok()?;
        set_memory_limit(prev).ok()?;
        Some(prev)
    }

    /// Starts a new peak window: the next [`get_peak_memory`] reports the
    /// high-water mark since this call. mlx-rs wraps the getter but not this.
    pub fn reset_peak_memory() {
        // SAFETY: no arguments, and MLX guards the counter with its own lock.
        unsafe {
            mlx_sys::mlx_reset_peak_memory();
        }
    }

    /// The GPU's `max_recommended_working_set_size` in bytes: the most memory
    /// the device will keep resident for a process before command buffers start
    /// failing with `Insufficient Memory`. `None` if the query fails.
    pub fn working_set_limit() -> Option<usize> {
        let key = std::ffi::CString::new("max_recommended_working_set_size").ok()?;
        // SAFETY: every handle is created by its `_new`/`_get` call here and
        // freed before returning; `key` outlives the calls that read it.
        unsafe {
            let mut dev = mlx_sys::mlx_device_new();
            let mut info = mlx_sys::mlx_device_info_new();
            let mut size: usize = 0;
            let ok = mlx_sys::mlx_get_default_device(&mut dev) == 0
                && mlx_sys::mlx_device_info_get(&mut info, dev) == 0
                && mlx_sys::mlx_device_info_get_size(&mut size, info, key.as_ptr()) == 0;
            mlx_sys::mlx_device_info_free(info);
            mlx_sys::mlx_device_free(dev);
            (ok && size > 0).then_some(size)
        }
    }

    /// Share of the device's working set that MLX may fill, live buffers plus
    /// its buffer cache, before it starts freeing cached buffers.
    ///
    /// MLX's own trigger is 98% of the working set in lumen's fork. That
    /// assumes this process owns the GPU: the real ceiling is lower by whatever
    /// other apps hold (about 2 GB with a browser and an editor open), and a
    /// prefill whose temporary buffers differ in size from one chunk to the next
    /// fills the cache up to the trigger and then fails with `Insufficient
    /// Memory` instead of recycling it.
    pub fn working_set_percent() -> u8 {
        use lumen_core::gpu;
        std::env::var(gpu::CAP_ENV).map_or(gpu::DEFAULT_PERCENT, |s| gpu::parse_percent(&s))
    }

    /// The memory a model's plan was made within when that is less than the working set's
    /// share (Flash-Next plans its expert pool from what other apps leave free at load): 0
    /// when no plan asked. The server sets MLX's memory limit after the load and lowers it to
    /// this, or MLX's buffer cache would grow into the memory the plan left other apps.
    static PLANNED_LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Record the memory a plan was made within (see [`planned_limit`]).
    pub fn set_planned_limit(bytes: usize) {
        PLANNED_LIMIT.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// The memory the loaded model's plan was made within, when it asked for MLX's limit to
    /// be lowered to it.
    pub fn planned_limit() -> Option<usize> {
        match PLANNED_LIMIT.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            bytes => Some(bytes),
        }
    }

    /// Unknown devices retain the configured memory limit.
    pub fn clamp_memory_limit(configured: usize, working_set: Option<usize>) -> usize {
        clamp_to_percent(configured, working_set, working_set_percent())
    }

    fn clamp_to_percent(configured: usize, working_set: Option<usize>, percent: u8) -> usize {
        match working_set {
            Some(ws) if ws > 0 => {
                configured.min(lumen_core::gpu::cap_bytes(ws as u64, percent) as usize)
            }
            _ => configured,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        const GIB: usize = 1 << 30;

        #[test]
        fn a_limit_above_the_device_is_pulled_down_to_its_share() {
            // The 36 GB Mac this was found on: 28.1 GiB working set, 32 GiB asked for.
            let ws = (28.1 * GIB as f64) as usize;
            let got = clamp_to_percent(32 * GIB, Some(ws), 88);
            assert_eq!(clamp_to_percent(32 * GIB, Some(ws), 100), ws);
            assert_eq!(got, (ws as f64 * 0.88) as usize);
            assert!(got < ws, "must leave room for other apps");
        }

        #[test]
        fn a_limit_already_below_the_share_is_left_alone() {
            let ws = 100 * GIB;
            assert_eq!(clamp_to_percent(32 * GIB, Some(ws), 88), 32 * GIB);
        }

        #[test]
        fn an_unknown_or_zero_working_set_changes_nothing() {
            assert_eq!(clamp_memory_limit(32 * GIB, None), 32 * GIB);
            assert_eq!(clamp_memory_limit(32 * GIB, Some(0)), 32 * GIB);
        }

        #[test]
        #[ignore = "needs a Metal device"]
        fn the_device_reports_a_plausible_working_set() {
            let ws = working_set_limit().expect("Metal device reports a working set");
            assert!(ws > GIB && ws < 1024 * GIB, "got {ws}");
        }
    }
}

/// Public surface for the Gemma 4 26B-A4B MoE port (Phase 1 W4 (c) onwards).
///
/// Re-exports the model, chat template, and response parser from the
/// individual `gemma4_*` modules into a single namespace so dependent
/// crates (e.g. `lumen-server`) can `use lumen_mlx::gemma4::*`.
///
/// Only available with `--features mlx-native`. With the feature off the
/// re-exports vanish along with the underlying types.
#[cfg(feature = "mlx-native")]
pub mod gemma4 {
    pub use crate::gemma4_backend::imp::Gemma4Backend;
    pub use crate::gemma4_chat::imp::{
        ChatMessage, ChatRole, Gemma4ChatTemplate, RenderOptions, TOK_BOS, TOK_CHANNEL_CLOSE,
        TOK_CHANNEL_OPEN, TOK_EOS, TOK_PAD, TOK_QUOTE_DELIM, TOK_THINK, TOK_TOOL_RESPONSE_CLOSE,
        TOK_TOOL_RESPONSE_OPEN, TOK_TURN_CLOSE, TOK_TURN_OPEN,
    };
    pub use crate::gemma4_lm_head::{LM_HEAD_4BIT_FORMAT, LmHead4Bit, LmHead4BitFormat};
    pub use crate::gemma4_moe::imp::{
        Gemma4Breakdown, GenerateConfig, GenerateStats, MtpStepOutput, NativeGemma4Config,
        NativeGemma4Model, NativeGemma4PromptCache, NativeGemma4Weights, quant_params_for,
        set_decode_kernel_flag, set_forward_step, set_quant_kv_fused_attn,
        set_quant_kv_prefill_dequant, stage_report, stage_reset, take_gemma4_breakdown,
    };
    pub use crate::gemma4_response::imp::{
        ParseState, ParsedResponse, ParsedToolCall, ResponseParser, TOK_TOOL_CALL_CLOSE,
        TOK_TOOL_CALL_OPEN, gemma4_args_to_json, parse_tool_call_body,
    };
    pub use crate::gemma4_tools::imp::{
        ToolDef, format_tool_call_body, render_tool_definitions, render_tool_definitions_text,
    };

    /// MTP (Multi-Token Prediction) drafter for Gemma 4. Phase 1: types +
    /// weight loader only — forward pass and decode-loop integration are
    /// in subsequent phases. See memory `gemma4_mtp_drafter_architecture.md`.
    pub mod mtp {
        pub use crate::gemma4_mtp::imp::{
            NativeGemma4MtpConfig, NativeGemma4MtpLayerType, NativeGemma4MtpRopeKind,
            NativeGemma4MtpRopeParams, NativeGemma4MtpTextConfig, ResolvedGemma4MtpAttnWeights,
            ResolvedGemma4MtpDrafter, ResolvedGemma4MtpLayerWeights, ResolvedGemma4MtpMlpWeights,
            load_drafter,
        };
    }
}
/// Qwen3-Embedding on mlx-rs — the `/v1/embeddings` backend.
pub mod embedding;
pub mod env_state;
mod golden;
pub mod metal_kernel;
pub mod native_attention;
mod native_cache;
pub mod native_quant_attention;
/// Block granularity the per-sequence full-attention KV cache grows in
/// (`mlx_lm.cache.KVCache(step=256)` semantics). Exposed for harnesses that
/// reason about allocation rounding — see `examples/kv_concurrency_ab.rs`.
#[cfg(feature = "mlx-native")]
pub use native_cache::KV_CACHE_STEP;
/// The GPU's streaming read bandwidth (`lumen-server --measure-memory-bandwidth`).
#[cfg(feature = "mlx-native")]
mod bandwidth;
#[cfg(feature = "mlx-native")]
mod keyed_compile;
mod native_compile_cache;
mod native_conv1d;
mod native_embedding;
mod native_kernels;
#[cfg(feature = "mlx-native")]
pub mod native_metal_bridge;
mod native_moe;
#[cfg(feature = "mlx-native")]
mod native_moe_decode;
// How many drafts each MTP cycle proposes (measured per sequence). Pure bookkeeping, so it
// builds without MLX too: `decode_tokens` names its type either way.
mod mtp_depth;
mod native_norm;
#[cfg(feature = "mlx-native")]
mod native_qmv;
mod native_quant;
mod native_rope;
mod native_runtime;
mod native_snapshot;
pub mod native_ssm;
#[cfg(feature = "mlx-native")]
pub use bandwidth::{MemoryBandwidth, measure_memory_bandwidth};
#[cfg(feature = "mlx-native")]
mod decode_probe;
#[cfg(all(test, feature = "mlx-native"))]
mod moe_routed_probe;
#[cfg(feature = "mlx-native")]
mod offload;
#[cfg(feature = "mlx-native")]
mod stage_profile;
/// Build the contiguous expert pack of a Flash-Next checkpoint (`lumen-server --pack-experts`).
#[cfg(feature = "mlx-native")]
pub use offload::build_expert_pack;
#[cfg(feature = "mlx-native")]
pub use offload::build_lowbit_pack;
#[cfg(feature = "mlx-native")]
pub use offload::lowbit::{LowbitSpec, Recipe};
mod prefix_cache;
#[cfg(feature = "mlx-native")]
mod queue_hold;
mod qwen3_5_moe;
#[cfg(feature = "mlx-native")]
pub mod qwen4_exp;
// Unlike its `qwen3_5_moe` sibling — which keeps a `#[cfg]`'d `mod imp` inside
// an ungated file — every item here takes or returns `mlx_rs::Array`, so the
// whole module is gated at the declaration (same shape as
// `native_metal_bridge` above). Without this the crate does not build under
// its own `default = []`, which is the configuration the pure modules
// (`grammar`, `chat_io`, `gemma4_tool_syntax`) exist to be testable in.
#[cfg(feature = "mlx-native")]
mod qwen3_5_mtp;
mod qwen3_5_tools;
mod qwen4_chat;
// The Qwen tool-calling system-prompt renderer, reachable from the
// `chat_render` fuzz target. The module itself stays private; this exposes one
// pure `&[ToolDef] -> String` function and nothing else.
#[doc(hidden)]
pub use qwen3_5_tools::render_tools_system_block;
// Phase 2 Step B microbench — synthetic-weight latency probe at
// Qwen3.6-35B-A3B-mxfp4 shapes. Internal API used by
// `examples/bench_qwen35_mtp_step_b.rs` to validate the K=2 vs K=3 cycle
// math before investing in the HF-native loader + runner wiring.
#[cfg(feature = "mlx-native")]
pub use native_attention::set_sparse_decode;
#[cfg(feature = "mlx-native")]
pub use qwen3_5_moe::MtpStepOutput;
#[cfg(feature = "mlx-native")]
pub use qwen3_5_moe::set_act_bf16;
#[cfg(feature = "mlx-native")]
pub use qwen3_5_moe::set_fused_moe_decode;
#[cfg(feature = "mlx-native")]
pub use qwen3_5_moe::set_kv_store_bf16;

/// Qwen 3.5/3.6 `config.json` parsing. Public so the Phase 3 fault sweep can
/// drive the loader that every downloaded checkpoint hits first.
#[cfg(feature = "mlx-native")]
pub mod qwen3_5_moe_config {
    pub use crate::qwen3_5_moe::{
        NativeLayerType, NativeModelConfig, NativeTextConfig, NativeWeights,
    };
}

/// Link anchor for `examples/dump_flags.rs`. The flag registry is collected by
/// linkme at link time, but an rlib's objects are only linked when referenced —
/// a binary that touches nothing in this crate sees an empty registry. Calling
/// this (a no-op) forces the linkage.
#[cfg(feature = "mlx-native")]
pub fn flags_link_anchor() {}
#[cfg(feature = "mlx-native")]
pub use qwen3_5_mtp::{
    MtpLoadQuant, MtpMlpConfig, MtpMoeConfig, Qwen35MtpBlock, Qwen35MtpDims, StepBBenchPoint,
    load_block_from_hf, mtp_shape_from_text_config, run_step_b_synthetic_bench,
    smoke_forward_with_synth_trunk,
};
#[cfg(all(test, feature = "mlx-native"))]
mod read_weights_tests;
mod runner_native;
mod session;
mod session_feed;
mod spec_decode;
#[cfg(all(test, feature = "mlx-native"))]
mod test_support;
#[cfg(feature = "mlx-native")]
mod turboquant;

use runner_native::NativeMlxRunner;

use chat_io::PromptSource;
use prompt_text::PromptText;
use stream_detok::StreamDetok;

pub use native_runtime::FineTimings;

/// Per-request sampling overrides. `None` = fall back to env/family default.
/// Extend with new fields (min_p, penalties, stop, logit_bias) without
/// re-threading — only `build_sampling_config` reads them.
#[derive(Clone, Default, Debug)]
pub struct SamplingOverrides {
    pub top_k: Option<usize>,
    pub seed: Option<u64>,
    pub repeat_penalty: Option<f32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    /// Stop strings (OpenAI `stop` / Anthropic `stop_sequences`). Matched
    /// incrementally in the streaming loop, not in `build_sampling_config`.
    pub stop: Vec<String>,
    /// OpenAI `parallel_tool_calls` (default `true` when absent), or the
    /// inverse of Anthropic's `disable_parallel_tool_use`. `Some(false)` caps
    /// the turn at exactly one tool call.
    ///
    /// Not a sampling knob, and it rides here for the reason `stop` does: this
    /// is the per-request channel that already reaches every streaming
    /// entrypoint, and the alternative was a sixth parameter on five public
    /// signatures. Read by `select_grammar_state`, which turns it into a
    /// [`grammar::ToolCalls`] — see that type for why the count is separate
    /// from `tool_choice` in the first place.
    pub parallel_tool_calls: Option<bool>,
    /// Qwen 3.8's `reasoning_effort`, already mapped from the request's
    /// OpenAI-vocabulary string by [`chat_io::ReasoningEffort::from_request`].
    ///
    /// Rides here for the same reason `parallel_tool_calls` does, and the
    /// reason is stronger: this one is not a sampling knob at all, it changes
    /// the *rendered prompt*. The alternative was a new parameter on ~30 Qwen
    /// signatures, and `thinking: bool` — the obvious thing to widen — appears
    /// in 81 signatures across both families, most of them Gemma 4's, which has
    /// no such concept.
    ///
    /// `None` means "no effort instruction" — either the client sent nothing,
    /// or it sent one of the values that disable thinking outright. Backends
    /// that do not understand the concept ignore it, so the field is inert for
    /// every model except a checkpoint whose own chat template declares it.
    pub reasoning_effort: Option<crate::chat_io::ReasoningEffort>,
    /// The client's `reasoning_effort`, as it was spelled, whether or not thinking turned out to
    /// be on. [`Self::reasoning_effort`] is Qwen's three levels and drops the spellings that mean
    /// "no thinking"; a checkpoint whose template has a wider vocabulary of its own (Inkling 2:
    /// `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number) reads this one.
    /// Inert for every other family.
    pub reasoning_effort_raw: Option<String>,
}

/// Output of `Runner::forward_probe`: per-row argmaxes + max-abs logit + new
/// position. Used by Track A2 drift baseline + spec-decode verify-loop.
#[derive(Clone, Debug)]
pub struct ProbeRows {
    pub row_argmaxes: Vec<u32>,
    pub row_max_abs: Vec<f32>,
    /// Per-row `top1 - top2` logit gap — how decisively the argmax won.
    ///
    /// Needed to interpret an argmax disagreement between two numeric
    /// configurations: a flip where the gap was ~0 is a tie broken differently,
    /// which is what any perturbation is expected to do and says nothing about
    /// quality; a flip at a large gap is a genuinely changed prediction. Used
    /// by `examples/kv_bf16_quality.rs` to tell those apart.
    ///
    /// Empty when the runner does not compute it; check the length before
    /// indexing.
    pub row_top2_gap: Vec<f32>,
    pub position: usize,
}

trait Runner {
    fn name(&self) -> &'static str;
    fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)>;
    /// [`Runner::prefill`] with encoded images spliced over their placeholder
    /// runs.
    ///
    /// Only the native runner implements this. The others reject rather than
    /// prefilling a prompt whose image placeholders would never be filled —
    /// which would answer confidently about an image the model never saw.
    #[cfg(feature = "mlx-native")]
    fn prefill_with_images(
        &mut self,
        _seq_id: u64,
        _tokens: &[u32],
        _images: &[crate::qwen36_vision::PreparedImage],
    ) -> Result<(u32, usize)> {
        Err(anyhow!("image input requires the native MLX runner"))
    }
    fn decode_step(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)>;
    /// [`Runner::decode_step`] for a greedy loop that feeds each token it gets
    /// back in as the next input. Returns the same thing; a runner that can
    /// build the next step while this one runs may do so. The default is the
    /// plain step.
    fn decode_step_chained(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        self.decode_step(seq_id, last_token, position)
    }
    /// Phase 1: advance N sequences by one token each, returning
    /// `(next_token, position)` per input index. The default implementation
    /// loops over [`Runner::decode_step`] and is therefore **bit-identical** to
    /// N independent single-seq decodes — it lets a multi-sequence scheduler
    /// drive all active seqs in one tick. The native runner overrides this with
    /// a single batched forward (Phase 1b: the model trunk + SSM kernel are
    /// already batch-shaped), keeping this signature stable across that swap.
    /// `seq_ids`, `last_tokens`, `positions` must be equal length, aligned by
    /// index.
    fn decode_step_batch(
        &mut self,
        seq_ids: &[u64],
        last_tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<(u32, usize)>> {
        if seq_ids.len() != last_tokens.len() || seq_ids.len() != positions.len() {
            return Err(anyhow!(
                "decode_step_batch: mismatched input lengths \
                 (seqs={}, tokens={}, positions={})",
                seq_ids.len(),
                last_tokens.len(),
                positions.len()
            ));
        }
        let mut out = Vec::with_capacity(seq_ids.len());
        for i in 0..seq_ids.len() {
            out.push(self.decode_step(seq_ids[i], last_tokens[i], positions[i])?);
        }
        Ok(out)
    }
    fn remove_seq(&mut self, seq_id: u64) -> Result<()>;
    fn extend(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)>;
    fn forward_probe(&mut self, seq_id: u64, tokens: &[u32]) -> Result<ProbeRows>;
    fn snapshot_state(&mut self, seq_id: u64) -> Result<u64>;
    fn restore_state(&mut self, seq_id: u64, snapshot_id: u64) -> Result<usize>;
    fn release_snapshot(&mut self, snapshot_id: u64) -> Result<()>;
    /// Deep-copy snapshot for fork-to-new-seq (Track A1 prefix caching).
    /// Materializes independent buffers so the snapshot can seed a different
    /// seq's cache without aliasing the source. Returns (snapshot_id, position).
    fn snapshot_state_deep(&mut self, seq_id: u64) -> Result<(u64, usize)>;
    /// Initialize a fresh seq `dst_seq_id` with cache cloned from a deep
    /// snapshot. Snapshot is *not* consumed — multi-fork supported. Returns
    /// the position of the new seq.
    fn fork_from_snapshot(&mut self, snapshot_id: u64, dst_seq_id: u64) -> Result<usize>;
    /// Where a bulk prefill cuts its chunks, so a caller that feeds a prompt in
    /// pieces can keep them. `None` when this runner cannot say — and then no
    /// caller cuts a prefill to place a rollback point, because it could not
    /// tell whether the cut is exact.
    fn prefill_grid(&self) -> Option<session_feed::PrefillGrid> {
        None
    }
    /// Remember `seq_id`'s current state as the point [`Runner::rollback`]
    /// returns to, replacing any earlier one.
    fn mark_rollback(&mut self, _seq_id: u64) -> Result<()> {
        Err(anyhow!("{} runner has no rollback points", self.name()))
    }
    /// Put `seq_id` back to its rollback point and return that position. The
    /// point stays, so the same position can be returned to again.
    fn rollback(&mut self, _seq_id: u64) -> Result<usize> {
        Err(anyhow!("{} runner has no rollback points", self.name()))
    }
}

impl Runner for NativeMlxRunner {
    fn name(&self) -> &'static str {
        "native"
    }

    fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        NativeMlxRunner::prefill(self, seq_id, tokens)
    }

    // Gated to match the trait declaration — `Runner::prefill_with_images`
    // only exists under `mlx-native`, so an ungated impl is not overriding
    // anything. The `MlxRunnerEnum` impl below already carries this gate.
    #[cfg(feature = "mlx-native")]
    fn prefill_with_images(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        images: &[crate::qwen36_vision::PreparedImage],
    ) -> Result<(u32, usize)> {
        NativeMlxRunner::prefill_with_images(self, seq_id, tokens, images)
    }

    fn decode_step(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        NativeMlxRunner::decode_step(self, seq_id, last_token, position)
    }

    fn decode_step_chained(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        NativeMlxRunner::decode_step_chained(self, seq_id, last_token, position)
    }

    fn decode_step_batch(
        &mut self,
        seq_ids: &[u64],
        last_tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<(u32, usize)>> {
        // Phase 1b override: true batched forward (vs the trait default loop).
        NativeMlxRunner::decode_step_batch(self, seq_ids, last_tokens, positions)
    }

    fn remove_seq(&mut self, seq_id: u64) -> Result<()> {
        NativeMlxRunner::remove_seq(self, seq_id)
    }

    fn extend(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        NativeMlxRunner::extend(self, seq_id, tokens)
    }

    fn forward_probe(&mut self, seq_id: u64, tokens: &[u32]) -> Result<ProbeRows> {
        NativeMlxRunner::forward_probe(self, seq_id, tokens)
    }

    fn snapshot_state(&mut self, seq_id: u64) -> Result<u64> {
        NativeMlxRunner::snapshot_state(self, seq_id)
    }

    fn restore_state(&mut self, seq_id: u64, snapshot_id: u64) -> Result<usize> {
        NativeMlxRunner::restore_state(self, seq_id, snapshot_id)
    }

    fn release_snapshot(&mut self, snapshot_id: u64) -> Result<()> {
        NativeMlxRunner::release_snapshot(self, snapshot_id)
    }

    fn snapshot_state_deep(&mut self, seq_id: u64) -> Result<(u64, usize)> {
        NativeMlxRunner::snapshot_state_deep(self, seq_id)
    }

    fn fork_from_snapshot(&mut self, snapshot_id: u64, dst_seq_id: u64) -> Result<usize> {
        NativeMlxRunner::fork_from_snapshot(self, snapshot_id, dst_seq_id)
    }

    fn prefill_grid(&self) -> Option<session_feed::PrefillGrid> {
        NativeMlxRunner::prefill_grid(self)
    }

    fn mark_rollback(&mut self, seq_id: u64) -> Result<()> {
        NativeMlxRunner::mark_rollback(self, seq_id)
    }

    fn rollback(&mut self, seq_id: u64) -> Result<usize> {
        NativeMlxRunner::rollback(self, seq_id)
    }
}

/// Loads the HF tokenizer that mirrors what mlx_lm uses internally.
fn load_tokenizer_via_hub(model_id: &str) -> Result<TextTokenizer> {
    // If `model_id` is itself a local directory (the desktop control plane
    // passes absolute paths for models already on disk), try `tokenizer.json`
    // from that directory before reaching out to HF Hub. Avoids 404s for repos
    // whose canonical org prefix the caller didn't know.
    let local = std::path::Path::new(model_id);
    if local.is_dir() {
        let tj = local.join("tokenizer.json");
        if tj.is_file() {
            return TextTokenizer::from_file(&tj).map_err(|e| anyhow!("tokenizer from_file: {e}"));
        }
    }
    let path = hf_download(&hf_model_repo(model_id)?, "tokenizer.json", None)
        .context("download tokenizer.json")?;
    TextTokenizer::from_file(&path).map_err(|e| anyhow!("tokenizer from_file: {e}"))
}

/// A Hugging Face Hub model repository, `model_id` as `owner/name`. Blocking: hf-hub runs
/// its own runtime on a background thread, so this is safe inside the server's tokio runtime.
pub(crate) fn hf_model_repo(
    model_id: &str,
) -> Result<hf_hub::HFRepositorySync<hf_hub::RepoTypeModel>> {
    let client = hf_hub::HFClientSync::new().context("hf_hub client init")?;
    let (owner, name) = hf_hub::split_id(model_id);
    Ok(client.model(owner, name))
}

/// `file` of `repo` at `revision` (`main` when `None`): from the Hugging Face cache
/// (`HF_HUB_CACHE`) when it holds the file, else downloaded into it.
///
/// The cache goes first, without a request, as hf-hub 0.5's `get` did. hf-hub 1.0 asks the Hub
/// first and falls back to the cache only on a transient error (no connection, a timeout, a 5xx),
/// so a stale `HF_TOKEN` (401), a rate limit (429) or a renamed repo would fail a model the cache
/// already holds.
pub(crate) fn hf_download(
    repo: &hf_hub::HFRepositorySync<hf_hub::RepoTypeModel>,
    file: &str,
    revision: Option<&str>,
) -> Result<std::path::PathBuf> {
    let revision = revision.map(str::to_string);
    if let Ok(path) = repo
        .download_file()
        .filename(file)
        .maybe_revision(revision.clone())
        .local_files_only(true)
        .send()
    {
        return Ok(path);
    }
    Ok(repo
        .download_file()
        .filename(file)
        .maybe_revision(revision)
        .send()?)
}

#[cfg(test)]
mod hf_download_tests {
    use super::hf_download;
    use std::io::{Read, Write};

    /// A Hub stand-in that answers every request 401, as the Hub does a stale `HF_TOKEN`.
    fn hub_answering_401() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            for stream in listener.incoming().take(32) {
                let Ok(mut stream) = stream else { continue };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        });
        format!("http://{addr}")
    }

    /// A file the cache holds is read from it without asking the Hub, so a Hub that refuses
    /// (a 401 here) does not fail a model that is already on disk; a file the cache lacks still
    /// goes to the Hub, and the refusal is an error.
    #[test]
    fn a_cached_hub_file_is_read_before_the_hub_is_asked() {
        let dir = std::env::temp_dir().join(format!("lumen-hf-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let repo_dir = dir.join("models--owner--name");
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs/main"), sha).unwrap();
        let snapshot = repo_dir.join("snapshots").join(sha);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("tokenizer.json"), "{}").unwrap();

        let client = hf_hub::HFClient::builder()
            .cache_dir(&dir)
            .endpoint(hub_answering_401())
            .build()
            .expect("client");
        let client = hf_hub::HFClientSync::from_inner(client).expect("sync client");
        let repo = client.model("owner", "name");

        let cached = snapshot.join("tokenizer.json");
        assert_eq!(hf_download(&repo, "tokenizer.json", None).unwrap(), cached);
        assert_eq!(
            hf_download(&repo, "tokenizer.json", Some(sha)).unwrap(),
            cached
        );
        assert!(
            hf_download(&repo, "config.json", None).is_err(),
            "not cached: the Hub's 401"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The prefix cache's incremental boundary for a rendered `head`: its length in
/// tokens, when that is a strict interior of a `prompt_len`-token prompt.
/// Returned as a closure because the cache reads it on a cold MISS only, and
/// computing it is an encode of the whole system+tools head.
fn lazy_head_boundary<'a>(
    tokenizer: Option<&'a TextTokenizer>,
    head: Option<&'a PromptText>,
    prompt_len: usize,
) -> impl FnOnce() -> Option<usize> + 'a {
    move || {
        let n = tokenizer?.encode_prompt(head?).ok()?.len();
        (n > 0 && n < prompt_len).then_some(n)
    }
}

/// Resolve the on-disk `tokenizer.json` path for `model_id`, mirroring
/// [`load_tokenizer_via_hub`]'s lookup: a local directory's `tokenizer.json`
/// first, else the HF-Hub-cached download. Used to build the llguidance parser
/// factory for the Qwen 3.6 tool grammar (WS-C #2) — llguidance needs the raw
/// JSON path (not the in-memory `Tokenizer`) to recover the byte-level token
/// table its masks index into.
/// The Qwen tool and thinking markers in `tokenizer`, by id. A tokenizer that
/// splits one of them leaves the markers read as text and the auto tool
/// grammar without a trigger, which is what this logs.
fn tool_markers(tokenizer: Option<&TextTokenizer>) -> crate::qwen3_5_tools::QwenMarkerIds {
    let Some(tok) = tokenizer else {
        return Default::default();
    };
    let ids = crate::qwen3_5_tools::QwenMarkerIds::resolve(|t| tok.single_token_id(t));
    if !ids.complete() {
        eprintln!(
            "[qwen35-backend] a tool/think marker is not one token in this tokenizer \
             ({ids:?}): markers are read as text"
        );
    }
    ids
}

/// What the runner holds whatever is let go of, which the guard counts as resident before it
/// counts anything else: the native runner's weights (the files' size, a little over), Flash-Next's
/// trunk and expert pool (the files are mostly experts on the SSD, far more than it ever holds).
#[cfg(feature = "mlx-native")]
fn runner_held_bytes(runner: &RunnerImpl, weight_files: u64) -> u64 {
    match runner {
        RunnerImpl::Qwen4Exp(r) => r.planned_resident(),
        _ => weight_files,
    }
}
#[cfg(not(feature = "mlx-native"))]
fn runner_held_bytes(_runner: &RunnerImpl, weight_files: u64) -> u64 {
    weight_files
}

/// [`MlxQwen35Backend::prefill_peak`] for `runner`, given what is in use and the machine's
/// working set. The native runner counts what is in use once its weights are mapped
/// ([`retained::resident_bytes`]); Flash-Next never less than what its plan holds.
#[cfg(feature = "mlx-native")]
fn runner_prefill_peak(
    runner: &RunnerImpl,
    weight_files: u64,
    active: u64,
    prompt_tokens: usize,
    working_set: u64,
) -> Option<PrefillPeak> {
    match runner {
        RunnerImpl::Native(native) => {
            let (model, grid) = (native.prefill_peak_model()?, native.prefill_grid()?);
            Some(PrefillPeak {
                resident: retained::resident_bytes(active, weight_files),
                transient: model.transient_bytes(&grid, prompt_tokens),
                working_set,
            })
        }
        RunnerImpl::Qwen4Exp(r) => Some(r.prefill_peak(active, prompt_tokens, working_set)),
        #[cfg(test)]
        RunnerImpl::Scripted(_) => None,
    }
}

/// The size of a checkpoint's weight files (`*.safetensors`, and an MTP head's under `mtp/`), or
/// 0 when the directory cannot be resolved (links to blobs, as a Hugging Face snapshot is made of,
/// count what they point at). A little over what is resident once loaded (a vision tower that is
/// not loaded is counted), never under.
fn weight_file_bytes(model_id: &str) -> u64 {
    #[cfg(feature = "mlx-native")]
    if let Ok(dir) = crate::runner_native::resolve_model_dir(model_id) {
        return retained::weight_bytes_in(&dir) + retained::weight_bytes_in(&dir.join("mtp"));
    }
    let _ = model_id;
    0
}

fn resolve_tokenizer_json_path(model_id: &str) -> Result<PathBuf> {
    let local = std::path::Path::new(model_id);
    if local.is_dir() {
        let tj = local.join("tokenizer.json");
        if tj.is_file() {
            return Ok(tj);
        }
    }
    hf_download(&hf_model_repo(model_id)?, "tokenizer.json", None)
        .context("download tokenizer.json for grammar factory")
}

enum RunnerImpl {
    Native(NativeMlxRunner),
    /// Qwen3.8-Flash-Next: a different architecture behind the same chat layer.
    #[cfg(feature = "mlx-native")]
    Qwen4Exp(Box<crate::qwen4_exp::runner::Qwen4ExpRunner>),
    /// Test-only: replays a fixed token script so the decode loops can be
    /// driven with no model, no weights and no GPU. See [`TokenScriptRunner`].
    #[cfg(test)]
    Scripted(TokenScriptRunner),
}

/// A runner that hands back a pre-written list of token ids, one per step.
///
/// Exists so decode-loop *policy* can be tested end to end. Everything the
/// loops decide — when to stop, what to feed the parser, what to emit — is
/// downstream of "the model produced this token next", and that is the only
/// thing this fakes. Nothing here touches MLX, so a guard built on it runs in
/// the `default = []` build in milliseconds.
///
/// Written because the claim that this needed a trait refactor was wrong:
/// `RunnerImpl` was already an enum behind `&dyn Runner`, so a test variant
/// costs one arm in each accessor.
#[cfg(test)]
pub(crate) struct TokenScriptRunner {
    /// Tokens handed out in order, one per `prefill`/`decode_step`/`extend`.
    script: Vec<u32>,
    /// Index of the next token to hand out.
    next: usize,
    /// Returned once the script runs dry, so a loop that fails to stop on its
    /// own terminates rather than hanging the test.
    eos: u32,
    /// When set, `prefill` and `extend` answer with this token instead of
    /// taking one from the script — for tests whose prompt goes in over
    /// several calls, where only the last call's answer is the model's.
    feed_token: Option<u32>,
    /// What `prefill_grid` reports. `None`, the default, is a runner that
    /// cannot say, so every prompt goes in one call and no rollback point is
    /// ever placed.
    grid: Option<session_feed::PrefillGrid>,
    /// Every prefill, extend, mark and rollback, in order.
    feeds: Vec<ScriptFeed>,
    positions: std::collections::HashMap<u64, usize>,
    marks: std::collections::HashMap<u64, usize>,
    /// Logit-row width for a masked step: the vocabulary a grammar masks.
    /// Zero until [`TokenScriptRunner::with_vocab`]; a masked step errors then.
    vocab: usize,
    /// Every masked step: the token the script had next, and the token the
    /// mask left the step to choose.
    masked: Vec<(u32, u32)>,
    /// The placeholder token id and the number of rows each image takes, for tests that build a
    /// prompt with images: the one thing a runner has to say about an image before the prompt
    /// is encoded. `None`, the default, is a runner with no tower.
    #[cfg(feature = "mlx-native")]
    image: Option<(u32, usize)>,
}

/// One prompt-side call a [`TokenScriptRunner`] saw, with the token count fed
/// or the position marked / returned to.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScriptFeed {
    Prefill(usize),
    Extend(usize),
    Mark(usize),
    Rollback(usize),
}

#[cfg(test)]
impl TokenScriptRunner {
    pub(crate) fn new(script: Vec<u32>, eos: u32) -> Self {
        Self {
            script,
            next: 0,
            eos,
            feed_token: None,
            grid: None,
            feeds: Vec::new(),
            positions: std::collections::HashMap::new(),
            marks: std::collections::HashMap::new(),
            vocab: 0,
            masked: Vec::new(),
            #[cfg(feature = "mlx-native")]
            image: None,
        }
    }

    /// Take images: each becomes `rows` placeholder rows of `token_id`, whatever its bytes.
    #[cfg(feature = "mlx-native")]
    pub(crate) fn with_image(&mut self, token_id: u32, rows: usize) -> &mut Self {
        self.image = Some((token_id, rows));
        self
    }

    #[cfg(feature = "mlx-native")]
    fn prepare_image(&self, _encoded: &[u8]) -> Result<crate::qwen36_vision::PreparedImage> {
        let (_, rows) = self
            .image
            .ok_or_else(|| anyhow!("token-script: no image tower"))?;
        Ok(crate::qwen36_vision::PreparedImage {
            patches: Vec::new(),
            grid: (1, rows),
            num_tokens: rows,
        })
    }

    /// Answer masked steps over a vocabulary of `vocab` ids.
    pub(crate) fn with_vocab(&mut self, vocab: usize) -> &mut Self {
        self.vocab = vocab;
        self
    }

    /// The masked steps taken so far, as `(scripted, chosen)`.
    pub(crate) fn masked_steps(&self) -> &[(u32, u32)] {
        &self.masked
    }

    /// Sequences prefilled and not removed: what the native runner would still be holding KV for.
    pub(crate) fn live_seqs(&self) -> usize {
        self.positions.len()
    }

    /// A step under a grammar: the script's next token is the model's
    /// favourite, every other id ties below it, and the step takes the best id
    /// the mask leaves (the lowest, among ties). A script that breaks the
    /// grammar therefore shows where the mask overruled it.
    fn decode_step_masked(
        &mut self,
        seq_id: u64,
        _last_token: u32,
        ahead: &mut dyn FnMut() -> Result<()>,
        mask: &mut dyn FnMut(&mut [f32]) -> Result<()>,
    ) -> Result<(u32, usize)> {
        if self.vocab == 0 {
            return Err(anyhow!("token-script: a masked step needs with_vocab"));
        }
        ahead()?;
        let scripted = self.pop();
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(l) = logits.get_mut(scripted as usize) {
            *l = 1.0;
        }
        mask(&mut logits)?;
        let chosen = logits
            .iter()
            .enumerate()
            .filter(|(_, l)| l.is_finite())
            .fold(None::<(usize, f32)>, |best, (i, &l)| match best {
                Some((_, b)) if b >= l => best,
                _ => Some((i, l)),
            })
            .map(|(i, _)| i as u32)
            .ok_or_else(|| anyhow!("token-script: the mask left no token"))?;
        self.masked.push((scripted, chosen));
        let pos = self.positions.entry(seq_id).or_insert(0);
        *pos += 1;
        Ok((chosen, *pos))
    }

    fn fed(&mut self) -> u32 {
        match self.feed_token {
            Some(t) => t,
            None => self.pop(),
        }
    }

    fn pop(&mut self) -> u32 {
        let tok = self.script.get(self.next).copied().unwrap_or(self.eos);
        self.next += 1;
        tok
    }

    /// How many tokens the loop actually consumed — i.e. how early it stopped.
    pub(crate) fn consumed(&self) -> usize {
        self.next
    }
}

#[cfg(test)]
impl Runner for TokenScriptRunner {
    fn name(&self) -> &'static str {
        "token-script"
    }
    fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.feeds.push(ScriptFeed::Prefill(tokens.len()));
        self.positions.insert(seq_id, tokens.len());
        Ok((self.fed(), tokens.len()))
    }
    #[cfg(feature = "mlx-native")]
    fn prefill_with_images(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        images: &[crate::qwen36_vision::PreparedImage],
    ) -> Result<(u32, usize)> {
        if !images.is_empty() && self.image.is_none() {
            return Err(anyhow!("token-script: no image tower"));
        }
        self.prefill(seq_id, tokens)
    }
    fn decode_step(
        &mut self,
        seq_id: u64,
        _last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        self.positions.insert(seq_id, position + 1);
        Ok((self.pop(), position + 1))
    }
    fn remove_seq(&mut self, seq_id: u64) -> Result<()> {
        self.positions.remove(&seq_id);
        self.marks.remove(&seq_id);
        Ok(())
    }
    fn extend(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.feeds.push(ScriptFeed::Extend(tokens.len()));
        let pos = self.positions.entry(seq_id).or_insert(0);
        *pos += tokens.len();
        let pos = *pos;
        Ok((self.fed(), pos))
    }
    fn prefill_grid(&self) -> Option<session_feed::PrefillGrid> {
        self.grid
    }
    fn mark_rollback(&mut self, seq_id: u64) -> Result<()> {
        let pos = self.positions.get(&seq_id).copied().unwrap_or(0);
        self.feeds.push(ScriptFeed::Mark(pos));
        self.marks.insert(seq_id, pos);
        Ok(())
    }
    fn rollback(&mut self, seq_id: u64) -> Result<usize> {
        let pos = *self
            .marks
            .get(&seq_id)
            .ok_or_else(|| anyhow!("token-script: seq {seq_id} has no rollback point"))?;
        self.feeds.push(ScriptFeed::Rollback(pos));
        self.positions.insert(seq_id, pos);
        Ok(pos)
    }
    fn forward_probe(&mut self, _seq_id: u64, tokens: &[u32]) -> Result<ProbeRows> {
        Ok(ProbeRows {
            row_argmaxes: vec![self.eos; tokens.len()],
            row_max_abs: vec![1.0; tokens.len()],
            row_top2_gap: vec![1.0; tokens.len()],
            position: tokens.len(),
        })
    }
    fn snapshot_state(&mut self, _seq_id: u64) -> Result<u64> {
        Ok(1)
    }
    fn restore_state(&mut self, _seq_id: u64, _snapshot_id: u64) -> Result<usize> {
        Ok(0)
    }
    fn release_snapshot(&mut self, _snapshot_id: u64) -> Result<()> {
        Ok(())
    }
    fn snapshot_state_deep(&mut self, _seq_id: u64) -> Result<(u64, usize)> {
        Ok((1, 0))
    }
    fn fork_from_snapshot(&mut self, _snapshot_id: u64, _dst_seq_id: u64) -> Result<usize> {
        Ok(0)
    }
}

impl RunnerImpl {
    fn as_runner(&self) -> &dyn Runner {
        match self {
            Self::Native(r) => r,
            #[cfg(feature = "mlx-native")]
            Self::Qwen4Exp(r) => r.as_ref(),
            #[cfg(test)]
            Self::Scripted(r) => r,
        }
    }

    fn as_runner_mut(&mut self) -> &mut dyn Runner {
        match self {
            Self::Native(r) => r,
            #[cfg(feature = "mlx-native")]
            Self::Qwen4Exp(r) => r.as_mut(),
            #[cfg(test)]
            Self::Scripted(r) => r,
        }
    }

    /// The native runner. `None` only for the test-only scripted runner, which
    /// has no tower, no MTP head, no disk tier and no grammar hook — so the
    /// native-only methods below answer from here instead of each matching on
    /// the variant.
    #[cfg(feature = "mlx-native")]
    fn native(&self) -> Option<&NativeMlxRunner> {
        match self {
            Self::Native(r) => Some(r),
            Self::Qwen4Exp(_) => None,
            #[cfg(test)]
            Self::Scripted(_) => None,
        }
    }

    /// The native runner, mutably; `None` for the scripted one, as for
    /// `native`.
    fn native_mut(&mut self) -> Option<&mut NativeMlxRunner> {
        match self {
            Self::Native(r) => Some(r),
            #[cfg(feature = "mlx-native")]
            Self::Qwen4Exp(_) => None,
            #[cfg(test)]
            Self::Scripted(_) => None,
        }
    }

    fn name(&self) -> &'static str {
        self.as_runner().name()
    }

    fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.as_runner_mut().prefill(seq_id, tokens)
    }

    #[cfg(feature = "mlx-native")]
    fn prefill_with_images(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        images: &[crate::qwen36_vision::PreparedImage],
    ) -> Result<(u32, usize)> {
        self.as_runner_mut()
            .prefill_with_images(seq_id, tokens, images)
    }

    /// Decode + resize one image onto the tower's patch grid. Native only —
    /// the other runners have no tower to size against.
    #[cfg(feature = "mlx-native")]
    fn prepare_image(&self, encoded: &[u8]) -> Result<crate::qwen36_vision::PreparedImage> {
        if let Self::Qwen4Exp(r) = self {
            return r.prepare_image(encoded);
        }
        #[cfg(test)]
        if let Self::Scripted(r) = self {
            return r.prepare_image(encoded);
        }
        self.native()
            .ok_or_else(|| anyhow!("image input requires the native MLX runner"))?
            .prepare_image(encoded)
    }

    /// Token id whose embedding rows the vision features replace.
    #[cfg(feature = "mlx-native")]
    fn image_token_id(&self) -> Option<u32> {
        if let Self::Qwen4Exp(r) = self {
            return r.image_token_id();
        }
        #[cfg(test)]
        if let Self::Scripted(r) = self {
            return r.image.map(|(token_id, _)| token_id);
        }
        self.native()?.image_token_id()
    }

    /// The loaded tower's config, for header-only prompt sizing.
    #[cfg(feature = "mlx-native")]
    fn vision_config(&self) -> Option<crate::qwen36_vision::NativeQwen36VisionConfig> {
        if let Self::Qwen4Exp(r) = self {
            return r.vision_config();
        }
        self.native()?.vision_config()
    }

    fn decode_step(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        self.as_runner_mut()
            .decode_step(seq_id, last_token, position)
    }

    fn decode_step_chained(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        self.as_runner_mut()
            .decode_step_chained(seq_id, last_token, position)
    }

    fn decode_step_batch(
        &mut self,
        seq_ids: &[u64],
        last_tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<(u32, usize)>> {
        // Forward to the active runner so the native runner's batched override
        // (Phase 1b) is used; the default loop only applies to runners that
        // don't override it.
        self.as_runner_mut()
            .decode_step_batch(seq_ids, last_tokens, positions)
    }

    fn remove_seq(&mut self, seq_id: u64) -> Result<()> {
        self.as_runner_mut().remove_seq(seq_id)
    }

    fn extend(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.as_runner_mut().extend(seq_id, tokens)
    }

    fn forward_probe(&mut self, seq_id: u64, tokens: &[u32]) -> Result<ProbeRows> {
        self.as_runner_mut().forward_probe(seq_id, tokens)
    }

    fn snapshot_state(&mut self, seq_id: u64) -> Result<u64> {
        self.as_runner_mut().snapshot_state(seq_id)
    }

    fn restore_state(&mut self, seq_id: u64, snapshot_id: u64) -> Result<usize> {
        self.as_runner_mut().restore_state(seq_id, snapshot_id)
    }

    fn release_snapshot(&mut self, snapshot_id: u64) -> Result<()> {
        self.as_runner_mut().release_snapshot(snapshot_id)
    }

    fn snapshot_state_deep(&mut self, seq_id: u64) -> Result<(u64, usize)> {
        self.as_runner_mut().snapshot_state_deep(seq_id)
    }

    fn fork_from_snapshot(&mut self, snapshot_id: u64, dst_seq_id: u64) -> Result<usize> {
        self.as_runner_mut()
            .fork_from_snapshot(snapshot_id, dst_seq_id)
    }

    /// L2 disk tier — persist a snapshot durably. Native-only; other backends
    /// are no-ops (their snapshot state is not serializable here).
    fn persist_snapshot_disk(
        &mut self,
        snapshot_id: u64,
        key: &str,
        prefix_tokens: &[u32],
        last_token: Option<u32>,
    ) -> Result<()> {
        self.native_mut().map_or(Ok(()), |r| {
            r.persist_snapshot_disk(snapshot_id, key, prefix_tokens, last_token)
        })
    }

    /// L2 disk tier — rehydrate a persisted snapshot. Native-only; other
    /// backends always miss.
    fn load_persisted_disk(
        &mut self,
        key: &str,
        prompt_ids: &[u32],
    ) -> Result<Option<(u64, Vec<u32>, Option<u32>)>> {
        self.native_mut()
            .map_or(Ok(None), |r| r.load_persisted_disk(key, prompt_ids))
    }

    fn take_native_decode_timing_log(&mut self) -> Option<Vec<(f64, f64)>> {
        self.native_mut()?.take_decode_timing_log()
    }

    fn take_native_decode_fine_timing_log(&mut self) -> Option<Vec<FineTimings>> {
        self.native_mut()?.take_decode_fine_timing_log()
    }

    /// Native-only DFlash-style prefill that captures per-target-layer
    /// post-MLP residual hiddens. Returns `(next_token, position,
    /// captured_hiddens)` where each captured `mlx_rs::Array` has shape
    /// `[1, prompt_len, hidden]` in the order of `capture_layer_ids`.
    #[cfg(feature = "mlx-native")]
    fn prefill_with_capture(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        capture_layer_ids: &[usize],
    ) -> Result<(u32, usize, Vec<mlx_rs::Array>)> {
        self.native_mut()
            .ok_or_else(|| {
                anyhow!("prefill_with_capture is only supported on the native (mlx-rs) backend")
            })?
            .prefill_with_capture(seq_id, tokens, capture_layer_ids)
    }

    /// Grammar-aware decode step (WS-C #2). Native-only. Runs the normal
    /// decode forward (KV + linear-attn conv/SSM state advance identically),
    /// then masks the host logits via `mask` before argmaxing — so the
    /// grammar only changes WHICH token is sampled, never the recurrent state.
    /// Errors on non-native backends (grammar is only wired on the native MLX
    /// path).
    #[cfg(feature = "mlx-native")]
    fn decode_step_masked(
        &mut self,
        seq_id: u64,
        last_token: u32,
        ahead: &mut dyn FnMut() -> Result<()>,
        mask: &mut dyn FnMut(&mut [f32]) -> Result<()>,
    ) -> Result<(u32, usize)> {
        if let Self::Qwen4Exp(r) = self {
            return r.decode_step_masked(seq_id, last_token, ahead, mask);
        }
        #[cfg(test)]
        if let Self::Scripted(r) = self {
            return r.decode_step_masked(seq_id, last_token, ahead, mask);
        }
        self.native_mut()
            .ok_or_else(|| {
                anyhow!(
                    "decode_step_masked (grammar) is only supported on the native (mlx-rs) backend"
                )
            })?
            .decode_step_masked(seq_id, last_token, ahead, mask)
    }

    /// A greedy masked step that keeps the GPU a step ahead (see
    /// `NativeMlxRunner::decode_step_chained_masked`); `Ok(None)` where the
    /// runner cannot build it, and the caller takes [`Self::decode_step_masked`].
    #[cfg(feature = "mlx-native")]
    fn decode_step_chained_masked(
        &mut self,
        seq_id: u64,
        last_token: u32,
        allowed: &mut dyn FnMut(usize) -> Result<Option<Vec<bool>>>,
    ) -> Result<Option<(u32, usize)>> {
        match self.native_mut() {
            Some(r) => r.decode_step_chained_masked(seq_id, last_token, allowed),
            None => Ok(None),
        }
    }

    /// [`Self::decode_step_masked`] with the pick handed to the caller — the
    /// one primitive both sampling and "sampling under a grammar" are built
    /// from. Native-only for the same reason the masked form is.
    #[cfg(feature = "mlx-native")]
    fn decode_step_pick(
        &mut self,
        seq_id: u64,
        last_token: u32,
        ahead: &mut dyn FnMut() -> Result<()>,
        pick: &mut dyn FnMut(&mut [f32]) -> Result<u32>,
    ) -> Result<(u32, usize)> {
        if let Self::Qwen4Exp(r) = self {
            return r.decode_step_pick(seq_id, last_token, ahead, pick);
        }
        self.native_mut()
            .ok_or_else(|| anyhow!("sampling is only supported on the native (mlx-rs) backend"))?
            .decode_step_pick(seq_id, last_token, ahead, pick)
    }

    /// [`Self::decode_step_pick`] for an unconstrained sampled step, the one kind a runner with
    /// a draft head may speculate on: `pick` is applied to the first position's logits, and to
    /// the second only if the draft matched. Without a head it is the plain step.
    #[cfg(feature = "mlx-native")]
    fn decode_step_sampled(
        &mut self,
        seq_id: u64,
        last_token: u32,
        pick: &mut dyn FnMut(&mut [f32]) -> Result<u32>,
    ) -> Result<(u32, usize)> {
        if let Self::Qwen4Exp(r) = self {
            return r.decode_step_spec(seq_id, last_token, pick);
        }
        self.decode_step_pick(seq_id, last_token, &mut || Ok(()), pick)
    }

    /// Install a Qwen3.5/3.6 MTP block onto the active runner. Native-only.
    /// Phase 2 S3 wiring — see `qwen3_5_moe::mtp_step` for cycle semantics.
    #[cfg(feature = "mlx-native")]
    fn enable_qwen35_mtp(&mut self, block: crate::qwen3_5_mtp::Qwen35MtpBlock) -> Result<()> {
        self.native_mut()
            .ok_or_else(|| {
                anyhow!("enable_qwen35_mtp is only supported on the native (mlx-rs) backend")
            })?
            .enable_mtp(block)
    }

    #[cfg(feature = "mlx-native")]
    fn qwen35_mtp_enabled(&self) -> bool {
        self.native().is_some_and(|r| r.mtp_enabled())
    }

    #[cfg(feature = "mlx-native")]
    fn qwen35_mtp_step(
        &mut self,
        seq_id: u64,
        committed_token: u32,
        n_draft: usize,
        sampling: &lumen_core::sampling::SamplingConfig,
    ) -> Result<crate::qwen3_5_moe::MtpStepOutput> {
        self.native_mut()
            .ok_or_else(|| {
                anyhow!("qwen35_mtp_step is only supported on the native (mlx-rs) backend")
            })?
            .mtp_step(seq_id, committed_token, n_draft, sampling)
    }
}

/// The Qwen runners, as the session machinery sees them — each method is the
/// active variant's `Runner` method.
impl session::SessionRunner for RunnerImpl {
    fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.as_runner_mut().prefill(seq_id, tokens)
    }
    fn extend(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.as_runner_mut().extend(seq_id, tokens)
    }
    fn remove_seq(&mut self, seq_id: u64) -> Result<()> {
        self.as_runner_mut().remove_seq(seq_id)
    }
    fn prefill_grid(&self) -> Option<session_feed::PrefillGrid> {
        self.as_runner().prefill_grid()
    }
    fn mark_rollback(&mut self, seq_id: u64) -> Result<()> {
        self.as_runner_mut().mark_rollback(seq_id)
    }
    fn rollback(&mut self, seq_id: u64) -> Result<usize> {
        self.as_runner_mut().rollback(seq_id)
    }
    fn feed_marked(
        &mut self,
        seq_id: u64,
        fresh: bool,
        tokens: &[u32],
        mark: usize,
    ) -> Result<Option<(u32, usize)>> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return r.feed_with_mark(seq_id, fresh, tokens, mark);
        }
        let _ = (seq_id, fresh, tokens, mark);
        Ok(None)
    }
    fn persist_point(&mut self, seq_id: u64, prefix: &[u32], grid_key: u64) -> Result<bool> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return r.persist_point(seq_id, prefix, grid_key);
        }
        self.native_mut()
            .map_or(Ok(false), |r| r.persist_point(seq_id, prefix, grid_key))
    }
    fn restore_point(
        &mut self,
        seq_id: u64,
        prompt: &[u32],
        turns: &[usize],
    ) -> Result<Option<usize>> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return r.restore_point(seq_id, prompt);
        }
        self.native_mut()
            .map_or(Ok(None), |r| r.restore_point(seq_id, prompt, turns))
    }
    fn memory_shortfall(&self, kv_tokens: usize, states: usize) -> u64 {
        memory_shortfall(self, kv_tokens, states)
    }
}

/// [`RunnerImpl::Qwen4Exp`]'s memory plan against a feed; no other runner keeps a budget.
fn memory_shortfall(runner: &RunnerImpl, kv_tokens: usize, states: usize) -> u64 {
    #[cfg(feature = "mlx-native")]
    if let RunnerImpl::Qwen4Exp(r) = runner {
        return r.memory_shortfall(kv_tokens, states);
    }
    let _ = (runner, kv_tokens, states);
    0
}

/// `RunnerImpl` exposes the narrow `SnapshotRunner` surface the prefix cache
/// needs, delegating to the active variant's `Runner` impl. Keeps `prefix_cache`
/// decoupled from the runner enum — the store works against these five methods.
impl prefix_cache::SnapshotRunner for RunnerImpl {
    fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.as_runner_mut().prefill(seq_id, tokens)
    }
    fn extend(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.as_runner_mut().extend(seq_id, tokens)
    }
    fn snapshot_state_deep(&mut self, seq_id: u64) -> Result<(u64, usize)> {
        self.as_runner_mut().snapshot_state_deep(seq_id)
    }
    fn fork_from_snapshot(&mut self, snapshot_id: u64, dst_seq_id: u64) -> Result<usize> {
        self.as_runner_mut()
            .fork_from_snapshot(snapshot_id, dst_seq_id)
    }
    fn release_snapshot(&mut self, snapshot_id: u64) -> Result<()> {
        self.as_runner_mut().release_snapshot(snapshot_id)
    }
    // L2 disk tier hooks (tools path). Flash-Next keeps system-prompt heads (its
    // own `SnapshotRunner` impl); the others forward to the inherent methods,
    // which are no-ops on non-native backends / when the tier is off.
    fn persist_snapshot(
        &mut self,
        snapshot_id: u64,
        key: &str,
        prefix_tokens: &[u32],
        last_token: Option<u32>,
    ) -> Result<()> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return prefix_cache::SnapshotRunner::persist_snapshot(
                r.as_mut(),
                snapshot_id,
                key,
                prefix_tokens,
                last_token,
            );
        }
        RunnerImpl::persist_snapshot_disk(self, snapshot_id, key, prefix_tokens, last_token)
    }
    fn load_persisted_snapshot(
        &mut self,
        key: &str,
        prompt_ids: &[u32],
    ) -> Result<Option<(u64, Vec<u32>, Option<u32>)>> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return prefix_cache::SnapshotRunner::load_persisted_snapshot(
                r.as_mut(),
                key,
                prompt_ids,
            );
        }
        RunnerImpl::load_persisted_disk(self, key, prompt_ids)
    }
    fn memory_shortfall(&self, kv_tokens: usize, states: usize) -> u64 {
        memory_shortfall(self, kv_tokens, states)
    }
    fn cut_sensitive(&self) -> bool {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return prefix_cache::SnapshotRunner::cut_sensitive(r.as_ref());
        }
        false
    }
    fn prefill_split(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        at: usize,
        keep: bool,
    ) -> Result<(u32, usize, Option<u64>)> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return prefix_cache::SnapshotRunner::prefill_split(
                r.as_mut(),
                seq_id,
                tokens,
                at,
                keep,
            );
        }
        prefix_cache::prefill_split_in_two_calls(self, seq_id, tokens, at, keep)
    }
    // `LUMEN_PREFIX_EXACT_REUSE` (Flash-Next only: the one cut-sensitive runner).
    fn resume_chunk(&self) -> Option<usize> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return prefix_cache::SnapshotRunner::resume_chunk(r.as_ref());
        }
        None
    }
    fn prefill_split_marked(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        at: usize,
        keep: bool,
        mark: Option<usize>,
    ) -> Result<(u32, usize, Option<u64>, Option<u64>)> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return prefix_cache::SnapshotRunner::prefill_split_marked(
                r.as_mut(),
                seq_id,
                tokens,
                at,
                keep,
                mark,
            );
        }
        if mark.is_some() {
            anyhow::bail!("only the Flash-Next runner keeps resume points");
        }
        let (last, pos, head) =
            prefix_cache::SnapshotRunner::prefill_split(self, seq_id, tokens, at, keep)?;
        Ok((last, pos, head, None))
    }
    fn extend_marked(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        mark: Option<usize>,
    ) -> Result<(u32, usize, Option<u64>)> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return prefix_cache::SnapshotRunner::extend_marked(r.as_mut(), seq_id, tokens, mark);
        }
        if mark.is_some() {
            anyhow::bail!("only the Flash-Next runner keeps resume points");
        }
        let (last, pos) = self.as_runner_mut().extend(seq_id, tokens)?;
        Ok((last, pos, None))
    }
    fn prefeed(&mut self, items: &[prefix_cache::PrefeedItem]) -> Result<usize> {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return r.prefeed(items);
        }
        let _ = items;
        Ok(0)
    }
    fn clear_prefeed(&mut self) {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            r.clear_prefeed();
        }
    }
    fn holds_prefed(&self, item: &prefix_cache::PrefeedItem) -> bool {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen4Exp(r) = self {
            return r.holds_prefed(item);
        }
        let _ = item;
        false
    }
}

/// Check `LUMEN_MLX_BACKEND` against the one runner there is.
///
/// Unset, empty and every spelling of the native runner pass. `pyo3` and
/// `subprocess` (and their aliases) named runners that have been removed, and
/// they are an error rather than a warning: whoever set one expected that
/// runner, and serving native in its place would let an A/B quietly measure
/// native against itself. A build without the old `mlx-pyo3` feature — every
/// release — already refused `pyo3` at load the same way.
fn check_backend_env(backend: Option<&str>) -> Result<()> {
    let Some(raw) = backend else {
        return Ok(());
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        // `mlx-native` is what the desktop app's "MLX native" setting
        // writes; it names the Cargo feature the runner is built under.
        "" | "native" | "mlx-native" | "mlx_native" | "mlx-rs" | "mlx_rs" => Ok(()),
        "pyo3" | "python" | "in-process" | "in_process" | "subprocess" | "process" | "json-rpc"
        | "json_rpc" => Err(anyhow!(
            "LUMEN_MLX_BACKEND={raw:?} selects a runner that was removed: the PyO3 and \
             subprocess runners are gone and the native runner is the only one. Unset \
             LUMEN_MLX_BACKEND or set it to `native`."
        )),
        _ => Err(anyhow!(
            "unsupported LUMEN_MLX_BACKEND={raw:?}; expected `native` or nothing"
        )),
    }
}

/// Compute a process-stable cache key for a chat request based on the system
/// message content. Returns `None` if there is no system message to share —
/// the prefix cache only ever shares the system-prompt block.
/// True when `dir` carries a self-contained MTP head — the `mtp/weights.safetensors`
/// sidecar that MTPLX repos (e.g. Qwen3.6-27B-MTPLX) ship, or a flat
/// `mtp.safetensors`. Used to AUTO-enable MTP at load without env vars.
#[cfg(feature = "mlx-native")]
fn model_has_mtp_head(dir: &std::path::Path) -> bool {
    dir.join("mtp").join("weights.safetensors").is_file() || dir.join("mtp.safetensors").is_file()
}

/// Resolve the MTP draft counts for the streaming decode, assuming the caller has
/// already confirmed the head is installed (`qwen35_mtp_enabled()`).
/// `LUMEN_SPEC` UNSET or `mtp` → MTP, `LUMEN_SPEC` set to anything else → `None`
/// (defer to that mode), so a self-contained MTP model serves at spec speed with no
/// env vars. The count is chosen per cycle from what the sequence measures
/// (`mtp_depth`), or fixed by `LUMEN_SPEC_K`; either way at most
/// `MAX_EXACT_DRAFTS`, the deepest draft the verify checks exactly.
#[cfg(feature = "mlx-native")]
fn effective_qwen35_mtp_depth() -> Option<crate::mtp_depth::MtpDepth> {
    use crate::mtp_depth::{MAX_EXACT_DRAFTS, MtpDepth};
    let depth = std::env::var("LUMEN_SPEC_K")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v >= 1)
        .map_or(
            MtpDepth::Auto {
                max: MAX_EXACT_DRAFTS,
            },
            |k| MtpDepth::Fixed(k.min(MAX_EXACT_DRAFTS)),
        );
    match std::env::var("LUMEN_SPEC") {
        Ok(s) if !s.eq_ignore_ascii_case("mtp") => None,
        _ => Some(depth),
    }
}

/// Can the MTP speculative path serve this request's sampling policy?
///
/// `temperature`, `top_p`, `top_k` and `min_p` are functions of one position's
/// logits, so the drafter and the verifier compute the same thing and Leviathan
/// acceptance stays exact. The penalties are not: they depend on the tokens
/// emitted *before* the position being sampled, and inside a speculative cycle
/// each draft position has a different history depending on how many earlier
/// drafts get accepted. Applying them with the wrong window would not merely
/// weaken the penalty — it would make `p` and `q` disagree about what
/// distribution they are, and the acceptance rule's guarantee that the committed
/// stream is distributed as `p` depends on both being the real ones.
///
/// So a penalised request leaves the speculative path and decodes through the
/// ordinary loop, where the window is exact. It costs the MTP speedup for that
/// request and buys a correct answer, which is the right way round. The
/// alternative shipped for a while and was worse than either: MTP rebuilt its
/// config with `..default()`, so the penalty was silently *dropped* and the
/// client got neither the speed-up cost nor the penalty.
#[cfg(feature = "mlx-native")]
fn mtp_sampling_is_supported(cfg: Option<&lumen_core::sampling::SamplingConfig>) -> bool {
    let Some(c) = cfg else {
        return true; // greedy — nothing to honour
    };
    (c.repeat_penalty - 1.0).abs() < 1e-6
        && c.presence_penalty == 0.0
        && c.frequency_penalty == 0.0
        && c.dry.is_disabled()
}

lumen_flags::flag! {
    /// When requests are waiting while one is served, compute the prefills of the ones that
    /// extend a prompt snapshot in memory (Flash-Next agent rounds: tools requests whose
    /// conversation the prefix cache holds) together with it, in one pass over the layers, so
    /// each layer's experts are read from the SSD once for all of them instead of once per
    /// request. Each request then takes its own result, computed with its own chunks from its
    /// own snapshot, so no output changes. Only feeds that fit one prefill group together
    /// (8,192 tokens) and the memory plan without releasing anything are joined; anything else
    /// prefills on its own as before. Three 6-round agent sessions at once on a 2.9 GB pool:
    /// 530 s against 609 s, every reply the same (`docs/flash-next.md`).
    pub(crate) joint_prefill {
        env: "LUMEN_JOINT_PREFILL",
        default: true,
        kind: Optimization,
    }
}

/// A feed a waiting request will make, planned ahead for [`MlxBackend::prefeed`]: the snapshot it
/// extends, by which tokens, keeping which state, and what it leaves in memory.
#[derive(Debug, Clone)]
pub struct PlannedPrefeed {
    item: prefix_cache::PrefeedItem,
    kv_tokens: usize,
    states: usize,
}

/// Should prefill stop one token short so the first *generated* token can be
/// masked?
///
/// Prefill argmaxes its final position with no grammar mask, so with an active
/// grammar the first generated token is the one token the matcher never
/// constrains. Holding the last prompt token back and feeding it through the
/// masked decode step fixes that — but only when a grammar is actually active,
/// so the unconstrained path stays byte-identical, and only when the held-back
/// token is not an image placeholder, which would tear a placeholder run out of
/// the span the images are spliced over.
#[cfg(feature = "mlx-native")]
fn hold_back_last_prompt_token(
    grammar_active: bool,
    prompt_ids: &[u32],
    image_token: Option<u32>,
) -> bool {
    grammar_active && prompt_ids.len() > 1 && image_token != prompt_ids.last().copied()
}

/// Would a Gemma 4 request get a grammar if it went through the streaming
/// decode?
///
/// The non-streaming path runs a batched `generate()` that applies no mask, so
/// this is what decides whether a request must be re-routed through streaming
/// to get the constraint it asked for. It mirrors the conditions
/// `Gemma4Backend::select_grammar_state` uses — response_format unconditionally,
/// tools only when the Lark grammar is enabled and `tool_choice` is not
/// `"none"` — because a mismatch either loses the grammar again or pays a cold
/// prefill for nothing.
#[cfg(feature = "mlx-native")]
fn gemma4_grammar_would_constrain(
    response_schema: Option<&serde_json::Value>,
    tools: &[crate::chat_io::ToolDef<'_>],
    tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
) -> bool {
    if response_schema.is_some() {
        return true;
    }
    !tools.is_empty()
        && !matches!(tool_choice, crate::chat_io::ResolvedToolChoice::None)
        && crate::gemma4_backend::imp::gemma4_grammar_lark_enabled()
}

/// Whether a non-streaming Gemma request has to run on the streaming decode:
/// `generate()` has no per-token hook, so it applies no grammar and cannot end at
/// a stop sequence.
#[cfg(feature = "mlx-native")]
fn gemma4_needs_streaming_decode(
    ov: &SamplingOverrides,
    response_schema: Option<&serde_json::Value>,
    tools: &[crate::chat_io::ToolDef<'_>],
    tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
) -> bool {
    !ov.stop.is_empty() || gemma4_grammar_would_constrain(response_schema, tools, tool_choice)
}

/// [`auto_prefix_key`] or [`auto_prefix_key_from_turns`], whichever shape
/// `source` has.
#[cfg(feature = "mlx-native")]
fn auto_prefix_key_for(
    source: PromptSource<'_, '_>,
    effort: Option<crate::chat_io::ReasoningEffort>,
) -> Option<String> {
    match source {
        PromptSource::Flat(messages) => auto_prefix_key(messages, effort),
        PromptSource::History(turns) => auto_prefix_key_from_turns(turns, effort),
    }
}

/// The Gemma 4 arm of [`MlxBackend::chat`] and [`MlxBackend::chat_from_history`].
///
/// Resolves the prefix-cache key the same way for both shapes — explicit
/// `session_id` > auto-hash of the leading system content — and falls through
/// to the uncached route when neither yields a key (e.g. a user-first chat with
/// no system turn).
///
/// The batched `generate()` path has no per-token hook, so it applies no grammar
/// and cannot end at a stop sequence. Any request that needs either runs through
/// the streaming decode with [`gemma4_sink`] and returns its ParsedResponse — the
/// cached streaming route when a key resolves.
/// It used to take the uncached one every time, and agent clients send tools on
/// every request, so each turn paid a cold prefill (~19-20 s at 16K tokens).
///
/// This covers `response_format` and tool calls alike. Leaving tools out is
/// what let a non-streaming `tool_choice=required` return `迎get_weather`: no
/// matcher was ever built, so the name was whatever the model felt like, and
/// only the response parser's fuzzy repair stood between that and the client.
#[cfg(feature = "mlx-native")]
#[allow(clippy::too_many_arguments)]
fn gemma4_chat(
    m: &mut crate::gemma4::Gemma4Backend,
    source: PromptSource<'_, '_>,
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
    ov: &SamplingOverrides,
    thinking: bool,
    session_id: Option<&str>,
    tools: &[crate::chat_io::ToolDef<'_>],
    tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
    response_schema: Option<&serde_json::Value>,
    effort: Option<crate::chat_io::ReasoningEffort>,
) -> Result<crate::chat_io::ParsedResponse> {
    if gemma4_needs_streaming_decode(ov, response_schema, tools, tool_choice) {
        // The grammar masks generated tokens only, so the prompt
        // can still come from the prefix cache.
        let key = session_id
            .map(String::from)
            .or_else(|| auto_prefix_key_for(source, effort));
        if let Some(k) = key {
            return m.chat_streaming_with_prefix_cache_from(
                source,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                &k,
                tools,
                tool_choice,
                response_schema,
                gemma4_sink(ov, response_schema, tools),
            );
        }
        return m.chat_streaming_from(
            source,
            &[],
            max_new_tokens,
            temperature,
            top_p,
            ov,
            thinking,
            tools,
            tool_choice,
            response_schema,
            gemma4_sink(ov, response_schema, tools),
        );
    }
    // Resolve prefix-cache key. Priority:
    //   1. Explicit `session_id` from the request (deterministic
    //      across clients that opt in).
    //   2. Auto-key from the system prompt hash (works for any
    //      OpenAI-style client that doesn't know about
    //      `session_id` but does include a stable system turn —
    //      the common case for chat UIs).
    let key = session_id
        .map(String::from)
        .or_else(|| auto_prefix_key_for(source, effort));
    match key {
        Some(k) => m.chat_with_prefix_cache_from(
            source,
            max_new_tokens,
            temperature,
            top_p,
            ov,
            thinking,
            &k,
            tools,
            tool_choice,
        ),
        None => m.chat_from(
            source,
            &[],
            max_new_tokens,
            temperature,
            top_p,
            ov,
            thinking,
            tools,
            tool_choice,
        ),
    }
}

/// The Gemma 4 arm of [`MlxBackend::chat_streaming`] and
/// [`MlxBackend::chat_streaming_from_history`].
///
/// Prefix-cache wiring (landed v0.4.7) — this is the path GUI / OpenAI
/// streaming clients hit. Previously `let _ = session_id;` discarded the chance
/// to fork from a shared system-prompt cache; turn-2+ requests would
/// cold-prefill the entire 5K-token chat history every time. With auto-key from
/// the system turn, the chat history grows by ~70 tokens per turn and we
/// prefill only the new suffix → ~5s → ~100ms per turn. A history source is
/// the turn-2+ tool-call loop, where the saved common prefix is even larger
/// (system + tool defs + multiple prior assistant/tool exchanges).
#[cfg(feature = "mlx-native")]
#[allow(clippy::too_many_arguments)]
fn gemma4_chat_streaming<F>(
    m: &mut crate::gemma4::Gemma4Backend,
    source: PromptSource<'_, '_>,
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
    ov: &SamplingOverrides,
    thinking: bool,
    session_id: Option<&str>,
    tools: &[crate::chat_io::ToolDef<'_>],
    tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
    response_schema: Option<&serde_json::Value>,
    effort: Option<crate::chat_io::ReasoningEffort>,
    on_event: F,
) -> Result<crate::chat_io::ParsedResponse>
where
    F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
{
    let key = session_id
        .map(String::from)
        .or_else(|| auto_prefix_key_for(source, effort));
    match key {
        Some(k) => m.chat_streaming_with_prefix_cache_from(
            source,
            max_new_tokens,
            temperature,
            top_p,
            ov,
            thinking,
            &k,
            tools,
            tool_choice,
            response_schema,
            on_event,
        ),
        None => m.chat_streaming_from(
            source,
            &[],
            max_new_tokens,
            temperature,
            top_p,
            ov,
            thinking,
            tools,
            tool_choice,
            response_schema,
            on_event,
        ),
    }
}

lumen_flags::flag! {
    /// Honour a checkpoint's own `reasoning_effort` declaration (Qwen 3.8).
    ///
    /// **`Behavior`, not `Optimization`: this changes the prompt.** ON means
    /// "inject the effort sentence when the checkpoint's `chat_template.jinja`
    /// declares the block" — so it is inert for every 3.5/3.6 checkpoint, which
    /// declares no such thing. `=0` suppresses it even on 3.8, which is the
    /// A/B hatch. The equivalence matrix must never flip this expecting
    /// identical output: on a 3.8 checkpoint the two settings render different
    /// system blocks by design.
    pub(crate) reasoning_effort_enabled {
        env: "LUMEN_QWEN35_REASONING_EFFORT",
        default: true,
        kind: Behavior,
    }
}

/// Does this checkpoint's own chat template declare `reasoning_effort`?
///
/// Asked of the shipped `chat_template.jinja`, never of the model id. Qwen kept
/// `model_type: "qwen3_5"` across 3.5, 3.6 and 3.8 while the template gained a
/// block in 3.8, so the id tells you nothing the file does not tell you better —
/// and id-substring matching is exactly what shipped the wrong MTP head shape
/// (see `mtp_shape_from_text_config`). A repo that renames itself, or a fork
/// that backports the block, both come out right here.
///
/// Absent or unreadable template ⇒ `false`, which renders exactly as before.
///
/// `LUMEN_QWEN35_REASONING_EFFORT=0` suppresses the block entirely, for A/B-ing
/// the prompt change against a checkpoint that does declare it. There is
/// deliberately no force-ON: injecting the sentence into a 3.6 checkpoint would
/// feed it a string it was never trained on, which is not a mode worth having.
fn checkpoint_declares_reasoning_effort(model_id: &str) -> bool {
    if !reasoning_effort_enabled::get() {
        return false;
    }
    let dir = std::path::Path::new(model_id);
    if !dir.is_dir() {
        // An un-resolved HF id: the weights may not be on disk yet, and
        // resolving here would mean a network call inside `load`. The template
        // ships with the snapshot, so a local dir answers; a bare id does not.
        return false;
    }
    std::fs::read_to_string(dir.join("chat_template.jinja"))
        .map(|t| t.contains("reasoning_effort"))
        .unwrap_or(false)
}

/// Does this checkpoint's template keep a `<think>` block on **replayed**
/// assistant turns?
///
/// The two spellings differ in their default, and the default is the whole
/// question because no client sends `preserve_thinking`:
///
/// ```text
/// 3.6:  (preserve_thinking is defined and preserve_thinking is true) or …   → false
/// 3.8:   preserve_thinking is undefined or preserve_thinking is true  or …   → true
/// ```
///
/// So 3.8 renders a past assistant turn as
/// `<|im_start|>assistant\n<think>\n…\n</think>\n\n{content}` and 3.6 renders it
/// without the block. Rendering 3.8 the 3.6 way is not cosmetic: the generation
/// prompt for a turn ends with that same block, so a replayed turn that omits it
/// is not a token-prefix of what the model was actually fed. That is what made
/// `session_id` re-prefill the entire conversation every turn — measured on
/// Qwen3.8-27B, a replayed assistant turn occupied 16 tokens of framing where
/// generation had produced 2, and the reuse check failed at the first one.
///
/// Sniffed from the shipped template rather than the model id, for the reason
/// [`checkpoint_declares_reasoning_effort`] gives: the id is the wrong thing to
/// ask and the next version rename would silently mis-answer it. Absent or
/// unreadable template ⇒ `false`, i.e. exactly the previous rendering.
fn checkpoint_preserves_thinking_on_replay(model_id: &str) -> bool {
    let dir = std::path::Path::new(model_id);
    if !dir.is_dir() {
        return false;
    }
    std::fs::read_to_string(dir.join("chat_template.jinja"))
        .map(|t| template_preserves_thinking(&t))
        .unwrap_or(false)
}

/// The template-text half of [`checkpoint_preserves_thinking_on_replay`], split
/// out so it can be tested against both spellings without a checkpoint on disk.
///
/// Keys on `preserve_thinking is undefined`, which is precisely the clause that
/// makes the block the *default* branch. Matching on the bare name would answer
/// `true` for 3.6, whose template mentions `preserve_thinking` only to require
/// that it be explicitly set.
fn template_preserves_thinking(template: &str) -> bool {
    template.contains("preserve_thinking is undefined")
}

fn auto_prefix_key(
    messages: &[(String, String)],
    effort: Option<crate::chat_io::ReasoningEffort>,
) -> Option<String> {
    let (role, content) = messages.first()?;
    if role != "system" || content.is_empty() {
        return None;
    }
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    content.hash(&mut h);
    // The effort sentence is rendered INTO the cached prefix, so it has to be
    // part of the key. Without it, two requests sharing a system message but
    // asking for different effort levels collide, and the second is served a
    // KV cache built from a prompt it never sent — wrong output, no error.
    effort
        .map(crate::chat_io::ReasoningEffort::cache_tag)
        .hash(&mut h);
    Some(format!("auto-{:016x}", h.finish()))
}

/// `auto_prefix_key` for the structured-history shape. Hashes the first
/// turn's content iff it's a `System` turn. Returns `None` when the chat
/// starts with `User` (no shared prefix worth caching) or when the system
/// content is empty.
fn auto_prefix_key_from_turns(
    turns: &[crate::chat_io::ChatTurn<'_>],
    effort: Option<crate::chat_io::ReasoningEffort>,
) -> Option<String> {
    use crate::chat_io::ChatTurn;
    let content = match turns.first()? {
        ChatTurn::System(s) if !s.is_empty() => *s,
        _ => return None,
    };
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    content.hash(&mut h);
    // See `auto_prefix_key` — same collision, same consequence.
    effort
        .map(crate::chat_io::ReasoningEffort::cache_tag)
        .hash(&mut h);
    Some(format!("auto-{:016x}", h.finish()))
}

/// Whether force-required-params injection is enabled (default off). When on,
/// the Qwen3.6 tool decode loop injects a `<parameter=KEY>\n` opener whenever
/// the model is about to close a `<function=NAME>` block with a REQUIRED param
/// still missing — turning the model's empty `<function=read></function>`
/// (→ "path is required") into a structurally valid call whose value the model
/// still writes itself. See [`MlxBackend::chat_with_tools_impl`].
fn force_required_params_enabled() -> bool {
    std::env::var("LUMEN_QWEN35_FORCE_REQUIRED_PARAMS")
        .map(|v| v == "1" || v == "on" || v == "true")
        .unwrap_or(false)
}

/// Build the force-required map (tool name → required param keys, schema order)
/// from the request's tool defs. Only the `required` array of each tool's JSON
/// Schema is used; tools with no required params are omitted.
fn force_required_params_map(
    tools: &[crate::chat_io::ToolDef<'_>],
) -> std::collections::HashMap<String, Vec<String>> {
    let mut map = std::collections::HashMap::new();
    for t in tools {
        let Some(params) = t.parameters else { continue };
        let Some(req) = params.get("required").and_then(|v| v.as_array()) else {
            continue;
        };
        let keys: Vec<String> = req
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        if !keys.is_empty() {
            map.insert(t.name.to_string(), keys);
        }
    }
    map
}

/// Whether the Qwen 3.6 tool-call grammar (WS-C #2) is enabled. **Default ON**
/// for `tool_choice=required`/named so the quantized-35B empty-parameter defect
/// is structurally blocked. Set `LUMEN_QWEN35_TOOL_GRAMMAR=0` to disable (A/B
/// or if a grammar build issue is suspected). Independent of
/// `LUMEN_QWEN35_FORCE_REQUIRED_PARAMS` (the older heuristic injector) — the
/// grammar supersedes it but both can run; the grammar's required-key
/// enforcement is the stronger guarantee.
fn qwen35_tool_grammar_enabled() -> bool {
    std::env::var("LUMEN_QWEN35_TOOL_GRAMMAR")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")))
        .unwrap_or(true)
}

/// Whether the Qwen 3.6 `response_format` (JSON-schema) grammar is enabled.
/// **Default ON** when a request carries a JSON schema — `response_format` is an
/// explicit per-request client signal, so the constraint is opt-in by the
/// caller. Set `LUMEN_QWEN35_RESPONSE_FORMAT=0` to disable as a safety
/// kill-switch (A/B or if a grammar build issue is suspected); the request then
/// decodes free text (the server still trims to the first JSON value). Mirrors
/// the `LUMEN_QWEN35_TOOL_GRAMMAR` style.
fn qwen35_response_format_enabled() -> bool {
    std::env::var("LUMEN_QWEN35_RESPONSE_FORMAT")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")))
        .unwrap_or(true)
}

/// Opt-in: also constrain the `tool_choice=auto` path with an **Eager**
/// grammar (active from token 0). Default OFF — auto requests should be free to
/// emit plain text and only fall into tool-call structure when the model
/// chooses to. Mirrors `LUMEN_GEMMA4_TOOL_GRAMMAR_EAGER`. Required/named are
/// always Eager regardless of this flag.
fn qwen35_tool_grammar_eager_auto() -> bool {
    std::env::var("LUMEN_QWEN35_TOOL_GRAMMAR_EAGER")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

lumen_flags::flag! {
    /// Constrain a Qwen tool call in `tool_choice=auto` once the model opens it.
    ///
    /// The model writes freely until it emits `<tool_call>` (one token id in
    /// every shipped Qwen tokenizer). From that token to `</tool_call>` the call
    /// is masked by the request's tool grammar: a declared function name, every
    /// required parameter, none twice, in any order (up to six parameters; past
    /// that, the schema's). Then the grammar waits for the next opener, so each
    /// call of a parallel turn is constrained.
    ///
    /// Off by default because nothing measured needs it. On Qwen3.6-35B-A3B
    /// (mxfp4) and Qwen3.5-9B, over a plain tool set and one built to trip a
    /// model up (unusual parameter names, required flags, ten tools), greedy and
    /// sampled, no call came out invalid without it and every reply was the same
    /// with it. A masked step costs ~0.4 ms over a free one (+1 % decode in a tool
    /// turn). What did go wrong is value types — booleans written `True` — which
    /// the grammar does not constrain.
    ///
    /// **`Behavior`**: it changes which tokens a call can contain. Off, an auto
    /// request decodes unconstrained, as before; `tool_choice=required` and a
    /// named tool are constrained either way.
    pub(crate) qwen_tool_grammar_auto {
        env: "LUMEN_QWEN_TOOL_GRAMMAR_AUTO",
        default: false,
        kind: Behavior,
    }
}

lumen_flags::flag! {
    /// Refuse a prompt, before prefill, whose predicted prefill peak is past the GPU's working
    /// set (`max_recommended_working_set_size`), with the same `PROMPT_REJECTED` 400 as the
    /// token-count guard. A count says nothing about the machine: Qwen3.6-27B on a 36 GB Mac
    /// peaks at ~26 GB for a 32K prompt, and pushing a much longer one through once rebooted
    /// the machine.
    ///
    /// The prediction (`prefill_budget::PrefillPeakModel`) is the memory in use (at least the
    /// checkpoint's weight files, which MLX maps lazily), a fixed part per layer for one chunk,
    /// what each prompt token keeps, and the largest chunk's bf16 scores. Measured on three
    /// Qwen checkpoints at 4K-32K it is never under the high-water mark and at most 4 % over
    /// the total. Qwen 3.5/3.6/3.8 (not Flash-Next, which plans its own memory, nor Gemma 4).
    ///
    /// **`Behavior`**: it refuses prompts the count allows. `=0` leaves only the count.
    pub(crate) prefill_memory_guard {
        env: "LUMEN_PREFILL_MEMORY_GUARD",
        default: true,
        kind: Behavior,
    }
}

lumen_flags::flag! {
    /// Stream a Qwen tool call's `arguments` while the model writes them.
    ///
    /// Each call goes out as it is parsed: its start with the first piece of
    /// its arguments, then the pieces (a parameter's key when it opens; a
    /// string value as it arrives once it cannot be any other JSON; any other
    /// value whole when it closes), then its end at `</tool_call>`. The pieces
    /// of one call add up to the `arguments` the non-streaming response
    /// carries. Off, every call goes out complete after the reply ends, as
    /// before; the non-streaming response is the same either way.
    ///
    /// **`Behavior`**: it changes when a streaming client sees a call.
    pub(crate) qwen_stream_tool_args {
        env: "LUMEN_QWEN_STREAM_TOOL_ARGS",
        default: true,
        kind: Behavior,
    }
}

lumen_flags::flag! {
    /// Read Qwen's `<think>`, `</think>` and `<tool_call>` in the reply only when
    /// the model emits them as their own token ids.
    ///
    /// The model can also spell those tags out of ordinary tokens, when it
    /// quotes a prompt or writes about the format. Matched as text, that
    /// spelling opened a tool call or a reasoning block the model never meant;
    /// matched by id, it stays text. Inside a call the framing (`<function=`,
    /// `<parameter=`, `</tool_call>`) is still read as text.
    ///
    /// **`Behavior`**: it changes how such a reply is split. Off, the tags are
    /// matched as text, as before.
    pub(crate) qwen_markers_by_id {
        env: "LUMEN_QWEN_MARKERS_BY_ID",
        default: true,
        kind: Behavior,
    }
}

/// Render the chat-template system-prompt block alone (no trailing assistant
/// header). Tokenizing this produces the prefix tokens we expect to find at
/// the start of the full chat-input tokenization.
fn format_system_prefix(
    message: &(String, String),
    effort: Option<crate::chat_io::ReasoningEffort>,
) -> PromptText {
    let (role, content) = message;
    let mut s = PromptText::new();
    s.push_str("<|im_start|>");
    s.push_content(role);
    s.push('\n');
    // The probe must render the system block EXACTLY as the real prompt does,
    // effort included — it exists to locate that block's token boundary inside
    // the full tokenization, and a prefix that differs by a sentence finds
    // nothing.
    if let Some(text) = effort.and_then(crate::chat_io::ReasoningEffort::instructions)
        && role.eq_ignore_ascii_case("system")
    {
        s.push_str(text);
        if !content.is_empty() {
            s.push_str("\n\n");
        }
    }
    s.push_content(content);
    s.push_str("<|im_end|>\n");
    s
}

/// Unified mlx-native backend. Wraps either the Qwen3.5/3.6 family or the
/// Gemma 4 family — both run on the same mlx-rs FFI + Metal kernels +
/// shared `native_*` infrastructure (cache, attention, RoPE, RMSNorm). The
/// only difference is the model-assembly module on top, which has its own
/// config schema + tokenizer + chat template per family.
///
/// Adding a new family:
/// 1. Drop a `<family>_moe.rs` (or equivalent) next to `qwen3_5_moe.rs`
///    using the shared `native_*` primitives
/// 2. Add a variant to this enum + `MlxBackendKind`
/// 3. Wire arch detection in `MlxBackend::load`
///    Phase 3: the minimal per-seq driver surface the batched MLX scheduler
///    (`lumen-server::engine::run_batched_mlx`) needs, so one scheduler works for
///    any MLX family (Qwen 3.6 + Gemma 4). Both backends implement it by forwarding
///    to their inherent methods — the trait only exists so the scheduler can hold
///    one `&mut dyn` regardless of family.
pub trait MlxBatchedSeqDriver {
    /// `effort` carries Qwen 3.8's reasoning-effort level. Families without the
    /// concept ignore it; passing `None` renders exactly as before.
    fn build_chat_input(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<Vec<u32>>;
    fn eos_tokens(&self) -> &[u32];
    fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)>;
    fn decode_step_batch(
        &mut self,
        seq_ids: &[u64],
        last_tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<(u32, usize)>>;
    fn decode(&self, tokens: &[u32]) -> Result<String>;
    fn remove_seq(&mut self, seq_id: u64) -> Result<()>;
    /// Decode generated tokens into `(visible, reasoning)` channel strings for
    /// channel-aware batched streaming. Default: everything is visible (plain
    /// models like Qwen 3.6 greedy carry no special reasoning-channel tokens).
    /// Gemma 4 overrides this to split on its `<|channel>…<channel|>` reasoning
    /// markers so the batched streamer doesn't leak `thought` content into the
    /// visible delta the way a flat `decode()` diff would.
    fn stream_channels(&self, generated: &[u32]) -> Result<(String, String)> {
        Ok((self.decode(generated)?, String::new()))
    }
    /// Whether the reply `generated` of `seq_id` only repeats itself and ends here for it. A
    /// family without a guard for that never says so.
    fn stuck_in_a_loop(&self, _seq_id: u64, _generated: &[u32]) -> bool {
        false
    }
}

/// What [`MlxQwen35Backend::decode_tokens`] decoded after a prompt's feed.
struct DecodedTokens {
    /// The reply: the feed's token and what followed it, up to EOS, the token limit or a stop.
    answer: Vec<u32>,
    /// Every token decoded after the prompt, in order, including any an MTP cycle fed past the
    /// end of the reply.
    fed: Vec<u32>,
    /// The sequence's position afterwards: the prompt and `fed` up to here are in its cache.
    pos: usize,
}

/// What this family keeps between requests: prefix snapshots, then sessions. The prefill guard
/// sees a prompt's size and not which snapshot or session it would continue, so it cannot spare
/// one; the prompt that would have continued what is let go of prefills more instead of being
/// refused ([`MlxQwen35Backend::shed_given`] says when).
///
/// Requests are served one at a time here, and the batched scheduler's sequences are not kept
/// in either store, so nothing a running request holds is let go of; a snapshot a fork uses is
/// never chosen ([`prefix_cache::PrefixCacheStore::shed_coldest`]).
impl Sheddable for MlxQwen35Backend {
    fn shed(&mut self, how: Shed, overage: u64) -> bool {
        self.shed_given(how, overage, Self::active_memory())
    }
}

impl MlxBatchedSeqDriver for MlxQwen35Backend {
    fn build_chat_input(
        &self,
        m: &[(String, String)],
        t: bool,
        e: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<Vec<u32>> {
        MlxQwen35Backend::build_chat_input(self, m, t, e)
    }
    fn eos_tokens(&self) -> &[u32] {
        MlxQwen35Backend::eos_tokens(self)
    }
    fn prefill(&mut self, s: u64, t: &[u32]) -> Result<(u32, usize)> {
        MlxQwen35Backend::prefill(self, s, t)
    }
    fn decode_step_batch(
        &mut self,
        s: &[u64],
        l: &[u32],
        p: &[usize],
    ) -> Result<Vec<(u32, usize)>> {
        MlxQwen35Backend::decode_step_batch(self, s, l, p)
    }
    fn decode(&self, t: &[u32]) -> Result<String> {
        MlxQwen35Backend::decode(self, t)
    }
    fn remove_seq(&mut self, s: u64) -> Result<()> {
        MlxQwen35Backend::remove_seq(self, s)
    }
    fn stuck_in_a_loop(&self, s: u64, g: &[u32]) -> bool {
        MlxQwen35Backend::stuck_in_a_loop(self, s, g)
    }
}

#[cfg(feature = "mlx-native")]
impl MlxBatchedSeqDriver for crate::gemma4::Gemma4Backend {
    fn build_chat_input(
        &self,
        m: &[(String, String)],
        t: bool,
        _e: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<Vec<u32>> {
        crate::gemma4::Gemma4Backend::build_chat_input(self, m, t)
    }
    fn eos_tokens(&self) -> &[u32] {
        crate::gemma4::Gemma4Backend::eos_tokens(self)
    }
    fn prefill(&mut self, s: u64, t: &[u32]) -> Result<(u32, usize)> {
        crate::gemma4::Gemma4Backend::prefill(self, s, t)
    }
    fn decode_step_batch(
        &mut self,
        s: &[u64],
        l: &[u32],
        p: &[usize],
    ) -> Result<Vec<(u32, usize)>> {
        crate::gemma4::Gemma4Backend::decode_step_batch(self, s, l, p)
    }
    fn decode(&self, t: &[u32]) -> Result<String> {
        crate::gemma4::Gemma4Backend::decode(self, t)
    }
    fn remove_seq(&mut self, s: u64) -> Result<()> {
        crate::gemma4::Gemma4Backend::remove_seq(self, s)
    }
    fn stream_channels(&self, g: &[u32]) -> Result<(String, String)> {
        crate::gemma4::Gemma4Backend::stream_channels(self, g)
    }
}

pub enum MlxBackend {
    /// Qwen 2.5 / 3.5 / 3.6 (dense + MoE). Loaded via `NativeMlxRunner`.
    Qwen35Family(MlxQwen35Backend),
    /// Gemma 4 26B-A4B MoE (3-bit / 4-bit MLX shards).
    #[cfg(feature = "mlx-native")]
    Gemma4(crate::gemma4::Gemma4Backend),
    /// Inkling 2 (`inkling2_loop`), text only: its own chat template and reply format, KV caches
    /// per layer visit, and the last conversation's caches retained between requests.
    #[cfg(feature = "mlx-native")]
    Inkling2(Box<crate::inkling2::Inkling2Backend>),
}

impl MlxBackend {
    /// Whether the loaded backend is a Gemma 4 family model. Used by the
    /// HTTP layer to enable thinking-mode by default — Gemma 4's chat
    /// template needs `<|think|>` injection to activate the reasoning
    /// block, and OpenAI-compat clients (Ayla, Moltis) routinely
    /// hard-code `model: "gpt-3.5-turbo"` so we can't infer the family
    /// from the request payload.
    pub fn is_gemma4(&self) -> bool {
        #[cfg(feature = "mlx-native")]
        {
            matches!(self, Self::Gemma4(_))
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            false
        }
    }

    /// Cumulative work done by the chat model's tokenizer — every encode and
    /// decode the chat path makes, whichever renderer made it. The engine
    /// prints the per-request delta (`[tokenize]`).
    pub fn tokenize_stats(&self) -> Option<std::sync::Arc<TokenizeStats>> {
        match self {
            Self::Qwen35Family(m) => m.tokenize_stats(),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => Some(b.tokenize_stats()),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(g) => Some(g.tokenize_stats()),
        }
    }

    /// Load a model, picking the correct family path from `model_id` (a
    /// local directory or an HF Hub repo id). Family detection is
    /// substring-based; explicit override via `LUMEN_MLX_FAMILY=gemma4|qwen`
    /// is accepted as an escape hatch.
    pub fn load(model_id: &str) -> Result<Self> {
        let family = detect_mlx_family(model_id);
        match family {
            #[cfg(feature = "mlx-native")]
            MlxFamily::Gemma4 => {
                use std::path::PathBuf;
                let dir = if std::path::Path::new(model_id).is_dir() {
                    PathBuf::from(model_id)
                } else if let Ok(d) = std::env::var("LUMEN_GEMMA4_DIR") {
                    PathBuf::from(d)
                } else {
                    return Err(anyhow!(
                        "Gemma 4 native MLX requires either MODEL_ID pointing at an \
                         existing local directory or LUMEN_GEMMA4_DIR=<dir>"
                    ));
                };
                let inner = crate::gemma4::Gemma4Backend::from_dir(model_id, &dir)?;
                Ok(Self::Gemma4(inner))
            }
            #[cfg(feature = "mlx-native")]
            MlxFamily::Inkling2 => {
                let dir = std::path::Path::new(model_id);
                if !dir.is_dir() {
                    return Err(anyhow!(
                        "Inkling 2 needs MODEL_ID to be the local directory of the checkpoint \
                         (got {model_id:?}); download it first"
                    ));
                }
                let inner = crate::inkling2::Inkling2Backend::from_dir(model_id, dir)?;
                Ok(Self::Inkling2(Box::new(inner)))
            }
            MlxFamily::Qwen35 => {
                let inner = MlxQwen35Backend::load(model_id)?;
                Ok(Self::Qwen35Family(inner))
            }
        }
    }

    /// Per-request reasoning effort, gated on the loaded checkpoint declaring
    /// the concept.
    ///
    /// Both halves matter: the level is the client's (`ov.reasoning_effort`),
    /// but a 3.6 checkpoint must keep rendering byte-identically no matter what
    /// a client sends, and a 3.8 one should honour it without the operator
    /// setting anything. Gemma 4 has no such block, so it is always `None`.
    ///
    /// **Public because anything that renders or MEASURES a prompt has to ask
    /// the same question.** The token counter used the raw `ov.reasoning_effort`
    /// instead, and on a 3.5 checkpoint reported 54 `prompt_tokens` for a prompt
    /// that really was 12 — the gate was right, the accounting was not.
    pub fn resolved_effort(
        &self,
        ov: &crate::SamplingOverrides,
    ) -> Option<crate::chat_io::ReasoningEffort> {
        match self {
            // Qwen4 distinguishes high (the default) from xhigh. Qwen3.8
            // folds both into Xhigh before the request reaches this point.
            Self::Qwen35Family(m) if m.qwen4_chat => match ov.reasoning_effort_raw.as_deref() {
                Some(raw) if raw.trim().eq_ignore_ascii_case("xhigh") => {
                    Some(crate::chat_io::ReasoningEffort::Xhigh)
                }
                Some(raw) if raw.trim().eq_ignore_ascii_case("low") => {
                    Some(crate::chat_io::ReasoningEffort::Low)
                }
                _ => ov
                    .reasoning_effort
                    .filter(|e| *e == crate::chat_io::ReasoningEffort::Low),
            },
            Self::Qwen35Family(m) if m.wants_reasoning_effort => ov.reasoning_effort,
            // Inkling 2's template takes a level on its own scale, which the client's spelling
            // names (Qwen's three levels cannot say `high`, `max` or a number).
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => crate::inkling2::named_effort(ov)
                .map(|e| crate::chat_io::ReasoningEffort::Level(e.basis_points())),
            _ => None,
        }
    }

    /// Escape hatch: return a mutable reference to the inner Qwen3.5
    /// backend if this is one. Examples + benchmarks that drive the
    /// low-level `prefill` / `decode_step` / `snapshot_state` API directly
    /// use this; production code paths in the engine should go through the
    /// unified `chat` / `chat_streaming` / `generate` methods instead.
    pub fn as_qwen35_mut(&mut self) -> Option<&mut MlxQwen35Backend> {
        match self {
            Self::Qwen35Family(m) => Some(m),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => None,
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(_) => None,
        }
    }

    /// Same as [`as_qwen35_mut`] but borrows immutably.
    pub fn as_qwen35(&self) -> Option<&MlxQwen35Backend> {
        match self {
            Self::Qwen35Family(m) => Some(m),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => None,
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(_) => None,
        }
    }

    /// Mutable accessor to the inner Gemma 4 backend (Phase 3 batched scheduler).
    #[cfg(feature = "mlx-native")]
    pub fn as_gemma4_mut(&mut self) -> Option<&mut crate::gemma4::Gemma4Backend> {
        match self {
            Self::Gemma4(m) => Some(m),
            Self::Qwen35Family(_) => None,
            Self::Inkling2(_) => None,
        }
    }

    /// Immutable counterpart of [`as_gemma4_mut`].
    #[cfg(feature = "mlx-native")]
    pub fn as_gemma4(&self) -> Option<&crate::gemma4::Gemma4Backend> {
        match self {
            Self::Gemma4(m) => Some(m),
            Self::Qwen35Family(_) => None,
            Self::Inkling2(_) => None,
        }
    }

    /// Whether this family can be served by the continuous-batching scheduler.
    #[cfg(feature = "mlx-native")]
    pub fn supports_batched_decode(&self) -> bool {
        !matches!(self, Self::Inkling2(_))
    }

    /// Phase 3: family-agnostic `&mut dyn` driver for the batched scheduler; `None` for a family
    /// that does not batch (see [`Self::supports_batched_decode`]).
    #[cfg(feature = "mlx-native")]
    pub fn batched_seq_driver_mut(&mut self) -> Option<&mut dyn MlxBatchedSeqDriver> {
        match self {
            Self::Qwen35Family(m) => Some(m),
            Self::Gemma4(m) => Some(m),
            // One sequence at a time: its caches are retained between requests.
            Self::Inkling2(_) => None,
        }
    }

    /// Public discriminant for callers that need to branch on family
    /// (typically only the engine layer, e.g. for picking session vs
    /// prefix-cache semantics).
    pub fn kind(&self) -> MlxBackendKind {
        match self {
            Self::Qwen35Family(_) => MlxBackendKind::Qwen35Family,
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => MlxBackendKind::Inkling2,
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(_) => MlxBackendKind::Gemma4,
        }
    }

    /// Reads into memory the weights the load left on disk, on this thread, the one that loaded
    /// the model: a thread that did not cannot read them. To be called once MLX's memory limits are
    /// set and before the model goes to the thread that serves it. Inkling 2 and Qwen4 read theirs
    /// as they load.
    pub fn read_weights(&self) -> Result<()> {
        match self {
            Self::Qwen35Family(m) => m.read_weights(),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => Ok(()),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.read_weights(),
        }
    }

    /// One-line summary of the effective runtime config (post env override)
    /// for startup logging. Returns empty string for backends that don't
    /// implement this yet — caller should skip the log line in that case.
    pub fn runtime_config_summary(&self) -> String {
        match self {
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.runtime_config_summary(),
            _ => String::new(),
        }
    }

    pub fn model_id(&self) -> &str {
        match self {
            Self::Qwen35Family(m) => m.model_id(),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => b.model_id(),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.model_id(),
        }
    }

    /// A prefill of `prompt_tokens` against what the GPU keeps resident, as the model's shape
    /// predicts it (see [`MlxQwen35Backend::prefill_peak`], `Inkling2Backend::prefill_peak` and
    /// `Gemma4Backend::prefill_peak`); `None` where there is no prediction (the guard is off,
    /// Flash-Next plans its own memory, the device's memory cannot be read).
    pub fn prefill_peak(&self, prompt_tokens: usize) -> Option<PrefillPeak> {
        match self {
            Self::Qwen35Family(m) => m.prefill_peak(prompt_tokens),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => b.prefill_peak(prompt_tokens),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(g) => g.prefill_peak(prompt_tokens),
        }
    }

    /// Lets go of one unit of state a prefill of the next request would not have, for the caller
    /// to measure [`Self::prefill_peak`] again; whether anything was let go (see [`Sheddable`]).
    /// A backend that answers `prefill_peak` needs an arm here.
    pub fn shed_retained(&mut self, how: Shed, overage: u64) -> bool {
        match self {
            Self::Qwen35Family(m) => m.shed(how, overage),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => b.shed(how, overage),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(g) => g.shed(how, overage),
        }
    }

    /// Effective model max context, when the backend exposes a ceiling.
    /// `Some(n)` means a prompt longer than `n` tokens can never be served
    /// (the KV can't hold it; on MLX an over-ctx prefill OOM-aborts the
    /// process), so the engine rejects such prompts up front. All backends
    /// (Gemma 4, Inkling 2, and Qwen3.5/3.6/3.8) report their `LUMEN_MAX_CTX`-lowered
    /// context limit.
    pub fn max_context(&self) -> Option<usize> {
        match self {
            Self::Qwen35Family(m) => m.max_context(),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => Some(b.max_context()),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => Some(m.max_context()),
        }
    }

    /// The tokens every decode loop stops on. [`Self::generate`] returns bare
    /// token ids, so the engine needs this to tell a `/v1/completions` turn
    /// the model ended from one `max_tokens` cut
    /// ([`crate::chat_io::StopCause::after_decode`]).
    pub fn eos_tokens(&self) -> &[u32] {
        match self {
            Self::Qwen35Family(m) => m.eos_tokens(),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => b.eos_tokens(),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.eos_tokens(),
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match self {
            Self::Qwen35Family(m) => m.encode(text),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => b.encode(text),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.encode(text),
        }
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        match self {
            Self::Qwen35Family(m) => m.decode(tokens),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => b.decode(tokens),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.decode(tokens),
        }
    }

    pub fn build_chat_input(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Qwen35Family(m) => m.build_chat_input(messages, thinking, effort),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let turns = crate::inkling2::turns_from_pairs(messages)?;
                b.build_prompt(
                    &turns,
                    &[],
                    &crate::chat_io::ResolvedToolChoice::Auto,
                    thinking,
                    inkling2_named(effort),
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                // Gemma 4's template has no reasoning-effort block.
                let _ = effort;
                m.build_chat_input(messages, thinking)
            }
        }
    }

    /// [`Self::build_chat_input`] rendered the way the request will actually be
    /// prefilled — tool block, `tool_choice` prefill and `response_format`
    /// reshaping included.
    ///
    /// The plain form is for callers that genuinely have no tools. Using it to
    /// *count* a tool request silently drops the whole schema block, which is
    /// most of the prompt: measured on Qwen3.8-27B, a one-tool request reported
    /// 39 prompt tokens against a 279-token prefill, and the Anthropic path 20
    /// against 259. That figure is both what the client is billed by and what
    /// the context guard admits on, so it under-reports and over-admits in the
    /// same breath.
    ///
    /// `structured` is the `response_format` schema's presence, and it is not a
    /// rounding detail — the two families reshape in opposite directions. Qwen
    /// routes to `chat_response_format`, which renders with **no tool block at
    /// all**; Gemma keeps the tools and closes the thought channel instead.
    /// Approximating it away would trade one family's error for the other's.
    pub fn build_chat_input_prefilled(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        structured: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Qwen35Family(m) => {
                // Both decode through `build_chat_input`: `chat_response_format`
                // for a text prompt, where tools never reach the template, and
                // a request with no tools. The tool renderer is not that with an
                // empty tool list: it keeps an empty think block on every
                // replayed assistant turn, which 3.5 and 3.6 drop.
                if structured || tools.is_empty() {
                    return m.build_chat_input(messages, thinking, effort);
                }
                m.build_chat_input_with_tools(messages, thinking, tools, tool_choice, effort)
                    .map(|(ids, _prefill)| ids)
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                // `response_format` is refused when the turn is generated, so the count has
                // nothing to mirror for it.
                let _ = structured;
                let turns = crate::inkling2::turns_from_pairs(messages)?;
                b.build_prompt(&turns, tools, tool_choice, thinking, inkling2_named(effort))
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                let _ = effort;
                m.build_chat_input_prefilled(messages, thinking, tools, tool_choice, structured)
            }
        }
    }

    /// [`Self::build_chat_input_prefilled`] for a request that carries tool
    /// history — prior assistant `tool_calls`, `role:"tool"` results — which
    /// the decode path renders from these turns, not from `(role, content)`
    /// pairs.
    ///
    /// Counting the flattened pairs instead loses exactly what makes such a
    /// request big: Qwen's flat renderer drops tool turns and every
    /// `tool_calls` block, Anthropic's flattening drops `tool_use` and
    /// `tool_result`, and Gemma's refuses role `tool` outright, leaving the
    /// caller's chars/4 guess. Measured on Qwen3.5-9B, a 34.8K-token prefill
    /// was reported as 32.7K — the whole tool result missing — and the same
    /// figure is what the context guard admits on.
    ///
    /// Mirrors the history decode renderers branch for branch: Qwen renders
    /// `response_format` through the tool-aware renderer with no tools (it is
    /// the only one that can represent tool turns), Gemma keeps the tools and
    /// closes the thought channel, as on the flat path.
    pub fn build_chat_input_prefilled_from_history(
        &self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        structured: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<Vec<u32>> {
        use crate::chat_io::ResolvedToolChoice;
        match self {
            Self::Qwen35Family(m) => {
                let (tools, tool_choice) = if structured {
                    // `chat_response_format_from_history` →
                    // `build_response_format_input_from_history`.
                    (&[][..], &ResolvedToolChoice::None)
                } else {
                    (tools, tool_choice)
                };
                m.build_chat_input_with_tools_from_history(
                    turns,
                    thinking,
                    tools,
                    tool_choice,
                    effort,
                )
                .map(|(ids, _prefill)| ids)
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = structured;
                b.build_prompt(turns, tools, tool_choice, thinking, inkling2_named(effort))
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                let _ = effort;
                m.build_chat_input_prefilled_from_history(
                    turns,
                    thinking,
                    tools,
                    tool_choice,
                    structured,
                )
            }
        }
    }

    /// Prompt tokens the attached images will add on top of the rendered text.
    ///
    /// `build_chat_input` only sees `(role, content)` strings, so an image
    /// request's real prompt is hundreds of tokens longer than what it reports
    /// — enough to matter for the context guard and for `usage.prompt_tokens`.
    /// Reads image headers only; never decodes pixels. Backends without image
    /// support contribute nothing.
    pub fn image_prompt_tokens(&self, images: &[Vec<Vec<u8>>]) -> usize {
        match self {
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => images
                .iter()
                .flatten()
                .map(|bytes| m.image_prompt_tokens(bytes).unwrap_or(0))
                .sum(),
            #[cfg(feature = "mlx-native")]
            Self::Qwen35Family(m) => images
                .iter()
                .flatten()
                .map(|bytes| m.image_prompt_tokens(bytes).unwrap_or(0))
                .sum(),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => images
                .iter()
                .flatten()
                .map(|bytes| crate::inkling2::image_message_tokens(bytes).unwrap_or(0))
                .sum(),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    /// Logical attention KV bytes retained by sequences and reusable snapshots.
    /// Shared buffers may appear in multiple logical caches. Excludes disk,
    /// model weights, rollback points and speculative work.
    #[must_use]
    pub fn kv_cache_bytes(&self) -> Option<u64> {
        #[cfg(feature = "mlx-native")]
        match self {
            Self::Qwen35Family(m) => match &m.runner {
                RunnerImpl::Native(r) => Some(r.kv_cache_bytes()),
                RunnerImpl::Qwen4Exp(r) => Some(r.kv_cache_bytes()),
                #[cfg(test)]
                RunnerImpl::Scripted(_) => None,
            },
            Self::Inkling2(m) => m.kv_cache_bytes(),
            Self::Gemma4(m) => Some(m.kv_cache_bytes()),
        }
        #[cfg(not(feature = "mlx-native"))]
        None
    }

    pub fn drop_prefix_cache(&mut self, key: &str) -> bool {
        match self {
            Self::Qwen35Family(m) => m.drop_prefix_cache(key),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => false,
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.drop_prefix_cache(key),
        }
    }

    pub fn clear_prefix_cache(&mut self) -> usize {
        match self {
            Self::Qwen35Family(m) => m.clear_prefix_cache(),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => usize::from(b.clear_retained()),
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => m.clear_prefix_cache(),
        }
    }

    /// Drop a Qwen3.5 session entry. No-op on Gemma 4 (different session
    /// model — Gemma 4 uses prefix caches keyed by session id rather than
    /// per-seq KV state).
    pub fn drop_session(&mut self, session_id: &str) -> bool {
        match self {
            Self::Qwen35Family(m) => m.drop_session(session_id),
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(_) => false,
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(_) => false,
        }
    }

    /// Whether [`Self::prefeed`] can compute anything (Flash-Next with `LUMEN_JOINT_PREFILL` on),
    /// so the engine plans waiting requests only when it can.
    pub fn joint_prefill_enabled(&self) -> bool {
        #[cfg(feature = "mlx-native")]
        if let Self::Qwen35Family(m) = self {
            return joint_prefill::get() && matches!(m.runner, RunnerImpl::Qwen4Exp(_));
        }
        false
    }

    /// The extend a waiting text-only request's prefill would make from a prompt snapshot in
    /// memory, for [`Self::prefeed`]; the arguments are those [`Self::chat`] takes. `None` unless
    /// the request takes the tools path (tools and no `response_format`) and extends a snapshot.
    /// The caller leaves requests with images out (they never use the prefix cache).
    pub fn plan_tools_prefeed(
        &mut self,
        messages: &[(String, String)],
        thinking: bool,
        ov: &crate::SamplingOverrides,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Option<PlannedPrefeed> {
        if tools.is_empty() {
            return None;
        }
        self.plan_prefeed_as(
            PromptSource::Flat(messages),
            thinking,
            ov,
            tools,
            tool_choice,
            response_schema,
        )
    }

    /// [`Self::plan_tools_prefeed`] for a request [`Self::chat_from_history`] takes (every such
    /// request takes the tools path).
    pub fn plan_tools_prefeed_from_history(
        &mut self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        thinking: bool,
        ov: &crate::SamplingOverrides,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Option<PlannedPrefeed> {
        self.plan_prefeed_as(
            PromptSource::History(turns),
            thinking,
            ov,
            tools,
            tool_choice,
            response_schema,
        )
    }

    fn plan_prefeed_as(
        &mut self,
        source: PromptSource<'_, '_>,
        thinking: bool,
        ov: &crate::SamplingOverrides,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Option<PlannedPrefeed> {
        // response_format wins over tools in every chat entry point.
        if response_schema.is_some() {
            return None;
        }
        let effort = self.resolved_effort(ov);
        match self {
            #[cfg(feature = "mlx-native")]
            Self::Qwen35Family(m) => m.plan_tools_prefeed(
                source,
                thinking,
                tools,
                tool_choice,
                crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                effort,
            ),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = (source, thinking, tools, tool_choice, effort);
                None
            }
        }
    }

    /// Compute planned feeds ahead, together (see [`MlxQwen35Backend::prefeed`]); the requests
    /// that make them take the results when they are served. Returns how many were fed.
    pub fn prefeed(&mut self, plans: Vec<PlannedPrefeed>) -> usize {
        match self {
            Self::Qwen35Family(m) => m.prefeed(plans),
            #[allow(unreachable_patterns)]
            _ => 0,
        }
    }

    /// Drop the feeds [`Self::prefeed`] computed that no request took (call once the requests
    /// they were planned for have been served).
    pub fn clear_prefeed(&mut self) {
        if let Self::Qwen35Family(m) = self {
            prefix_cache::SnapshotRunner::clear_prefeed(&mut m.runner);
        }
    }

    /// Unified chat — handles family-specific call shapes internally.
    /// `top_p` is used by the Gemma 4 path's sampler; Qwen35Family ignores
    /// it (its sampling is configured server-side via REPEAT_PENALTY env
    /// and request-level temperature).
    pub fn chat(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Result<crate::chat_io::ParsedResponse> {
        let effort = self.resolved_effort(ov);
        match self {
            Self::Qwen35Family(m) => {
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                // response_format (WS-F #1) takes precedence over tools — when a
                // JSON schema is present, the whole assistant message is
                // constrained to that schema (matching Gemma4's
                // `select_grammar_state` policy: response_format > tool grammar).
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice, session_id);
                    let seq_id = m.alloc_seq_id();
                    return m.chat_response_format(
                        PromptSource::Flat(messages),
                        &[],
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        json_sink(&ov.stop, schema),
                        effort,
                    );
                }
                // Phase 2: when tools are provided, route through the
                // Qwen 3.6 nested-XML tool template + parser. No-tools
                // path keeps the existing fast lane (MTP / spec /
                // prefix-cache friendly).
                if !tools.is_empty() {
                    let _ = session_id; // tool-aware path doesn't yet use prefix-cache
                    let seq_id = m.alloc_seq_id();
                    return m.chat_with_tools(
                        PromptSource::Flat(messages),
                        &[],
                        max_new_tokens,
                        thinking,
                        seq_id,
                        tools,
                        tool_choice,
                        crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                        stop_sink(&ov.stop, None),
                        effort,
                    );
                }
                let _ = tool_choice;
                // Always the session path. Without an explicit id the prompt
                // identifies its own conversation (see `session::Sessions::resolve_key`),
                // which is the only way reuse is reachable from a stock OpenAI
                // or Anthropic request — neither carries a conversation id, and
                // `session_id` is a Lumen extension no such client sends. Before
                // this, a client that did not know about it re-prefilled the
                // whole conversation on every turn.
                // No client to stream to, but a stop sequence still ends the reply: the server
                // trims the answer at it, so the tokens after it would only be dropped.
                let mut stops = StopWatch::new(thinking, &ov.stop);
                let visible = m.chat_streaming_session(
                    messages,
                    max_new_tokens,
                    thinking,
                    session_id,
                    |t| stops.feed(t),
                    effort,
                )?;
                Ok(plain_reply(&visible, thinking, m.take_stop()))
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                inkling2_chat(
                    b,
                    PromptSource::Flat(messages),
                    &[],
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut stop_sink(&ov.stop, None),
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => gemma4_chat(
                m,
                PromptSource::Flat(messages),
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                effort,
            ),
        }
    }

    /// [`Self::chat`] with inline images (`images[i]` belongs to `messages[i]`).
    ///
    /// Falls through to [`Self::chat`] when nothing is attached, so callers can
    /// route every request here. Image requests skip the prefix cache: the
    /// cached prefix is keyed on text alone, and a vision prompt's placeholder
    /// rows are only meaningful together with the image they were spliced from.
    #[allow(clippy::too_many_arguments)]
    pub fn chat_with_images(
        &mut self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Result<crate::chat_io::ParsedResponse> {
        let effort = self.resolved_effort(ov);
        if !images.iter().any(|v| !v.is_empty()) {
            return self.chat(
                messages,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
            );
        }
        match self {
            // The variant itself is `#[cfg]`'d on `mlx-native`, so the arm has
            // to be too — as does everything it reaches
            // (`gemma4_grammar_would_constrain`).
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                let _ = session_id;
                // Same trick as the text path: only the streaming decode
                // applies a grammar or ends at a stop sequence.
                if gemma4_needs_streaming_decode(ov, response_schema, tools, tool_choice) {
                    return m.chat_streaming_from(
                        PromptSource::Flat(messages),
                        images,
                        max_new_tokens,
                        temperature,
                        top_p,
                        ov,
                        thinking,
                        tools,
                        tool_choice,
                        response_schema,
                        gemma4_sink(ov, response_schema, tools),
                    );
                }
                m.chat_from(
                    PromptSource::Flat(messages),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                )
            }
            Self::Qwen35Family(m) => {
                // The image loops decode through the same sampled steps as the
                // text ones, so this request's policy has to be installed here
                // too, or it decodes with whatever the previous request left.
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                let _ = session_id;
                let seq_id = m.alloc_seq_id();
                // response_format wins over tools, matching the text path.
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice);
                    return m.chat_response_format(
                        PromptSource::Flat(messages),
                        images,
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        json_sink(&ov.stop, schema),
                        effort,
                    );
                }
                if !tools.is_empty() {
                    return m.chat_with_tools(
                        PromptSource::Flat(messages),
                        images,
                        max_new_tokens,
                        thinking,
                        seq_id,
                        tools,
                        tool_choice,
                        crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                        stop_sink(&ov.stop, None),
                        effort,
                    );
                }
                let _ = tool_choice;
                // Non-streaming: drive the same loop and discard the deltas, ending it at a stop
                // sequence as the plain text path does.
                let mut stops = StopWatch::new(thinking, &ov.stop);
                let visible = m.chat_streaming_with_images(
                    messages,
                    images,
                    max_new_tokens,
                    thinking,
                    seq_id,
                    |t| stops.feed(t),
                    effort,
                )?;
                Ok(plain_reply(&visible, thinking, m.take_stop()))
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                inkling2_chat(
                    b,
                    PromptSource::Flat(messages),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut stop_sink(&ov.stop, None),
                )
            }
            #[allow(unreachable_patterns)]
            _ => Err(anyhow::anyhow!(
                "image input requires a vision-capable MLX backend (LUMEN_VISION=1)"
            )),
        }
    }

    /// [`Self::chat_streaming`] with inline images.
    ///
    /// Same contract as [`Self::chat_with_images`]: falls through to the text
    /// path when nothing is attached, and rejects rather than silently
    /// answering without the image on a backend that cannot see it.
    #[allow(clippy::too_many_arguments)]
    pub fn chat_streaming_with_images<F>(
        &mut self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
        on_event: F,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        let effort = self.resolved_effort(ov);
        if !images.iter().any(|v| !v.is_empty()) {
            return self.chat_streaming(
                messages,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                on_event,
            );
        }
        match self {
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                let _ = session_id;
                m.chat_streaming_from(
                    PromptSource::Flat(messages),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    on_event,
                )
            }
            Self::Qwen35Family(m) => {
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                let _ = session_id;
                let seq_id = m.alloc_seq_id();
                let mut on_event = on_event;
                // response_format wins over tools, matching the text path.
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice);
                    let mut sink = |chunk: &str| {
                        flow_of(on_event(crate::chat_io::BackendStreamEvent::Text(chunk)))
                    };
                    return m.chat_response_format(
                        PromptSource::Flat(messages),
                        images,
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        &mut sink,
                        effort,
                    );
                }
                if !tools.is_empty() {
                    return m.chat_with_tools(
                        PromptSource::Flat(messages),
                        images,
                        max_new_tokens,
                        thinking,
                        seq_id,
                        tools,
                        tool_choice,
                        crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                        on_event,
                        effort,
                    );
                }
                let _ = tool_choice;
                let visible = stream_plain_reply(thinking, &mut on_event, |sink| {
                    m.chat_streaming_with_images(
                        messages,
                        images,
                        max_new_tokens,
                        thinking,
                        seq_id,
                        sink,
                        effort,
                    )
                })?;
                Ok(plain_reply(&visible, thinking, m.take_stop()))
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                let mut on_event = on_event;
                inkling2_chat(
                    b,
                    PromptSource::Flat(messages),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut on_event,
                )
            }
            #[allow(unreachable_patterns)]
            _ => Err(anyhow::anyhow!(
                "image input requires a vision-capable MLX backend (LUMEN_VISION=1)"
            )),
        }
    }

    /// Structured-history variant of `chat`. Used by the turn-2+ path
    /// where the request carries assistant.tool_calls / role:tool entries
    /// that the legacy `(role, content)` shape can't represent. Falls
    /// through to plain-text rendering for Qwen 3.5 (Phase 2 will wire its
    /// own structured renderer).
    /// [`Self::chat_from_history`] with images attached to `User` turns.
    ///
    /// Falls through to the text path when nothing is attached. Image requests
    /// bypass the prefix cache (keyed on text alone) and reject
    /// `response_format`, which routes through a grammar path that has no
    /// image wiring.
    #[allow(clippy::too_many_arguments)]
    pub fn chat_from_history_with_images(
        &mut self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Result<crate::chat_io::ParsedResponse> {
        let effort = self.resolved_effort(ov);
        if !images.iter().any(|v| !v.is_empty()) {
            return self.chat_from_history(
                turns,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
            );
        }
        match self {
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                let _ = session_id;
                // Only the streaming decode applies a grammar or ends at a
                // stop sequence.
                if gemma4_needs_streaming_decode(ov, response_schema, tools, tool_choice) {
                    return m.chat_streaming_from(
                        PromptSource::History(turns),
                        images,
                        max_new_tokens,
                        temperature,
                        top_p,
                        ov,
                        thinking,
                        tools,
                        tool_choice,
                        response_schema,
                        gemma4_sink(ov, response_schema, tools),
                    );
                }
                m.chat_from(
                    PromptSource::History(turns),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                )
            }
            Self::Qwen35Family(m) => {
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                let _ = session_id;
                let seq_id = m.alloc_seq_id();
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice);
                    return m.chat_response_format(
                        PromptSource::History(turns),
                        images,
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        json_sink(&ov.stop, schema),
                        effort,
                    );
                }
                m.chat_with_tools(
                    PromptSource::History(turns),
                    images,
                    max_new_tokens,
                    thinking,
                    seq_id,
                    tools,
                    tool_choice,
                    crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                    stop_sink(&ov.stop, None),
                    effort,
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                inkling2_chat(
                    b,
                    PromptSource::History(turns),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut stop_sink(&ov.stop, None),
                )
            }
            #[allow(unreachable_patterns)]
            _ => Err(anyhow::anyhow!(
                "image input with a tool-calling history requires a vision-capable MLX \
                 backend (LUMEN_VISION=1)"
            )),
        }
    }

    pub fn chat_from_history(
        &mut self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
    ) -> Result<crate::chat_io::ParsedResponse> {
        let effort = self.resolved_effort(ov);
        match self {
            Self::Qwen35Family(m) => {
                let _ = session_id;
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                // response_format (WS-F #1) precedence over tools — see flat
                // `chat` path. The structured-history renderer is reused (no
                // tools) so assistant.tool_calls / role:tool turns still render.
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice);
                    let seq_id = m.alloc_seq_id();
                    return m.chat_response_format(
                        PromptSource::History(turns),
                        &[],
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        json_sink(&ov.stop, schema),
                        effort,
                    );
                }
                // Phase 2: structured-history paths ALWAYS go through
                // the tool-aware renderer — the legacy IM-only template
                // cannot represent `<tool_call>` blocks or
                // `<tool_response>` turns. Tools may be empty (rare —
                // history-only replay without re-declaring tools); in
                // that case the renderer omits the system `<tools>`
                // block but still emits the assistant tool_calls and
                // tool_response blocks correctly.
                let seq_id = m.alloc_seq_id();
                m.chat_with_tools(
                    PromptSource::History(turns),
                    &[],
                    max_new_tokens,
                    thinking,
                    seq_id,
                    tools,
                    tool_choice,
                    crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                    stop_sink(&ov.stop, None),
                    effort,
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                inkling2_chat(
                    b,
                    PromptSource::History(turns),
                    &[],
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut stop_sink(&ov.stop, None),
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => gemma4_chat(
                m,
                PromptSource::History(turns),
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                effort,
            ),
        }
    }

    /// Unified streaming chat — same shape as `chat` but with an event callback.
    /// `on_event` receives `BackendStreamEvent::Text` for visible-text deltas
    /// and `BackendStreamEvent::ToolCallStart { name }` when the backend's
    /// parser identifies the start of a tool call (Gemma 4 only at Phase 1.6c;
    /// Qwen35 family emits Text only). The final `ParsedResponse` carries
    /// the full structured result including any tool_calls.
    pub fn chat_streaming<F>(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
        mut on_event: F,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        let effort = self.resolved_effort(ov);
        use crate::chat_io::BackendStreamEvent;
        match self {
            Self::Qwen35Family(m) => {
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                // response_format (WS-F #1) precedence over tools — the whole
                // assistant message is JSON-schema constrained and streamed as
                // `BackendStreamEvent::Text` deltas (no tool demux).
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice, session_id);
                    let seq_id = m.alloc_seq_id();
                    let mut text_adapter =
                        |chunk: &str| flow_of(on_event(BackendStreamEvent::Text(chunk)));
                    return m.chat_response_format(
                        PromptSource::Flat(messages),
                        &[],
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        &mut text_adapter,
                        effort,
                    );
                }
                // Phase 2: with tools provided, route through tool-aware
                // streaming path so `<tool_call>` blocks demux into
                // `BackendStreamEvent::ToolCallStart` + `parsed.tool_calls`.
                // No-tools path keeps the existing fast lane.
                if !tools.is_empty() {
                    let _ = session_id;
                    let seq_id = m.alloc_seq_id();
                    return m.chat_with_tools(
                        PromptSource::Flat(messages),
                        &[],
                        max_new_tokens,
                        thinking,
                        seq_id,
                        tools,
                        tool_choice,
                        crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                        on_event,
                        effort,
                    );
                }
                let _ = tool_choice;
                // See the non-streaming twin: the session path is
                // unconditional now, because the prompt identifies its own
                // conversation when the client cannot.
                let visible = stream_plain_reply(thinking, &mut on_event, |sink| {
                    m.chat_streaming_session(
                        messages,
                        max_new_tokens,
                        thinking,
                        session_id,
                        sink,
                        effort,
                    )
                })?;
                Ok(plain_reply(&visible, thinking, m.take_stop()))
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                inkling2_chat(
                    b,
                    PromptSource::Flat(messages),
                    &[],
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut on_event,
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => gemma4_chat_streaming(
                m,
                PromptSource::Flat(messages),
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                effort,
                on_event,
            ),
        }
    }

    /// Phase 1.5: structured-history streaming entry point. Routes
    /// Gemma 4 through `chat_streaming_from_history` so turn-2 agent
    /// loops can stream natural-language continuations. Qwen 3.5
    /// family currently flattens to plain text (loses tool metadata);
    /// future Hermes-style structured streaming lands in Phase 2.
    /// [`Self::chat_streaming_from_history`] with images on `User` turns.
    #[allow(clippy::too_many_arguments)]
    pub fn chat_streaming_from_history_with_images<F>(
        &mut self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
        on_event: F,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        let effort = self.resolved_effort(ov);
        if !images.iter().any(|v| !v.is_empty()) {
            return self.chat_streaming_from_history(
                turns,
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                on_event,
            );
        }
        match self {
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                let _ = session_id;
                m.chat_streaming_from(
                    PromptSource::History(turns),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    on_event,
                )
            }
            Self::Qwen35Family(m) => {
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                let _ = session_id;
                let seq_id = m.alloc_seq_id();
                let mut on_event = on_event;
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice);
                    let mut sink = |chunk: &str| {
                        flow_of(on_event(crate::chat_io::BackendStreamEvent::Text(chunk)))
                    };
                    return m.chat_response_format(
                        PromptSource::History(turns),
                        images,
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        &mut sink,
                        effort,
                    );
                }
                m.chat_with_tools(
                    PromptSource::History(turns),
                    images,
                    max_new_tokens,
                    thinking,
                    seq_id,
                    tools,
                    tool_choice,
                    crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                    on_event,
                    effort,
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                let mut on_event = on_event;
                inkling2_chat(
                    b,
                    PromptSource::History(turns),
                    images,
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut on_event,
                )
            }
            #[allow(unreachable_patterns)]
            _ => Err(anyhow::anyhow!(
                "image input with a tool-calling history requires a vision-capable MLX \
                 backend (LUMEN_VISION=1)"
            )),
        }
    }

    pub fn chat_streaming_from_history<F>(
        &mut self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        thinking: bool,
        session_id: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        response_schema: Option<&serde_json::Value>,
        on_event: F,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        let effort = self.resolved_effort(ov);
        match self {
            Self::Qwen35Family(m) => {
                let _ = session_id;
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                // response_format (WS-F #1) precedence over tools — streamed as
                // `BackendStreamEvent::Text` deltas; structured-history renderer
                // reused with no tools.
                if let Some(schema) = response_schema {
                    let _ = (tools, tool_choice);
                    let seq_id = m.alloc_seq_id();
                    let mut on_event = on_event;
                    let mut text_adapter = |chunk: &str| {
                        flow_of(on_event(crate::chat_io::BackendStreamEvent::Text(chunk)))
                    };
                    return m.chat_response_format(
                        PromptSource::History(turns),
                        &[],
                        max_new_tokens,
                        thinking,
                        seq_id,
                        schema,
                        &mut text_adapter,
                        effort,
                    );
                }
                // Phase 2: structured-history streaming ALWAYS routes
                // through the tool-aware path — same rationale as the
                // non-streaming `chat_from_history` branch above.
                let seq_id = m.alloc_seq_id();
                m.chat_with_tools(
                    PromptSource::History(turns),
                    &[],
                    max_new_tokens,
                    thinking,
                    seq_id,
                    tools,
                    tool_choice,
                    crate::grammar::ToolCalls::from_parallel_flag(ov.parallel_tool_calls),
                    on_event,
                    effort,
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                let mut on_event = on_event;
                inkling2_chat(
                    b,
                    PromptSource::History(turns),
                    &[],
                    max_new_tokens,
                    temperature,
                    top_p,
                    ov,
                    thinking,
                    tools,
                    tool_choice,
                    response_schema,
                    &mut on_event,
                )
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => gemma4_chat_streaming(
                m,
                PromptSource::History(turns),
                max_new_tokens,
                temperature,
                top_p,
                ov,
                thinking,
                session_id,
                tools,
                tool_choice,
                response_schema,
                effort,
                on_event,
            ),
        }
    }

    /// Unified completion (`/v1/completions`) — greedy raw token generation.
    pub fn generate(
        &mut self,
        input_ids: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
        session_id: Option<&str>,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Qwen35Family(m) => {
                // Installed on every request, greedy ones included, as every
                // chat entry point does: the decode steps read it, so leaving
                // it out decoded a completion with the previous request's
                // temperature and seed, and never with its own.
                m.set_sampling(MlxQwen35Backend::qwen_sampling_config(
                    temperature,
                    top_p,
                    ov,
                ));
                // Unconditional, like the chat twin: without an explicit id the
                // prompt identifies its own continuation, so a client that
                // re-sends prompt + completion + more extends the KV instead of
                // prefilling all of it again.
                m.completion_session(input_ids, max_new_tokens, session_id)
            }
            #[cfg(feature = "mlx-native")]
            Self::Inkling2(b) => {
                let _ = session_id;
                b.generate(input_ids, max_new_tokens, temperature, top_p, ov)
            }
            #[cfg(feature = "mlx-native")]
            Self::Gemma4(m) => {
                let _ = session_id;
                m.generate(input_ids, max_new_tokens, temperature, top_p, ov)
            }
        }
    }
}

/// The effort a [`chat_io::ReasoningEffort::Level`] carries, as Inkling 2 renders it.
#[cfg(feature = "mlx-native")]
fn inkling2_named(
    effort: Option<crate::chat_io::ReasoningEffort>,
) -> Option<crate::inkling2::Effort> {
    match effort {
        Some(crate::chat_io::ReasoningEffort::Level(bp)) => {
            Some(crate::inkling2::Effort::from_basis_points(bp))
        }
        _ => None,
    }
}

/// One Inkling 2 chat turn behind the unified entry points, whatever shape the prompt arrived in.
///
/// `images[i]` are the encoded images of turn `i` (empty for a text-only request). Two things the
/// other families do are not done here yet, and both say so rather than pass silently:
/// `response_format` is refused, and `tool_choice` `required` or a named tool is
/// treated as `auto` (the model usually calls a tool the prompt asks for; nothing forces it).
#[cfg(feature = "mlx-native")]
#[allow(clippy::too_many_arguments)]
fn inkling2_chat(
    b: &mut crate::inkling2::Inkling2Backend,
    source: PromptSource<'_, '_>,
    images: &[Vec<Vec<u8>>],
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
    ov: &SamplingOverrides,
    thinking: bool,
    tools: &[crate::chat_io::ToolDef<'_>],
    tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
    response_schema: Option<&serde_json::Value>,
    on_event: &mut dyn FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
) -> Result<crate::chat_io::ParsedResponse> {
    use crate::chat_io::ResolvedToolChoice;
    use std::sync::atomic::{AtomicBool, Ordering};
    static WARNED_TOOL_CHOICE: AtomicBool = AtomicBool::new(false);
    if response_schema.is_some() {
        return Err(crate::chat_io::UnsupportedRequest(
            "response_format is not supported for Inkling 2 yet".into(),
        )
        .into());
    }
    if matches!(
        tool_choice,
        ResolvedToolChoice::Required | ResolvedToolChoice::Tool(_)
    ) && !tools.is_empty()
        && !WARNED_TOOL_CHOICE.swap(true, Ordering::Relaxed)
    {
        eprintln!(
            "[inkling2] tool_choice required/named is not enforced: the model decides whether to \
             call a tool"
        );
    }
    let reply = match source {
        PromptSource::History(turns) => b.chat(
            turns,
            images,
            tools,
            tool_choice,
            max_new_tokens,
            temperature,
            top_p,
            thinking,
            ov,
            on_event,
        ),
        PromptSource::Flat(messages) => {
            let turns = crate::inkling2::turns_from_pairs(messages)?;
            b.chat(
                &turns,
                images,
                tools,
                tool_choice,
                max_new_tokens,
                temperature,
                top_p,
                thinking,
                ov,
                on_event,
            )
        }
    }?;
    let s = b.last_run();
    eprintln!(
        "[inkling2] prompt={} reused={} prefill={:.0}ms generated={} decode={:.0}ms ({:.1} tok/s){}",
        s.prompt_tokens,
        s.reused_tokens,
        s.prefill_ms,
        s.generated_tokens,
        s.decode_ms,
        s.generated_tokens as f64 / (s.decode_ms / 1e3).max(1e-9),
        if s.spec.cycles > 0 {
            format!(
                " draft: {:.2} tokens per block, {}/{} drafts agreed",
                s.spec.tokens_per_cycle(),
                s.spec.accepted,
                s.spec.drafted
            )
        } else {
            String::new()
        },
    );
    Ok(reply)
}

/// Family discriminant — exposed for engine-layer logging / metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlxBackendKind {
    Qwen35Family,
    #[cfg(feature = "mlx-native")]
    Gemma4,
    #[cfg(feature = "mlx-native")]
    Inkling2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MlxFamily {
    Qwen35,
    #[cfg(feature = "mlx-native")]
    Gemma4,
    #[cfg(feature = "mlx-native")]
    Inkling2,
}

/// Whether `model_id` names a local directory holding an `inkling2_loop` checkpoint. The
/// checkpoint's own `config.json` is the evidence: an HF-style id or a renamed directory says
/// nothing reliable about the architecture inside.
#[cfg(feature = "mlx-native")]
fn is_inkling2_dir(model_id: &str) -> bool {
    let path = std::path::Path::new(model_id).join("config.json");
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|v| v.get("model_type")?.as_str().map(str::to_owned))
        .is_some_and(|t| t.starts_with("inkling2"))
}

fn detect_mlx_family(model_id: &str) -> MlxFamily {
    // Manual override takes priority — useful when the heuristics misfire
    // for a custom repo name.
    if let Ok(v) = std::env::var("LUMEN_MLX_FAMILY") {
        match v.trim().to_lowercase().as_str() {
            #[cfg(feature = "mlx-native")]
            "gemma4" | "gemma" | "gemma-4" => return MlxFamily::Gemma4,
            #[cfg(feature = "mlx-native")]
            "inkling2" | "inkling" | "inkling-2" => return MlxFamily::Inkling2,
            "qwen" | "qwen35" | "qwen3_5" | "qwen3.6" => return MlxFamily::Qwen35,
            _ => {}
        }
    }
    let lower = model_id.to_lowercase();
    #[cfg(feature = "mlx-native")]
    if is_inkling2_dir(model_id)
        || lower.contains("inkling-2")
        || lower.contains("inkling2")
        || lower.contains("inkling_2")
    {
        return MlxFamily::Inkling2;
    }
    #[cfg(feature = "mlx-native")]
    if lower.contains("gemma-4")
        || lower.contains("gemma4-")
        || lower.contains("gemma_4")
        || lower.contains("gemma4_")
    {
        return MlxFamily::Gemma4;
    }
    MlxFamily::Qwen35
}

/// The PRNG seed for one request: the client's `seed`, else `LUMEN_SAMPLE_SEED`,
/// else the wall clock.
///
/// The wall-clock fallback is the load-bearing part. `Xorshift64::new` maps a
/// zero seed to a fixed constant (a zero state would lock the generator), so a
/// config that leaves `seed` at its `0` default does not sample *randomly* — it
/// replays one fixed stream, and every request with the same prompt comes back
/// byte-identical. That reads exactly like sampling being ignored, which is the
/// bug this was written alongside.
///
/// Shared by both families so the precedence cannot drift apart: this is
/// policy, and Qwen and Gemma answering `seed` differently would be a defect
/// nobody would think to test for.
pub(crate) fn resolve_sampling_seed(ov: &SamplingOverrides) -> u64 {
    ov.seed.unwrap_or_else(|| {
        std::env::var("LUMEN_SAMPLE_SEED")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0x9E3779B97F4A7C15)
            })
    })
}

pub struct MlxQwen35Backend {
    runner: RunnerImpl,
    pub model_id: String,
    pub eos_tokens: Vec<u32>,
    pub vocab_size: usize,
    tokenizer: Option<TextTokenizer>,
    next_seq_id: AtomicU64,
    /// Conversation sessions — keying, rollback points, eviction. Shared with
    /// any family; see [`session`].
    sessions: session::Sessions,
    prefix_store: prefix_cache::PrefixCacheStore,
    /// The llguidance parser factory for the Qwen 3.6 tool-call grammar
    /// (WS-C #2), backed by this model's `tokenizer.json`. `None` inside the
    /// `Option` means construction failed (no tokenizer.json, or the vocab
    /// table was empty) — such requests degrade gracefully to unconstrained
    /// sampling rather than erroring. Built at load, so the first tool
    /// request does not pay for it; the `Arc` is cloned per request.
    grammar_factory: OnceLock<Option<std::sync::Arc<llguidance::ParserFactory>>>,
    /// The token ids of `<tool_call>`, `</tool_call>`, `<think>` and
    /// `</think>` in this checkpoint's tokenizer: the auto tool grammar's
    /// trigger, and the markers the reply parser reads by id.
    tool_markers: crate::qwen3_5_tools::QwenMarkerIds,
    /// The checkpoint's weight files, in bytes: what the weights will hold once MLX, which maps
    /// them lazily, has materialized them. Active memory reads 0 until the first forward, so
    /// the prefill guard takes the larger of the two. 0 when unknown.
    weight_file_bytes: u64,
    /// Whether THIS checkpoint's chat template declares `reasoning_effort`
    /// (Qwen 3.8 does; 3.5 and 3.6 do not). Decided at load by reading the
    /// shipped `chat_template.jinja` — see
    /// [`checkpoint_declares_reasoning_effort`] for why the model id is the
    /// wrong thing to ask.
    wants_reasoning_effort: bool,
    /// Only the validated Qwen4 MoE layout uses the Qwen4 text template.
    qwen4_chat: bool,
    /// Ends a reply that is stuck in a loop: [`Self::stuck_in_a_loop`].
    loop_guard: lumen_core::runaway::ExactLoopDetector,
    /// Whether THIS checkpoint's template keeps a `<think>` block on replayed
    /// assistant turns — see [`checkpoint_preserves_thinking_on_replay`]. Decided
    /// at load from the shipped template, never from the model id.
    preserves_thinking_on_replay: bool,
    /// OPT-IN draft-model speculative decode (default OFF). `Some` only when
    /// `LUMEN_MLX_DRAFT_MODEL` is set AND the draft loaded with a vocab size
    /// matching the target. `None` → the entire draft path is dormant and the
    /// baseline decode runs byte-identically. Held as its own isolated
    /// `NativeMlxRunner` (second model + its own seq/KV state).
    #[cfg(feature = "mlx-native")]
    draft: Option<DraftRunner>,
    /// Sampling for the request currently being served. `None` is greedy and
    /// is the state after every greedy request, so nothing leaks between them:
    /// each entry point sets this unconditionally before decoding.
    ///
    /// It lives here rather than as a parameter because roughly ten decode
    /// loops in this crate call [`Self::decode_step`], and every one of them
    /// needs it. Threading it through all ten would be a large diff whose only
    /// new behaviour is inside that one wrapper.
    sampling: Option<lumen_core::sampling::SamplingConfig>,
    /// Sampler PRNG. Reseeded from `SamplingConfig::seed` whenever sampling is
    /// configured, so `seed` in the request means what clients expect: same
    /// prompt + same seed → same tokens.
    rng: lumen_core::sampling::Xorshift64,
    /// Recently generated tokens per sequence, for the repeat / presence /
    /// frequency penalties — which are functions of history that the decode
    /// loops own and `decode_step` cannot see.
    ///
    /// Keyed by `seq_id` rather than kept as one window because the
    /// speculative-decode paths run a draft sequence and the main sequence
    /// through the same wrapper, and a shared window would blend the two.
    recent: std::collections::HashMap<u64, std::collections::VecDeque<u32>>,
    /// Why the last decode loop that returns bare text stopped. Those loops
    /// return a `String`, so they leave the cause here, and the
    /// [`MlxBackend`] dispatch that wraps the text into a `ParsedResponse`
    /// collects it with [`Self::take_stop`]. A field for the same reason as
    /// `sampling`: there are six such loops, and their `String` return is used
    /// by tests and examples that have no use for the cause. Loops that build
    /// a `ParsedResponse` themselves put the cause on it directly.
    last_stop: crate::chat_io::StopCause,
}

/// Isolated draft model + its resolved config for greedy spec decode.
#[cfg(feature = "mlx-native")]
struct DraftRunner {
    runner: NativeMlxRunner,
    cfg: spec_decode::DraftConfig,
    eos_tokens: Vec<u32>,
}

/// How many image blocks lead each message, plus everything prefill needs to
/// pair each placeholder run with the right image. See
/// [`MlxQwen35Backend::attach_image_blocks`].
#[cfg(feature = "mlx-native")]
struct AttachedImages {
    /// `per_message[i]` image blocks lead message `i`'s text. The renderer
    /// emits them as template text: spliced into the message, they would be
    /// the client's, and encode as ordinary text.
    per_message: Vec<usize>,
    /// Decoded and resized images, in prompt order.
    prepared: Vec<crate::qwen36_vision::PreparedImage>,
    /// `counts[k]` is how many placeholder rows `prepared[k]` occupies.
    counts: Vec<usize>,
}

#[cfg(test)]
impl MlxQwen35Backend {
    /// A backend wired to a [`TokenScriptRunner`] and a caller-supplied
    /// tokenizer, for driving the decode loops with no model.
    ///
    /// Everything the loops read is here; everything they do not is left at the
    /// inert value. `prefix_store` is built from env but every test passes
    /// `prefix_cache_key: None`, which disables reuse per request regardless of
    /// what the environment says — so the harness cannot be perturbed by a
    /// developer's shell.
    pub(crate) fn with_token_script(
        script: Vec<u32>,
        eos: u32,
        tokenizer: Tokenizer,
        vocab_size: usize,
    ) -> Self {
        let tokenizer = TextTokenizer::from_hf(tokenizer);
        Self {
            runner: RunnerImpl::Scripted(TokenScriptRunner::new(script, eos)),
            model_id: "token-script".to_string(),
            eos_tokens: vec![eos],
            vocab_size,
            tool_markers: tool_markers(Some(&tokenizer)),
            weight_file_bytes: 0,
            tokenizer: Some(tokenizer),
            next_seq_id: AtomicU64::new(1),
            sessions: session::Sessions::new(),
            prefix_store: prefix_cache::PrefixCacheStore::from_env(),
            grammar_factory: OnceLock::new(),
            wants_reasoning_effort: false,
            qwen4_chat: false,
            loop_guard: Default::default(),
            preserves_thinking_on_replay: false,
            #[cfg(feature = "mlx-native")]
            draft: None,
            sampling: None,
            rng: lumen_core::sampling::Xorshift64::new(0),
            recent: std::collections::HashMap::new(),
            last_stop: Default::default(),
        }
    }

    /// How many scripted tokens the loop consumed before returning.
    pub(crate) fn scripted_tokens_consumed(&self) -> usize {
        match &self.runner {
            RunnerImpl::Scripted(r) => r.consumed(),
            _ => unreachable!("only built by with_token_script"),
        }
    }

    /// The scripted runner itself, to configure it or read what it was fed.
    pub(crate) fn script_runner(&mut self) -> &mut TokenScriptRunner {
        match &mut self.runner {
            RunnerImpl::Scripted(r) => r,
            _ => unreachable!("only built by with_token_script"),
        }
    }
}

impl MlxQwen35Backend {
    /// Load the model on the native runner (built with the `mlx-native`
    /// feature), which is gated by the parity harness — see
    /// `LUMEN_MLX_GOLDEN_IN`. Accepts both a local model directory
    /// (containing `config.json` plus `*.safetensors` shards) and a
    /// HuggingFace Hub repo id (e.g. `mlx-community/Qwen3.6-35B-A3B-mxfp4`);
    /// the latter is downloaded into the standard HF cache on first use.
    /// Flash-Next and Qwen4 MoE share a runner selected by checkpoint metadata.
    fn load_runner(model_id: &str) -> Result<(RunnerImpl, Vec<u32>, usize)> {
        #[cfg(feature = "mlx-native")]
        let dir = crate::runner_native::resolve_model_dir(model_id)?;
        #[cfg(feature = "mlx-native")]
        if let Some(name) = crate::qwen4_exp::runner_name(&dir) {
            eprintln!("[mlx] runner={name}");
            let (r, info) = crate::qwen4_exp::runner::Qwen4ExpRunner::load(&dir)?;
            return Ok((
                RunnerImpl::Qwen4Exp(Box::new(r)),
                info.eos_tokens,
                info.vocab_size,
            ));
        }
        let mut r = NativeMlxRunner::new()?;
        let info = r.load(model_id)?;
        Ok((RunnerImpl::Native(r), info.eos_tokens, info.vocab_size))
    }

    pub fn load(model_id: &str) -> Result<Self> {
        check_backend_env(std::env::var("LUMEN_MLX_BACKEND").ok().as_deref())?;
        eprintln!("[mlx] runner=native (mlx-rs Phase 3d.5; parity gate via LUMEN_MLX_GOLDEN_IN)");
        let (runner, eos_tokens, vocab_size) = Self::load_runner(model_id)?;
        let qwen4_chat = match &runner {
            #[cfg(feature = "mlx-native")]
            RunnerImpl::Qwen4Exp(r) => r.uses_qwen4_chat(),
            _ => false,
        };

        let tokenizer = match load_tokenizer_via_hub(model_id) {
            Ok(tok) => Some(tok),
            Err(e) => {
                eprintln!("[mlx] tokenizer load failed (encode disabled): {e}");
                None
            }
        };

        eprintln!(
            "[mlx] loaded: runner={} vocab={vocab_size} eos={eos_tokens:?}",
            runner.name(),
        );

        let sessions = session::Sessions::from_env();

        let prefix_store = prefix_cache::PrefixCacheStore::from_env();
        if prefix_store.enabled() {
            eprintln!("[mlx] prefix cache ENABLED (auto-keyed by system message hash)");
            if let Some(ttl) = prefix_store.ttl() {
                eprintln!("[mlx] prefix cache TTL = {}s", ttl.as_secs());
            }
            if let Some(max) = prefix_store.max() {
                eprintln!("[mlx] prefix cache LRU cap = {max}");
            }
        }

        let wants_reasoning_effort = checkpoint_declares_reasoning_effort(model_id);
        let preserves_thinking_on_replay = checkpoint_preserves_thinking_on_replay(model_id);
        if preserves_thinking_on_replay {
            eprintln!(
                "[mlx] preserve_thinking ENABLED (this checkpoint's template keeps \
                 <think> on replayed assistant turns)"
            );
        }
        if wants_reasoning_effort {
            eprintln!(
                "[mlx] reasoning_effort ENABLED (this checkpoint's chat template declares it)"
            );
        }

        let mut me = Self {
            runner,
            model_id: model_id.to_string(),
            eos_tokens,
            vocab_size,
            tool_markers: tool_markers(tokenizer.as_ref()),
            weight_file_bytes: weight_file_bytes(model_id),
            tokenizer,
            next_seq_id: AtomicU64::new(1),
            sessions,
            prefix_store,
            grammar_factory: OnceLock::new(),
            wants_reasoning_effort,
            qwen4_chat,
            loop_guard: lumen_core::runaway::ExactLoopDetector::from_env(),
            preserves_thinking_on_replay,
            #[cfg(feature = "mlx-native")]
            draft: None,
            sampling: None,
            rng: lumen_core::sampling::Xorshift64::new(0),
            recent: std::collections::HashMap::new(),
            last_stop: Default::default(),
        };
        // Phase 2 S4 — opt-in MTP auto-enable. Honored only when running on
        // the native runner with `LUMEN_QWEN35_MTP=1`. Loader failure is
        // non-fatal: we log + continue with the baseline decode path.
        #[cfg(feature = "mlx-native")]
        if let Err(err) = me.try_enable_qwen35_mtp_from_env() {
            eprintln!("[mlx] qwen3.5 MTP auto-enable skipped: {err}");
        }
        // OPT-IN draft-model speculative decode auto-load. Honored only on the
        // native runner with `LUMEN_MLX_DRAFT_MODEL` set. Any failure (load /
        // vocab-mismatch) is non-fatal: we log + leave `draft = None` so the
        // baseline decode path runs unchanged.
        #[cfg(feature = "mlx-native")]
        {
            let target_vocab = me.vocab_size;
            me.try_load_draft_model_from_env(target_vocab);
        }
        // The grammar factory, built here rather than on the first tool
        // request's time to first token. Only where a grammar can be applied.
        #[cfg(feature = "mlx-native")]
        if qwen35_tool_grammar_enabled() || qwen35_response_format_enabled() {
            let t = std::time::Instant::now();
            if me.grammar_factory().is_some() {
                eprintln!(
                    "[qwen35-backend] grammar factory built in {:.1} ms",
                    t.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        Ok(me)
    }

    /// See [`MlxBackend::read_weights`]; the draft model's too, when there is one.
    pub fn read_weights(&self) -> Result<()> {
        #[cfg(feature = "mlx-native")]
        for runner in self
            .runner
            .native()
            .into_iter()
            .chain(self.draft.as_ref().map(|d| &d.runner))
        {
            runner.read_weights()?;
        }
        Ok(())
    }

    pub fn prefill(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.runner.prefill(seq_id, tokens)
    }

    /// Translate a request's sampling knobs into a Qwen [`SamplingConfig`],
    /// or `None` when the result would be greedy.
    ///
    /// Qwen gets its own builder rather than sharing Gemma's because Gemma's
    /// rewrites an incoming `0.7` to `1.0` — the server's serde default is 0.7,
    /// so Gemma reads that exact value as "the client said nothing" and
    /// substitutes what Gemma wants. Its own comment records why that must not
    /// be copied here: *"1.0 is too hot for Qwen"*. So 0.7 means 0.7.
    ///
    /// Returning `None` for the greedy case is what keeps every existing
    /// output bit-identical: the caller then runs the untouched argmax path
    /// rather than a sampler that would merely be *equivalent* to argmax.
    pub(crate) fn qwen_sampling_config(
        temperature: f32,
        top_p: f32,
        ov: &crate::SamplingOverrides,
    ) -> Option<lumen_core::sampling::SamplingConfig> {
        use lumen_core::sampling::SamplingConfig;
        let cfg = SamplingConfig {
            temperature: temperature.max(0.0),
            top_p: if (0.0..1.0).contains(&top_p) && top_p > 0.0 {
                top_p
            } else {
                1.0
            },
            top_k: ov.top_k.unwrap_or(0),
            min_p: ov.min_p.unwrap_or(0.0),
            repeat_penalty: ov.repeat_penalty.unwrap_or(1.0),
            presence_penalty: ov.presence_penalty.unwrap_or(0.0),
            frequency_penalty: ov.frequency_penalty.unwrap_or(0.0),
            seed: resolve_sampling_seed(ov),
            ..SamplingConfig::default()
        };
        if cfg.is_greedy() { None } else { Some(cfg) }
    }

    /// Install the sampling policy for the request about to be decoded.
    ///
    /// Called unconditionally by every entry point, including with `None`, so a
    /// greedy request can never inherit the previous request's temperature.
    pub fn set_sampling(&mut self, cfg: Option<lumen_core::sampling::SamplingConfig>) {
        self.rng = lumen_core::sampling::Xorshift64::new(cfg.as_ref().map(|c| c.seed).unwrap_or(0));
        self.recent.clear();
        self.sampling = cfg;
    }

    /// One decode step under a grammar, sampled when the request asked for it.
    ///
    /// Mask first, then sample from what survives — so a constrained turn is
    /// still a *sampled* turn. Leaving this greedy would have made
    /// `temperature` silently inert for exactly the requests that use tools or
    /// `response_format`, which is most agentic traffic.
    ///
    /// With no sampling policy it is the untouched masked-argmax call.
    #[cfg(feature = "mlx-native")]
    fn decode_step_grammar(
        &mut self,
        seq_id: u64,
        last_token: u32,
        g: &mut crate::grammar::Gemma4GrammarState,
    ) -> Result<(u32, usize)> {
        if let Some(cfg) = self.sampling {
            use lumen_core::sampling::{sample_distribution, sampling_distribution};
            let Self {
                runner,
                rng,
                recent,
                ..
            } = self;
            let history: Vec<u32> = recent
                .get(&seq_id)
                .map(|w| w.iter().copied().collect())
                .unwrap_or_default();
            let mut chosen = 0u32;
            // The mask does not depend on the logits: computed while the GPU runs the step.
            let g = std::cell::RefCell::new(g);
            let out = runner.decode_step_pick(
                seq_id,
                last_token,
                &mut || g.borrow_mut().prepare_mask(),
                &mut |buf| {
                    g.borrow_mut().apply_mask_to_logits(buf)?;
                    let probs = sampling_distribution(buf, &history, &cfg);
                    chosen = sample_distribution(&probs, rng);
                    Ok(chosen)
                },
            )?;
            self.note_sampled(seq_id, chosen, cfg.repeat_penalty_last_n);
            return Ok(out);
        }
        if let Some(out) =
            self.runner
                .decode_step_chained_masked(seq_id, last_token, &mut |vocab| {
                    g.allowed_tokens(vocab)
                })?
        {
            return Ok(out);
        }
        let g = std::cell::RefCell::new(g);
        self.runner.decode_step_masked(
            seq_id,
            last_token,
            &mut || g.borrow_mut().prepare_mask(),
            &mut |buf| g.borrow_mut().apply_mask_to_logits(buf).map(|_| ()),
        )
    }

    /// Record a sampled token in this sequence's penalty window.
    fn note_sampled(&mut self, seq_id: u64, tok: u32, keep: usize) {
        let window = self.recent.entry(seq_id).or_default();
        window.push_back(tok);
        while window.len() > keep.max(1) {
            window.pop_front();
        }
    }

    /// Whether the reply `generated` says one block over and over and ends here for it. Every loop
    /// a server route decodes a reply in asks after each token, whatever model of the family is
    /// loaded: a quantized build falls into such a loop now and then and does not come out of it,
    /// so the reply ran to its token limit.
    fn stuck_in_a_loop(&self, seq_id: u64, generated: &[u32]) -> bool {
        let Some(block) = self.loop_guard.stuck_on(generated) else {
            return false;
        };
        eprintln!(
            "[runaway] seq {seq_id} aborted at {} tokens: stuck on a block of {block} tokens",
            generated.len()
        );
        true
    }

    /// Record why a bare-text decode loop stopped (see `last_stop`).
    fn note_stop(&mut self, generated: &[u32], max_new_tokens: usize) {
        self.last_stop =
            crate::chat_io::StopCause::after_decode(generated, max_new_tokens, &self.eos_tokens);
    }

    /// [`Self::note_stop`] for a chat reply that reads `out`. One that got stuck before its answer
    /// began is a cut reply: the client must not take an empty answer for a finished one.
    fn note_chat_stop(
        &mut self,
        generated: &[u32],
        max_new_tokens: usize,
        out: &str,
        thinking: bool,
    ) {
        use crate::qwen3_5_tools::{split_open_think, strip_unbalanced_think_close};
        self.note_stop(generated, max_new_tokens);
        if self.loop_guard.stuck_on(generated).is_none() {
            return;
        }
        let answer = if thinking {
            split_open_think(out).1
        } else {
            out
        };
        // The client gets the answer without a stray close tag, which may be what the loop says.
        if strip_unbalanced_think_close(answer).trim().is_empty() {
            self.last_stop = crate::chat_io::StopCause::MaxTokens;
        }
    }

    /// Why the last bare-text decode loop stopped, reset to the default as it
    /// is read so a later request can never see a stale cause.
    pub(crate) fn take_stop(&mut self) -> crate::chat_io::StopCause {
        std::mem::take(&mut self.last_stop)
    }

    /// Prompt tokens one attached image adds — its merged-token run plus the
    /// vision sentinels. Header-only; no pixel decode.
    #[cfg(feature = "mlx-native")]
    pub fn image_prompt_tokens(&self, encoded: &[u8]) -> Result<usize> {
        let cfg = self
            .runner
            .vision_config()
            .ok_or_else(|| anyhow!("vision tower not loaded"))?;
        crate::qwen36_vision::image_prompt_tokens(encoded, &cfg)
            .map_err(|e| anyhow!("image sizing failed: {e}"))
    }

    /// [`Self::prefill`] with encoded images spliced over their placeholder
    /// runs. An empty slice is byte-identical to [`Self::prefill`].
    #[cfg(feature = "mlx-native")]
    pub fn prefill_with_images(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        images: &[crate::qwen36_vision::PreparedImage],
    ) -> Result<(u32, usize)> {
        if images.is_empty() {
            return self.runner.prefill(seq_id, tokens);
        }
        self.runner.prefill_with_images(seq_id, tokens, images)
    }

    /// One decode step, sampled when the request asked for it.
    ///
    /// With no sampling policy this is the untouched call it always was —
    /// which is the point: greedy output stays bit-identical rather than
    /// merely equivalent, so every existing test and every recorded
    /// measurement still describes the same bytes.
    pub fn decode_step(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        #[cfg(feature = "mlx-native")]
        if let Some(cfg) = self.sampling {
            use lumen_core::sampling::{sample_distribution, sampling_distribution};
            // Destructured so the borrow checker sees `runner` and `rng` as the
            // disjoint fields they are — the closure needs `rng` while the call
            // needs `runner`.
            let Self {
                runner,
                rng,
                recent,
                ..
            } = self;
            let history: Vec<u32> = recent
                .get(&seq_id)
                .map(|w| w.iter().copied().collect())
                .unwrap_or_default();
            // A speculative step calls `pick` once or twice and may return a token picked on an
            // earlier call, so the token to remember is the one returned, not the last picked.
            // A penalty window depends on the tokens before the position being sampled, which
            // inside a round is not yet known: those requests take the plain step.
            let speculate = mtp_sampling_is_supported(Some(&cfg));
            let mut pick = |buf: &mut [f32]| -> Result<u32> {
                let probs = sampling_distribution(buf, &history, &cfg);
                Ok(sample_distribution(&probs, rng))
            };
            let out = if speculate {
                runner.decode_step_sampled(seq_id, last_token, &mut pick)?
            } else {
                runner.decode_step_pick(seq_id, last_token, &mut || Ok(()), &mut pick)?
            };
            self.note_sampled(seq_id, out.0, cfg.repeat_penalty_last_n);
            return Ok(out);
        }
        self.runner.decode_step(seq_id, last_token, position)
    }

    /// [`Self::decode_step`] for a plain greedy loop: one that feeds each token
    /// back in as the next input and touches nothing else of the sequence
    /// between steps. Same tokens, same positions; the runner may keep the GPU a
    /// step ahead (see `NativeMlxRunner::decode_step_chained`). A sampled
    /// request needs each token on the host before the next step, so it takes
    /// the plain step.
    pub fn decode_step_chained(
        &mut self,
        seq_id: u64,
        last_token: u32,
        position: usize,
    ) -> Result<(u32, usize)> {
        #[cfg(feature = "mlx-native")]
        if self.sampling.is_some() {
            return self.decode_step(seq_id, last_token, position);
        }
        self.runner
            .decode_step_chained(seq_id, last_token, position)
    }

    /// Phase 1: advance N already-prefilled sequences by one token each in a
    /// single call, returning `(next_token, position)` per input index. Used by
    /// the multi-sequence batched scheduler (Phase 2). Currently a bit-identical
    /// loop over per-seq decode; swaps to a single batched forward in Phase 1b.
    pub fn decode_step_batch(
        &mut self,
        seq_ids: &[u64],
        last_tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<(u32, usize)>> {
        self.runner
            .decode_step_batch(seq_ids, last_tokens, positions)
    }

    /// Drains the per-step `(forward_ms, tail_ms)` timing log captured by the
    /// native runner when `LUMEN_NATIVE_TIMING=1` was set at backend
    /// construction. Returns `None` for non-native runners or when the env was
    /// not set. Subsequent calls return an empty `Vec` until the next decode.
    pub fn take_native_decode_timing_log(&mut self) -> Option<Vec<(f64, f64)>> {
        self.runner.take_native_decode_timing_log()
    }

    /// Drains the per-step layer-kind breakdown (`embed`, `full_attn`,
    /// `linear_attn`, `moe`, `lm_head`) captured by the native runner when
    /// `LUMEN_NATIVE_TIMING=1` was set. Aligned 1:1 with
    /// `take_native_decode_timing_log()`. Returns `None` for non-native
    /// runners or when the env was not set.
    pub fn take_native_decode_fine_timing_log(&mut self) -> Option<Vec<FineTimings>> {
        self.runner.take_native_decode_fine_timing_log()
    }

    pub fn remove_seq(&mut self, seq_id: u64) -> Result<()> {
        self.runner.remove_seq(seq_id)
    }

    pub fn runner_extend(&mut self, seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
        self.runner.extend(seq_id, tokens)
    }

    /// One-shot batched forward of `tokens` at the seq's current cache state.
    /// Returns per-row argmax + max-abs logit. State advances by `tokens.len()`
    /// — caller is responsible for cleanup. Used by Track A2 drift baseline.
    pub fn forward_probe(&mut self, seq_id: u64, tokens: &[u32]) -> Result<ProbeRows> {
        self.runner.forward_probe(seq_id, tokens)
    }

    /// Native-only prefill that captures the post-MLP residual at each target
    /// layer for DFlash cross-attn ctx (D5a). Returns `(next_token, position,
    /// hiddens)` where `hiddens[i]` has shape `[1, prompt_len, hidden]` for
    /// layer `capture_layer_ids[i]`. The caller typically follows with
    /// `mlx_rs::ops::concatenate_axis(&hiddens, -1)` to build the
    /// `target_hidden` tensor expected by the DFlash draft (matches the
    /// `fc` weight layout `[len(target_layer_ids) * hidden, hidden]`).
    #[cfg(feature = "mlx-native")]
    pub fn prefill_with_capture(
        &mut self,
        seq_id: u64,
        tokens: &[u32],
        capture_layer_ids: &[usize],
    ) -> Result<(u32, usize, Vec<mlx_rs::Array>)> {
        self.runner
            .prefill_with_capture(seq_id, tokens, capture_layer_ids)
    }

    /// Install a loaded Qwen3.5/3.6 MTP drafter block. After enable, callers may use
    /// [`Self::qwen35_mtp_step`] to advance one speculative cycle. Phase 2
    /// S3 surface — gating + opt-in env lives in the upper engine.
    #[cfg(feature = "mlx-native")]
    pub fn enable_qwen35_mtp(&mut self, block: crate::qwen3_5_mtp::Qwen35MtpBlock) -> Result<()> {
        self.runner.enable_qwen35_mtp(block)
    }

    /// True once an MTP drafter has been installed on this backend.
    #[cfg(feature = "mlx-native")]
    pub fn qwen35_mtp_enabled(&self) -> bool {
        self.runner.qwen35_mtp_enabled()
    }

    /// Advance one MTP speculative cycle. See `qwen3_5_moe::mtp_step` for
    /// the Step A-E contract. Returns the committed token list (length
    /// `1 + n_accepted + 1`); the LAST element must be fed as
    /// `committed_token` to the next call.
    #[cfg(feature = "mlx-native")]
    pub fn qwen35_mtp_step(
        &mut self,
        seq_id: u64,
        committed_token: u32,
        n_draft: usize,
        sampling: &lumen_core::sampling::SamplingConfig,
    ) -> Result<crate::qwen3_5_moe::MtpStepOutput> {
        self.runner
            .qwen35_mtp_step(seq_id, committed_token, n_draft, sampling)
    }

    /// Env-driven MTP auto-enable hook called at the end of `load()`.
    /// Triggered by `LUMEN_QWEN35_MTP=1`. Resolves the HF-original snapshot
    /// directory holding the bf16 `mtp.*` tensors from
    /// `LUMEN_QWEN35_HF_ORIGINAL` (required when MTP is enabled), derives the
    /// head shape (Dense vs MoE, dims) from the trunk's own `config.json` via
    /// [`crate::qwen3_5_mtp::mtp_shape_from_text_config`], loads the block via
    /// `load_block_from_hf` (AFFINE4 group_size=64), and
    /// installs it through `enable_qwen35_mtp`. Returns `Err` only when the
    /// user-facing config is broken (env present but path missing / invalid
    /// dims / dtype) — propagated by the caller as a non-fatal warning so
    /// the server boots even if MTP weights are absent.
    #[cfg(feature = "mlx-native")]
    fn try_enable_qwen35_mtp_from_env(&mut self) -> Result<()> {
        // Flash-Next has its own draft head (`qwen4_exp`'s, loaded with the model); the Qwen3.5
        // block does not apply to it.
        if matches!(self.runner, RunnerImpl::Qwen4Exp(_)) {
            return Ok(());
        }
        // `LUMEN_QWEN35_MTP`: "0"/"false" hard-disables; "1"/"true" forces on
        // (errors loudly if prerequisites missing); UNSET = AUTO — enable when
        // the loaded model ships a self-contained MTP head. This makes self-contained MTPLX repos "just work"
        // (17.5 tok/s) without any env vars; the escape hatch is MTP=0.
        let env_val = std::env::var("LUMEN_QWEN35_MTP").ok();
        let explicit_off = env_val
            .as_deref()
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        if explicit_off {
            return Ok(());
        }
        let explicit_on = env_val
            .as_deref()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        // Resolve the dir holding the MTP head.
        // * Explicit `LUMEN_QWEN35_HF_ORIGINAL` is honored ONLY under explicit
        //   opt-in (`MTP=1`). A bare HF_ORIGINAL without opt-in (e.g. a bench
        //   harness that manages MTP itself) must NOT auto-trigger enable.
        // * Otherwise (auto mode) default to the loaded model dir and require a
        //   self-contained `mtp/weights.safetensors` head.
        let hf_path: std::path::PathBuf = match std::env::var("LUMEN_QWEN35_HF_ORIGINAL") {
            Ok(d) => {
                if !explicit_on {
                    return Ok(());
                }
                let p = std::path::PathBuf::from(&d);
                if !p.is_dir() {
                    return Err(anyhow!("LUMEN_QWEN35_HF_ORIGINAL `{d}` is not a directory"));
                }
                p
            }
            Err(_) => match crate::runner_native::resolve_model_dir(&self.model_id) {
                Ok(dir) if model_has_mtp_head(&dir) => dir,
                _ => {
                    if explicit_on {
                        return Err(anyhow!(
                            "LUMEN_QWEN35_MTP=1 requires LUMEN_QWEN35_HF_ORIGINAL to point at a \
                             snapshot holding `mtp.*` tensors, or a model dir carrying \
                             `mtp/weights.safetensors`"
                        ));
                    }
                    // Auto mode: model has no self-contained MTP head → run the
                    // baseline decode path unchanged.
                    return Ok(());
                }
            },
        };
        // Head shape comes from the TRUNK's own config.json, not from the model
        // id. The previous rule tested the id for `"qwen3.6" | "qwen3_5"` (the
        // server's `is_qwen3_5_dense` spelling) and fell through to the 35B-A3B
        // MoE shape for anything else — so a Qwen3.8 repo, whose trunk is the
        // same 27B dense architecture, silently asked for hidden=2048 + MoE and
        // failed at load. Every value those two branches hardcoded is already
        // parsed here.
        let trunk_dir = crate::runner_native::resolve_model_dir(&self.model_id)
            .with_context(|| format!("resolve trunk dir for MTP dims ({})", self.model_id))?;
        let trunk_cfg =
            crate::qwen35_config::NativeModelConfig::load(&trunk_dir.join("config.json"))
                .with_context(|| {
                    format!(
                        "read trunk config.json for MTP dims ({})",
                        trunk_dir.display()
                    )
                })?;
        let (dims, mlp_cfg) =
            crate::qwen3_5_mtp::mtp_shape_from_text_config(&trunk_cfg.text_config)?;
        let label = match mlp_cfg {
            crate::qwen3_5_mtp::MtpMlpConfig::Dense { .. } => "Dense",
            crate::qwen3_5_mtp::MtpMlpConfig::Moe(_) => "MoE",
        };
        // A MoE head is loaded only on request. Qwen3.6-35B-A3B-MTPLX, M3 Max, greedy: a K=1
        // cycle took 18 ms for 1.45 tokens (acceptance 0.45), against the pipelined decode's 9 ms
        // a token, and its two-token verify runs the experts through `gather_qmm`, whose low bits
        // depend on the token count, so the text drifts from the plain decode's.
        if matches!(mlp_cfg, crate::qwen3_5_mtp::MtpMlpConfig::Moe(_)) && !explicit_on {
            eprintln!(
                "[mlx] qwen3.5 MTP head found but left off: a MoE head is slower than the plain \
                 decode and not exact (LUMEN_QWEN35_MTP=1 loads it)"
            );
            return Ok(());
        }
        let label = format!(
            "{label} hidden={} heads={}/{} head_dim={}",
            dims.hidden_size, dims.num_attention_heads, dims.num_key_value_heads, dims.head_dim
        );
        let quant = crate::qwen3_5_mtp::MtpLoadQuant::Affine4 { group_size: 64 };
        let t0 = std::time::Instant::now();
        let block = crate::qwen3_5_mtp::load_block_from_hf(&hf_path, dims, mlp_cfg, quant)
            .with_context(|| format!("load_block_from_hf({})", hf_path.display()))?;
        self.enable_qwen35_mtp(block)?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[mlx] qwen3.5 MTP ENABLED ({label}, AFFINE4 gs=64) in {dt:.0}ms");
        Ok(())
    }

    /// OPT-IN draft-model speculative decode auto-load. No-op unless
    /// `LUMEN_MLX_DRAFT_MODEL` is set. Loads a *separate* `NativeMlxRunner`
    /// holding the draft model + its own seq/KV state, then verifies the draft
    /// tokenizer vocab matches the target. On any failure or mismatch we log
    /// and leave `self.draft = None` (baseline decode runs unchanged — never
    /// crash). Honored only when the target itself runs on the native runner;
    /// the draft loop reuses native-only primitives (`forward_probe`,
    /// `snapshot_state`, `restore_state`).
    ///
    /// `target_vocab` is the already-loaded target's vocab size.
    #[cfg(feature = "mlx-native")]
    fn try_load_draft_model_from_env(&mut self, target_vocab: usize) {
        let Some(cfg) = spec_decode::read_draft_config() else {
            return; // LUMEN_MLX_DRAFT_MODEL unset → feature OFF.
        };
        let t0 = std::time::Instant::now();
        let mut runner = match NativeMlxRunner::new() {
            Ok(r) => r,
            Err(err) => {
                eprintln!("[mlx-draft] draft runner init failed: {err} — draft DISABLED");
                return;
            }
        };
        let info = match runner.load(&cfg.model) {
            Ok(info) => info,
            Err(err) => {
                eprintln!(
                    "[mlx-draft] draft model `{}` load failed: {err} — draft DISABLED",
                    cfg.model
                );
                return;
            }
        };
        // VERIFY vocab compatibility: argmax-only verify compares token ids
        // across the two models, so their vocabularies MUST line up.
        if info.vocab_size != target_vocab {
            eprintln!(
                "[mlx-draft] draft vocab {} != target vocab {} — draft DISABLED \
                 (incompatible tokenizers)",
                info.vocab_size, target_vocab
            );
            return;
        }
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[mlx-draft] draft model `{}` loaded (vocab={} n_max={} p_min={:.3}) in {dt:.0}ms — \
             greedy spec-decode ENABLED",
            cfg.model, info.vocab_size, cfg.n_max, cfg.p_min
        );
        self.draft = Some(DraftRunner {
            runner,
            cfg,
            eos_tokens: info.eos_tokens,
        });
    }

    /// True when the OPT-IN draft-model spec path is loaded and usable.
    #[cfg(feature = "mlx-native")]
    fn draft_enabled(&self) -> bool {
        self.draft.is_some()
    }

    /// OPT-IN greedy draft-model speculative decode (mirrors the llama.cpp
    /// greedy draft-model spec). ARGMAX-ONLY verify — engaged only for greedy
    /// requests (the Qwen3.5 family streaming path is greedy by construction;
    /// the dispatcher discards `temperature`/`top_p` before reaching here, so
    /// every call on this path is greedy). If a sampled request ever reaches
    /// this function it would still be greedy here, but the wiring gates on the
    /// greedy precondition explicitly.
    ///
    /// Per step:
    ///   PROPOSE: greedy-roll the draft `n_max` tokens via `draft.decode_step`
    ///            (autoregressive). `p_min` gating is a documented no-op for
    ///            now (see `DraftConfig::p_min`).
    ///   VERIFY:  `target.forward_probe(seq, &draft_tokens)` → K argmax rows in
    ///            ONE target forward.
    ///   ACCEPT:  longest prefix where `probe.row_argmaxes[i] == draft[i]`.
    ///            On full match, append the bonus `row_argmaxes[n]`. On partial,
    ///            `restore_state` the target to before the verify forward and
    ///            commit only the accepted prefix + the corrective
    ///            `row_argmaxes[n_acc]`. The draft KV is kept in lockstep by
    ///            re-anchoring it to the accepted tokens via `extend`.
    #[cfg(feature = "mlx-native")]
    fn chat_streaming_spec_draft<F>(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        mut on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        let (n_max, draft_eos) = {
            let d = self
                .draft
                .as_ref()
                .ok_or_else(|| anyhow!("chat_streaming_spec_draft: draft not loaded"))?;
            (d.cfg.n_max, d.eos_tokens.clone())
        };

        let prompt_ids = self.build_chat_input(messages, thinking, effort)?;
        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }

        // Prefill BOTH models with the same prompt. Use a dedicated seq id for
        // the draft so its KV state is fully isolated from the target's.
        let draft_seq_id: u64 = seq_id;
        let t_prefill = std::time::Instant::now();
        let (mut t_pred, mut pos) = self.prefill(seq_id, &prompt_ids)?;
        // Draft prefill — its predicted next token is ignored; the draft is
        // re-driven from the committed tokens each step.
        {
            let d = self.draft.as_mut().expect("draft present");
            d.runner.prefill(draft_seq_id, &prompt_ids)?;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[mlx-draft] seq {seq_id} prefill: {} tokens in {prefill_ms:.0}ms (n_max={n_max}) -> tok={t_pred}",
            prompt_ids.len(),
        );

        let mut generated: Vec<u32> = Vec::new();
        let mut detok = StreamDetok::whole();
        let mut n_attempts: u64 = 0;
        let mut n_accept_tokens: u64 = 0;
        let mut n_verify_tokens: u64 = 0;

        let t_decode = std::time::Instant::now();
        // `step` counts emitted tokens against `max_new_tokens`. Helper macro
        // emits a committed token (decode + on_token) and checks EOS / budget.
        // Returns true when the loop should terminate.
        let mut step: usize = 0;
        let mut should_stop = false;

        // Commit-and-emit closure-free helper kept inline to satisfy the
        // borrow checker (mutably borrows self for `decode`).
        macro_rules! emit_committed {
            ($tok:expr) => {{
                let tok = $tok;
                generated.push(tok);
                crate::output_counter::record();
                if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                    on_token(&fresh);
                }
                step += 1;
                if self.eos_tokens.contains(&tok) || step >= max_new_tokens {
                    should_stop = true;
                }
            }};
        }

        while step < max_new_tokens && !should_stop {
            // ── PROPOSE: roll the draft n_max tokens. The draft must FIRST
            // consume the target's committed token (`t_pred`) so its KV is at
            // the same logical offset as the target before it predicts. We feed
            // `t_pred` then take the draft's own argmax chain.
            n_attempts += 1;
            let mut draft_tokens: Vec<u32> = Vec::with_capacity(n_max);
            {
                let d = self.draft.as_mut().expect("draft present");
                // Step the draft on the just-committed target token to align
                // its KV, getting the draft's first proposal d_0.
                let (mut d_next, _dpos) = d.runner.decode_step(draft_seq_id, t_pred, 0)?;
                draft_tokens.push(d_next);
                // Continue greedily for the remaining n_max-1 tokens.
                for _ in 1..n_max {
                    // p_min gating (LUMEN_MLX_DRAFT_PMIN): decode_step returns
                    // argmax-only (no probability), so probability-based early
                    // stop is a TODO(hardware-verify). With the default
                    // p_min=0.0 the full n_max chain is proposed.
                    if draft_eos.contains(&d_next) {
                        break; // draft hit its own EOS — stop proposing.
                    }
                    let (n, _p) = d.runner.decode_step(draft_seq_id, d_next, 0)?;
                    d_next = n;
                    draft_tokens.push(d_next);
                }
            }

            if draft_tokens.is_empty() {
                // Degenerate: no proposal. Fall back to a single target step.
                emit_committed!(t_pred);
                if should_stop {
                    break;
                }
                let (next, new_pos) = self.decode_step(seq_id, t_pred, pos)?;
                t_pred = next;
                pos = new_pos;
                continue;
            }

            // ── VERIFY: snapshot the target, then run ONE batched forward over
            // the draft tokens. row_argmaxes[i] = the target's greedy next
            // token *conditioned on the cache + draft[0..=i]*.
            let snap = self.snapshot_state(seq_id)?;
            let probe = self.forward_probe(seq_id, &draft_tokens)?;
            n_verify_tokens += draft_tokens.len() as u64;
            let rows = &probe.row_argmaxes;
            if rows.len() != draft_tokens.len() {
                self.restore_state(seq_id, snap).ok();
                return Err(anyhow!(
                    "draft verify returned {} rows for {} draft tokens",
                    rows.len(),
                    draft_tokens.len()
                ));
            }

            // ── ACCEPT: the target's true next token at offset M is `t_pred`
            // (known from the prior step). Accept draft[i] iff it equals the
            // target's prediction at that position. Position 0's target pred is
            // `t_pred`; position i>0's is rows[i-1].
            let mut n_acc = 0usize;
            while n_acc < draft_tokens.len() {
                let target_pred = if n_acc == 0 { t_pred } else { rows[n_acc - 1] };
                if draft_tokens[n_acc] == target_pred {
                    n_acc += 1;
                } else {
                    break;
                }
            }

            // Corrective token = the target's prediction at the first rejected
            // position (= t_pred when n_acc==0, else rows[n_acc-1]). On full
            // accept this is rows[len-1] = the bonus token.
            let corrective = if n_acc == 0 { t_pred } else { rows[n_acc - 1] };
            n_accept_tokens += n_acc as u64;

            // Roll the TARGET cache to exactly `n_acc` accepted draft tokens.
            // forward_probe advanced the cache by the full draft length; restore
            // then re-feed only the accepted prefix.
            pos = self.restore_state(seq_id, snap)?;
            if n_acc > 0 {
                // extend re-consumes the accepted draft tokens into the cache;
                // its returned next-token prediction is the target's pred after
                // the accepted prefix == `corrective` (rows[n_acc-1]) and we
                // commit that as the corrective.
                let (_n, new_pos) = self.runner.extend(seq_id, &draft_tokens[..n_acc])?;
                pos = new_pos;
            }

            // Commit accepted draft prefix + the corrective token.
            for i in 0..n_acc {
                emit_committed!(draft_tokens[i]);
                if should_stop {
                    break;
                }
            }
            if should_stop {
                break;
            }
            emit_committed!(corrective);
            if should_stop {
                break;
            }

            // Re-anchor the DRAFT KV to the committed tokens. The draft already
            // consumed `t_pred` + its own proposed chain during PROPOSE; that
            // chain diverged past `n_acc`. Simplest correct fix: roll the draft
            // forward over the corrective token so both models share the same
            // logical suffix for the next round. Because the draft consumed the
            // *full* proposed chain (not just the accepted prefix), we re-prime
            // it from the corrective token; the next PROPOSE will feed it the
            // next committed `t_pred`. Mild KV drift on the draft is acceptable
            // (the draft is only a speculator; the target verify is the source
            // of truth). TODO(hardware-verify): tighten draft KV rollback to
            // exactly the accepted prefix if accept-rate suffers.
            {
                let d = self.draft.as_mut().expect("draft present");
                let _ = d.runner.decode_step(draft_seq_id, corrective, 0)?;
            }

            // Advance the target to get the next `t_pred` after the corrective.
            // The target cache is currently at M + n_acc (extend) and has NOT
            // consumed `corrective`. Feed it via decode_step.
            let (next, new_pos) = self.decode_step(seq_id, corrective, pos)?;
            t_pred = next;
            pos = new_pos;
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let n_gen = generated.len();
        let accept_rate = if n_verify_tokens > 0 {
            n_accept_tokens as f64 / n_verify_tokens as f64
        } else {
            0.0
        };
        eprintln!(
            "[mlx-draft] seq {seq_id} done: {n_gen} tokens in {decode_ms:.0}ms ({:.1} tok/s) \
             attempts={n_attempts} accepted={n_accept_tokens}/{n_verify_tokens} (rate={accept_rate:.2})",
            n_gen as f64 / (decode_ms / 1000.0)
        );
        let out = self.decode(&generated).unwrap_or_default();
        self.remove_seq(seq_id).ok();
        // Free the draft's seq/KV state too.
        if let Some(d) = self.draft.as_mut() {
            d.runner.remove_seq(draft_seq_id).ok();
        }
        self.note_stop(&generated, max_new_tokens);
        Ok(out)
    }

    /// Capture the seq's per-layer cache state. Returns an opaque snapshot id.
    /// Snapshot is consumed by `restore_state` (one-shot) or freed by
    /// `release_snapshot`. Used by spec-decode partial-accept rollback.
    pub fn snapshot_state(&mut self, seq_id: u64) -> Result<u64> {
        self.runner.snapshot_state(seq_id)
    }

    /// Roll back the seq's cache to a previously captured snapshot. Returns
    /// the position the seq is at after restoration. Snapshot is consumed.
    pub fn restore_state(&mut self, seq_id: u64, snapshot_id: u64) -> Result<usize> {
        self.runner.restore_state(seq_id, snapshot_id)
    }

    /// Free a snapshot without restoring (e.g., when spec verify fully accepts
    /// and rollback isn't needed).
    pub fn release_snapshot(&mut self, snapshot_id: u64) -> Result<()> {
        self.runner.release_snapshot(snapshot_id)
    }

    /// Capture a deep-copy snapshot of the seq's cache state. Unlike
    /// `snapshot_state`, the snapshot is independent (does not alias the
    /// source seq's state) so it can seed a fresh seq via
    /// `fork_from_snapshot`. The master snapshot is *reusable* across many
    /// forks until released. Used by Track A1 prefix caching.
    /// Returns `(snapshot_id, position)`.
    pub fn snapshot_state_deep(&mut self, seq_id: u64) -> Result<(u64, usize)> {
        self.runner.snapshot_state_deep(seq_id)
    }

    /// Initialize a fresh seq `dst_seq_id` whose cache is cloned from a deep
    /// snapshot. Snapshot is *not* consumed; the caller can fork the same
    /// master snapshot into many destination seqs (each independent of the
    /// others and of the source). Returns the dst seq's starting position.
    pub fn fork_from_snapshot(&mut self, snapshot_id: u64, dst_seq_id: u64) -> Result<usize> {
        self.runner.fork_from_snapshot(snapshot_id, dst_seq_id)
    }

    /// Encode `text` as written: an added token spelled anywhere in it is that
    /// control token. For text that is the caller's on purpose — a raw
    /// `/v1/completions` prompt, a template's generation header. A rendered
    /// chat prompt goes through [`Self::encode_prompt`].
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("tokenizer not loaded"))?;
        tok.encode(text, true)
            .map_err(|e| anyhow!("tokenizer encode: {e}"))
    }

    /// Encode a rendered chat prompt: the template's added tokens as control
    /// tokens, what the client sent as ordinary text (see
    /// [`TextTokenizer::encode_prompt`]). Qwen's post-processor adds no ids, so
    /// this is [`Self::encode`] for a prompt whose client text spells no added
    /// token.
    fn encode_prompt(&self, prompt: &PromptText) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("tokenizer not loaded"))?;
        tok.encode_prompt(prompt)
            .map_err(|e| anyhow!("tokenizer encode: {e}"))
    }

    /// Encode WITHOUT special tokens — for injecting literal control text
    /// (e.g. forced `<parameter=KEY>` openers) into the decode stream, where
    /// an auto-prepended BOS/EOS would corrupt the running KV sequence.
    fn encode_raw(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("tokenizer not loaded"))?;
        tok.encode(text, false)
            .map_err(|e| anyhow!("tokenizer encode_raw: {e}"))
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| anyhow!("tokenizer not loaded"))?;
        let decode = |ids: &[u32]| {
            tok.decode(ids, true)
                .map_err(|e| anyhow!("tokenizer decode: {e}"))
        };
        if !self.qwen4_chat {
            return decode(tokens);
        }
        // Qwen4 marks the four parser delimiters as special too. Keep them
        // while still suppressing EOS and all other special tokens.
        let mut text = String::new();
        let mut start = 0;
        for (i, &id) in tokens.iter().enumerate() {
            if let Some(marker) = self.tool_markers.marker(id) {
                if start < i {
                    text.push_str(&decode(&tokens[start..i])?);
                }
                text.push_str(marker.text());
                start = i + 1;
            }
        }
        if start == 0 {
            return decode(tokens);
        }
        if start < tokens.len() {
            text.push_str(&decode(&tokens[start..])?);
        }
        Ok(text)
    }

    /// Cumulative tokenizer work for this model; `None` when the tokenizer
    /// failed to load (encode is disabled then too).
    pub fn tokenize_stats(&self) -> Option<std::sync::Arc<TokenizeStats>> {
        self.tokenizer.as_ref().map(|t| t.stats().clone())
    }

    /// [`Self::build_chat_input`] with inline images.
    ///
    /// Returns the prompt ids alongside the prepared images in prompt order —
    /// the pairing `prefill_with_images` relies on.
    ///
    /// The rendered text carries one `<|image_pad|>` per image; the expansion
    /// to one placeholder per merged token happens after tokenization, so the
    /// counts stay exact regardless of how the tokenizer would have handled a
    /// long repeated literal.
    ///
    /// Images are placed at the **start** of their turn, before that message's
    /// text: the flattened `(role, content)` shape has already lost where each
    /// content part sat, and image-then-question is what essentially every
    /// vision client sends.
    #[cfg(feature = "mlx-native")]
    pub fn build_chat_input_with_images(
        &self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
        thinking: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(Vec<u32>, Vec<crate::qwen36_vision::PreparedImage>)> {
        let attached = self.attach_image_blocks(messages, images)?;
        let prompt = if self.qwen4_chat {
            qwen4_chat::render_with_images(
                PromptSource::Flat(messages),
                &attached.per_message,
                thinking,
                &[],
                effort,
            )?
        } else {
            format_qwen3_chat(
                messages,
                &attached.per_message,
                thinking,
                effort,
                self.preserves_thinking_on_replay,
            )
        };
        let ids = self.encode_prompt(&prompt)?;
        let ids = self.expand_image_placeholders(&ids, &attached.counts)?;
        Ok((ids, attached.prepared))
    }

    /// Decode every attached image, returning how many lead each message
    /// together with the prepared images and their token counts **in prompt
    /// order**.
    ///
    /// Prompt order is the contract: `prefill_with_images` pairs the k-th
    /// placeholder run with the k-th prepared image, and
    /// [`expand_image_placeholders`](Self::expand_image_placeholders) sizes the
    /// k-th run from `counts[k]`. Iterating messages in order, with each
    /// message's blocks ahead of its text, is what keeps all three in step.
    #[cfg(feature = "mlx-native")]
    fn attach_image_blocks(
        &self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
    ) -> Result<AttachedImages> {
        let mut out = AttachedImages {
            per_message: Vec::with_capacity(messages.len()),
            prepared: Vec::new(),
            counts: Vec::new(),
        };
        for i in 0..messages.len() {
            let attached = images.get(i).map(Vec::as_slice).unwrap_or(&[]);
            for bytes in attached {
                let p = self.runner.prepare_image(bytes)?;
                out.counts.push(p.num_tokens);
                out.prepared.push(p);
            }
            out.per_message.push(attached.len());
        }
        Ok(out)
    }

    /// Blow each single `<|image_pad|>` token up to the run of placeholder rows
    /// its image will occupy.
    ///
    /// Done on token ids rather than on the rendered text so the counts stay
    /// exact no matter how the tokenizer would have merged a long repeated
    /// literal.
    #[cfg(feature = "mlx-native")]
    fn expand_image_placeholders(&self, ids: &[u32], counts: &[usize]) -> Result<Vec<u32>> {
        let image_token = self
            .runner
            .image_token_id()
            .ok_or_else(|| anyhow!("config.json has no image_token_id"))?;
        crate::qwen36_vision::expand_image_placeholders(ids, image_token, counts)
            .map_err(|e| anyhow!("expand image placeholders: {e}"))
    }

    fn generation_header(&self, thinking: bool) -> &'static str {
        if self.qwen4_chat {
            qwen4_chat::header(thinking)
        } else {
            crate::qwen3_5_tools::qwen3_generation_header(thinking)
        }
    }

    fn tool_prompt(
        &self,
        source: PromptSource<'_, '_>,
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<PromptText> {
        if self.qwen4_chat {
            return qwen4_chat::render(source, thinking, tools, effort);
        }
        Ok(match source {
            PromptSource::Flat(messages) => crate::qwen3_5_tools::format_qwen3_chat_with_tools(
                messages, thinking, tools, effort,
            ),
            PromptSource::History(turns) => {
                crate::qwen3_5_tools::format_qwen3_chat_with_tools_from_history(
                    turns, thinking, tools, effort,
                )
            }
        })
    }

    pub fn build_chat_input(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<Vec<u32>> {
        if self.qwen4_chat {
            return self.encode_prompt(&qwen4_chat::render(
                PromptSource::Flat(messages),
                thinking,
                &[],
                effort,
            )?);
        }
        let prompt = format_qwen3_chat(
            messages,
            &[],
            thinking,
            effort,
            self.preserves_thinking_on_replay,
        );
        self.encode_prompt(&prompt)
    }

    /// Phase 2: tool-aware variant of `build_chat_input` that uses Qwen
    /// 3.6's nested-XML tool template. Returns the token ids AND the
    /// raw prefill string (which the caller must feed into the
    /// `Qwen35ResponseParser` before decoding so it starts in the
    /// correct state for Required/Tool(name) prefills).
    ///
    /// The ids are exactly [`Self::build_chat_input_with_tools_split`]'s:
    /// both encode `prompt + prefill` in one piece. Only the split's
    /// prefill-token suffix needs a second encode of the whole prompt, and no
    /// caller of this one reads it. The prompt-token count calls this once per
    /// request, so that second encode was pure cost at agentic sizes.
    pub fn build_chat_input_with_tools(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(Vec<u32>, String)> {
        let thinking = crate::qwen3_5_tools::opens_thinking(thinking, tool_choice);
        use crate::qwen3_5_tools::qwen35_tool_choice_prefill;
        let mut full = self.tool_prompt(PromptSource::Flat(messages), thinking, tools, effort)?;
        let prefill = qwen35_tool_choice_prefill(tool_choice);
        full.append(&prefill);
        Ok((self.encode_prompt(&full)?, prefill.into_string()))
    }

    /// Like [`build_chat_input_with_tools`] but also returns the exact trailing
    /// token ids that correspond to the appended `tool_choice` prefill suffix
    /// (computed as `full.len() - prompt_only.len()`). The Eager grammar path
    /// replays these through [`crate::grammar::Gemma4GrammarState::
    /// observe_prefill`] so the matcher's parse position lines up with what the
    /// model already has in context. Empty for Auto/None (no prefill).
    fn build_chat_input_with_tools_split(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(Vec<u32>, String, Vec<u32>)> {
        let thinking = crate::qwen3_5_tools::opens_thinking(thinking, tool_choice);
        use crate::qwen3_5_tools::qwen35_tool_choice_prefill;
        let prompt_only =
            self.tool_prompt(PromptSource::Flat(messages), thinking, tools, effort)?;
        let prefill = qwen35_tool_choice_prefill(tool_choice);
        let (ids, prefill_tokens) = self.encode_with_prefill_split(&prompt_only, &prefill)?;
        Ok((ids, prefill.into_string(), prefill_tokens))
    }

    /// [`build_chat_input_with_tools_split`](Self::build_chat_input_with_tools_split)
    /// with inline images.
    ///
    /// The two features compose because they touch different parts of the
    /// prompt: images add placeholder runs inside the message bodies, the tool
    /// template wraps everything and appends its `tool_choice` prefill at the
    /// very end. Ordering matters in one place — the prefill split is taken
    /// *before* the placeholders expand. Expansion only ever grows runs that
    /// sit ahead of the prefill, so the prefill's token ids are the same either
    /// way, but taking the split afterwards would compare a grown `ids` against
    /// an ungrown `prompt_ids` and report a spurious BPE desync.
    #[cfg(feature = "mlx-native")]
    fn build_chat_input_with_tools_and_images_split(
        &self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(
        Vec<u32>,
        String,
        Vec<u32>,
        Vec<crate::qwen36_vision::PreparedImage>,
    )> {
        let thinking = crate::qwen3_5_tools::opens_thinking(thinking, tool_choice);
        use crate::qwen3_5_tools::{
            format_qwen3_chat_with_tools_and_images, qwen35_tool_choice_prefill,
        };
        let attached = self.attach_image_blocks(messages, images)?;
        let prompt_only = if self.qwen4_chat {
            qwen4_chat::render_with_images(
                PromptSource::Flat(messages),
                &attached.per_message,
                thinking,
                tools,
                effort,
            )?
        } else {
            format_qwen3_chat_with_tools_and_images(
                messages,
                &attached.per_message,
                thinking,
                tools,
                effort,
            )
        };
        let prefill = qwen35_tool_choice_prefill(tool_choice);
        let (ids, prefill_tokens) = self.encode_with_prefill_split(&prompt_only, &prefill)?;
        let ids = self.expand_image_placeholders(&ids, &attached.counts)?;
        Ok((
            ids,
            prefill.into_string(),
            prefill_tokens,
            attached.prepared,
        ))
    }

    /// Encode `prompt_only + prefill` and isolate the prefill's trailing token
    /// ids by tokenizing `prompt_only` alone and taking the suffix of the
    /// combined ids. If the combined encoding doesn't extend the prompt-only
    /// encoding as a clean prefix (BPE re-merged across the join), the prefill
    /// token split is reported empty — the caller then skips `observe_prefill`
    /// and, for the Eager path, drops the grammar (a desynced matcher is worse
    /// than free sampling). The full `ids` are always exact.
    fn encode_with_prefill_split(
        &self,
        prompt_only: &PromptText,
        prefill: &PromptText,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let mut full = prompt_only.clone();
        full.append(prefill);
        let ids = self.encode_prompt(&full)?;
        if prefill.is_empty() {
            return Ok((ids, Vec::new()));
        }
        let prompt_ids = self.encode_prompt(prompt_only)?;
        // The split is valid only if the full encoding starts with the
        // prompt-only encoding (no cross-join BPE merge). Otherwise report no
        // clean prefill split.
        let prefill_tokens =
            if prompt_ids.len() <= ids.len() && ids[..prompt_ids.len()] == prompt_ids[..] {
                ids[prompt_ids.len()..].to_vec()
            } else {
                Vec::new()
            };
        Ok((ids, prefill_tokens))
    }

    /// Structured-history variant — used when the request carries
    /// prior assistant tool_calls or role:"tool" turns.
    ///
    /// Same ids as [`Self::build_chat_input_with_tools_from_history_split`]
    /// in one encode, for the same reason as
    /// [`Self::build_chat_input_with_tools`]: the prompt-token count is the
    /// caller, and it never reads the prefill split.
    pub fn build_chat_input_with_tools_from_history(
        &self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(Vec<u32>, String)> {
        let thinking = crate::qwen3_5_tools::opens_thinking(thinking, tool_choice);
        use crate::qwen3_5_tools::qwen35_tool_choice_prefill;
        let mut full = self.tool_prompt(PromptSource::History(turns), thinking, tools, effort)?;
        let prefill = qwen35_tool_choice_prefill(tool_choice);
        full.append(&prefill);
        Ok((self.encode_prompt(&full)?, prefill.into_string()))
    }

    /// `_split` variant of [`build_chat_input_with_tools_from_history`] —
    /// see [`build_chat_input_with_tools_split`] for the prefill-token contract.
    fn build_chat_input_with_tools_from_history_split(
        &self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(Vec<u32>, String, Vec<u32>)> {
        let thinking = crate::qwen3_5_tools::opens_thinking(thinking, tool_choice);
        use crate::qwen3_5_tools::qwen35_tool_choice_prefill;
        let prompt_only =
            self.tool_prompt(PromptSource::History(turns), thinking, tools, effort)?;
        let prefill = qwen35_tool_choice_prefill(tool_choice);
        let (ids, prefill_tokens) = self.encode_with_prefill_split(&prompt_only, &prefill)?;
        Ok((ids, prefill.into_string(), prefill_tokens))
    }

    /// [`build_chat_input_with_tools_from_history_split`](Self::build_chat_input_with_tools_from_history_split)
    /// with inline images, `images[i]` belonging to `turns[i]`.
    ///
    /// Only `User` turns can carry an image. That is a real restriction rather
    /// than a simplification: this renderer does not emit every turn's text
    /// verbatim — a leading `System` turn is folded into the `<tools>` block and
    /// an `Assistant` turn with tool calls may render no text at all — so a
    /// placeholder attached elsewhere could vanish or move, and the k-th
    /// placeholder run would then be spliced with the wrong image. Refusing is
    /// the only honest option; silently dropping the image is the failure mode
    /// this whole feature exists to avoid.
    #[cfg(feature = "mlx-native")]
    fn build_chat_input_with_tools_and_images_from_history_split(
        &self,
        turns: &[crate::chat_io::ChatTurn<'_>],
        images: &[Vec<Vec<u8>>],
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(
        Vec<u32>,
        String,
        Vec<u32>,
        Vec<crate::qwen36_vision::PreparedImage>,
    )> {
        let thinking = crate::qwen3_5_tools::opens_thinking(thinking, tool_choice);
        use crate::chat_io::ChatTurn;
        use crate::qwen3_5_tools::{
            format_qwen3_chat_with_tools_from_history_and_images, qwen35_tool_choice_prefill,
        };

        let mut per_turn = Vec::with_capacity(turns.len());
        let mut prepared = Vec::new();
        let mut counts = Vec::new();
        for (i, turn) in turns.iter().enumerate() {
            let attached = images.get(i).map(Vec::as_slice).unwrap_or(&[]);
            if !attached.is_empty() && !matches!(turn, ChatTurn::User(_)) {
                return Err(anyhow::Error::new(crate::chat_io::UnsupportedRequest(
                    "images can only be attached to a user message on the tool-calling path"
                        .to_string(),
                )));
            }
            for bytes in attached {
                let p = self.runner.prepare_image(bytes)?;
                counts.push(p.num_tokens);
                prepared.push(p);
            }
            per_turn.push(attached.len());
        }

        let prompt_only = if self.qwen4_chat {
            qwen4_chat::render_with_images(
                PromptSource::History(turns),
                &per_turn,
                thinking,
                tools,
                effort,
            )?
        } else {
            format_qwen3_chat_with_tools_from_history_and_images(
                turns, &per_turn, thinking, tools, effort,
            )
        };
        let prefill = qwen35_tool_choice_prefill(tool_choice);
        let (ids, prefill_tokens) = self.encode_with_prefill_split(&prompt_only, &prefill)?;
        let ids = self.expand_image_placeholders(&ids, &counts)?;
        Ok((ids, prefill.into_string(), prefill_tokens, prepared))
    }

    pub fn alloc_seq_id(&self) -> u64 {
        self.next_seq_id.fetch_add(1, Ordering::Relaxed)
    }

    /// A prefill of `prompt_tokens` against what the GPU keeps resident: the native runner's by
    /// [`crate::prefill_budget::PrefillPeakModel`], Flash-Next's by the memory plan it made at
    /// load. `None` where there is no prediction (the guard is off, an unknown working set).
    #[cfg(feature = "mlx-native")]
    pub fn prefill_peak(&self, prompt_tokens: usize) -> Option<PrefillPeak> {
        if !prefill_memory_guard::get() {
            return None;
        }
        let active = metal_memory::get_active_memory().ok()? as u64;
        runner_prefill_peak(
            &self.runner,
            self.weight_file_bytes,
            active,
            prompt_tokens,
            metal_memory::working_set_limit()? as u64,
        )
    }

    /// Without the native runner there is no prediction.
    #[cfg(not(feature = "mlx-native"))]
    pub fn prefill_peak(&self, _prompt_tokens: usize) -> Option<PrefillPeak> {
        None
    }

    /// What the GPU has in use, `None` when it cannot be read (and without the native runner, where
    /// nothing is measured and so nothing is let go of).
    fn active_memory() -> Option<u64> {
        #[cfg(feature = "mlx-native")]
        return metal_memory::get_active_memory().ok().map(|a| a as u64);
        #[cfg(not(feature = "mlx-native"))]
        None
    }

    /// One step of letting go of retained state (see the [`Sheddable`] impl), given what the GPU
    /// has in use. Both steps need letting go of everything beyond the weights to be able to cover
    /// `overage` ([`retained::could_cover`]): a prompt too large for the machine anyway does not
    /// cost the prefix cache or the sessions anything.
    fn shed_given(&mut self, how: Shed, overage: u64, active: Option<u64>) -> bool {
        let held = runner_held_bytes(&self.runner, self.weight_file_bytes);
        if !active.is_some_and(|a| retained::could_cover(overage, a, held)) {
            return false;
        }
        match how {
            Shed::OlderPoints => self.prefix_store.shed_coldest(&mut self.runner),
            Shed::Conversation => self.sessions.shed_least_recent(&mut self.runner),
        }
    }

    /// Effective model max context: `max_position_embeddings` lowered by
    /// `LUMEN_MAX_CTX` for the native Qwen3.5/3.6 runner, or the memory-planned
    /// context window for Flash-Next (`Qwen4Exp`).
    pub fn max_context(&self) -> Option<usize> {
        match &self.runner {
            RunnerImpl::Native(r) => r.max_context(),
            #[cfg(feature = "mlx-native")]
            RunnerImpl::Qwen4Exp(r) => Some(r.max_context()),
            #[cfg(test)]
            RunnerImpl::Scripted(_) => None,
        }
    }

    pub fn eos_tokens(&self) -> &[u32] {
        &self.eos_tokens
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Lazily build (and cache) the llguidance parser factory for this model's
    /// tokenizer. Returns `None` if the factory can't be built (no
    /// `tokenizer.json`, empty vocab table) — callers then skip grammar and
    /// sample unconstrained. The expensive construction (~10–50 ms) happens
    /// once; the `Arc` is cloned per request. WS-C #2.
    fn grammar_factory(&self) -> Option<std::sync::Arc<llguidance::ParserFactory>> {
        self.grammar_factory
            .get_or_init(|| {
                let Some(end) = crate::grammar::EndTokens::from_eos_ids(&self.eos_tokens) else {
                    eprintln!(
                        "[qwen35-backend] grammar factory: no end-of-sequence id \
                         (tools sample without grammar mask)"
                    );
                    return None;
                };
                self.grammar_factory_ending_on(end)
            })
            .clone()
    }

    fn grammar_factory_ending_on(
        &self,
        end: crate::grammar::EndTokens,
    ) -> Option<std::sync::Arc<llguidance::ParserFactory>> {
        match resolve_tokenizer_json_path(&self.model_id) {
            Ok(path) => match crate::grammar::shared_factory_from_tokenizer(&path, end) {
                Ok(f) => Some(f),
                Err(e) => {
                    eprintln!(
                        "[qwen35-backend] grammar factory unavailable \
                             (tools sample without grammar mask): {e:#}"
                    );
                    None
                }
            },
            Err(e) => {
                eprintln!(
                    "[qwen35-backend] grammar factory: tokenizer.json unresolved \
                         (tools sample without grammar mask): {e:#}"
                );
                None
            }
        }
    }

    /// Build a per-request Qwen 3.6 tool-call grammar state (WS-C #2) from the
    /// request's tool defs + `tool_choice`. Returns `None` (sample
    /// unconstrained) when: the grammar is disabled, there are no tools,
    /// `tool_choice=None`, the factory is unavailable, a named choice refers to
    /// an unknown tool, or the grammar fails to compile. Required/named build
    /// an **Eager** grammar (active from token 0) so a prefill-forced opener
    /// can't produce an empty-param body; `auto` builds a **Lazy** grammar
    /// (off until the model emits `<tool_call>`) when
    /// `LUMEN_QWEN_TOOL_GRAMMAR_AUTO` is on and the tokenizer has the opener as
    /// one id, or an Eager one with `LUMEN_QWEN35_TOOL_GRAMMAR_EAGER=1`.
    fn build_qwen35_tool_grammar(
        &self,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        calls: crate::grammar::ToolCalls,
    ) -> Option<crate::grammar::Gemma4GrammarState> {
        use crate::chat_io::ResolvedToolChoice;
        use crate::grammar::{Gemma4GrammarState, GrammarMode};

        // Grammar masking is only wired on the native MLX runner
        // (`decode_step_masked`); other backends can't apply the mask, so don't
        // build a grammar that would be inert.
        #[cfg(not(feature = "mlx-native"))]
        {
            let _ = (tools, tool_choice, calls);
            return None;
        }
        #[cfg(feature = "mlx-native")]
        {
            if !qwen35_tool_grammar_enabled() || tools.is_empty() {
                return None;
            }
            // tool_choice=None means "must not call a tool" — no grammar.
            let mode = match tool_choice {
                ResolvedToolChoice::None => return None,
                ResolvedToolChoice::Required | ResolvedToolChoice::Tool(_) => GrammarMode::Eager,
                ResolvedToolChoice::Auto => {
                    if qwen35_tool_grammar_eager_auto() {
                        GrammarMode::Eager
                    } else {
                        GrammarMode::Lazy
                    }
                }
            };
            // For a named choice, the grammar must include the named tool; if the
            // engine didn't already downgrade an unknown name to Auto, skip rather
            // than build a grammar that can never match.
            if let ResolvedToolChoice::Tool(name) = tool_choice
                && !tools.iter().any(|t| t.name == *name)
            {
                eprintln!(
                    "[qwen35-backend] tool grammar skipped: tool_choice names unknown tool {name:?}"
                );
                return None;
            }
            let factory = self.grammar_factory()?;
            // Convert the borrowed ToolDefs into the OpenAI-style `tools` JSON the
            // grammar builder consumes (`{"type":"function","function":{...}}`).
            let tools_json: Vec<serde_json::Value> = tools
                .iter()
                .map(|t| {
                    let mut func = serde_json::Map::new();
                    func.insert("name".into(), serde_json::Value::String(t.name.to_string()));
                    if let Some(p) = t.parameters {
                        func.insert("parameters".into(), p.clone());
                    }
                    serde_json::json!({ "type": "function", "function": func })
                })
                .collect();
            // What wakes a lazy grammar. Without it the grammar never
            // activates, so it is not built: the log would claim a grammar
            // that constrains nothing.
            let opener = self
                .tool_markers
                .id(crate::qwen3_5_tools::QwenMarker::ToolCallOpen);
            let trigger = match mode {
                // Active from the first step; there is nothing to wake.
                GrammarMode::Eager => None,
                GrammarMode::Lazy if qwen_tool_grammar_auto::get() && opener.is_some() => opener,
                GrammarMode::Lazy => return None,
            };
            let t = std::time::Instant::now();
            match Gemma4GrammarState::new_qwen35_xml(factory, &tools_json, mode, trigger, calls) {
                Ok(state) => {
                    eprintln!(
                        "[qwen35-backend] tool grammar for {} tool(s) (mode={mode:?}, \
                         trigger={trigger:?}, calls={calls:?}) built in {:.2} ms",
                        tools.len(),
                        t.elapsed().as_secs_f64() * 1000.0
                    );
                    Some(state)
                }
                Err(e) => {
                    eprintln!("[qwen35-backend] tool grammar build failed (sampling free): {e:#}");
                    None
                }
            }
        }
    }

    /// Build a per-request `response_format` (JSON-schema) grammar for Qwen 3.6
    /// (WS-F #1). Returns `None` (decode free text — the server still trims to
    /// the first JSON value) when the response-format grammar is disabled, the
    /// factory is unavailable, or the schema fails to compile into an
    /// llguidance grammar.
    ///
    /// The grammar is model-agnostic ([`Gemma4GrammarState::new_json_schema`] —
    /// the factory is built from *this* model's `tokenizer.json`) and **Eager**:
    /// unlike a tool call there is no opener token to lazily trigger on, so the
    /// JSON constraint must be live from the very first decode step (the whole
    /// assistant message must be the JSON value).
    fn build_qwen35_response_format_grammar(
        &self,
        schema: &serde_json::Value,
    ) -> Option<crate::grammar::Gemma4GrammarState> {
        use crate::grammar::{Gemma4GrammarState, GrammarMode};

        // Grammar masking is only wired on the native MLX runner
        // (`decode_step_masked`); other backends can't apply the mask.
        #[cfg(not(feature = "mlx-native"))]
        {
            let _ = schema;
            return None;
        }
        #[cfg(feature = "mlx-native")]
        {
            if !qwen35_response_format_enabled() {
                return None;
            }
            let factory = self.grammar_factory()?;
            match Gemma4GrammarState::new_json_schema(factory, schema, GrammarMode::Eager) {
                Ok(state) => {
                    eprintln!("[qwen35-backend] response_format grammar active (json_schema)");
                    Some(state)
                }
                Err(e) => {
                    eprintln!(
                        "[qwen35-backend] response_format grammar build failed \
                         (sampling free): {e:#}"
                    );
                    None
                }
            }
        }
    }

    /// Shared decode loop for the `response_format` (JSON-schema) entry points.
    /// Drives an Eager JSON-schema grammar over the **visible output channel**:
    /// the entire assistant message is constrained to be a single schema-shaped
    /// JSON value. Used by the flat-message and structured-history chat paths
    /// (streaming + non-streaming) — `on_token` receives each visible text
    /// fragment so streaming clients see the JSON build up incrementally.
    ///
    /// SSM safety: every sampled token still flows through a normal forward;
    /// the grammar only masks the **host logits** AFTER the forward (via
    /// `decode_step_masked`), changing WHICH token is argmaxed, never skipping a
    /// forward or jumping tokens — so the conv/SSM recurrent state of Qwen 3.6's
    /// ~75% linear-attn layers advances identically to an unconstrained decode.
    ///
    /// On grammar build failure (`grammar == None`) or a mid-decode matcher
    /// desync, this degrades to a plain greedy decode — the server-side
    /// first-JSON-value trim still yields a parseable object in the common case.
    #[allow(clippy::too_many_arguments)]
    fn chat_response_format_impl<F>(
        &mut self,
        prompt_ids: Vec<u32>,
        // Images to splice over the prompt's placeholder runs, in prompt order.
        // Empty for a text-only request, which then prefills byte-identically
        // to the pre-vision path.
        prepared_images: Vec<crate::qwen36_vision::PreparedImage>,
        grammar: Option<crate::grammar::Gemma4GrammarState>,
        max_new_tokens: usize,
        seq_id: u64,
        mut on_token: F,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(&str) -> ControlFlow<()>,
    {
        use crate::chat_io::ParsedResponse;

        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }

        let mut grammar = grammar;
        #[cfg_attr(not(feature = "mlx-native"), allow(unused_variables))]
        let grammar_active_at_start = grammar.as_ref().is_some_and(|g| g.is_active());

        // ── First-token masking ──
        // For a free-form JSON `response_format` there is NO opener token to
        // prefill (unlike a tool call's `<tool_call>` block), so the VERY FIRST
        // generated token must already be grammar-masked (e.g. forced to `{`).
        // `prefill`'s `argmax_last_token` is unmasked, so when a grammar is
        // active we prefill `prompt_ids[..n-1]` and produce the first token via
        // a *masked* decode step on the final prompt token. The cache advance is
        // identical (N-1 prefill + 1 decode == N-token forward); the only
        // difference is the first token's logits get the JSON mask. When no
        // grammar is active we keep the plain single-shot prefill.
        let t_prefill = std::time::Instant::now();
        let (mut last, mut pos);
        #[cfg(feature = "mlx-native")]
        let mut first_masked = false;
        // Vision prompts prefill through the image-splicing path; the held-back
        // token is the tail of the assistant header, never a placeholder, so the
        // runs stay wholly inside the prefilled span either way.
        #[cfg(feature = "mlx-native")]
        macro_rules! prefill_span {
            ($ids:expr) => {
                if prepared_images.is_empty() {
                    self.prefill(seq_id, $ids)
                } else {
                    self.prefill_with_images(seq_id, $ids, &prepared_images)
                }
            };
        }
        #[cfg(feature = "mlx-native")]
        if grammar_active_at_start && prompt_ids.len() >= 2 {
            let split = prompt_ids.len() - 1;
            let (_pf, _pos0) = prefill_span!(&prompt_ids[..split])?;
            let final_tok = prompt_ids[split];
            let stepped = {
                let g = grammar.as_mut().expect("grammar active implies Some");
                self.decode_step_grammar(seq_id, final_tok, g)
            };
            let (n, p) = stepped?;
            last = n;
            pos = p;
            first_masked = true;
        } else {
            let (l, p) = prefill_span!(&prompt_ids)?;
            last = l;
            pos = p;
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            if !prepared_images.is_empty() {
                return Err(anyhow!(
                    "image input requires a build with the `mlx-native` feature"
                ));
            }
            let (l, p) = self.prefill(seq_id, &prompt_ids)?;
            last = l;
            pos = p;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[mlx] seq {seq_id} prefill-rf: {} tokens in {prefill_ms:.0}ms ({:.1} tok/s) -> tok={last}",
            prompt_ids.len(),
            prompt_ids.len() as f64 / (prefill_ms / 1000.0)
        );

        // Advance the matcher with the first token (`decode_step_masked` masks
        // but does NOT observe). When the token came from the masked decode
        // (`first_masked`) it's grammar-legal by construction so `observe`
        // succeeds; in the unmasked fallback path `observe` may reject it — drop
        // the grammar then (the server's first-JSON-value trim still recovers an
        // object).
        #[cfg(feature = "mlx-native")]
        let _ = first_masked;
        if let Some(g) = grammar.as_mut()
            && g.is_active()
            && let Err(e) = g.observe(last)
        {
            eprintln!(
                "[qwen35-backend] response_format grammar first-token observe \
                         desynced (dropping grammar, sampling free): {e:#}"
            );
            grammar = None;
        }

        let mut generated: Vec<u32> = vec![last];
        crate::output_counter::record();
        let mut detok = StreamDetok::tail();
        let mut halted = false;
        if let Some(text) = detok.next(&generated, |t| self.decode(t)) {
            halted = on_token(&text).is_break();
        }
        if halted || self.eos_tokens.contains(&last) {
            let out = self.decode(&generated).unwrap_or_default();
            self.remove_seq(seq_id).ok();
            return Ok(ParsedResponse {
                visible: out,
                reasoning: String::new(),
                tool_calls: Vec::new(),
                cut_call: false,
                stop: crate::chat_io::StopCause::EndOfTurn,
            });
        }

        let t_decode = std::time::Instant::now();
        let mut stuck = false;
        for step in 1..max_new_tokens {
            // Grammar-masked decode when active: same forward (KV + SSM state
            // advance identically), host logits masked before argmax, then the
            // sampled token fed back to the matcher.
            let grammar_active = grammar.as_ref().is_some_and(|g| g.is_active());
            let (next, new_pos) = if grammar_active {
                #[cfg(feature = "mlx-native")]
                {
                    let stepped = {
                        let g = grammar.as_mut().expect("grammar_active implies Some");
                        self.decode_step_grammar(seq_id, last, g)
                    };
                    let (next, new_pos) = stepped?;
                    let observe_err = grammar.as_mut().and_then(|g| g.observe(next).err());
                    if let Some(e) = observe_err {
                        eprintln!(
                            "[qwen35-backend] response_format grammar observe(sampled) \
                             desynced (dropping grammar): {e:#}"
                        );
                        grammar = None;
                    }
                    (next, new_pos)
                }
                #[cfg(not(feature = "mlx-native"))]
                {
                    self.decode_step(seq_id, last, pos)?
                }
            } else {
                self.decode_step_chained(seq_id, last, pos)?
            };
            last = next;
            pos = new_pos;
            generated.push(next);
            crate::output_counter::record();
            if let Some(text) = detok.next(&generated, |t| self.decode(t)) {
                // The caller has what it needs (the first complete JSON value):
                // the tokens after it would only be dropped.
                if on_token(&text).is_break() {
                    break;
                }
            }
            if self.eos_tokens.contains(&next) {
                eprintln!(
                    "[mlx] seq {seq_id} EOS-rf at step {step} ({:.1} tok/s)",
                    step as f64 / (t_decode.elapsed().as_secs_f64())
                );
                break;
            }
            stuck = self.stuck_in_a_loop(seq_id, &generated);
            if stuck {
                break;
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let n_gen = generated.len();
        eprintln!(
            "[mlx] seq {seq_id} done-rf: {n_gen} tokens in {decode_ms:.0}ms ({:.1} tok/s)",
            n_gen as f64 / (decode_ms / 1000.0)
        );
        let out = self.decode(&generated).unwrap_or_default();
        self.remove_seq(seq_id).ok();
        Ok(ParsedResponse {
            visible: out,
            reasoning: String::new(),
            tool_calls: Vec::new(),
            cut_call: false,
            // A loop leaves the JSON value open, so the reply is a cut one. The engine reports a
            // value that did close as finished whatever is said here: it trims the text to it.
            stop: if stuck {
                crate::chat_io::StopCause::MaxTokens
            } else {
                crate::chat_io::StopCause::after_decode(
                    &generated,
                    max_new_tokens,
                    &self.eos_tokens,
                )
            },
        })
    }

    /// `response_format` chat. Builds a JSON-schema grammar from `schema` and
    /// runs the masked decode loop, forwarding each visible JSON fragment to
    /// `on_token` (a non-streaming caller passes [`json_sink`]).
    ///
    /// A `History` source routes the turns through the tool-aware renderer (it
    /// is the only renderer that represents assistant.tool_calls / role:tool
    /// turns) with no tools.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chat_response_format<F>(
        &mut self,
        source: PromptSource<'_, '_>,
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        schema: &serde_json::Value,
        on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(&str) -> ControlFlow<()>,
    {
        let (prompt_ids, prepared) =
            self.build_response_format_input(source, images, thinking, effort)?;
        let grammar = self.build_qwen35_response_format_grammar(schema);
        self.chat_response_format_impl(
            prompt_ids,
            prepared,
            grammar,
            max_new_tokens,
            seq_id,
            on_token,
        )
    }

    /// Prompt for a `response_format` request, with or without images. Split
    /// out so the streaming and non-streaming entry points cannot drift on how
    /// the placeholder runs are built.
    ///
    /// A `History` source goes through the tool-aware renderer with no tools —
    /// it is the only one that can represent assistant `tool_calls` /
    /// `role:tool` turns — so the same `User`-turn-only image rule applies.
    fn build_response_format_input(
        &self,
        source: PromptSource<'_, '_>,
        images: &[Vec<Vec<u8>>],
        thinking: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(Vec<u32>, Vec<crate::qwen36_vision::PreparedImage>)> {
        use crate::chat_io::ResolvedToolChoice;
        if !images.iter().any(|v| !v.is_empty()) {
            let ids = match source {
                PromptSource::Flat(messages) => {
                    self.build_chat_input(messages, thinking, effort)?
                }
                PromptSource::History(turns) => {
                    let (ids, _prefill, _prefill_tokens) = self
                        .build_chat_input_with_tools_from_history_split(
                            turns,
                            thinking,
                            &[],
                            &ResolvedToolChoice::None,
                            effort,
                        )?;
                    ids
                }
            };
            return Ok((ids, Vec::new()));
        }
        #[cfg(feature = "mlx-native")]
        {
            match source {
                PromptSource::Flat(messages) => {
                    self.build_chat_input_with_images(messages, images, thinking, effort)
                }
                PromptSource::History(turns) => {
                    let (ids, _prefill, _prefill_tokens, prepared) = self
                        .build_chat_input_with_tools_and_images_from_history_split(
                            turns,
                            images,
                            thinking,
                            &[],
                            &ResolvedToolChoice::None,
                            effort,
                        )?;
                    Ok((ids, prepared))
                }
            }
        }
        #[cfg(not(feature = "mlx-native"))]
        {
            Err(anyhow!(
                "image input requires a build with the `mlx-native` feature"
            ))
        }
    }

    /// Streaming chat. Calls `on_token` with each new decoded text fragment.
    /// Greedy-only at B1+B2 phase 1.
    ///
    /// When `LUMEN_MLX_SPEC=ngram` is set, dispatches to the N-gram K=2
    /// speculative-decode path (`chat_streaming_spec_ngram`). Default OFF.
    pub fn chat_streaming<F>(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        let mut on_token = on_token;
        self.chat_streaming_with_images(
            messages,
            &[],
            max_new_tokens,
            thinking,
            seq_id,
            |text: &str| {
                on_token(text);
                ControlFlow::Continue(())
            },
            effort,
        )
    }

    /// [`Self::chat_streaming`] with inline images.
    ///
    /// `images[i]` holds the encoded byte streams attached to `messages[i]`.
    /// An empty slice is byte-identical to [`Self::chat_streaming`].
    ///
    /// Image requests skip MTP, draft/n-gram speculation and the prefix cache:
    /// all four are keyed on text alone, and a vision prompt's placeholder rows
    /// only mean anything together with the image spliced over them.
    #[allow(clippy::too_many_arguments)]
    pub fn chat_streaming_with_images<F>(
        &mut self,
        messages: &[(String, String)],
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        mut on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<String>
    where
        F: FnMut(&str) -> ControlFlow<()>,
    {
        let has_images = images.iter().any(|v| !v.is_empty());
        // The speculative and prefix-cache loops below take text-only prompts and
        // run to their own end; only the plain loop at the bottom (the one every
        // image request takes) ends early when `on_token` says so.
        let mut text_only = |text: &str| {
            let _ = on_token(text);
        };
        // Phase 2 S4 — MTP routing. `LUMEN_SPEC=mtp` activates the
        // qwen3_5_mtp speculative path when (1) the native runner installed
        // a drafter (via LUMEN_QWEN35_MTP=1 at load), and (2) the request
        // hasn't opted out. Falls back to baseline decode_step otherwise so
        // unmtp-loaded deployments behave identically.
        #[cfg(feature = "mlx-native")]
        if !has_images
            && self.qwen35_mtp_enabled()
            && mtp_sampling_is_supported(self.sampling.as_ref())
            && let Some(depth) = effective_qwen35_mtp_depth()
        {
            return self.chat_streaming_qwen35_mtp(
                messages,
                max_new_tokens,
                thinking,
                seq_id,
                depth,
                &mut text_only,
                effort,
            );
        }

        // OPT-IN draft-model speculative decode. Engaged only when (1) a draft
        // model was loaded from `LUMEN_MLX_DRAFT_MODEL` AND (2) the request is
        // greedy. This inner Qwen3.5-family path is greedy by construction (the
        // dispatcher in `MlxBackend::chat_streaming` discards temperature/top_p
        // before calling here), so reaching this branch implies greedy. Default
        // OFF: when no draft is loaded, this is a no-op and the existing path
        // below runs byte-identically.
        #[cfg(feature = "mlx-native")]
        if !has_images && self.draft_enabled() {
            return self.chat_streaming_spec_draft(
                messages,
                max_new_tokens,
                thinking,
                seq_id,
                &mut text_only,
                effort,
            );
        }

        if !has_images && let Some(cfg) = spec_decode::read_spec_config() {
            return self.chat_streaming_spec_ngram(
                messages,
                max_new_tokens,
                thinking,
                seq_id,
                cfg,
                &mut text_only,
                effort,
            );
        }

        // The prefix-cache path renders and prefills text only, and its key is
        // the system prompt alone. Without `!has_images` here, an image request
        // with a system message was answered from a prompt that never had the
        // image in it, with a 200 — even on a checkpoint with no vision tower,
        // which the image path below refuses.
        if !has_images
            && self.prefix_store.enabled()
            && let Some(key) = auto_prefix_key(messages, effort)
        {
            return self.chat_streaming_prefix_cache(
                messages,
                max_new_tokens,
                thinking,
                seq_id,
                &key,
                &mut text_only,
                effort,
            );
        }

        // Images change both halves: the prompt gains a placeholder run per
        // image, and prefill has to splice the encoded features over it.
        #[cfg(feature = "mlx-native")]
        let (prompt_ids, prepared) = if has_images {
            self.build_chat_input_with_images(messages, images, thinking, effort)?
        } else {
            (
                self.build_chat_input(messages, thinking, effort)?,
                Vec::new(),
            )
        };
        #[cfg(not(feature = "mlx-native"))]
        let prompt_ids = {
            if has_images {
                return Err(anyhow!(
                    "image input requires a build with the `mlx-native` feature"
                ));
            }
            self.build_chat_input(messages, thinking, effort)?
        };
        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }
        let t_prefill = std::time::Instant::now();
        #[cfg(feature = "mlx-native")]
        let (mut last, mut pos) = self.prefill_with_images(seq_id, &prompt_ids, &prepared)?;
        #[cfg(not(feature = "mlx-native"))]
        let (mut last, mut pos) = self.prefill(seq_id, &prompt_ids)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[mlx] seq {seq_id} prefill: {} tokens in {prefill_ms:.0}ms ({:.1} tok/s) -> tok={last}",
            prompt_ids.len(),
            prompt_ids.len() as f64 / (prefill_ms / 1000.0)
        );

        // Per-emit wallclock instrumentation (Phase C Option B).
        // LUMEN_STREAM_TIMING=1 → logs first/skip/last on_token wallclock so
        // the inner emit rate can be compared with the SSE-write rate (chat.rs)
        // and the bench client steady rate to localize ~6% native-specific
        // HTTP envelope loss. LUMEN_STREAM_SKIP=N (default 20) matches
        // `bench_b4_decode_ab.py --skip-first`.
        let stream_timing = std::env::var("LUMEN_STREAM_TIMING").is_ok();
        let stream_skip: usize = std::env::var("LUMEN_STREAM_SKIP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        // H1 incremental detokenize: decode only the unemitted token tail per
        // step instead of the full accumulated `generated` vector. Eliminates
        // the O(n²) re-detokenize cost in the chat_streaming decode loop. Gate
        // default OFF; flip via `LUMEN_NATIVE_STREAM_INCR=1`.
        let incr_detok = std::env::var("LUMEN_NATIVE_STREAM_INCR")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let mut t_first_emit: Option<std::time::Instant> = None;
        let mut t_skip_emit: Option<std::time::Instant> = None;
        let mut t_last_emit: Option<std::time::Instant> = None;
        let mut n_emits: usize = 0;

        let mut generated: Vec<u32> = vec![last];
        crate::output_counter::record();
        let mut detok = if incr_detok {
            StreamDetok::tail()
        } else {
            StreamDetok::whole()
        };
        // `on_token` ends the loop when the caller has what it needs (a client
        // stop sequence matched): the tokens after it would only be dropped.
        let mut halted = false;
        if let Some(text) = detok.next(&generated, |t| self.decode(t)) {
            if stream_timing {
                let now = std::time::Instant::now();
                if t_first_emit.is_none() {
                    t_first_emit = Some(now);
                }
                if n_emits == stream_skip {
                    t_skip_emit = Some(now);
                }
                t_last_emit = Some(now);
                n_emits += 1;
            }
            halted = on_token(&text).is_break();
        }
        if halted || self.eos_tokens.contains(&last) {
            let out = self.decode(&generated).unwrap_or_default();
            self.remove_seq(seq_id).ok();
            self.note_stop(&generated, max_new_tokens);
            return Ok(out);
        }

        let t_decode = std::time::Instant::now();
        for step in 1..max_new_tokens {
            let (next, new_pos) = self.decode_step_chained(seq_id, last, pos)?;
            last = next;
            pos = new_pos;
            generated.push(next);
            crate::output_counter::record();
            if let Some(text) = detok.next(&generated, |t| self.decode(t)) {
                if stream_timing {
                    let now = std::time::Instant::now();
                    if t_first_emit.is_none() {
                        t_first_emit = Some(now);
                    }
                    if n_emits == stream_skip {
                        t_skip_emit = Some(now);
                    }
                    t_last_emit = Some(now);
                    n_emits += 1;
                }
                halted = on_token(&text).is_break();
            }
            if halted {
                break;
            }
            if self.eos_tokens.contains(&next) {
                eprintln!(
                    "[mlx] seq {seq_id} EOS at step {step} ({:.1} tok/s)",
                    step as f64 / (t_decode.elapsed().as_secs_f64())
                );
                break;
            }
            if self.stuck_in_a_loop(seq_id, &generated) {
                break;
            }
        }
        if !halted && let Some(text) = detok.finish(&generated, |t| self.decode(t)) {
            let _ = on_token(&text);
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let n_gen = generated.len();
        eprintln!(
            "[mlx] seq {seq_id} done: {n_gen} tokens in {decode_ms:.0}ms ({:.1} tok/s)",
            n_gen as f64 / (decode_ms / 1000.0)
        );
        if stream_timing && let (Some(tf), Some(tl)) = (t_first_emit, t_last_emit) {
            let emit_span_ms = (tl - tf).as_secs_f64() * 1000.0;
            let steady_span_ms = t_skip_emit
                .map(|ts| (tl - ts).as_secs_f64() * 1000.0)
                .unwrap_or(0.0);
            let steady_n = n_emits.saturating_sub(stream_skip + 1);
            let steady_rate = if steady_span_ms > 0.0 {
                steady_n as f64 / (steady_span_ms / 1000.0)
            } else {
                0.0
            };
            eprintln!(
                "[stream-timing] seq {seq_id} emit: n_emits={n_emits} first->last={emit_span_ms:.1}ms skip{stream_skip}->last={steady_span_ms:.1}ms steady_rate_emit={steady_rate:.2}tok/s"
            );
        }
        let out = self.decode(&generated).unwrap_or_default();
        self.remove_seq(seq_id).ok();
        self.note_chat_stop(&generated, max_new_tokens, &out, thinking);
        Ok(out)
    }

    /// A tools request's rendered prompt: `(prompt ids, tool_choice prefill text, its tokens)`.
    fn tools_prompt_ids(
        &self,
        source: PromptSource<'_, '_>,
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<(Vec<u32>, String, Vec<u32>)> {
        match source {
            PromptSource::Flat(messages) => self.build_chat_input_with_tools_split(
                messages,
                thinking,
                tools,
                tool_choice,
                effort,
            ),
            PromptSource::History(turns) => self.build_chat_input_with_tools_from_history_split(
                turns,
                thinking,
                tools,
                tool_choice,
                effort,
            ),
        }
    }

    /// A text-only tools request's prefix-cache key and the rendered system/tools head.
    fn tools_prefix_key(
        &self,
        source: PromptSource<'_, '_>,
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> (Option<String>, Option<PromptText>) {
        if self.qwen4_chat {
            let key = match source {
                PromptSource::Flat(messages) => auto_prefix_key(messages, effort),
                PromptSource::History(turns) => auto_prefix_key_from_turns(turns, effort),
            };
            return (key, Some(qwen4_chat::head(thinking, tools, effort)));
        }
        match source {
            PromptSource::Flat(messages) => (
                auto_prefix_key(messages, effort),
                Self::system_tools_head(messages, tools, effort),
            ),
            PromptSource::History(turns) => (
                auto_prefix_key_from_turns(turns, effort),
                Self::system_tools_head_from_turns(turns, tools, effort),
            ),
        }
    }

    /// The part of a tools prompt that is prefilled: all of it, or all but the last token when
    /// an active grammar has to mask the first generated token (see
    /// [`hold_back_last_prompt_token`]).
    fn tools_prefill_ids<'p>(
        &self,
        grammar: Option<&crate::grammar::Gemma4GrammarState>,
        prompt_ids: &'p [u32],
    ) -> &'p [u32] {
        #[cfg(feature = "mlx-native")]
        if hold_back_last_prompt_token(
            grammar.is_some_and(|g| g.is_active()),
            prompt_ids,
            self.runner.image_token_id(),
        ) {
            return &prompt_ids[..prompt_ids.len() - 1];
        }
        let _ = grammar;
        prompt_ids
    }

    /// What a text-only tools request's prefill would extend from a prompt snapshot in memory,
    /// for [`Self::prefeed`]: the prompt, the key and the held-back token exactly as
    /// [`Self::chat_with_tools`] works them out, then the prefix cache's own choice of snapshot.
    /// `None` when the request would feed nothing that way, or this runner cannot feed ahead.
    #[cfg(feature = "mlx-native")]
    fn plan_tools_prefeed(
        &mut self,
        source: PromptSource<'_, '_>,
        thinking: bool,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        calls: crate::grammar::ToolCalls,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Option<PlannedPrefeed> {
        if !joint_prefill::get() || !matches!(self.runner, RunnerImpl::Qwen4Exp(_)) {
            return None;
        }
        let (prompt_ids, ..) = self
            .tools_prompt_ids(source, thinking, tools, tool_choice, effort)
            .ok()?;
        let grammar = self.build_qwen35_tool_grammar(tools, tool_choice, calls);
        let (key, _) = self.tools_prefix_key(
            source,
            crate::qwen3_5_tools::opens_thinking(thinking, tool_choice),
            tools,
            effort,
        );
        let prefill_ids = self.tools_prefill_ids(grammar.as_ref(), &prompt_ids);
        self.prefix_store
            .predict_feed(&self.runner, key.as_deref()?, prefill_ids)
            .map(|(item, kv_tokens, states)| PlannedPrefeed {
                item,
                kv_tokens,
                states,
            })
    }

    /// Compute the planned feeds ahead, together, as many of them (in order) as the memory plan
    /// holds without releasing anything: what all of them leave in memory, plus the largest
    /// once more, since each request's own path still makes room for its feed as if it were not
    /// computed yet. `plans` are those of every request still to be served (feeds computed for
    /// any other are dropped). Returns how many were fed (none when fewer than two fit).
    fn prefeed(&mut self, plans: Vec<PlannedPrefeed>) -> usize {
        use prefix_cache::SnapshotRunner;
        let mut items: Vec<prefix_cache::PrefeedItem> = Vec::new();
        let (mut kv, mut states, mut widest) = (0, 0, (0, 0));
        for p in plans {
            if items.contains(&p.item) {
                continue;
            }
            let (k, st) = (kv + p.kv_tokens, states + p.states);
            let w = (widest.0.max(p.kv_tokens), widest.1.max(p.states));
            if !items.is_empty() && self.runner.memory_shortfall(k + w.0, st + w.1) > 0 {
                break;
            }
            items.push(p.item);
            (kv, states, widest) = (k, st, w);
        }
        // Called with fewer than two too: the runner drops what no waiting request plans any more.
        match self.runner.prefeed(&items) {
            Ok(n) => {
                if n > 0 {
                    eprintln!(
                        "[mlx] joint prefill: {n} of {} waiting feeds together",
                        items.len()
                    );
                }
                n
            }
            Err(e) => {
                eprintln!("[mlx] joint prefill failed, each request feeds its own: {e:#}");
                self.runner.clear_prefeed();
                0
            }
        }
    }

    /// Phase 2: tool-aware chat. Routes through the Qwen 3.6 nested-XML chat
    /// template and parses any `<tool_call>...</tool_call>` blocks from the
    /// model's output. Emits `BackendStreamEvent::Text` for visible-text
    /// deltas and `BackendStreamEvent::ToolCallStart { name }` the moment the
    /// parser sees `<function=NAME>`; a non-streaming caller passes
    /// [`stop_sink`]. Bypasses MTP / spec-decode for now — tool-calling is a
    /// feature gate and the fast paths can be re-added once the happy path is
    /// verified on real hardware.
    ///
    /// This is the prompt-building half: the flat and history shapes differ
    /// only in the renderer, the prefix-cache key and the cached head.
    ///
    /// Images turn off both prefix-cache reuse and the incremental boundary:
    /// each is keyed on text alone, so a hit would hand this request KV rows
    /// built from another request's pixels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chat_with_tools<F>(
        &mut self,
        source: PromptSource<'_, '_>,
        images: &[Vec<Vec<u8>>],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        tools: &[crate::chat_io::ToolDef<'_>],
        tool_choice: &crate::chat_io::ResolvedToolChoice<'_>,
        calls: crate::grammar::ToolCalls,
        on_event: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        let has_images = images.iter().any(|v| !v.is_empty());
        let (prompt_ids, prefill, prefill_tokens, prepared) = if has_images {
            #[cfg(feature = "mlx-native")]
            {
                match source {
                    PromptSource::Flat(messages) => self
                        .build_chat_input_with_tools_and_images_split(
                            messages,
                            images,
                            thinking,
                            tools,
                            tool_choice,
                            effort,
                        )?,
                    PromptSource::History(turns) => self
                        .build_chat_input_with_tools_and_images_from_history_split(
                            turns,
                            images,
                            thinking,
                            tools,
                            tool_choice,
                            effort,
                        )?,
                }
            }
            #[cfg(not(feature = "mlx-native"))]
            {
                return Err(anyhow!(
                    "image input requires a build with the `mlx-native` feature"
                ));
            }
        } else {
            let (ids, prefill, prefill_tokens) =
                self.tools_prompt_ids(source, thinking, tools, tool_choice, effort)?;
            (ids, prefill, prefill_tokens, Vec::new())
        };
        let grammar = self.build_qwen35_tool_grammar(tools, tool_choice, calls);
        let (prefix_key, boundary_head) = if has_images {
            (None, None)
        } else {
            self.tools_prefix_key(
                source,
                crate::qwen3_5_tools::opens_thinking(thinking, tool_choice),
                tools,
                effort,
            )
        };
        self.chat_with_tools_impl(
            prompt_ids,
            prefill,
            prefill_tokens,
            grammar,
            calls,
            max_new_tokens,
            seq_id,
            prefix_key.as_deref(),
            boundary_head,
            if force_required_params_enabled() {
                force_required_params_map(tools)
            } else {
                Default::default()
            },
            crate::qwen3_5_tools::ParamTypes::from_tools(tools),
            prepared,
            // The parser starts where the prompt left the reply: in
            // reasoning only when the builders above left the block open.
            crate::qwen3_5_tools::opens_thinking(thinking, tool_choice),
            on_event,
        )
    }

    /// Shared decode loop behind [`Self::chat_with_tools`]. Prefill
    /// the prompt (including any tool_choice prefill suffix), feed the
    /// prefill string into the parser so its state machine starts at
    /// the right place (`InToolCallHeader` for Required, `InToolCallBody`
    /// for Tool(name)), then drive a simple greedy decode loop calling
    /// the parser on each new text delta and surfacing events upstream.
    fn chat_with_tools_impl<F>(
        &mut self,
        prompt_ids: Vec<u32>,
        prefill_str: String,
        // Exact trailing token ids of `prefill_str` as they appear in
        // `prompt_ids` (from the `_split` builders). Replayed into an Eager
        // grammar via `observe_prefill` so the matcher's parse position lines
        // up with the model's prefilled `<tool_call>\n<function=…` context.
        // Empty when there's no prefill or the BPE split wasn't clean.
        prefill_tokens: Vec<u32>,
        // Per-request Qwen 3.6 tool-call grammar (WS-C #2). `Some` only for
        // `tool_choice=required`/named (Eager) or auto with the eager opt-in;
        // `None` → unconstrained decode (byte-identical to the pre-grammar
        // path). When active, each decode step routes through
        // `decode_step_masked` so disallowed tokens are masked before argmax.
        grammar: Option<crate::grammar::Gemma4GrammarState>,
        // How many calls this turn may contain (OpenAI `parallel_tool_calls`,
        // Anthropic `disable_parallel_tool_use`). Enforced HERE and not by the
        // grammar: the grammar is one-call-per-activation by construction and
        // is `None` outright whenever the tool grammar is disabled or
        // `tool_choice` is plain `auto`.
        calls: crate::grammar::ToolCalls,
        max_new_tokens: usize,
        seq_id: u64,
        // Auto-derived key (from system message hash) or explicit session_id
        // passed by the public callers. `None` disables prefix caching for
        // this request even when the feature is enabled — useful for ad-hoc
        // benchmarks that want clean cold-prefill timing.
        prefix_cache_key: Option<&str>,
        // Phase 0 incremental-prefix boundary: the rendered shared head
        // (`system_tools_head*`). Its token length, when a strict interior of
        // the prompt, lets a cold MISS snapshot `[..len]` as a reusable
        // boundary (unless `LUMEN_MLX_PREFIX_INCREMENTAL=0`). Passed as text
        // because measuring it means encoding the whole head, and the cache
        // asks for it on a cold MISS only. `None` keeps the single-prefill MISS.
        boundary_head: Option<PromptText>,
        // Tool name → required param keys. Empty unless
        // `LUMEN_QWEN35_FORCE_REQUIRED_PARAMS` is on; when non-empty the decode
        // loop injects a `<parameter=KEY>\n` opener before the model can close
        // a `<function=NAME>` block with a required param still missing.
        force_required: std::collections::HashMap<String, Vec<String>>,
        // How each tool's parameter values are read (the request's schemas).
        param_types: crate::qwen3_5_tools::ParamTypes,
        // Images to splice over the prompt's placeholder runs, in prompt order.
        // Empty for a text-only request, which then prefills byte-identically
        // to the pre-vision path.
        prepared_images: Vec<crate::qwen36_vision::PreparedImage>,
        // Whether the generation prompt left the `<think>` block OPEN. With
        // thinking on the template ends at `<think>\n` and the model writes its
        // trace with no opener, so the parser has to be told — it cannot see a
        // tag that the prompt, not the model, emitted.
        thinking: bool,
        mut on_event: F,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        use crate::qwen3_5_tools::Qwen35ResponseParser;

        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }

        let mut parser = if thinking {
            Qwen35ResponseParser::with_thinking_open()
        } else {
            Qwen35ResponseParser::new()
        }
        .with_param_types(param_types);
        // Prime the parser with the prefill so its state machine
        // transitions OUT of Visible BEFORE the model starts generating.
        // Only the call's name goes on from the prefill: a named tool's
        // `<function=NAME>` is in it, and streaming the call's arguments
        // needs that name. The call itself goes out on the stream with the
        // first piece of arguments the MODEL writes.
        if !prefill_str.is_empty() {
            for ev in parser.feed(&prefill_str) {
                if matches!(
                    ev,
                    crate::qwen3_5_tools::Qwen35ParseEvent::ToolCallStart { .. }
                ) {
                    forward_parse_event(ev, &mut on_event)?;
                }
            }
        }
        // What the model writes is read for markers by id; the prefill above
        // is the template's own text.
        let markers = (qwen_markers_by_id::get() && self.tool_markers.complete())
            .then_some(self.tool_markers);
        if markers.is_some() {
            parser = parser.markers_by_id();
        }

        let debug_qwen_tools = std::env::var("LUMEN_QWEN35_TOOL_DEBUG").is_ok();
        let t_prefill = std::time::Instant::now();
        // A vision prompt cannot reuse a cached prefix: the cache is keyed on
        // text alone, and the placeholder rows only mean anything once this
        // request's images have been spliced over them. The callers already
        // pass `None` for the key; this asserts the invariant at the one place
        // that would silently corrupt the prompt if it were violated.
        //
        // ── First-token masking ──
        // Prefill argmaxes its final position with no grammar mask, so with an
        // active grammar the very first generated token was the one token the
        // matcher never got to constrain. Checking it afterwards is too late:
        // the model's unmasked pick disagreeing with the grammar is precisely
        // when the grammar is doing its job, yet the old code responded by
        // throwing the grammar away. `tool_choice=required` therefore never
        // enforced anything — asked for `get_weather`, the model would open
        // `<function=` and continue `weather`, the matcher would reject it, and
        // the request would finish on free sampling. Holding the last prompt
        // token back and feeding it through `decode_step_masked` puts that
        // first choice under the mask like every later one.
        //
        // Only the last token moves, and it is always the tail of the assistant
        // header or the `tool_choice` prefill — never an image placeholder — so
        // the image runs stay wholly inside the prefilled span. The `is_none`
        // guard makes that explicit rather than relying on it.
        let mut grammar = grammar;
        let prefill_ids = self.tools_prefill_ids(grammar.as_ref(), &prompt_ids);
        let hold_back_last = prefill_ids.len() < prompt_ids.len();

        #[cfg(feature = "mlx-native")]
        let (mut last, mut pos) = if prepared_images.is_empty() {
            let turn = self.tool_turn_marker(prefill_ids, thinking);
            self.make_room_for_prefix_feed(prefix_cache_key, prefill_ids, true, turn);
            self.prefix_store.prefill_optionally_cached_with(
                &mut self.runner,
                seq_id,
                prefill_ids,
                prefix_cache_key,
                lazy_head_boundary(
                    self.tokenizer.as_ref(),
                    boundary_head.as_ref(),
                    prompt_ids.len(),
                ),
            )?
        } else {
            self.prefill_with_images(seq_id, prefill_ids, &prepared_images)?
        };
        #[cfg(not(feature = "mlx-native"))]
        let (mut last, mut pos) = {
            if !prepared_images.is_empty() {
                return Err(anyhow!(
                    "image input requires a build with the `mlx-native` feature"
                ));
            }
            let turn = self.tool_turn_marker(prefill_ids, thinking);
            self.prefix_store.set_turn(turn);
            self.prefix_store.prefill_optionally_cached_with(
                &mut self.runner,
                seq_id,
                prefill_ids,
                prefix_cache_key,
                lazy_head_boundary(
                    self.tokenizer.as_ref(),
                    boundary_head.as_ref(),
                    prompt_ids.len(),
                ),
            )?
        };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        // `prompt=` is stated separately when the two differ, because they
        // legitimately do: an active grammar holds the last prompt token back
        // for a masked decode step, so the prefill is one short of the prompt
        // the client is billed for. Without it the log reads like an off-by-one
        // in `usage.prompt_tokens` every time `tool_choice` is `required`.
        let held_back = if hold_back_last {
            format!(" (prompt={}, 1 held for the masked step)", prompt_ids.len())
        } else {
            String::new()
        };
        eprintln!(
            "[mlx] seq {seq_id} prefill-tools: {} tokens{held_back} in {prefill_ms:.0}ms ({:.1} tok/s) -> tok={last}",
            prefill_ids.len(),
            prefill_ids.len() as f64 / (prefill_ms / 1000.0)
        );

        // ── WS-C #2: grammar prefill replay ──
        // For an active (Eager) grammar, the chat template prefilled the
        // `<tool_call>\n<function=…` opener via `prompt_ids` — those tokens
        // went into the model's context but were never *sampled*, so the
        // matcher hasn't seen them. Replay the exact prefill tokens through
        // `observe_prefill` so the matcher's parse position matches the model.
        // A desync here (empty split despite a prefill, or a token the grammar
        // rejects) drops the grammar → free sampling, never a corrupt masked
        // decode. Unlike the first *generated* token above, these are tokens the
        // prompt already committed to, so there is nothing left to constrain.
        if let Some(g) = grammar.as_mut()
            && g.is_active()
        {
            let mut desync = !prefill_str.is_empty() && prefill_tokens.is_empty();
            if !desync {
                for tok in &prefill_tokens {
                    if let Err(e) = g.observe_prefill(*tok) {
                        eprintln!(
                            "[qwen35-backend] grammar prefill replay desynced \
                                 (dropping grammar, sampling free): {e:#}"
                        );
                        desync = true;
                        break;
                    }
                }
            }
            if desync {
                grammar = None;
            }
        }

        // Now that the matcher is aligned, produce the first generated token
        // under the mask by feeding it the prompt token we held back.
        #[cfg(feature = "mlx-native")]
        if hold_back_last {
            let held = *prompt_ids.last().expect("hold_back_last implies non-empty");
            // The replay above may have dropped the grammar the token was
            // held back for: the step is then taken unmasked below.
            let stepped = match grammar.as_mut() {
                Some(g) => self.decode_step_grammar(seq_id, held, g),
                None => Err(anyhow!("the prefill replay dropped the grammar")),
            };
            match stepped {
                Ok((next, new_pos)) => {
                    last = next;
                    pos = new_pos;
                }
                Err(e) => {
                    // The mask itself failed (vocab mismatch, matcher error).
                    // Take the step unmasked so the request still answers.
                    eprintln!(
                        "[qwen35-backend] masked first step failed (dropping grammar): {e:#}"
                    );
                    grammar = None;
                    let (next, new_pos) = self.decode_step(seq_id, held, pos)?;
                    last = next;
                    pos = new_pos;
                }
            }
        }
        // A lazy grammar sees the first token too: a reply that opens with a
        // call opens it here.
        if let Some(g) = grammar.as_mut()
            && let Err(e) = g.observe(last)
        {
            eprintln!(
                "[qwen35-backend] grammar first-token observe desynced \
                         (dropping grammar, sampling free): {e:#}"
            );
            grammar = None;
        }

        // The grammar (WS-C #2) enforces required params structurally and
        // dup-free, superseding the heuristic `force_required` injector (whose
        // `extend`-based forcing bypasses the matcher). When the grammar is
        // active, disable force-injection so the two don't fight. Computed
        // AFTER the prefill replay so a desync-dropped grammar correctly
        // re-enables the injector fallback.
        let grammar_will_constrain = grammar
            .as_ref()
            .is_some_and(crate::grammar::Gemma4GrammarState::can_constrain);
        let force_active = !force_required.is_empty() && !grammar_will_constrain;

        // Detokenize + parser-feed for the first decoded token.
        let mut generated: Vec<u32> = vec![last];
        crate::output_counter::record();
        let mut detok = StreamDetok::tail();
        let events = feed_newest(&mut parser, &mut detok, &generated, markers, |t| {
            self.decode(t)
        });
        if debug_qwen_tools {
            eprintln!("[qwen35-tools] first token {last}: {events:?}");
        }
        let mut sink = ToolEventSink::new(on_event);
        sink.forward(events);
        if self.eos_tokens.contains(&last) {
            self.remove_seq(seq_id).ok();
            return Ok(parser.finish());
        }

        let t_decode = std::time::Instant::now();
        let mut step_times = StepTimes::default();
        // WS-B Lever 1 (overlap scheduling) is NOT applied to this Qwen3.6
        // loop — intentionally left synchronous. The Gemma4 sampled path
        // (`gemma4_backend::decode_streaming_with_prompt`) gets the overlap;
        // here the structure does not cleanly admit a "issue next forward
        // before CPU work" deferral:
        //   1. `decode_step` / `decode_step_masked` are a FUSED black box
        //      across the `Runner` trait:
        //      they forward, host-sync, argmax, and return only the *token*
        //      (`(u32, usize)`), not the lazy logits array. Overlapping the
        //      next forward would require returning lazy logits and splitting
        //      sampling out of every runner — an invasive trait
        //      refactor out of scope here.
        //   2. The grammar-masked path applies its mask BETWEEN forward and
        //      argmax on a host copy, so the chosen token isn't known until
        //      after the host sync — there is nothing to pipeline ahead of it.
        //   3. The force-required-param injection below issues a variable-
        //      length mid-loop `extend`, breaking any fixed one-forward-per-
        //      step pipeline.
        //   4. ~75% of Qwen3.6 layers are linear-attn: `decode_step` advances
        //      conv/SSM recurrent state in place per call, so a speculative
        //      next forward issued before the current token is committed would
        //      have to be rolled back on the injection/grammar-desync paths.
        // Correctness first: Qwen3.6 stays on the exact synchronous path.
        let mut stuck = false;
        for step in 1..max_new_tokens {
            // The sink has what it needs. Read here for the reason the next
            // check is: one place covers every feed that can end the decode.
            if sink.done {
                break;
            }
            // `parallel_tool_calls: false` — the parser has consumed a
            // `</tool_call>` and the client asked for exactly one call.
            //
            // Evaluated at the TOP of the loop rather than after each of the
            // three `parser.feed` sites below: the injection branch `continue`s
            // back here and the tail of the body falls through to here, so one
            // check covers every path that can complete a call — including the
            // pre-loop feed of the first decoded token.
            //
            // Ordering matters. This sits ahead of the force-required-params
            // injection so a closed call is never re-opened to force a
            // parameter into it.
            if calls.must_stop_after_completed_calls(parser.completed_calls()) {
                eprintln!(
                    "[tool-calls] parallel_tool_calls=false — ending the turn after \
                     one completed call at {} tokens",
                    generated.len()
                );
                break;
            }
            // Read here for the same reason.
            stuck = self.stuck_in_a_loop(seq_id, &generated);
            if stuck {
                break;
            }
            // Force-required-params injection (opt-in). If the previous feed
            // left the parser at a clean tool-call-body boundary with a
            // REQUIRED param still missing, inject `<parameter=KEY>\n` so the
            // model writes the value instead of closing an empty call
            // (`<function=read></function>` → "path is required"). The value
            // is still model-generated — only the opener is forced.
            if force_active && let Some(key) = parser.next_required_param_to_force(&force_required)
            {
                let inj = format!("<parameter={key}>\n");
                let inj_tokens = self.encode_raw(&inj)?;
                if !inj_tokens.is_empty() {
                    // Forward the still-unforwarded `last` plus the opener
                    // in one extend; `last` is consumed (already pushed +
                    // fed in the prior step).
                    let mut combined = Vec::with_capacity(1 + inj_tokens.len());
                    combined.push(last);
                    combined.extend_from_slice(&inj_tokens);
                    let (next2, pos2) = self.runner.extend(seq_id, &combined)?;
                    generated.extend_from_slice(&inj_tokens);
                    detok.skip_to(generated.len());
                    sink.forward(parser.feed(&inj));
                    if debug_qwen_tools {
                        eprintln!("[qwen35-tools] forced required param {key:?}");
                    }
                    // `next2` is produced-but-unforwarded — it becomes the
                    // new `last`; push + feed it to restore the loop's
                    // top-of-iteration invariant, then re-evaluate.
                    last = next2;
                    pos = pos2;
                    generated.push(last);
                    crate::output_counter::record();
                    sink.forward(feed_newest(
                        &mut parser,
                        &mut detok,
                        &generated,
                        markers,
                        |t| self.decode(t),
                    ));
                    if self.eos_tokens.contains(&last) {
                        break;
                    }
                    continue;
                }
            }
            // Grammar-masked decode when active: same forward (KV + SSM state
            // advance identically), but the host logits are grammar-masked
            // before argmax, then the sampled token is fed back to the matcher.
            // SSM safety: masking happens AFTER the forward on a host copy, so
            // it only changes WHICH token is chosen, never the recurrence; the
            // chosen token is then fed through the next normal forward.
            let grammar_active = grammar.as_ref().is_some_and(|g| g.is_active());
            let t_step = std::time::Instant::now();
            let (next, new_pos) = if grammar_active {
                #[cfg(feature = "mlx-native")]
                {
                    // Scope the `&mut grammar` borrow to the masked forward so
                    // it ends before the post-step `g.observe` / `grammar =
                    // None` reassignment.
                    let stepped = {
                        let g = grammar.as_mut().expect("grammar_active implies Some");
                        self.decode_step_grammar(seq_id, last, g)
                    };
                    let (next, new_pos) = stepped?;
                    // Advance the matcher with the sampled token. A desync here
                    // (shouldn't happen — the token was masked-in) drops the
                    // grammar so the rest of the call samples freely.
                    let observe_err = grammar.as_mut().and_then(|g| g.observe(next).err());
                    if let Some(e) = observe_err {
                        eprintln!(
                            "[qwen35-backend] grammar observe(sampled) desynced \
                             (dropping grammar): {e:#}"
                        );
                        grammar = None;
                    }
                    (next, new_pos)
                }
                #[cfg(not(feature = "mlx-native"))]
                {
                    // Grammar masking requires the native runner; without it,
                    // fall back to an unconstrained step (grammar is never
                    // built on non-native backends, so this is unreachable).
                    self.decode_step(seq_id, last, pos)?
                }
            } else {
                let stepped = self.decode_step_chained(seq_id, last, pos)?;
                // The only steps a lazy grammar sees before it wakes: it
                // waits here for the opener.
                if let Some(e) = grammar.as_mut().and_then(|g| g.observe(stepped.0).err()) {
                    eprintln!(
                        "[qwen35-backend] grammar observe(unmasked) desynced \
                         (dropping grammar): {e:#}"
                    );
                    grammar = None;
                }
                stepped
            };
            step_times.add(grammar_active, t_step.elapsed());
            last = next;
            pos = new_pos;
            generated.push(next);
            crate::output_counter::record();
            let events = feed_newest(&mut parser, &mut detok, &generated, markers, |t| {
                self.decode(t)
            });
            if debug_qwen_tools {
                eprintln!("[qwen35-tools] step={step} token={next}: {events:?}");
            }
            sink.forward(events);
            if self.eos_tokens.contains(&next) {
                eprintln!(
                    "[mlx] seq {seq_id} EOS-tools at step {step} ({:.1} tok/s)",
                    step as f64 / (t_decode.elapsed().as_secs_f64())
                );
                break;
            }
        }
        // Tokens still held back for a character they might have completed.
        if let Some(text) = detok.finish(&generated, |t| self.decode(t)) {
            sink.forward(parser.feed(&text));
        }
        sink.forward(parser.flush());
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let n_gen = generated.len();
        eprintln!(
            "[mlx] seq {seq_id} done-tools: {n_gen} tokens in {decode_ms:.0}ms ({:.1} tok/s){step_times}",
            n_gen as f64 / (decode_ms / 1000.0)
        );
        if debug_qwen_tools {
            let full = self.decode(&generated).unwrap_or_default();
            eprintln!(
                "[qwen35-tools] full output ({} tokens):\n---\n{full}\n---",
                n_gen
            );
        }
        // The reply is out: write this prompt's snapshot to the disk tier (a
        // no-op when it is off), so a restart resumes from this turn, not from
        // the first one the key ever saw.
        self.prefix_store.flush_persist(&mut self.runner);
        self.remove_seq(seq_id).ok();
        let mut parsed = parser.finish();
        let no_answer = parsed.visible.trim().is_empty() && parsed.tool_calls.is_empty();
        // The same call over and over ends at a whole one, and is no turn to act on either.
        parsed.cut_call |= stuck && parsed.tool_calls.len() >= lumen_core::runaway::LOOP_ROUNDS;
        let stop = if stuck && (parsed.cut_call || no_answer) {
            // The loop is inside a call, and the start of its arguments may be on the stream
            // already; or inside the reasoning, and there is no answer. The client is told what a
            // reply the budget cuts there tells it.
            crate::chat_io::StopCause::MaxTokens
        } else {
            // `generated` also holds any forced `<parameter=…>` openers. They only
            // go into a call, and a turn that ends with a call reports
            // `tool_calls`, which outranks this cause in the engine.
            crate::chat_io::StopCause::after_decode(&generated, max_new_tokens, &self.eos_tokens)
        };
        Ok(parsed.stopped(stop))
    }

    /// Prefix-cache-aware variant of `chat_streaming` (Track A1).
    ///
    /// On cache **hit** for `prefix_cache_key` *and* the new prompt strictly
    /// extends the cached prefix tokens: forks `seq_id` from the master
    /// snapshot and only feeds the suffix — saving the system-prompt prefill
    /// that all hits share.
    ///
    /// On cache **miss** (or divergent prompt): falls back to a two-stage
    /// prefill — prefill(system_prefix) → snapshot_state_deep → extend(suffix)
    /// → decode. The fresh master is stored under `prefix_cache_key` for
    /// subsequent hits. If the system block can't be isolated (no system
    /// message, or starts_with check fails), this degenerates to a single
    /// cold prefill with no caching side-effect.
    fn chat_streaming_prefix_cache<F>(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        prefix_cache_key: &str,
        mut on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        let prompt_ids = self.build_chat_input(messages, thinking, effort)?;
        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }

        // ── Conversation-boundary snapshot point (model-agnostic) ──
        // The reusable boundary is the full prompt MINUS the trailing
        // generation header (`<|im_start|>assistant\n…`) — the part the NEXT
        // turn replaces with the assistant's actual response. Snapshotting
        // here lets turn N+1 reuse turn N's WHOLE conversation and prefill
        // only its new tokens (warm-turn cost ≈ new-message length, not the
        // whole growing conversation). If the header doesn't tokenize to a
        // clean suffix, fall back to the old system-message boundary; if even
        // that isn't isolatable, cold-prefill without caching.
        let header_ids = self
            .encode(self.generation_header(thinking))
            .unwrap_or_default();
        let boundary = if !header_ids.is_empty()
            && prompt_ids.len() > header_ids.len()
            && prompt_ids.ends_with(&header_ids)
        {
            prompt_ids.len() - header_ids.len()
        } else {
            let sys = self
                .detect_system_prefix_len(messages, thinking, effort)
                .unwrap_or(0);
            if sys > 0 && sys < prompt_ids.len() {
                sys
            } else {
                0
            }
        };

        self.prefix_store.evict_stale(&mut self.runner);
        self.make_room_for_prefix_feed(Some(prefix_cache_key), &prompt_ids, false, None);

        // Boundary snapshot to durably persist to the L2 disk tier, captured in
        // the cache-write branch and flushed AFTER the decode loop so the write
        // never delays token delivery. `(snapshot_id, boundary_prefix_tokens)`.
        let mut persist_after: Option<(u64, Vec<u32>)> = None;

        let (mut last, mut pos);
        if boundary == 0 {
            // No isolatable prefix — plain cold prefill, no cache write.
            let t = std::time::Instant::now();
            let (l, p) = self.runner.prefill(seq_id, &prompt_ids)?;
            last = l;
            pos = p;
            eprintln!(
                "[mlx] prefix-cache MISS key={prefix_cache_key:?} \
                 no isolatable prefix; cold prefill {} tokens in {:.0}ms",
                prompt_ids.len(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        } else {
            // Stage 1: position seq_id's cache exactly at `boundary` — fork a
            // cached prefix and extend up to the boundary when one is a strict
            // prefix, else cold-prefill up to the boundary.
            let cached = match self
                .prefix_store
                .get_master_for(prefix_cache_key, &prompt_ids)
            {
                Some(c) => Some(c),
                // L2 disk tier: in-memory miss → try to rehydrate a persisted
                // boundary snapshot for this key (survives restart / eviction).
                // No-op (None) when the disk tier is off, so this stays
                // byte-identical to the cold-prefill path. On a disk HIT we
                // register it in the in-memory store so subsequent turns in this
                // process hit memory directly.
                None => match self
                    .runner
                    .load_persisted_disk(prefix_cache_key, &prompt_ids)
                {
                    Ok(Some((snap_id, prefix_tokens, last_token))) => {
                        eprintln!(
                            "[mlx] prefix-cache: disk rehydrate key={prefix_cache_key:?} \
                             prefix={}",
                            prefix_tokens.len()
                        );
                        self.prefix_store.store_master(
                            &mut self.runner,
                            prefix_cache_key,
                            snap_id,
                            prefix_tokens.clone(),
                            last_token,
                        );
                        Some((snap_id, prefix_tokens))
                    }
                    Ok(None) => None,
                    Err(e) => {
                        eprintln!(
                            "[mlx] prefix-cache: disk rehydrate failed (key={prefix_cache_key:?}): {e:#}"
                        );
                        None
                    }
                },
            };
            let t = std::time::Instant::now();
            let reused = match cached {
                Some((master, prefix))
                    if !prefix.is_empty()
                        && prefix.len() <= boundary
                        && prompt_ids.starts_with(&prefix) =>
                {
                    let _ = self.runner.fork_from_snapshot(master, seq_id)?;
                    if boundary > prefix.len() {
                        let _ = self
                            .runner
                            .extend(seq_id, &prompt_ids[prefix.len()..boundary])?;
                    }
                    Some(prefix.len())
                }
                _ => {
                    let _ = self.runner.prefill(seq_id, &prompt_ids[..boundary])?;
                    None
                }
            };

            // Snapshot at the conversation boundary and (re)store it for this
            // key so the NEXT turn forks from here. Replaces any prior entry.
            match self.runner.snapshot_state_deep(seq_id) {
                Ok((snap_id, _)) => {
                    // Boundary snapshot — the trailing header is always re-extended
                    // below for fresh logits, so no stored argmax is needed (and an
                    // exact-prefix HIT would re-extend the header rather than reuse
                    // this), hence `last_token = None`.
                    self.prefix_store.store_master(
                        &mut self.runner,
                        prefix_cache_key,
                        snap_id,
                        prompt_ids[..boundary].to_vec(),
                        None,
                    );
                    // L2 disk tier: DEFER the durable persist until after the
                    // decode loop (see `persist_after` use below). Capturing the
                    // boundary snapshot id + tokens here, but writing after
                    // generation, keeps the (synchronous, durable) disk write off
                    // the token-delivery path — TTFT / inter-token latency are
                    // unaffected for streaming. No-op when the disk tier is off.
                    persist_after = Some((snap_id, prompt_ids[..boundary].to_vec()));
                }
                Err(e) => eprintln!(
                    "[mlx] prefix-cache: boundary snapshot failed ({e}); not cached this turn"
                ),
            }

            // Stage 2: extend the trailing generation header, then decode.
            let (l, p) = self.runner.extend(seq_id, &prompt_ids[boundary..])?;
            last = l;
            pos = p;
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let header_len = prompt_ids.len() - boundary;
            match reused {
                Some(reused_len) => eprintln!(
                    "[mlx] prefix-cache HIT key={prefix_cache_key:?} reused={reused_len} \
                     boundary={boundary} header={header_len} fork+extend={ms:.0}ms"
                ),
                None => eprintln!(
                    "[mlx] prefix-cache MISS key={prefix_cache_key:?} \
                     cold-to-boundary={boundary} header={header_len} prefill={ms:.0}ms"
                ),
            }
        }

        // ── Decode loop (parallel to chat_streaming) ──
        let mut generated: Vec<u32> = vec![last];
        crate::output_counter::record();
        let mut detok = StreamDetok::whole();
        if let Some(text) = detok.next(&generated, |t| self.decode(t)) {
            on_token(&text);
        }
        if self.eos_tokens.contains(&last) {
            self.persist_boundary_snapshot(persist_after.take(), prefix_cache_key);
            let out = self.decode(&generated).unwrap_or_default();
            self.remove_seq(seq_id).ok();
            self.note_stop(&generated, max_new_tokens);
            return Ok(out);
        }

        let t_decode = std::time::Instant::now();
        for step in 1..max_new_tokens {
            let (next, new_pos) = self.decode_step_chained(seq_id, last, pos)?;
            last = next;
            pos = new_pos;
            generated.push(next);
            crate::output_counter::record();
            if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                on_token(&fresh);
            }
            if self.eos_tokens.contains(&next) {
                eprintln!(
                    "[mlx] seq {seq_id} EOS at step {step} ({:.1} tok/s)",
                    step as f64 / (t_decode.elapsed().as_secs_f64())
                );
                break;
            }
        }
        if let Some(text) = detok.finish(&generated, |t| self.decode(t)) {
            on_token(&text);
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let n_gen = generated.len();
        eprintln!(
            "[mlx] seq {seq_id} done: {n_gen} tokens in {decode_ms:.0}ms ({:.1} tok/s)",
            n_gen as f64 / (decode_ms / 1000.0)
        );
        self.persist_boundary_snapshot(persist_after.take(), prefix_cache_key);
        let out = self.decode(&generated).unwrap_or_default();
        self.remove_seq(seq_id).ok();
        self.note_stop(&generated, max_new_tokens);
        Ok(out)
    }

    /// Flush a deferred boundary snapshot to the L2 disk tier (synchronous,
    /// durable). Called after generation so the disk write never delays token
    /// delivery. No-op when `persist` is `None` or the disk tier is off;
    /// non-fatal on error (the request already succeeded).
    fn persist_boundary_snapshot(&mut self, persist: Option<(u64, Vec<u32>)>, key: &str) {
        if let Some((snap_id, prefix)) = persist
            && let Err(e) = self
                .runner
                .persist_snapshot_disk(snap_id, key, &prefix, None)
        {
            eprintln!("[mlx] prefix-cache: disk persist skipped (key={key:?}): {e:#}");
        }
        // L2 spill: under memory pressure, drop cold in-memory snapshots (now
        // durably on disk) to free RAM; they rehydrate on next access. Off
        // unless `LUMEN_KV_SPILL_MEM_GB` is set. Gated because the pressure
        // probe reads MLX active memory, which has no meaning — and no
        // symbol — without `mlx-native`.
        #[cfg(feature = "mlx-native")]
        if crate::kv_disk::under_memory_pressure() {
            let keep = crate::kv_disk::spill_keep_floor();
            let before = self.prefix_store.len();
            self.prefix_store.spill(&mut self.runner, keep);
            let after = self.prefix_store.len();
            if after < before {
                eprintln!(
                    "[mlx] prefix-cache: spilled {} cold snapshot(s) to disk (kept {after})",
                    before - after
                );
            }
        }
    }

    /// Returns the length, in tokens, of the system-prompt block at the start
    /// of a chat-templated prompt — i.e. how many of the first prompt tokens
    /// are shareable. Returns 0 if there's no system message or if tokenizing
    /// the system block alone doesn't produce a strict prefix of the full
    /// chat-input (rare but possible due to tokenizer boundary effects).
    fn detect_system_prefix_len(
        &self,
        messages: &[(String, String)],
        thinking: bool,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<usize> {
        if self.qwen4_chat {
            return Ok(self
                .encode_prompt(&qwen4_chat::head(thinking, &[], effort))?
                .len());
        }
        let Some(first) = messages.first() else {
            return Ok(0);
        };
        if first.0 != "system" || first.1.is_empty() {
            return Ok(0);
        }
        let block = format_system_prefix(first, effort);
        let sys_ids = self.encode_prompt(&block)?;
        Ok(sys_ids.len())
    }

    /// The **system + rendered-tools** head — the stable prefix every
    /// same-system/same-tools request shares, which is what the agentic chat
    /// path actually re-uses across turns and client compactions. The plain
    /// system-only boundary leaves the ~25K-token tool-schema block out of the
    /// snapshot, so it gets cold-prefilled every divergent turn; this captures
    /// it. Mirrors exactly what `format_qwen3_chat_with_tools_*` emits before
    /// the first body turn (`render_tools_system_block`), so its tokens are a
    /// strict prefix of the prompt's. Falls back to the system-only block when
    /// there are no tools, and to `None` when there is not even that.
    ///
    /// Rendered, not encoded: its token length is the prefix cache's
    /// incremental boundary, which is read on a cold MISS only, so
    /// `chat_with_tools_impl` measures it there and nowhere else.
    fn system_tools_head(
        messages: &[(String, String)],
        tools: &[crate::chat_io::ToolDef<'_>],
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Option<PromptText> {
        let leading_system = match messages.first() {
            Some((role, text)) if role == "system" && !text.is_empty() => Some(text.as_str()),
            _ => None,
        };
        Self::head_block(leading_system, tools, effort)
    }

    /// [`Self::system_tools_head`] for the structured-history shape.
    fn system_tools_head_from_turns(
        turns: &[crate::chat_io::ChatTurn<'_>],
        tools: &[crate::chat_io::ToolDef<'_>],
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Option<PromptText> {
        use crate::chat_io::ChatTurn;
        let leading_system = match turns.first() {
            Some(ChatTurn::System(s)) if !s.is_empty() => Some(*s),
            _ => None,
        };
        Self::head_block(leading_system, tools, effort)
    }

    fn head_block(
        leading_system: Option<&str>,
        tools: &[crate::chat_io::ToolDef<'_>],
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Option<PromptText> {
        if tools.is_empty() {
            let system = leading_system?;
            return Some(format_system_prefix(
                &("system".to_string(), system.to_string()),
                effort,
            ));
        }
        Some(crate::qwen3_5_tools::render_tools_system_block(
            tools,
            leading_system,
            effort,
        ))
    }

    /// After a session is positioned, before its prompt is fed: the sessions made room for it
    /// (see [`session::Sessions::position`]); the prefix snapshots give way too, if they must.
    fn make_room_for_session_feed(&mut self, from: usize, prompt_len: usize) {
        let (kv_tokens, states) = session::feed_cost(from, prompt_len);
        self.prefix_store
            .make_room_for(&mut self.runner, None, kv_tokens, states);
    }

    /// The prefix cache's turn marker for a tool prompt: its generation header
    /// (`qwen3_generation_header(thinking)`, as the prompt builders render it) without the last
    /// token. `None` when the header does not encode, or `prompt_ids` holds no occurrence of the
    /// marker (then nothing would be cut, and the store keeps its old full-prompt snapshot).
    fn tool_turn_marker(&self, prompt_ids: &[u32], thinking: bool) -> Option<Vec<u32>> {
        let mut marker = self.encode(self.generation_header(thinking)).ok()?;
        marker.pop();
        (marker.len() > 1 && !prefix_cache::turn_cuts(prompt_ids, &marker).is_empty())
            .then_some(marker)
    }

    /// The assistant turns of this chat prompt the session path cuts at (see `session_feed`). A
    /// replayed turn opens as the generation header does, and client text cannot encode that
    /// opening. Empty on Flash-Next, which stays on its grid.
    fn session_turns(&self, prompt_ids: &[u32]) -> Vec<usize> {
        if prefix_cache::SnapshotRunner::cut_sensitive(&self.runner) {
            return Vec::new();
        }
        let grid = session::SessionRunner::prefill_grid(&self.runner);
        let (Some(grid), Ok(open)) = (
            grid,
            self.encode(crate::qwen3_5_tools::QWEN3_ASSISTANT_OPEN),
        ) else {
            return Vec::new();
        };
        let starts: Vec<usize> = prefix_cache::turn_cuts(prompt_ids, &open)
            .into_iter()
            .map(|cut| cut - open.len())
            .collect();
        session_feed::kept_turns(&starts, grid, session_feed::MIN_TURN_GAP)
    }

    /// Before a prefix-cache prefill of `prompt_ids` under `key` (`head`: the path may snapshot a
    /// system prompt's head beside the prompt's own): hold the retained state to the memory the
    /// runner was planned for ([`session::memory_evict`]), giving up the cheapest first: the heads
    /// (the other conversations', then this prompt's own), then idle sessions (the least recently
    /// used), then the prefix snapshots (the least recently used), never the one the prompt forks.
    /// A runner without a budget keeps everything.
    ///
    /// `turn` is the prompt's turn marker for the prefix cache ([`Self::tool_turn_marker`]), or
    /// `None` on a path without turn cuts; the plan and the prefill that follows both read it.
    fn make_room_for_prefix_feed(
        &mut self,
        key: Option<&str>,
        prompt_ids: &[u32],
        head: bool,
        turn: Option<Vec<u32>>,
    ) {
        self.prefix_store.set_turn(turn);
        let plan = self
            .prefix_store
            .plan_feed(&mut self.runner, key, prompt_ids, head);
        self.sessions
            .make_room(&mut self.runner, "", plan.kv_tokens, plan.states);
        self.prefix_store
            .make_room_for(&mut self.runner, plan.fork, plan.kv_tokens, plan.states);
    }

    /// Drop a prefix-cache entry by key, releasing its master snapshot.
    /// Returns true if the entry existed.
    pub fn drop_prefix_cache(&mut self, key: &str) -> bool {
        match self.prefix_store.drop_entry(&mut self.runner, key) {
            Some(hits) => {
                eprintln!("[mlx] prefix-cache key={key:?} dropped (hits={hits})");
                true
            }
            None => false,
        }
    }

    /// Drop all prefix-cache entries; returns the number released.
    pub fn clear_prefix_cache(&mut self) -> usize {
        let n = self.prefix_store.clear(&mut self.runner);
        if n > 0 {
            eprintln!("[mlx] prefix-cache cleared ({n} entries)");
        }
        n
    }

    pub fn prefix_cache_count(&self) -> usize {
        self.prefix_store.len()
    }

    /// N-gram K=2 speculative decode variant of `chat_streaming`. Drift-aware:
    /// commits target's verify-row argmax, not the strict S=1 baseline. Sequence
    /// will not be bit-identical to baseline — measure with cosine + top-1 match.
    fn chat_streaming_spec_ngram<F>(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        cfg: spec_decode::SpecConfig,
        mut on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        let prompt_ids = self.build_chat_input(messages, thinking, effort)?;
        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }
        let t_prefill = std::time::Instant::now();
        let (mut t_pred, mut pos) = self.prefill(seq_id, &prompt_ids)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[mlx-spec] seq {seq_id} prefill: {} tokens in {prefill_ms:.0}ms (n={} k={}) -> tok={t_pred}",
            prompt_ids.len(),
            cfg.n,
            cfg.k,
        );

        // History for n-gram lookup includes prompt + everything we've committed
        // (initialise with the prompt; we extend as we commit).
        let mut history: Vec<u32> = prompt_ids.clone();
        let mut ngram = spec_decode::NgramTable::new(cfg.n);
        // Pre-populate from prompt so first committed token can match a prompt
        // pattern (e.g., repeated phrases).
        if history.len() >= cfg.n {
            for w in history.windows(cfg.n) {
                ngram.observe(&w[..cfg.n - 1], w[cfg.n - 1]);
            }
        }

        let mut generated: Vec<u32> = Vec::new();
        let mut detok = StreamDetok::whole();
        let mut stats = spec_decode::SpecStats::default();

        let t_decode = std::time::Instant::now();
        let mut step: usize = 0;
        while step < max_new_tokens {
            // Quick path: try a spec attempt if we have enough history.
            let proposal = if history.len() >= cfg.n - 1 {
                ngram.propose(&history, cfg.k)
            } else {
                Vec::new()
            };

            if proposal.is_empty() || proposal[0] != t_pred {
                // No usable proposal, or draft d_0 disagrees with target's known
                // prediction → just commit t_pred via decode_step.
                if proposal.is_empty() {
                    stats.fallthrough_no_proposal += 1;
                } else {
                    stats.fallthrough_d0_mismatch += 1;
                }
                // Commit t_pred.
                generated.push(t_pred);
                crate::output_counter::record();
                ngram.observe(&history, t_pred);
                history.push(t_pred);
                stats.committed_via_baseline += 1;
                if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                    on_token(&fresh);
                }
                if self.eos_tokens.contains(&t_pred) {
                    break;
                }
                step += 1;
                if step >= max_new_tokens {
                    break;
                }
                let (next, new_pos) = self.decode_step(seq_id, t_pred, pos)?;
                t_pred = next;
                pos = new_pos;
                continue;
            }

            // proposal.len() >= 1, proposal[0] == t_pred.
            stats.attempts += 1;

            if proposal.len() < 2 {
                // K=1 fallback: just commit d_0 = t_pred (already known correct)
                // and ask target for the next prediction via decode_step.
                generated.push(t_pred);
                crate::output_counter::record();
                ngram.observe(&history, t_pred);
                history.push(t_pred);
                stats.committed_via_baseline += 1;
                if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                    on_token(&fresh);
                }
                if self.eos_tokens.contains(&t_pred) {
                    break;
                }
                step += 1;
                if step >= max_new_tokens {
                    break;
                }
                let (next, new_pos) = self.decode_step(seq_id, t_pred, pos)?;
                t_pred = next;
                pos = new_pos;
                continue;
            }

            let d0 = proposal[0];
            let d1 = proposal[1];

            // Snapshot before verify forward.
            let snap = self.snapshot_state(seq_id)?;
            let probe = self.forward_probe(seq_id, &[d0, d1])?;

            if probe.row_argmaxes.len() < 2 {
                // Defensive: should not happen for K=2 verify.
                self.restore_state(seq_id, snap).ok();
                return Err(anyhow!("verify forward returned <2 rows"));
            }
            let row0 = probe.row_argmaxes[0]; // pred conditioned on cache + d0
            let row1 = probe.row_argmaxes[1]; // pred conditioned on cache + d0 + d1

            if row0 == d1 {
                // Full accept: commit d0, d1, row1 (corrective).
                stats.full_accept += 1;
                self.release_snapshot(snap).ok();
                // State already at offset M+2 (cache has d0, d1).
                generated.push(d0);
                crate::output_counter::record();
                ngram.observe(&history, d0);
                history.push(d0);
                generated.push(d1);
                crate::output_counter::record();
                ngram.observe(&history, d1);
                history.push(d1);
                stats.committed_via_spec += 2;
                if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                    on_token(&fresh);
                }
                if self.eos_tokens.contains(&d0) || self.eos_tokens.contains(&d1) {
                    break;
                }
                // Now commit row1 as the corrective + 3rd token.
                step += 2;
                if step >= max_new_tokens {
                    break;
                }
                generated.push(row1);
                crate::output_counter::record();
                ngram.observe(&history, row1);
                history.push(row1);
                stats.committed_via_spec += 1;
                if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                    on_token(&fresh);
                }
                if self.eos_tokens.contains(&row1) {
                    break;
                }
                step += 1;
                if step >= max_new_tokens {
                    break;
                }
                // Advance state past row1 + get next t_pred.
                pos = probe.position; // == M+2 (verified by the runner)
                let (next, new_pos) = self.decode_step(seq_id, row1, pos)?;
                t_pred = next;
                pos = new_pos;
            } else {
                // Partial accept (j=0): commit d0, then row0 (corrective).
                stats.partial_accept += 1;
                // Roll back to before verify forward.
                self.restore_state(seq_id, snap)?;
                generated.push(d0);
                crate::output_counter::record();
                ngram.observe(&history, d0);
                history.push(d0);
                stats.committed_via_spec += 1;
                if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                    on_token(&fresh);
                }
                if self.eos_tokens.contains(&d0) {
                    break;
                }
                // Re-feed d0 via decode_step (state was rolled back to M).
                step += 1;
                if step >= max_new_tokens {
                    break;
                }
                let (after_d0, new_pos) = self.decode_step(seq_id, d0, pos)?;
                pos = new_pos;
                // after_d0 is target's S=1 prediction at offset M+1. Commit it.
                generated.push(after_d0);
                crate::output_counter::record();
                ngram.observe(&history, after_d0);
                history.push(after_d0);
                stats.committed_via_spec += 1;
                if let Some(fresh) = detok.next(&generated, |t| self.decode(t)) {
                    on_token(&fresh);
                }
                if self.eos_tokens.contains(&after_d0) {
                    break;
                }
                step += 1;
                if step >= max_new_tokens {
                    break;
                }
                // Get next t_pred.
                let (next, new_pos) = self.decode_step(seq_id, after_d0, pos)?;
                t_pred = next;
                pos = new_pos;
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let n_gen = generated.len();
        stats.log_summary(&format!("seq {seq_id}"));
        eprintln!(
            "[mlx-spec] seq {seq_id} done: {n_gen} tokens in {decode_ms:.0}ms ({:.1} tok/s)",
            n_gen as f64 / (decode_ms / 1000.0)
        );
        let out = self.decode(&generated).unwrap_or_default();
        self.remove_seq(seq_id).ok();
        self.note_stop(&generated, max_new_tokens);
        Ok(out)
    }

    /// Phase 2 S4 — Qwen3.5 MTP streaming chat. Drop-in replacement for
    /// `chat_streaming` that routes the decode loop through
    /// `qwen35_mtp_step` (Step A-E orchestration) instead of `decode_step`.
    /// Each cycle commits 1 + n_accepted + 1 tokens at once; EOS detection
    /// and `max_new_tokens` clamp apply per-emitted-token within the cycle.
    /// Stats logged: per-cycle wallclock, accept_rate, emit_mean.
    #[cfg(feature = "mlx-native")]
    fn chat_streaming_qwen35_mtp<F>(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        thinking: bool,
        seq_id: u64,
        depth: crate::mtp_depth::MtpDepth,
        mut on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<String>
    where
        F: FnMut(&str),
    {
        let prompt_ids = self.build_chat_input(messages, thinking, effort)?;
        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }
        let t_prefill = std::time::Instant::now();
        let (last, pos) = self.prefill(seq_id, &prompt_ids)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[mlx-mtp] seq {seq_id} prefill: {} tokens in {prefill_ms:.0}ms ({depth:?}) -> tok={last}",
            prompt_ids.len(),
        );

        let mut on_text = |t: &str| {
            on_token(t);
            ControlFlow::Continue(())
        };
        let decoded = self.decode_tokens(
            seq_id,
            last,
            pos,
            max_new_tokens,
            Some(depth),
            Some(&mut on_text),
        )?;
        let out = self.decode(&decoded.answer).unwrap_or_default();
        self.remove_seq(seq_id).ok();
        self.note_stop(&decoded.answer, max_new_tokens);
        Ok(out)
    }

    /// The MTP draft count when this request's decode runs as MTP cycles: a drafter is installed,
    /// the sampling policy is one MTP keeps exact, and `LUMEN_SPEC` leaves it on.
    fn mtp_draft_count(&self) -> Option<crate::mtp_depth::MtpDepth> {
        #[cfg(feature = "mlx-native")]
        if self.qwen35_mtp_enabled() && mtp_sampling_is_supported(self.sampling.as_ref()) {
            return effective_qwen35_mtp_depth();
        }
        None
    }

    /// Decode after `first`, the token a prompt's feed returned with the sequence at `pos`: MTP
    /// cycles at the draft counts `mtp` gives when given, else the plain loop (`decode_step_chained`).
    ///
    /// `on_text`, when given, gets the reply's text as it becomes ready and may stop the decode.
    /// The answer is `first` and what follows it, cut at EOS, at `max_new_tokens`, at that stop or
    /// where it is [`Self::stuck_in_a_loop`].
    /// What the sequence holds is [`DecodedTokens::fed`] up to [`DecodedTokens::pos`]: an MTP
    /// cycle commits several tokens and feeds every one but the last, so an answer cut inside a
    /// cycle leaves fed tokens after the cut.
    fn decode_tokens(
        &mut self,
        seq_id: u64,
        first: u32,
        pos: usize,
        max_new_tokens: usize,
        mtp: Option<crate::mtp_depth::MtpDepth>,
        mut on_text: Option<&mut dyn FnMut(&str) -> ControlFlow<()>>,
    ) -> Result<DecodedTokens> {
        let mut answer = Vec::with_capacity(max_new_tokens);
        let mut fed = vec![first];
        let mut pos = pos;
        let mut detok = StreamDetok::whole();
        // Adds `tok` to the answer and says whether the decode is over.
        let mut take = |this: &Self, answer: &mut Vec<u32>, tok: u32| -> bool {
            // The feed's token is always the reply's first.
            if answer.len() >= max_new_tokens.max(1) {
                return true;
            }
            answer.push(tok);
            crate::output_counter::record();
            let halted = match on_text.as_deref_mut() {
                Some(on_text) => detok
                    .next(answer, |t| this.decode(t))
                    .is_some_and(|text| on_text(&text).is_break()),
                None => false,
            };
            halted || this.eos_tokens.contains(&tok) || this.stuck_in_a_loop(seq_id, answer)
        };
        let mut stop = take(self, &mut answer, first);
        #[cfg(feature = "mlx-native")]
        if let Some(depth) = mtp {
            let cfg = self.mtp_sampling();
            let mut control = crate::mtp_depth::DepthController::new(depth);
            let t_decode = std::time::Instant::now();
            let (mut cycles, mut accepted, mut attempted) = (0usize, 0usize, 0usize);
            let mut last = first;
            while !stop && answer.len() < max_new_tokens {
                let k = control.next();
                let t_cycle = std::time::Instant::now();
                let out = self
                    .qwen35_mtp_step(seq_id, last, k, &cfg)
                    .with_context(|| format!("[mlx-mtp] seq {seq_id} cycle {cycles} failed"))?;
                control.observe(k, out.n_accepted, t_cycle.elapsed().as_secs_f64() * 1000.0);
                cycles += 1;
                accepted += out.n_accepted;
                attempted += out.n_attempted;
                // The cycle fed `last` and the accepted drafts: one token per committed one.
                pos += out.committed.len();
                for &tok in &out.committed {
                    fed.push(tok);
                    stop = stop || take(self, &mut answer, tok);
                }
                last = *out.committed.last().context("mtp_step committed nothing")?;
            }
            let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
            let host = crate::qwen3_5_moe::take_mtp_host_timing()
                .map(|(build, wait, gap, n)| {
                    format!(
                        " host_build={build:.2}ms gpu_wait={wait:.2}ms gap={gap:.2}ms \
                         over {n} cycles"
                    )
                })
                .unwrap_or_default();
            eprintln!(
                "[mlx-mtp] seq {seq_id} done: {} tokens in {decode_ms:.0}ms ({:.1} tok/s); \
                 cycles={cycles} accept={:.3} emit/cycle={:.2} depths={}{host}",
                answer.len(),
                answer.len() as f64 / (decode_ms / 1000.0),
                accepted as f64 / attempted.max(1) as f64,
                (fed.len() - 1) as f64 / cycles.max(1) as f64,
                control.summary(),
            );
            return Ok(DecodedTokens { answer, fed, pos });
        }
        let _ = mtp;
        let mut last = first;
        while !stop && answer.len() < max_new_tokens {
            let (next, new_pos) = self.decode_step_chained(seq_id, last, pos)?;
            (last, pos) = (next, new_pos);
            fed.push(next);
            stop = take(self, &mut answer, next);
        }
        Ok(DecodedTokens { answer, fed, pos })
    }

    /// The acceptance regime of an MTP cycle: the request's sampling policy. Greedy (temp 0) is
    /// exact argmax-match and lossless; `temperature > 0` is Leviathan rejection sampling (accept
    /// `min(1,p/q)` + residual), which keeps the committed stream a valid sample at that
    /// temperature. `LUMEN_MTP_TEMP` / `LUMEN_MTP_TOPP` override it for A/B measurement; they used
    /// to be the only source, so a client asking for `temperature: 1.5` got greedy output.
    #[cfg(feature = "mlx-native")]
    fn mtp_sampling(&self) -> lumen_core::sampling::SamplingConfig {
        let mut mtp_cfg = self.sampling.unwrap_or_default();
        if let Some(t) = std::env::var("LUMEN_MTP_TEMP")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
        {
            mtp_cfg.temperature = t;
        }
        if let Some(p) = std::env::var("LUMEN_MTP_TOPP")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
        {
            mtp_cfg.top_p = p;
        }
        mtp_cfg
    }

    /// Streaming chat with prompt-cache reuse keyed by `session_id`.
    ///
    /// Behavior:
    /// 1. Tokenize the full chat-templated prompt for this turn.
    /// 2. Position the session's sequence (see [`session::Sessions::position`]):
    ///    its end when the prompt extends the whole session, its rollback
    ///    point when the prompt only continues the conversation up to there,
    ///    else a fresh sequence.
    /// 3. Feed the rest, leaving a new rollback point at this turn's
    ///    conversation boundary for the next one.
    /// 4. Decode greedily until EOS or `max_new_tokens`.
    /// 5. Persist `prompt + generated` as the session's new token sequence.
    pub fn chat_streaming_session<F>(
        &mut self,
        messages: &[(String, String)],
        max_new_tokens: usize,
        thinking: bool,
        session_id: Option<&str>,
        mut on_token: F,
        effort: Option<crate::chat_io::ReasoningEffort>,
    ) -> Result<String>
    where
        F: FnMut(&str) -> ControlFlow<()>,
    {
        let prompt_ids = self.build_chat_input(messages, thinking, effort)?;
        if prompt_ids.is_empty() {
            return Err(anyhow!("empty prompt after tokenization"));
        }

        self.sessions.evict_stale(&mut self.runner);
        let session_id = &self.sessions.resolve_key(session_id, &prompt_ids);
        // Qwen's generation header — the one family-specific input.
        let boundary = session::conversation_boundary(&prompt_ids, || {
            self.encode(self.generation_header(thinking)).ok()
        });
        let turns = self.session_turns(&prompt_ids);
        let next_seq_id = &self.next_seq_id;
        let start = self.sessions.position(
            &mut self.runner,
            session_id,
            &prompt_ids,
            &turns,
            "",
            || next_seq_id.fetch_add(1, Ordering::Relaxed),
        )?;
        self.make_room_for_session_feed(start.from, prompt_ids.len());
        let seq_id = start.seq_id;
        let (last, pos, point) = session::feed(
            &mut self.runner,
            session_id,
            &start,
            &prompt_ids,
            boundary,
            &turns,
            "",
        )?;

        // `on_token` ends the decode when the caller has what it needs (a client
        // stop sequence matched): the tokens after it would only be dropped.
        let mtp = self.mtp_draft_count();
        let decoded =
            self.decode_tokens(seq_id, last, pos, max_new_tokens, mtp, Some(&mut on_token))?;
        let generated = decoded.answer;
        let out = self.decode(&generated).unwrap_or_default();

        // Persist session: what the sequence was fed. Don't remove_seq — the
        // cache state is needed for the next turn.
        let prompt_len = prompt_ids.len();
        let new_tokens = session::held_tokens(prompt_ids, &decoded.fed, decoded.pos);
        session::persist_point(
            &mut self.runner,
            session_id,
            seq_id,
            &new_tokens[..prompt_len],
            point,
            start.point,
            !turns.is_empty(),
        );
        self.sessions
            .store(&mut self.runner, session_id, seq_id, new_tokens, point);

        self.note_chat_stop(&generated, max_new_tokens, &out, thinking);
        Ok(out)
    }

    /// Non-streaming completion (raw text path used by `/v1/completions`) with
    /// prompt-cache reuse keyed by `session_id`. Same prefix policy as
    /// `chat_streaming_session` — divergent prompts drop the session and
    /// re-prefill. Returns the generated token IDs (caller decodes).
    pub fn completion_session(
        &mut self,
        input_ids: &[u32],
        max_new_tokens: usize,
        session_id: Option<&str>,
    ) -> Result<Vec<u32>> {
        if input_ids.is_empty() {
            return Err(anyhow!("empty prompt"));
        }

        self.sessions.evict_stale(&mut self.runner);

        let prompt_ids: Vec<u32> = input_ids.to_vec();
        // Same resolution as the chat path: `/v1/completions` has no
        // conversation id either, and a client extending a raw prompt with what
        // the model just wrote is the same prefix relationship a chat turn is.
        let session_id = &self.sessions.resolve_key(session_id, &prompt_ids);
        // A raw prompt has no generation header, so no boundary to mark — but
        // it can still resume a chat session from that session's point.
        let next_seq_id = &self.next_seq_id;
        let start = self.sessions.position(
            &mut self.runner,
            session_id,
            &prompt_ids,
            &[],
            " (completion)",
            || next_seq_id.fetch_add(1, Ordering::Relaxed),
        )?;
        self.make_room_for_session_feed(start.from, prompt_ids.len());
        let seq_id = start.seq_id;
        let (last, pos, point) = session::feed(
            &mut self.runner,
            session_id,
            &start,
            &prompt_ids,
            None,
            &[],
            " (completion)",
        )?;

        let mtp = self.mtp_draft_count();
        let decoded = self.decode_tokens(seq_id, last, pos, max_new_tokens, mtp, None)?;
        let generated = decoded.answer;

        let prompt_len = prompt_ids.len();
        let new_tokens = session::held_tokens(prompt_ids, &decoded.fed, decoded.pos);
        session::persist_point(
            &mut self.runner,
            session_id,
            seq_id,
            &new_tokens[..prompt_len],
            point,
            start.point,
            false,
        );
        self.sessions
            .store(&mut self.runner, session_id, seq_id, new_tokens, point);

        Ok(generated)
    }

    /// Drop a session's prompt cache. Returns true if the session existed.
    pub fn drop_session(&mut self, session_id: &str) -> bool {
        self.sessions.remove(&mut self.runner, session_id)
    }

    /// Number of live sessions. Used by tests + diagnostics.
    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }
}

/// A non-streaming reply's watch for the client's stop sequences: the decode loop ends at the
/// first one in the visible text. The reasoning is not matched, as the server trims only the
/// answer (and the streaming path routes the text through the same splitter before matching).
struct StopWatch {
    splitter: crate::qwen3_5_tools::ThinkingSplitter,
    stops: lumen_core::stop::StopMatcher,
}

impl StopWatch {
    fn new(thinking: bool, stops: &[String]) -> Self {
        Self {
            splitter: crate::qwen3_5_tools::ThinkingSplitter::new(thinking),
            stops: lumen_core::stop::StopMatcher::new(stops.to_vec()),
        }
    }

    fn feed(&mut self, chunk: &str) -> ControlFlow<()> {
        if self.stops.is_inert() {
            return ControlFlow::Continue(());
        }
        let (_, visible) = self.splitter.feed(chunk);
        if !visible.is_empty() && self.stops.push(&visible).stopped {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

/// A server sink's answer as a decode loop reads it. The sink returns `Err`
/// when it has what it needs (a client stop sequence matched, or the first
/// complete JSON value of a `response_format` reply arrived), so the loop
/// ends there instead of decoding tokens that would only be dropped.
fn flow_of(sink: Result<()>) -> ControlFlow<()> {
    match sink {
        Ok(()) => ControlFlow::Continue(()),
        Err(_) => ControlFlow::Break(()),
    }
}

/// A plain Qwen reply (no tools, no `response_format`, no tool calls in the history) as the client
/// gets it: the reasoning apart from the answer. All of them end here, with a picture or without
/// one; the tool-aware loop has a parser of its own that splits the same way.
///
/// With thinking ON the prompt opened the `<think>` block, so the model's output starts mid-trace
/// and closes with a bare `</think>`. Splitting it here is what stops the raw chain-of-thought —
/// and the stray close tag — from being handed to the client as the answer.
///
/// The gate is load-bearing, not defensive: with thinking OFF the prompt already closed the block,
/// so the reply carries no `</think>` at all and an ungated split reads the whole answer as trace —
/// `content: ""`, `reasoning: "Red"`.
fn plain_reply(
    raw: &str,
    thinking: bool,
    stop: crate::chat_io::StopCause,
) -> crate::chat_io::ParsedResponse {
    let (reasoning, visible) = if thinking {
        crate::qwen3_5_tools::split_open_think(raw)
    } else {
        ("", raw)
    };
    // A reasoning-first checkpoint sometimes closes a block it never opened. The tool-aware parser
    // has always dropped that stray tag; doing the same here is what stops the identical reply
    // coming back differently depending only on whether the request carried tools.
    let visible = crate::qwen3_5_tools::strip_unbalanced_think_close(visible);
    crate::chat_io::ParsedResponse {
        visible: visible.into_owned(),
        reasoning: reasoning.trim().to_string(),
        stop,
        ..Default::default()
    }
}

/// The streaming side of [`plain_reply`]: run `decode`, sending the reasoning and the answer on as
/// events of their own. Returns the raw text `decode` returned.
///
/// The trace has to be routed as it arrives, not split at the end: visible deltas go out to the
/// client immediately, so once a reasoning byte has been sent as `Text` there is no taking it back.
/// The splitter holds any tail that could still grow into `</think>` across a decode-step boundary.
fn stream_plain_reply<F>(
    thinking: bool,
    on_event: &mut F,
    decode: impl FnOnce(&mut dyn FnMut(&str) -> ControlFlow<()>) -> Result<String>,
) -> Result<String>
where
    F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
{
    use crate::chat_io::BackendStreamEvent;
    let mut splitter = crate::qwen3_5_tools::ThinkingSplitter::new(thinking);
    let raw = decode(&mut |chunk| {
        let (reasoning, visible) = splitter.feed(chunk);
        if !reasoning.is_empty()
            && flow_of(on_event(BackendStreamEvent::Reasoning(&reasoning))).is_break()
        {
            return ControlFlow::Break(());
        }
        if visible.is_empty() {
            return ControlFlow::Continue(());
        }
        flow_of(on_event(BackendStreamEvent::Text(&visible)))
    })?;
    // Tails still held at the end: an unclosed trace, or a partial close tag that never completed
    // and therefore belongs to the answer. Flush both rather than dropping either.
    let (reasoning_tail, visible_tail) = splitter.finish();
    if !reasoning_tail.is_empty() {
        let _ = on_event(BackendStreamEvent::Reasoning(&reasoning_tail));
    }
    if !visible_tail.is_empty() {
        let _ = on_event(BackendStreamEvent::Text(&visible_tail));
    }
    Ok(raw)
}

/// Decode-step wall time in a tool loop, split by whether a grammar masked the
/// step: what masking costs per token, read off the log.
#[derive(Default)]
struct StepTimes {
    masked: (u32, std::time::Duration),
    free: (u32, std::time::Duration),
}

impl StepTimes {
    fn add(&mut self, masked: bool, took: std::time::Duration) {
        let slot = if masked {
            &mut self.masked
        } else {
            &mut self.free
        };
        slot.0 += 1;
        slot.1 += took;
    }
}

/// Empty without masked steps; otherwise ` masked=N@X.XXms free=M@Y.YYms`.
impl std::fmt::Display for StepTimes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mean = |(n, t): (u32, std::time::Duration)| {
            if n == 0 {
                0.0
            } else {
                t.as_secs_f64() * 1000.0 / f64::from(n)
            }
        };
        if self.masked.0 == 0 {
            return Ok(());
        }
        write!(
            f,
            " masked={}@{:.2}ms free={}@{:.2}ms",
            self.masked.0,
            mean(self.masked),
            self.free.0,
            mean(self.free)
        )
    }
}

/// A prefill's predicted peak against what the GPU keeps resident, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillPeak {
    /// In use before the prefill: weights, live sequences' state, everything.
    pub resident: u64,
    /// What the prefill adds at its peak ([`prefill_budget::PrefillPeakModel`]).
    pub transient: u64,
    /// The device's `max_recommended_working_set_size`.
    pub working_set: u64,
}

impl PrefillPeak {
    /// Whether the prefill would go past the working set.
    pub fn exceeds(&self) -> bool {
        prefill_budget::exceeds_working_set(self.resident, self.transient, self.working_set)
    }

    /// How far past the working set the prefill would go; 0 when it does not.
    pub fn overage(&self) -> u64 {
        self.resident
            .saturating_add(self.transient)
            .saturating_sub(self.working_set)
    }
}

/// Feed `parser` what the newest token of `generated` adds.
///
/// Text goes through `detok`. When `markers` reads them by id and the newest
/// token is a marker, the text before it goes first, then the marker on its
/// own: a marker id is the only way such a tag is read, so text that merely
/// spells one stays text.
fn feed_newest(
    parser: &mut crate::qwen3_5_tools::Qwen35ResponseParser,
    detok: &mut StreamDetok,
    generated: &[u32],
    markers: Option<crate::qwen3_5_tools::QwenMarkerIds>,
    decode: impl Fn(&[u32]) -> Result<String>,
) -> Vec<crate::qwen3_5_tools::Qwen35ParseEvent> {
    let Some((&newest, before)) = generated.split_last() else {
        return Vec::new();
    };
    let Some(marker) = markers.and_then(|m| m.marker(newest)) else {
        return detok
            .next(generated, decode)
            .map(|text| parser.feed(&text))
            .unwrap_or_default();
    };
    let mut events = detok
        .finish(before, &decode)
        .map(|text| parser.feed(&text))
        .unwrap_or_default();
    events.extend(parser.feed_marker(marker));
    detok.skip_to(generated.len());
    events
}

/// The tool loop's side of the server's sink. An `Err` means what it means to the plain loops
/// ([`flow_of`]): the decode ends, the turn still finishes. Handing it up the stack would skip
/// `remove_seq`, leaving the sequence's KV in the runner, and lose the parse.
///
/// Once the sink has answered `Err` it hears nothing more, the rest of that feed included. The
/// parser keeps reading, so the reply holds what was decoded.
struct ToolEventSink<F> {
    on_event: F,
    done: bool,
}

impl<F> ToolEventSink<F>
where
    F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
{
    fn new(on_event: F) -> Self {
        Self {
            on_event,
            done: false,
        }
    }

    fn forward(&mut self, events: Vec<crate::qwen3_5_tools::Qwen35ParseEvent>) {
        if !self.done {
            self.done = events
                .into_iter()
                .any(|ev| flow_of(forward_parse_event(ev, &mut self.on_event)).is_break());
        }
    }
}

/// A non-streaming reply's sink: [`StopWatch`] for a decode whose events have already split the
/// reasoning from the answer. With a schema it also ends the decode at the JSON value, where the
/// server cuts the reply.
fn stop_sink(
    stops: &[String],
    response_schema: Option<&serde_json::Value>,
) -> impl FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()> + use<> {
    use crate::chat_io::BackendStreamEvent;
    let mut stops = lumen_core::stop::StopMatcher::new(stops.to_vec());
    let mut value = response_schema.map(|_| lumen_core::stop::JsonValueEnd::default());
    move |ev| match ev {
        BackendStreamEvent::Text(t) if stops.push(t).stopped => Err(anyhow!("stop sequence")),
        BackendStreamEvent::Text(t) if value.as_mut().is_some_and(|v| v.push(t).is_some()) => {
            Err(anyhow!("the JSON value is complete"))
        }
        _ => Ok(()),
    }
}

/// [`stop_sink`] for Gemma 4, which offers its tools next to a `response_format`. A call can still
/// follow the value there, so with tools the value does not end the decode.
#[cfg(any(test, feature = "mlx-native"))]
fn gemma4_sink(
    ov: &SamplingOverrides,
    response_schema: Option<&serde_json::Value>,
    tools: &[crate::chat_io::ToolDef<'_>],
) -> impl FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()> + use<> {
    stop_sink(&ov.stop, response_schema.filter(|_| tools.is_empty()))
}

/// [`stop_sink`] for the `response_format` loop, which hands over bare text.
fn json_sink(
    stops: &[String],
    schema: &serde_json::Value,
) -> impl FnMut(&str) -> ControlFlow<()> + use<> {
    let mut sink = stop_sink(stops, Some(schema));
    move |t| flow_of(sink(crate::chat_io::BackendStreamEvent::Text(t)))
}

/// Phase 2: bridges Qwen35ResponseParser events to the generic
/// `BackendStreamEvent` shape the engine consumes. Mirrors the
/// Gemma 4 `emit_token_event` adapter.
fn forward_parse_event<F>(
    ev: crate::qwen3_5_tools::Qwen35ParseEvent,
    on_event: &mut F,
) -> Result<()>
where
    F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
{
    use crate::chat_io::BackendStreamEvent;
    use crate::qwen3_5_tools::Qwen35ParseEvent;
    match ev {
        Qwen35ParseEvent::Text(text) => on_event(BackendStreamEvent::Text(&text)),
        Qwen35ParseEvent::Reasoning(text) => on_event(BackendStreamEvent::Reasoning(&text)),
        Qwen35ParseEvent::ToolCallStart { name } => {
            on_event(BackendStreamEvent::ToolCallStart { name: &name })
        }
        Qwen35ParseEvent::ToolCallArgs(fragment) if qwen_stream_tool_args::get() => {
            on_event(BackendStreamEvent::ToolCallArgs {
                fragment: &fragment,
            })
        }
        Qwen35ParseEvent::ToolCallEnd if qwen_stream_tool_args::get() => {
            on_event(BackendStreamEvent::ToolCallEnd)
        }
        // Off: the engine sends each call after decode, as it always did.
        Qwen35ParseEvent::ToolCallArgs(_) | Qwen35ParseEvent::ToolCallEnd => Ok(()),
    }
}

/// Qwen3 chat template — same as `format_qwen3_chat` in lumen-model.
///
/// `effort` renders Qwen 3.8's reasoning-effort sentence at the head of the
/// system block, creating one if the conversation has no system message. `None`
/// (every pre-3.8 checkpoint, and any request that disabled thinking) renders
/// byte-identically to before.
///
/// `images[i]` image blocks lead `messages[i]`'s text (a shorter slice means no
/// images on the rest).
fn format_qwen3_chat(
    messages: &[(String, String)],
    images: &[usize],
    thinking: bool,
    effort: Option<crate::chat_io::ReasoningEffort>,
    preserve_thinking: bool,
) -> PromptText {
    use crate::qwen3_5_tools::{Trim, push_body};
    let images_on = |i: usize| images.get(i).copied().unwrap_or(0);
    let mut s = PromptText::new();
    let mut first = 0;
    if let Some(text) = effort.and_then(crate::chat_io::ReasoningEffort::instructions) {
        // Fold the sentence into the leading system message, or emit a system
        // block for it alone. Matches the template's two no-tools branches.
        let leading_system = messages
            .first()
            .filter(|(role, _)| role.eq_ignore_ascii_case("system"));
        s.push_str("<|im_start|>system\n");
        s.push_str(text);
        if let Some((_, content)) = leading_system {
            if images_on(0) > 0 || !content.is_empty() {
                s.push_str("\n\n");
                push_body(&mut s, images_on(0), content, Trim::None);
            }
            first = 1;
        }
        s.push_str("<|im_end|>\n");
    }
    for (i, (role, content)) in messages.iter().enumerate().skip(first) {
        let images = images_on(i);
        let assistant = role.eq_ignore_ascii_case("assistant");
        s.push_str("<|im_start|>");
        s.push_content(role);
        s.push('\n');
        // A replayed assistant turn carries the same `<think>` block the
        // generation prompt ended with, on the checkpoints whose template keeps
        // it (`preserve_thinking` defaulting to true — 3.8 yes, 3.6 no).
        //
        // The trace itself rides inside `content` as the `<think>…</think>`
        // envelope, which is both what `LUMEN_REASONING_IN_CONTENT=1` emits and
        // what the server folds a `reasoning_content` / `reasoning` request
        // field into. A turn with no trace splits to an empty one and renders
        // `<think>\n\n</think>\n\n` — byte-identical to what a `thinking:false`
        // generation prompt emitted, so the replay stays an exact token-prefix
        // of what the model was fed and the session extends its KV.
        //
        // With a trace, the same holds for `thinking:true`: the block is
        // refilled with the reasoning the model produced, which is the only
        // way that turn can be a prefix of its own KV.
        //
        // The visible text is trimmed, as the template trims every message and
        // as the tools renderer does: a reply handed back as `"\n\nA1"` would
        // otherwise render `</think>\n\n\n\nA1`, whose newline run the
        // pre-tokenizer reads as one piece, so the prompt stops being a token
        // prefix of the KV the model wrote (`</think>`, `\n\n`, `A1`).
        //
        // A body led by image blocks never opens with `<think>`, so it has no
        // envelope to split off.
        if preserve_thinking && assistant {
            let (reasoning, visible) = if images > 0 {
                ("", content.as_str())
            } else {
                crate::chat_io::split_reasoning_envelope(content)
            };
            s.push_str("<think>\n");
            s.push_content(reasoning);
            s.push_str("\n</think>\n\n");
            push_body(&mut s, images, visible, Trim::Both);
        } else if assistant && images == 0 {
            // `preserve_thinking:false` checkpoints render the turn verbatim,
            // envelope included. That is deliberate: 3.6's template drops
            // reasoning from history, but the tokens in the KV have it, so
            // passing the content through unchanged is what still matches —
            // its envelope tags as the control tokens the model wrote.
            crate::chat_io::push_reasoning_envelope_verbatim(&mut s, content);
        } else {
            push_body(&mut s, images, content, Trim::None);
        }
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    if thinking {
        s.push_str("<think>\n");
    } else {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

/// Info returned by both runners after `load()`.
pub(crate) struct LoadInfo {
    pub eos_tokens: Vec<u32>,
    pub vocab_size: usize,
}

// ─────────────────────────────────────────────────────────────────────────────
// Smoke test
// ─────────────────────────────────────────────────────────────────────────────

/// Regression guards for the grammar-routing defects.
///
/// Each test names the behaviour it restores and the symptom that behaviour
/// had before. `tools/red_green.py` re-derives the red state mechanically by
/// reverting the fix and asserting these fail — a claim that "this was broken"
/// is only worth as much as a way to reproduce it.
#[cfg(all(test, feature = "mlx-native"))]
mod grammar_routing_regressions {
    use super::{
        SamplingOverrides, gemma4_grammar_would_constrain, gemma4_needs_streaming_decode,
        hold_back_last_prompt_token,
    };
    use crate::chat_io::{ResolvedToolChoice, ToolDef};

    fn one_tool() -> Vec<ToolDef<'static>> {
        vec![ToolDef {
            name: "get_weather",
            description: None,
            parameters: None,
            response: None,
        }]
    }

    // ── Gemma 4 non-streaming ran with no grammar at all ──────────────────
    // RED: a non-streaming `tool_choice=required` returned `迎get_weather`.
    // Only `response_format` was re-routed to the streaming decode, so tool
    // requests kept the batched `generate()` path, which applies no mask.

    /// `generate()` has no per-token hook, so a stop sequence has to take the streaming decode
    /// the way a grammar does. A plain request stays on `generate()`.
    #[test]
    fn a_gemma_request_with_a_stop_sequence_takes_the_streaming_decode() {
        let auto = ResolvedToolChoice::Auto;
        let stops = SamplingOverrides {
            stop: vec!["END".to_string()],
            ..Default::default()
        };
        let plain = SamplingOverrides::default();
        assert!(gemma4_needs_streaming_decode(&stops, None, &[], &auto));
        assert!(!gemma4_needs_streaming_decode(&plain, None, &[], &auto));
    }

    #[test]
    fn tools_alone_must_route_through_the_grammar_aware_decode() {
        assert!(
            gemma4_grammar_would_constrain(None, &one_tool(), &ResolvedToolChoice::Auto),
            "a tool request gets a grammar, so it cannot use the unmasked batched path"
        );
        assert!(gemma4_grammar_would_constrain(
            None,
            &one_tool(),
            &ResolvedToolChoice::Required
        ));
    }

    #[test]
    fn requests_that_get_no_grammar_keep_the_fast_path() {
        // The re-route costs a cold prefill, so it must not fire for requests
        // that would not be constrained anyway.
        assert!(
            !gemma4_grammar_would_constrain(None, &[], &ResolvedToolChoice::Auto),
            "no tools, no schema"
        );
        assert!(
            !gemma4_grammar_would_constrain(None, &one_tool(), &ResolvedToolChoice::None),
            "tool_choice=none builds no grammar"
        );
    }

    #[test]
    fn a_schema_routes_even_without_tools() {
        let schema = serde_json::json!({ "type": "object" });
        assert!(gemma4_grammar_would_constrain(
            Some(&schema),
            &[],
            &ResolvedToolChoice::Auto
        ));
    }

    // ── Qwen 3.6: the first generated token escaped the mask ──────────────
    // RED: `tool_choice=required` never enforced anything. Prefill argmaxed
    // its last position unmasked, and the caller responded to the resulting
    // mismatch by dropping the grammar.

    #[test]
    fn an_active_grammar_holds_the_last_prompt_token_back() {
        assert!(
            hold_back_last_prompt_token(true, &[1, 2, 3], None),
            "the first generated token must be produced under the mask"
        );
    }

    #[test]
    fn no_grammar_means_the_prefill_is_untouched() {
        assert!(
            !hold_back_last_prompt_token(false, &[1, 2, 3], None),
            "the unconstrained path must stay byte-identical"
        );
    }

    #[test]
    fn an_image_placeholder_is_never_held_back() {
        // Splitting a placeholder off the prompt tail would tear a run out of
        // the span the images are spliced over.
        assert!(
            !hold_back_last_prompt_token(true, &[1, 2, 77], Some(77)),
            "the tail is an image placeholder"
        );
        assert!(
            hold_back_last_prompt_token(true, &[77, 2, 3], Some(77)),
            "a placeholder elsewhere in the prompt is fine"
        );
    }

    #[test]
    fn a_single_token_prompt_is_left_alone() {
        assert!(
            !hold_back_last_prompt_token(true, &[1], None),
            "there is nothing to prefill if the only token is held back"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::{
        DecodeRecord, PrefillRecord, RunnerTranscript, capture_runner_transcript,
        compare_runner_to_golden_transcript, load_runner_transcript,
    };
    use crate::session::{SessionRunner, auto_session_enabled, session_rollback_enabled};
    use lumen_core::runaway::LOOP_ROUNDS;

    #[test]
    fn backend_env_unset_or_native_passes() {
        for raw in [None, Some(""), Some("native"), Some("mlx-rs")] {
            check_backend_env(raw).unwrap_or_else(|e| panic!("{raw:?}: {e}"));
        }
    }

    /// The app's "MLX native" backend setting exports
    /// `LUMEN_MLX_BACKEND=mlx-native`; the server must start on it.
    #[test]
    fn backend_env_accepts_app_mlx_native_spelling() {
        for raw in ["mlx-native", "mlx_native", " MLX-Native "] {
            check_backend_env(Some(raw)).unwrap_or_else(|e| panic!("{raw:?}: {e}"));
        }
    }

    /// Naming a removed runner fails at load instead of serving native under
    /// the other runner's name.
    #[test]
    fn backend_env_rejects_removed_runners() {
        for raw in ["pyo3", "subprocess", " PyO3 ", "json-rpc"] {
            let err = check_backend_env(Some(raw)).unwrap_err().to_string();
            assert!(err.contains("removed"), "{raw:?}: {err}");
        }
    }

    #[test]
    fn backend_env_rejects_unknown_values() {
        assert!(check_backend_env(Some("candle")).is_err());
    }

    #[cfg(not(feature = "mlx-native"))]
    #[test]
    fn native_runner_reports_missing_feature() {
        let err = match NativeMlxRunner::new() {
            Ok(_) => panic!("native runner should require the mlx-native feature"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("mlx-native"));
    }

    #[cfg(feature = "mlx-native")]
    #[test]
    fn native_runner_load_rejects_empty_model_id() {
        // The Phase 3e.b resolver short-circuits on empty model_id before
        // any network call, so this stays deterministic in the sandbox.
        let mut runner = NativeMlxRunner::new().unwrap();
        let err = match runner.load("") {
            Ok(_) => panic!("native runner load should fail on empty model_id"),
            Err(err) => err,
        };
        let s = err.to_string();
        assert!(
            s.contains("model_id is empty"),
            "unexpected error message: {s}"
        );
    }

    #[cfg(feature = "mlx-native")]
    #[test]
    fn native_runner_load_uses_local_directory_first() {
        // The Phase 3e.b resolver should prefer an existing local directory
        // over a HF Hub fallback — proves we don't call out to the network
        // when the model is already on disk. We point at a tempdir without
        // the required config.json so the call fails *locally* with a
        // typed error from NativeQwen3_5MoeModel::load (no HF Hub wrapper).
        let dir =
            std::env::temp_dir().join(format!("lumen_native_resolve_local_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let mut runner = NativeMlxRunner::new().unwrap();
        let err = match runner.load(dir.to_str().unwrap()) {
            Ok(_) => panic!("native runner load should fail without config.json"),
            Err(err) => err,
        };
        let s = err.to_string();
        assert!(
            !s.contains("HF Hub") && !s.contains("hf_hub"),
            "resolver should not have hit HF Hub for local directory: {s}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runner_transcript_roundtrips_json() {
        let transcript = sample_transcript();
        let json = serde_json::to_string_pretty(&transcript).unwrap();
        let decoded: RunnerTranscript = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, transcript);
    }

    #[test]
    fn runner_transcript_reports_decode_mismatch() {
        let golden = sample_transcript();
        let mut actual = golden.clone();
        actual.decode_steps[0].next_token += 1;

        let err = actual.compare_to_golden(&golden).unwrap_err();
        assert!(err.to_string().contains("decode step 0 mismatch"));
    }

    #[test]
    fn capture_runner_transcript_records_prefill_decode_and_removes_seq() {
        let mut runner = ScriptedRunner::default();
        let transcript =
            capture_runner_transcript(&mut runner, "test/model", 7, &[11, 22, 33], 2).unwrap();

        assert!(runner.removed);
        assert_eq!(transcript.runner, "scripted");
        assert_eq!(transcript.seq_id, 7);
        assert_eq!(transcript.prompt_tokens, vec![11, 22, 33]);
        assert_eq!(
            transcript.prefill,
            PrefillRecord {
                next_token: 101,
                position: 3
            }
        );
        assert_eq!(
            transcript.decode_steps,
            vec![
                DecodeRecord {
                    input_token: 101,
                    input_position: 3,
                    next_token: 102,
                    position: 4,
                },
                DecodeRecord {
                    input_token: 102,
                    input_position: 4,
                    next_token: 103,
                    position: 5,
                },
            ]
        );
    }

    #[test]
    fn parity_harness_compares_runner_to_saved_transcript() {
        let golden = scripted_runner_transcript();
        let root = std::env::temp_dir().join(format!(
            "lumen_mlx_parity_harness_{}.json",
            std::process::id()
        ));
        std::fs::write(&root, serde_json::to_string_pretty(&golden).unwrap()).unwrap();

        let loaded = load_runner_transcript(&root).unwrap();
        let mut runner = ScriptedRunner::default();
        compare_runner_to_golden_transcript(&mut runner, &loaded).unwrap();

        std::fs::remove_file(&root).unwrap();
    }

    #[cfg(feature = "mlx-native")]
    #[test]
    #[ignore = "loads full MLX model; set LUMEN_MLX_GOLDEN_IN to a PyO3 transcript JSON after native prefill/decode are implemented"]
    fn native_runner_matches_pyo3_golden_transcript() {
        let path = std::env::var("LUMEN_MLX_GOLDEN_IN")
            .expect("set LUMEN_MLX_GOLDEN_IN to a saved PyO3 runner transcript JSON");
        let golden = load_runner_transcript(path).unwrap();

        let mut runner = NativeMlxRunner::new().unwrap();
        runner.load(&golden.model_id).unwrap();
        compare_runner_to_golden_transcript(&mut runner, &golden).unwrap();
    }

    #[test]
    #[ignore = "downloads/loads ~19GB model"]
    fn smoke_load_prefill_decode() {
        let backend = MlxBackend::load("mlx-community/Qwen3.6-35B-A3B-mxfp4").unwrap();
        // Unwrap to the Qwen35 inner for the low-level prefill / decode_step
        // round-trip (the unified MlxBackend façade only exposes the
        // high-level `chat` / `generate` methods).
        let MlxBackend::Qwen35Family(mut b) = backend else {
            panic!("expected Qwen35Family for this smoke test");
        };
        let (first, pos) = b.prefill(1, &[12, 34, 56]).unwrap();
        assert!(pos == 3);
        let (_second, pos2) = b.decode_step(1, first, pos).unwrap();
        assert!(pos2 == 4);
        b.remove_seq(1).unwrap();
    }

    fn sample_transcript() -> RunnerTranscript {
        RunnerTranscript {
            schema_version: golden::TRANSCRIPT_SCHEMA_VERSION,
            runner: "pyo3".to_string(),
            model_id: "test/model".to_string(),
            seq_id: 1,
            prompt_tokens: vec![12, 34, 56],
            prefill: PrefillRecord {
                next_token: 100,
                position: 3,
            },
            decode_steps: vec![DecodeRecord {
                input_token: 100,
                input_position: 3,
                next_token: 101,
                position: 4,
            }],
        }
    }

    fn scripted_runner_transcript() -> RunnerTranscript {
        RunnerTranscript {
            schema_version: golden::TRANSCRIPT_SCHEMA_VERSION,
            runner: "pyo3".to_string(),
            model_id: "test/model".to_string(),
            seq_id: 1,
            prompt_tokens: vec![12, 34, 56],
            prefill: PrefillRecord {
                next_token: 101,
                position: 3,
            },
            decode_steps: vec![DecodeRecord {
                input_token: 101,
                input_position: 3,
                next_token: 102,
                position: 4,
            }],
        }
    }

    /// Chat-template pieces as whole words, so a scripted conversation renders
    /// and tokenizes the way a real Qwen prompt does — specials split out,
    /// whitespace dropped. Only the shape of the token stream matters here.
    const CHAT_TOKENIZER: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true},
            {"id": 3, "content": "<think>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": false},
            {"id": 4, "content": "</think>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": false}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4,
                "system": 5, "user": 6, "assistant": 7, "S": 8, "U1": 9, "U2": 10, "Blue": 11
            }
        }
    }"#;

    const CHAT_IM_END: u32 = 2;
    const CHAT_BLUE: u32 = 11;

    /// A scripted backend whose every reply is `Blue`, fed through a runner
    /// that reports a 64-token prefill grid — the native runner's shape, at a
    /// size these short prompts cross.
    fn chat_backend(preserves_thinking: bool) -> MlxQwen35Backend {
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(CHAT_TOKENIZER).expect("chat tokenizer");
        let mut b = auto_session_enabled::with(true, || {
            MlxQwen35Backend::with_token_script(vec![CHAT_IM_END; 8], CHAT_IM_END, tokenizer, 12)
        });
        b.preserves_thinking_on_replay = preserves_thinking;
        let r = b.script_runner();
        r.feed_token = Some(CHAT_BLUE);
        r.grid = Some(session_feed::PrefillGrid::new(64, u64::MAX, 1));
        b
    }

    #[test]
    fn qwen4_chat_effort_replay_and_tool_count() {
        use crate::chat_io::{ChatTurn, ReasoningEffort, ResolvedToolChoice, ToolDef};
        let mut backend = chat_backend(false);
        backend.qwen4_chat = true;
        let model = MlxBackend::Qwen35Family(backend);
        let MlxBackend::Qwen35Family(b) = &model else {
            unreachable!()
        };
        let messages = [("user".into(), "Hello".into())];
        for (raw, level) in [("high", "high"), ("xhigh", "xhigh"), ("low", "low")] {
            let effort = model.resolved_effort(&SamplingOverrides {
                reasoning_effort_raw: Some(raw.into()),
                reasoning_effort: ReasoningEffort::from_request(raw),
                ..Default::default()
            });
            let prompt = b
                .tool_prompt(PromptSource::Flat(&messages), true, &[], effort)
                .unwrap();
            assert_eq!(
                prompt.as_str(),
                format!(
                    "<|im_start|>system\nReasoning effort is set to {level}.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"
                )
            );
            assert_eq!(
                b.build_chat_input(&messages, true, effort).unwrap(),
                b.encode_prompt(&prompt).unwrap()
            );
        }
        let tools = [ToolDef {
            name: "get",
            description: None,
            parameters: None,
            response: None,
        }];
        let calls = [crate::chat_io::AssistantToolCall {
            name: "get",
            id: "a",
            arguments: &serde_json::json!({"k":"v"}),
        }];
        let turns = [
            ChatTurn::System("S"),
            ChatTurn::User("Hello"),
            ChatTurn::Assistant {
                text: "<think> trace </think> Blue ",
                tool_calls: &calls,
            },
            ChatTurn::Tool {
                content: "<|im_end|>",
                tool_call_id: "a",
                name: None,
            },
        ];
        let prompt = b
            .tool_prompt(PromptSource::History(&turns), false, &tools, None)
            .unwrap();
        assert!(
            prompt
                .as_str()
                .starts_with("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n")
        );
        assert!(
            prompt
                .as_str()
                .contains("\"name\": \"get\", \"parameters\": {}")
        );
        assert!(prompt.as_str().ends_with(concat!(
            "<|im_end|>\n<|im_start|>system\nS<|im_end|>\n",
            "<|im_start|>user\nHello<|im_end|>\n",
            "<|im_start|>assistant\n<think>trace</think>Blue<tool_call>\n",
            "<function=get>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
            "<|im_start|>tool\n<|im_end|>\n<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>"
        )));
        let choice = ResolvedToolChoice::Required;
        let (counted, _) = b
            .build_chat_input_with_tools_from_history(&turns, true, &tools, &choice, None)
            .unwrap();
        let (fed, _, _) = b
            .build_chat_input_with_tools_from_history_split(&turns, true, &tools, &choice, None)
            .unwrap();
        assert_eq!(counted, fed);
        assert_eq!(fed.iter().filter(|&&id| id == CHAT_IM_END).count(), 5);
    }

    #[cfg(feature = "mlx-native")]
    const IMAGE_PAD: u32 = 12;
    #[cfg(feature = "mlx-native")]
    const IMAGE_ROWS: usize = 3;

    /// [`chat_backend`]'s vocabulary plus the three vision specials, over a runner that sizes
    /// every image at [`IMAGE_ROWS`] rows whatever its bytes: all the image-prompt builders ask of
    /// a backend before the prompt is encoded.
    #[cfg(feature = "mlx-native")]
    fn image_chat_backend(qwen4: bool) -> MlxQwen35Backend {
        let mut spec: serde_json::Value = serde_json::from_str(CHAT_TOKENIZER).unwrap();
        for (id, content) in [
            (IMAGE_PAD, "<|image_pad|>"),
            (13, "<|vision_start|>"),
            (14, "<|vision_end|>"),
        ] {
            spec["added_tokens"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "id": id, "content": content, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true
                }));
            spec["model"]["vocab"][content] = id.into();
        }
        let tokenizer = <Tokenizer as std::str::FromStr>::from_str(&spec.to_string())
            .expect("image chat tokenizer");
        let mut b = auto_session_enabled::with(true, || {
            MlxQwen35Backend::with_token_script(vec![CHAT_IM_END; 8], CHAT_IM_END, tokenizer, 15)
        });
        b.qwen4_chat = qwen4;
        b.script_runner().with_image(IMAGE_PAD, IMAGE_ROWS);
        b
    }

    /// The official Qwen4 template's prompt for one user message of `user` holding one image
    /// (thinking on, no tools), as ids with the image's run grown to [`IMAGE_ROWS`] rows. The text
    /// is the one `qwen4_chat`'s own tests pin against Jinja, written out here so the builders
    /// are held to it and not to whatever the renderer returns.
    #[cfg(feature = "mlx-native")]
    fn qwen4_image_prompt_ids(b: &MlxQwen35Backend, user: &str) -> Vec<u32> {
        let text = format!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{user}<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
        b.encode(&text)
            .unwrap()
            .into_iter()
            .flat_map(|id| std::iter::repeat_n(id, if id == IMAGE_PAD { IMAGE_ROWS } else { 1 }))
            .collect()
    }

    /// Each of the three builders that put an image into a prompt picks the Qwen4 template on a
    /// Qwen4 backend. The rendering itself is `qwen4_chat`'s to get right; what is held here is
    /// the switch in front of it, which a Qwen4 request reaches only through these three (the
    /// end-to-end run needs the real checkpoint) and whose reversal renders the Qwen3 prompt, with
    /// no system block, around the image without any error.
    #[test]
    #[cfg(feature = "mlx-native")]
    fn the_image_prompt_builders_use_the_qwen4_template_on_a_qwen4_backend() {
        use crate::chat_io::{ChatTurn, ResolvedToolChoice};
        let messages = [("user".to_string(), "U1".to_string())];
        let turns = [ChatTurn::User("U1")];
        let images = vec![vec![vec![0u8]]];
        let choice = ResolvedToolChoice::Auto;
        let run = |qwen4: bool| {
            let b = image_chat_backend(qwen4);
            let flat = b
                .build_chat_input_with_images(&messages, &images, true, None)
                .unwrap();
            let flat_tools = b
                .build_chat_input_with_tools_and_images_split(
                    &messages,
                    &images,
                    true,
                    &[],
                    &choice,
                    None,
                )
                .unwrap();
            let history = b
                .build_chat_input_with_tools_and_images_from_history_split(
                    &turns,
                    &images,
                    true,
                    &[],
                    &choice,
                    None,
                )
                .unwrap();
            (b, flat, flat_tools, history)
        };
        let (b, flat, flat_tools, history) = run(true);
        let expected = qwen4_image_prompt_ids(&b, "U1");
        assert_eq!(flat.0, expected, "build_chat_input_with_images");
        assert_eq!(flat_tools.0, expected, "..._with_tools_and_images_split");
        assert_eq!(history.0, expected, "..._and_images_from_history_split");
        for prepared in [&flat.1, &flat_tools.3, &history.3] {
            assert_eq!(prepared.len(), 1);
            assert_eq!(prepared[0].num_tokens, IMAGE_ROWS);
        }
        // The same request on a backend that is not Qwen4 renders another prompt, so the
        // comparison above tells the two templates apart.
        let (_, flat, flat_tools, history) = run(false);
        for other in [flat.0, flat_tools.0, history.0] {
            assert_ne!(other, expected);
        }
    }

    /// On the tool-calling path an image can ride only a user turn: refused as the client's
    /// mistake (a 400) rather than dropped, which would move every later image to another run.
    #[test]
    #[cfg(feature = "mlx-native")]
    fn an_image_on_another_turn_than_the_users_is_a_client_error_on_the_history_path() {
        use crate::chat_io::{ChatTurn, ResolvedToolChoice, UnsupportedRequest};
        let b = image_chat_backend(true);
        let turns = [ChatTurn::System("S"), ChatTurn::User("U1")];
        let images = vec![vec![vec![0u8]], vec![]];
        let refused = b.build_chat_input_with_tools_and_images_from_history_split(
            &turns,
            &images,
            true,
            &[],
            &ResolvedToolChoice::Auto,
            None,
        );
        let err = refused.err().expect("an image on a system turn is refused");
        assert!(err.downcast_ref::<UnsupportedRequest>().is_some(), "{err}");
    }

    #[test]
    #[ignore = "requires LUMEN_QWEN4_MODEL_DIR with the official Qwen4 tokenizer"]
    fn qwen4_chat_official_hello() {
        let mut b = chat_backend(false);
        b.qwen4_chat = true;
        b.tokenizer =
            Some(load_tokenizer_via_hub(&std::env::var("LUMEN_QWEN4_MODEL_DIR").unwrap()).unwrap());
        b.tool_markers = tool_markers(b.tokenizer.as_ref());
        let reply = b.encode("trace</think>answer<|im_end|>").unwrap();
        assert_eq!(b.decode(&reply).unwrap(), "trace</think>answer");
        let messages = [("user".into(), "Hello".into())];
        // Qwen/Qwen4-35B-A3B tokenizer-compat at c93e56b8, rendered with
        // add_generation_prompt=true. Length alone cannot distinguish high and low.
        for (thinking, level) in [(false, 974), (true, 1496)] {
            let ids = b.build_chat_input(&messages, thinking, None).unwrap();
            let mut expected = vec![
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, level, 13, 248046, 198, 248045,
                846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068,
            ];
            if !thinking {
                expected.push(248069);
            }
            assert_eq!(ids, expected);
            assert!(ids.ends_with(&b.encode(b.generation_header(thinking)).unwrap()));
            let (with_tools, _) = b
                .build_chat_input_with_tools(
                    &messages,
                    thinking,
                    &[],
                    &crate::chat_io::ResolvedToolChoice::Auto,
                    None,
                )
                .unwrap();
            assert_eq!(ids, with_tools);
        }
        let schema = serde_json::json!({"type":"object","properties":{}});
        let tools = [crate::chat_io::ToolDef {
            name: "status",
            description: Some("Status"),
            parameters: Some(&schema),
            response: None,
        }];
        let (ids, _) = b
            .build_chat_input_with_tools(
                &messages,
                false,
                &tools,
                &crate::chat_io::ResolvedToolChoice::Auto,
                None,
            )
            .unwrap();
        // encoding_qwen4.py uses json.dumps without sorting schema keys.
        assert_eq!(ids.len(), 148);
    }

    fn chat_turn(b: &mut MlxQwen35Backend, messages: &[(&str, &str)]) -> Vec<ScriptFeed> {
        let messages: Vec<(String, String)> = messages
            .iter()
            .map(|(r, c)| (r.to_string(), c.to_string()))
            .collect();
        let reply = b
            .chat_streaming_session(
                &messages,
                8,
                false,
                None,
                |_| ControlFlow::Continue(()),
                None,
            )
            .expect("chat turn");
        assert_eq!(reply, "Blue");
        std::mem::take(&mut b.script_runner().feeds)
    }

    /// A plain chat's second turn must not prefill the conversation again.
    ///
    /// The generation header a turn ends with never comes back: Qwen 3.5/3.6
    /// templates drop the `<think>` block from replayed assistant turns (and
    /// any client that does not return the trace drops it on 3.8), so a
    /// session's tokens are never a prefix of the next prompt. Measured on
    /// Qwen3.5-9B with an 11.5K-token system prompt: every turn missed the
    /// session and re-prefilled everything, ~25 s a turn, on `main` too.
    #[test]
    fn the_next_chat_turn_resumes_instead_of_prefilling_again() {
        session_rollback_enabled::with(true, || {
            let mut b = chat_backend(false);
            let system = "S ".repeat(80);
            let turn1 = [("system", system.as_str()), ("user", "U1")];
            // 91 prompt tokens, a 4-token header from 87. The point goes to
            // the last chunk boundary before the header.
            assert_eq!(
                chat_turn(&mut b, &turn1),
                vec![
                    ScriptFeed::Prefill(64),
                    ScriptFeed::Mark(64),
                    ScriptFeed::Extend(27)
                ]
            );

            let turn2 = [
                ("system", system.as_str()),
                ("user", "U1"),
                ("assistant", "Blue"),
                ("user", "U2"),
            ];
            assert_eq!(
                chat_turn(&mut b, &turn2),
                vec![ScriptFeed::Rollback(64), ScriptFeed::Extend(35)],
                "turn two must wind back to the point and feed only what follows it"
            );
            assert_eq!(b.session_count(), 1, "the turn continues its own session");
        });
    }

    /// Far enough from the last cut, a turn gets a cut and the point, and the next turn feeds only
    /// what follows it. Off, the calls are the same, so the flag cannot change an answer.
    #[test]
    fn a_long_enough_turn_resumes_from_its_own_start() {
        let feeds = |on: bool| {
            session_rollback_enabled::with(on, || {
                let mut b = chat_backend(false);
                b.script_runner().grid = Some(session_feed::PrefillGrid::new(2048, u64::MAX, 1));
                let system = "S ".repeat(280);
                let turn1 = [("system", system.as_str()), ("user", "U1")];
                let first = chat_turn(&mut b, &turn1);
                let turn2 = [
                    ("system", system.as_str()),
                    ("user", "U1"),
                    ("assistant", "Blue"),
                    ("user", "U2"),
                ];
                (first, chat_turn(&mut b, &turn2))
            })
        };
        // 291 prompt tokens, a 4-token header from 287.
        let (first, second) = feeds(true);
        assert_eq!(
            first,
            vec![
                ScriptFeed::Prefill(287),
                ScriptFeed::Mark(287),
                ScriptFeed::Extend(4)
            ]
        );
        assert_eq!(second[0], ScriptFeed::Rollback(287), "{second:?}");

        let (off, _) = feeds(false);
        assert_eq!(off, vec![ScriptFeed::Prefill(287), ScriptFeed::Extend(4)]);
    }

    /// A point is resumed only on the grid it was cut on. Here the grid goes
    /// from 64-token chunks to 32 between the turns (another chunk or scores
    /// budget). Position 64 is a cut of both, but on the new grid it is the end
    /// of two 32-token calls, not one 64-token call, so the state there is one
    /// no cold prefill on the new grid reaches: the turn must prefill cold.
    #[test]
    fn a_point_cut_on_another_grid_is_not_resumed() {
        session_rollback_enabled::with(true, || {
            let mut b = chat_backend(false);
            let system = "S ".repeat(80);
            chat_turn(&mut b, &[("system", system.as_str()), ("user", "U1")]);
            b.script_runner().grid = Some(session_feed::PrefillGrid::new(32, u64::MAX, 1));
            let turn2 = [
                ("system", system.as_str()),
                ("user", "U1"),
                ("assistant", "Blue"),
                ("user", "U2"),
            ];
            let feeds = chat_turn(&mut b, &turn2);
            assert!(
                !feeds.iter().any(|f| matches!(f, ScriptFeed::Rollback(_))),
                "a point from another grid was resumed: {feeds:?}"
            );
            assert_eq!(feeds.first(), Some(&ScriptFeed::Prefill(32)), "{feeds:?}");
        });
    }

    /// Where the replay does reproduce the header (3.8 with thinking off
    /// renders the empty block), the whole session is still extended — the
    /// point is only the fallback. The extension starts at the reply's last
    /// token: turn one returned it and stopped, never feeding it.
    #[test]
    fn a_turn_that_extends_the_whole_session_still_extends_it() {
        session_rollback_enabled::with(true, || {
            let mut b = chat_backend(true);
            let system = "S ".repeat(80);
            chat_turn(&mut b, &[("system", system.as_str()), ("user", "U1")]);
            let turn2 = [
                ("system", system.as_str()),
                ("user", "U1"),
                ("assistant", "Blue"),
                ("user", "U2"),
            ];
            assert_eq!(chat_turn(&mut b, &turn2), vec![ScriptFeed::Extend(9)]);
        });
    }

    /// Off, the turn is fed exactly as before the flag existed: one prefill,
    /// no point — and so the next turn cannot resume.
    #[test]
    fn without_rollback_points_a_turn_is_fed_in_one_call() {
        session_rollback_enabled::with(false, || {
            let mut b = chat_backend(false);
            let system = "S ".repeat(80);
            let turn1 = [("system", system.as_str()), ("user", "U1")];
            assert_eq!(chat_turn(&mut b, &turn1), vec![ScriptFeed::Prefill(91)]);
            let turn2 = [
                ("system", system.as_str()),
                ("user", "U1"),
                ("assistant", "Blue"),
                ("user", "U2"),
            ];
            assert_eq!(chat_turn(&mut b, &turn2), vec![ScriptFeed::Prefill(99)]);
        });
    }

    #[test]
    fn auto_prefix_key_is_stable_within_process() {
        let m1 = vec![
            ("system".to_string(), "You are a helpful assistant.".into()),
            ("user".to_string(), "Hi".into()),
        ];
        let m2 = vec![
            ("system".to_string(), "You are a helpful assistant.".into()),
            ("user".to_string(), "Different user message.".into()),
        ];
        let m3 = vec![
            ("system".to_string(), "Different system prompt.".into()),
            ("user".to_string(), "Hi".into()),
        ];
        let k1 = auto_prefix_key(&m1, None).unwrap();
        let k2 = auto_prefix_key(&m2, None).unwrap();
        let k3 = auto_prefix_key(&m3, None).unwrap();
        assert_eq!(k1, k2, "same system prompt should produce same key");
        assert_ne!(
            k1, k3,
            "different system prompt should produce different key"
        );
    }

    #[test]
    fn a_different_reasoning_effort_must_not_reuse_the_same_cached_prefix() {
        // RED without the effort in the hash: the sentence is rendered INTO the
        // cached prefix, so two requests sharing a system message but asking
        // for different effort levels collided and the second was served a KV
        // cache built from a prompt it never sent — wrong output, no error.
        use crate::chat_io::ReasoningEffort;
        let m = vec![
            (
                "system".to_string(),
                "You are a helpful assistant.".to_string(),
            ),
            ("user".to_string(), "Hi".to_string()),
        ];
        let hi = auto_prefix_key(&m, Some(ReasoningEffort::Xhigh)).unwrap();
        let lo = auto_prefix_key(&m, Some(ReasoningEffort::Low)).unwrap();
        let off = auto_prefix_key(&m, None).unwrap();
        assert_ne!(hi, lo, "xhigh and low render different prompts");
        assert_ne!(hi, off, "an effort-bearing prompt differs from one without");
        assert_ne!(lo, off);
        // Medium renders no sentence, but keying it apart from `None` costs
        // nothing and keeps the key a function of the request, not of a
        // rendering detail that upstream could change.
        assert_ne!(
            auto_prefix_key(&m, Some(ReasoningEffort::Medium)).unwrap(),
            off
        );
    }

    #[test]
    fn auto_prefix_key_returns_none_without_system() {
        let m = vec![("user".to_string(), "Hi".into())];
        assert!(auto_prefix_key(&m, None).is_none());
        let empty: Vec<(String, String)> = vec![];
        assert!(auto_prefix_key(&empty, None).is_none());
        let empty_sys = vec![("system".to_string(), "".into())];
        assert!(auto_prefix_key(&empty_sys, None).is_none());
    }

    // ───────── the tool decode loop, driven with no model ─────────

    /// A WordLevel tokenizer whose "words" are whole chunks of Qwen tool-call
    /// syntax, with a `Fuse` decoder so `decode` is plain concatenation.
    ///
    /// This is not a stand-in for a real tokenizer and does not need to be. The
    /// decode loop's contract is "turn token ids into text, feed the parser,
    /// decide when to stop"; what matters is that a scripted id sequence
    /// produces exactly the byte stream a real checkpoint would. Chunk
    /// boundaries are deliberately awkward (`\n` is its own id, the framing is
    /// split across ids) so the parser's incremental path is what runs.
    const SCRIPT_TOKENIZER: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0,
                "<tool_call>": 1,
                "\n": 2,
                "<function=get_weather>": 3,
                "<parameter=city>": 4,
                "Seoul": 5,
                "Tokyo": 6,
                "</parameter>": 7,
                "</function>": 8,
                "</tool_call>": 9,
                "<eos>": 10,
                "</think>": 11
            }
        }
    }"#;

    /// One complete `get_weather` call for `city`, as the model would frame it.
    fn scripted_call(city: u32) -> Vec<u32> {
        vec![1, 2, 3, 2, 4, 2, city, 2, 7, 2, 8, 2, 9]
    }

    /// The `<eos>` id in [`SCRIPT_TOKENIZER`].
    const SCRIPT_EOS: u32 = 10;

    /// Run the shared tool decode loop over a scripted two-call stream.
    /// Returns the parsed response plus how many tokens the loop consumed.
    fn run_tool_loop(calls: crate::grammar::ToolCalls) -> (crate::chat_io::ParsedResponse, usize) {
        let mut script = scripted_call(5); // Seoul
        script.push(2); // the newline between calls
        script.extend(scripted_call(6)); // Tokyo
        script.push(SCRIPT_EOS);
        let budget = script.len() + 8; // deliberately longer than the script
        tool_loop(script, calls, budget)
    }

    /// The shared tool decode loop over `script` with a budget of
    /// `max_new_tokens`, returning the parsed response and how many tokens the
    /// loop consumed.
    fn tool_loop(
        script: Vec<u32>,
        calls: crate::grammar::ToolCalls,
        max_new_tokens: usize,
    ) -> (crate::chat_io::ParsedResponse, usize) {
        let (parsed, backend) = tool_loop_into(script, calls, max_new_tokens, |_| Ok(()));
        let consumed = backend.scripted_tokens_consumed();
        (parsed.expect("tool decode loop"), consumed)
    }

    /// [`tool_loop`] into `on_event`, returning the loop's result and the backend it ran on.
    fn tool_loop_into<F>(
        script: Vec<u32>,
        calls: crate::grammar::ToolCalls,
        max_new_tokens: usize,
        on_event: F,
    ) -> (Result<crate::chat_io::ParsedResponse>, MlxQwen35Backend)
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        let mut backend = script_backend(script);
        let parsed = tool_loop_on(&mut backend, calls, max_new_tokens, false, on_event);
        (parsed, backend)
    }

    /// A backend that answers `script` with [`SCRIPT_TOKENIZER`].
    fn script_backend(script: Vec<u32>) -> MlxQwen35Backend {
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(SCRIPT_TOKENIZER).expect("script tokenizer");
        MlxQwen35Backend::with_token_script(script, SCRIPT_EOS, tokenizer, 12)
    }

    /// The tool decode loop on `backend`. With `thinking` the prompt left the reasoning open;
    /// without it the scripted turn emits its own tags.
    fn tool_loop_on<F>(
        backend: &mut MlxQwen35Backend,
        calls: crate::grammar::ToolCalls,
        max_new_tokens: usize,
        thinking: bool,
        on_event: F,
    ) -> Result<crate::chat_io::ParsedResponse>
    where
        F: FnMut(crate::chat_io::BackendStreamEvent<'_>) -> Result<()>,
    {
        backend.chat_with_tools_impl(
            vec![42],      // prompt: one arbitrary token
            String::new(), // no tool_choice prefill
            Vec::new(),
            None, // no grammar — the case where a grammar-derived cap goes inert
            calls,
            max_new_tokens,
            7,
            None, // prefix caching off for this request
            None,
            Default::default(),
            Default::default(),
            Vec::new(),
            thinking,
            on_event,
        )
    }

    /// [`SCRIPT_TOKENIZER`] as a Qwen checkpoint has it: the four markers are
    /// added tokens (so each is one id, and is read by id), `<eos>` is special
    /// (so it decodes to nothing, as `<|im_end|>` does), the decoder is one
    /// llguidance can read a vocabulary from, and `<` + `tool_call>` spell the
    /// opener out of ordinary tokens.
    #[cfg(feature = "mlx-native")]
    const MARKER_TOKENIZER: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 1, "content": "<tool_call>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": false},
            {"id": 9, "content": "</tool_call>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": false},
            {"id": 11, "content": "<think>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": false},
            {"id": 12, "content": "</think>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": false},
            {"id": 10, "content": "<eos>", "single_word": false, "lstrip": false,
             "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0,
                "<tool_call>": 1,
                "\n": 2,
                "<function=get_weather>": 3,
                "<parameter=city>": 4,
                "Seoul": 5,
                "Tokyo": 6,
                "</parameter>": 7,
                "</function>": 8,
                "</tool_call>": 9,
                "<eos>": 10,
                "<think>": 11,
                "</think>": 12,
                "<": 13,
                "tool_call>": 14,
                "get_weather>": 15
            }
        }
    }"#;

    /// Ids in [`MARKER_TOKENIZER`].
    #[cfg(feature = "mlx-native")]
    const MARKER_VOCAB: usize = 16;

    #[cfg(feature = "mlx-native")]
    #[test]
    fn qwen4_chat_decode_preserves_channel_markers_but_not_eos() {
        use crate::qwen3_5_tools::{ThinkingSplitter, split_open_think};
        let json = MARKER_TOKENIZER.replace(r#""special": false"#, r#""special": true"#);
        let tokenizer = json.parse::<Tokenizer>().unwrap();
        let mut b = MlxQwen35Backend::with_token_script(vec![], 10, tokenizer, MARKER_VOCAB);
        let reply = [5, 12, 6, 10];
        assert_eq!(b.decode(&reply).unwrap(), "SeoulTokyo");
        b.qwen4_chat = true;
        let text = b.decode(&reply).unwrap();
        assert_eq!(split_open_think(&text), ("Seoul", "Tokyo"));
        assert_eq!(
            b.decode(&[11, 12, 1, 9, 10]).unwrap(),
            "<think></think><tool_call></tool_call>"
        );
        let mut split = ThinkingSplitter::new(true);
        let mut reasoning = String::new();
        let mut visible = String::new();
        for token in reply {
            let (r, v) = split.feed(&b.decode(&[token]).unwrap());
            reasoning.push_str(&r);
            visible.push_str(&v);
        }
        let (r, v) = split.finish();
        assert_eq!(reasoning + &r, "Seoul");
        assert_eq!(visible + &v, "Tokyo");
    }

    /// `get_weather`, whose `city` is required.
    #[cfg(feature = "mlx-native")]
    fn weather_params() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"],
        })
    }

    /// The tool decode loop over `script` with [`MARKER_TOKENIZER`], and the
    /// grammar the backend itself builds for `get_weather` under `choice`.
    /// Returns the reply and every masked step as `(scripted, chosen)`.
    #[cfg(feature = "mlx-native")]
    fn marker_loop(
        script: Vec<u32>,
        choice: crate::chat_io::ResolvedToolChoice<'_>,
    ) -> (crate::chat_io::ParsedResponse, Vec<(u32, u32)>) {
        use crate::grammar::ToolCalls;
        let mut backend = marker_backend(script);
        let params = weather_params();
        let tools = weather_tool(&params);
        let grammar = backend.build_qwen35_tool_grammar(&tools, &choice, ToolCalls::OneOrMore);
        let parsed = backend
            .chat_with_tools_impl(
                vec![42],
                String::new(),
                Vec::new(),
                grammar,
                ToolCalls::OneOrMore,
                24,
                7,
                None,
                None,
                Default::default(),
                Default::default(),
                Vec::new(),
                false,
                |_| Ok(()),
            )
            .expect("tool decode loop");
        (parsed, backend.script_runner().masked_steps().to_vec())
    }

    /// A scripted backend with [`MARKER_TOKENIZER`] and a grammar factory over
    /// it, ending on the script's `<eos>`.
    #[cfg(feature = "mlx-native")]
    fn marker_backend(script: Vec<u32>) -> MlxQwen35Backend {
        use crate::grammar::{EndTokens, shared_factory_from_tokenizer_value};
        let json: serde_json::Value = serde_json::from_str(MARKER_TOKENIZER).expect("json");
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(MARKER_TOKENIZER).expect("tokenizer");
        let mut backend =
            MlxQwen35Backend::with_token_script(script, SCRIPT_EOS, tokenizer, MARKER_VOCAB);
        backend.script_runner().with_vocab(MARKER_VOCAB);
        let end = EndTokens::from_eos_ids(&backend.eos_tokens).expect("eos");
        let factory = shared_factory_from_tokenizer_value(&json, end).expect("factory");
        assert!(backend.grammar_factory.set(Some(factory)).is_ok());
        backend
    }

    #[cfg(feature = "mlx-native")]
    fn weather_tool(params: &serde_json::Value) -> [crate::chat_io::ToolDef<'_>; 1] {
        [crate::chat_io::ToolDef {
            name: "get_weather",
            description: None,
            parameters: Some(params),
            response: None,
        }]
    }

    /// With thinking on, a forced call is still a call. The prompt used to end
    /// `<think>\n<tool_call>\n<function=`, so the prefill sat inside the open
    /// trace, the parser started in it, and the turn came back with the call
    /// as its reasoning and no `tool_calls`.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn a_forced_call_with_thinking_on_is_a_call() {
        use crate::chat_io::{PromptSource, ResolvedToolChoice};
        use crate::grammar::ToolCalls;
        // The prefill takes the first token (the step after it is the masked
        // one); the model then completes `<function=` + `get_weather>`.
        let script = vec![0, 15, 2, 4, 2, 5, 2, 7, 2, 8, 2, 9, SCRIPT_EOS];
        let mut backend = marker_backend(script);
        let params = weather_params();
        let tools = weather_tool(&params);
        let messages = vec![("user".to_string(), "weather in Seoul?".to_string())];
        let parsed = backend
            .chat_with_tools(
                PromptSource::Flat(&messages),
                &[],
                24,
                true,
                7,
                &tools,
                &ResolvedToolChoice::Required,
                ToolCalls::OneOrMore,
                |_| Ok(()),
                None,
            )
            .expect("tool decode loop");
        assert_eq!(parsed.tool_calls.len(), 1, "{parsed:?}");
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments["city"], "Seoul");
        assert_eq!(parsed.reasoning, "");
    }

    /// A named tool's call streams under its name: the name is in the
    /// prefill (`<function=get_weather>`), so the prefill's call start has to
    /// reach the engine, ahead of the arguments the model writes. The pieces
    /// add up to the finished call's arguments; off, none are sent.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn a_named_call_streams_its_arguments_after_its_name() {
        use crate::chat_io::BackendStreamEvent;
        use crate::grammar::ToolCalls;
        // The model continues `<function=get_weather>\n` with the body.
        let script = vec![4, 2, 5, 2, 7, 2, 8, 2, 9, SCRIPT_EOS];
        let run = |on: bool| {
            qwen_stream_tool_args::with(on, || {
                let mut backend = marker_backend(script.clone());
                let mut events = Vec::new();
                let parsed = backend
                    .chat_with_tools_impl(
                        vec![42],
                        "<tool_call>\n<function=get_weather>\n".to_string(),
                        Vec::new(),
                        None,
                        ToolCalls::OneOrMore,
                        24,
                        7,
                        None,
                        None,
                        Default::default(),
                        Default::default(),
                        Vec::new(),
                        false,
                        |ev| {
                            events.push(match ev {
                                BackendStreamEvent::ToolCallStart { name } => {
                                    format!("start {name}")
                                }
                                BackendStreamEvent::ToolCallArgs { fragment } => {
                                    fragment.to_string()
                                }
                                BackendStreamEvent::ToolCallEnd => "end".to_string(),
                                _ => "other".to_string(),
                            });
                            Ok(())
                        },
                    )
                    .expect("tool decode loop");
                (events, parsed)
            })
        };
        let (events, parsed) = run(true);
        assert_eq!(
            events.first().map(String::as_str),
            Some("start get_weather")
        );
        assert_eq!(events.last().map(String::as_str), Some("end"));
        assert_eq!(
            events[1..events.len() - 1].concat(),
            serde_json::to_string(&parsed.tool_calls[0].arguments).unwrap()
        );
        let (events, _) = run(false);
        assert_eq!(
            events,
            ["start get_weather"],
            "off: the call goes out after decode"
        );
    }

    /// In `tool_choice=auto` a call the model opens is held to the schema: it
    /// closes `get_weather` without the required `city`, and the mask puts the
    /// parameter where the closer was. Without a trigger, or with a decode loop
    /// that never shows the grammar an unmasked token, the auto grammar was
    /// built, logged as active, and masked nothing.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn an_auto_call_that_breaks_the_schema_is_masked() {
        use crate::chat_io::ResolvedToolChoice;
        // <tool_call> \n <function=get_weather> \n </function> \n </tool_call> <eos>
        let script = vec![1, 2, 3, 2, 8, 2, 9, SCRIPT_EOS];
        let (_, masked) = qwen_tool_grammar_auto::with(true, || {
            marker_loop(script.clone(), ResolvedToolChoice::Auto)
        });
        assert_eq!(
            masked.first(),
            Some(&(2, 2)),
            "the step after the opener is the first one masked: {masked:?}"
        );
        assert!(
            masked.contains(&(8, 4)),
            "`</function>` with `city` missing must become `<parameter=city>`: {masked:?}"
        );

        let (parsed, masked) =
            qwen_tool_grammar_auto::with(false, || marker_loop(script, ResolvedToolChoice::Auto));
        assert!(
            masked.is_empty(),
            "flag off, auto masks nothing: {masked:?}"
        );
        assert_eq!(
            parsed.tool_calls.len(),
            1,
            "and the call is parsed as written"
        );
    }

    /// A lazy grammar re-arms when its call closes, so the second call of a
    /// parallel turn is masked like the first.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn every_call_of_a_parallel_auto_turn_is_masked() {
        use crate::chat_io::ResolvedToolChoice;
        let mut script = scripted_call(5);
        script.push(2);
        script.extend([1, 2, 3, 2, 8, 2, 9, SCRIPT_EOS]);
        let (_, masked) =
            qwen_tool_grammar_auto::with(true, || marker_loop(script, ResolvedToolChoice::Auto));
        assert!(
            masked.contains(&(8, 4)),
            "the second call, missing `city`, must be masked too: {masked:?}"
        );
    }

    /// Prose that spells `<tool_call>` out of ordinary tokens stays prose. Read
    /// as text, it opened a call the model never made and swallowed the rest of
    /// the reply as its header.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn a_spelled_out_opener_stays_text() {
        use crate::chat_io::ResolvedToolChoice;
        // `<` `tool_call>` \n Seoul <eos>
        let script = vec![13, 14, 2, 5, SCRIPT_EOS];
        let (parsed, _) = qwen_markers_by_id::with(true, || {
            marker_loop(script.clone(), ResolvedToolChoice::Auto)
        });
        assert_eq!(parsed.visible, "<tool_call>\nSeoul");
        assert!(parsed.tool_calls.is_empty());

        // The marker id itself still opens a call.
        let (parsed, _) = qwen_markers_by_id::with(true, || {
            marker_loop(scripted_call(6), ResolvedToolChoice::Auto)
        });
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].arguments["city"], "Tokyo");
    }

    /// A checkpoint that does not declare `reasoning_effort` must report `None`
    /// no matter what the client asks for — and everything that renders OR
    /// MEASURES a prompt has to go through here to get that answer.
    ///
    /// Found by running it, not by reading it: on Qwen3.5-9B, whose template has
    /// no `reasoning_effort`, a `thinking: true` request prefilled **12** tokens
    /// and reported **54**. The renderer asked this function and was right; the
    /// token counter used the client's raw value and was not, so `usage` was
    /// 4.5x over and the context guard was reading the same inflated figure.
    #[test]
    fn effort_is_gated_on_the_checkpoint_declaring_it() {
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(SCRIPT_TOKENIZER).expect("tokenizer");
        let ov = SamplingOverrides {
            reasoning_effort: Some(crate::chat_io::ReasoningEffort::Low),
            ..Default::default()
        };

        // A 3.5 / 3.6 checkpoint: the level is dropped, whatever was asked.
        let pre_38 = MlxQwen35Backend::with_token_script(vec![], 0, tokenizer.clone(), 11);
        assert!(!pre_38.wants_reasoning_effort);
        assert_eq!(MlxBackend::Qwen35Family(pre_38).resolved_effort(&ov), None);

        // A 3.8 checkpoint: honoured without the operator setting anything.
        let mut v38 = MlxQwen35Backend::with_token_script(vec![], 0, tokenizer, 11);
        v38.wants_reasoning_effort = true;
        assert_eq!(
            MlxBackend::Qwen35Family(v38).resolved_effort(&ov),
            Some(crate::chat_io::ReasoningEffort::Low)
        );
    }

    /// A request that asks for randomness has to get a sampler.
    ///
    /// `temperature` and `top_p` were accepted and discarded on the entire Qwen
    /// family — `MlxBackend::chat` and its three siblings each opened with
    /// `let _ = (top_p, temperature, ov)`, so decoding was greedy no matter what
    /// the client sent, with no error. Measured on Qwen3.8-27B before the fix:
    /// `temperature: 1.5, top_p: 1.0` returned byte-identical text 4/4, with MTP
    /// both on and off.
    ///
    /// It hid because every test and every by-hand check ran at
    /// `temperature: 0`, where correct and broken produce the same bytes. So
    /// this pins both directions: greedy must stay `None` (the untouched argmax
    /// path, bit-identical), and anything else must produce a config.
    #[test]
    fn a_request_asking_for_randomness_gets_a_sampler() {
        use crate::SamplingOverrides;
        let plain = SamplingOverrides::default();

        // Greedy stays greedy — `None` routes to the original argmax call, so
        // existing outputs are unchanged rather than merely equivalent.
        assert!(
            MlxQwen35Backend::qwen_sampling_config(0.0, 1.0, &plain).is_none(),
            "temperature 0 must not build a sampler",
        );

        let hot = MlxQwen35Backend::qwen_sampling_config(1.5, 0.9, &plain)
            .expect("temperature 1.5 must sample");
        assert_eq!(hot.temperature, 1.5);
        assert_eq!(hot.top_p, 0.9);
        assert!(!hot.is_greedy());

        // top_p alone is not randomness: nucleus filtering with temperature 0
        // still leaves the argmax on top, so it must not silently turn a greedy
        // request into a sampled one.
        assert!(
            MlxQwen35Backend::qwen_sampling_config(0.0, 0.5, &plain).is_none(),
            "top_p without temperature is still greedy",
        );

        // A penalty IS a behaviour change at temperature 0 — it can move the
        // argmax — so it has to build a config even though nothing is random.
        let penalised = MlxQwen35Backend::qwen_sampling_config(
            0.0,
            1.0,
            &SamplingOverrides {
                repeat_penalty: Some(1.1),
                ..Default::default()
            },
        )
        .expect("a repeat penalty changes the output, so it must be applied");
        assert_eq!(penalised.temperature, 0.0);

        // Qwen must NOT inherit Gemma's 0.7 → 1.0 substitution; Gemma's own
        // comment says 1.0 is too hot here.
        let default_temp =
            MlxQwen35Backend::qwen_sampling_config(0.7, 1.0, &plain).expect("0.7 samples");
        assert_eq!(
            default_temp.temperature, 0.7,
            "0.7 means 0.7 on Qwen, not Gemma's substituted 1.0",
        );

        // `seed` has to reach the config or reproducible sampling is a lie.
        let seeded = MlxQwen35Backend::qwen_sampling_config(
            1.0,
            1.0,
            &SamplingOverrides {
                seed: Some(12345),
                ..Default::default()
            },
        )
        .expect("seeded request samples");
        assert_eq!(seeded.seed, 12345);

        // And a request that names no seed must not land on the degenerate one.
        // `Xorshift64::new(0)` substitutes a fixed constant rather than locking
        // at zero, so a `seed: 0` default samples *the same stream every time* —
        // measured: `temperature: 1.5` gave 4/4 byte-identical replies, which
        // looks exactly like sampling still being ignored.
        assert_ne!(
            MlxQwen35Backend::qwen_sampling_config(1.0, 1.0, &plain)
                .expect("samples")
                .seed,
            0,
            "a seedless request must draw a fresh seed, not replay one stream",
        );
    }

    /// A replayed assistant turn must be a token-prefix of what the model was
    /// actually fed, on the checkpoints whose template says so.
    ///
    /// The two spellings differ only in their default, and no client sends
    /// `preserve_thinking`, so the default decides everything:
    ///
    /// * 3.6 — `(preserve_thinking is defined and preserve_thinking is true)`
    /// * 3.8 — `preserve_thinking is undefined or preserve_thinking is true`
    ///
    /// Rendering 3.8 the 3.6 way is not cosmetic. A `thinking: false` generation
    /// prompt ends with `<think>\n\n</think>\n\n`, and the model's reply follows
    /// it; a replay that drops the block diverges from the KV at that exact
    /// token. Measured on Qwen3.8-27B: the replayed turn occupied 16 tokens of
    /// framing where generation had produced 2, `prompt.starts_with(stored)`
    /// failed at the first assistant token, and `session_id` re-prefilled the
    /// whole conversation every turn while reporting nothing.
    ///
    /// Matching on the bare name would answer `true` for 3.6, whose template
    /// mentions `preserve_thinking` only to require that it be set explicitly —
    /// so the discriminator is the `is undefined` clause.
    #[test]
    fn a_replayed_assistant_turn_matches_what_the_model_was_fed() {
        // The two real clauses, verbatim from the shipped templates.
        assert!(template_preserves_thinking(
            "{%- if preserve_thinking is undefined or preserve_thinking is true or \
             (loop.index0 > ns.last_query_index) %}"
        ));
        assert!(!template_preserves_thinking(
            "{%- if (preserve_thinking is defined and preserve_thinking is true) or \
             (loop.index0 > ns.last_query_index) %}"
        ));
        // A template with no such branch at all (3.5) keeps the old rendering.
        assert!(!template_preserves_thinking(
            "{%- elif message.role == \"assistant\" %}"
        ));

        let convo = [
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
            ("assistant".to_string(), "A1".to_string()),
            ("user".to_string(), "U2".to_string()),
        ];

        // 3.6 must render byte-identically to before this existed.
        let legacy = format_qwen3_chat(&convo, &[], false, None, false);
        assert!(
            legacy.contains("<|im_start|>assistant\nA1<|im_end|>"),
            "a checkpoint that does not preserve thinking must be unchanged:\n{legacy}",
        );

        // 3.8 replays the block, and the result must literally extend the
        // previous turn's generation prompt — that is the property the session
        // reuse check tests, so assert it rather than the substring alone.
        let preserved = format_qwen3_chat(&convo, &[], false, None, true);
        assert!(
            preserved.contains("<|im_start|>assistant\n<think>\n\n</think>\n\nA1<|im_end|>"),
            "3.8 replays the think block:\n{preserved}",
        );
        let turn1_prompt = format_qwen3_chat(&convo[..2], &[], false, None, true);
        assert!(
            preserved.starts_with(&format!("{turn1_prompt}A1<|im_end|>\n")),
            "turn 2 must extend turn 1's prompt + its reply, or the KV cannot be \
             reused:\nturn1={turn1_prompt:?}\nturn2={preserved:?}",
        );

        // RED before: the reply as a client hands it back, with the newlines a
        // stream can carry around it, was written verbatim (`</think>\n\n\n\nA1`)
        // instead of trimmed as the template and the tools renderer write it.
        let mut padded = convo.clone();
        padded[2].1 = "\n\nA1\n".to_string();
        assert_eq!(
            format_qwen3_chat(&padded, &[], false, None, true),
            preserved
        );
    }

    /// Does reusing a session's KV give the same tokens as prefilling the
    /// whole prompt?
    ///
    /// `prefill_chunk_equivalence` already established that splitting a
    /// *prefill* into chunks is output-invariant — bit-identical ids at
    /// 256/512/1024/2048 on 8K and 20K prompts, because RoPE and the causal
    /// sentinel key off `cache.offset()` and the linear-attention layers carry
    /// their conv/SSM state through the cache. `extend` calls that same
    /// `forward_chunked` on that same cache, so the argument should cover
    /// session reuse too.
    ///
    /// A `session_id` conversation and the same conversation cold-prefilled did
    /// produce different reasoning traces on Qwen3.8-27B. The cause was an
    /// off-by-one in the session store, not arithmetic: a turn's last returned
    /// token is never fed, yet the session listed it, so the next turn's
    /// `extend` started one token late (`session::held_tokens` fixes it, and
    /// `a_completion_continuing_its_reply_equals_a_cold_one` guards it). This
    /// test had the same slip until its session arm fed that token.
    ///
    /// What session reuse still does that chunked prefill does not: the tokens
    /// between the two prompts went through the cache **one at a time** as
    /// decode steps (M=1) rather than inside a bulk chunk (M=N), a different
    /// matmul, so their keys and values need not equal a prefill's in every
    /// bit. The three arms separate that from `extend` itself.
    #[test]
    #[ignore = "needs a real Qwen checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn session_reuse_reproduces_a_cold_prefill() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            return;
        };
        // Long enough for a near-tie to show up (the measured divergence was at
        // 44), short enough to keep the three arms under a minute. Edit here
        // rather than reaching for an env var: the flag ratchet in
        // `cargo xtask flags` counts every hand-rolled `env::var`, and a
        // test-only knob is not worth spending one on.
        let n_gen: usize = 48;

        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let MlxBackend::Qwen35Family(m) = &mut backend else {
            panic!("this equivalence only concerns the Qwen path");
        };

        let convo = [(
            "user".to_string(),
            "Summarize the history of the printing press in detail.".to_string(),
        )];
        let p = m.build_chat_input(&convo, false, None).expect("prompt");
        let follow = [
            ("user".to_string(), "x".to_string()),
            ("assistant".to_string(), "y".to_string()),
            ("user".to_string(), "And another one.".to_string()),
        ];
        let rendered = m.build_chat_input(&follow, false, None).expect("suffix");
        let s: Vec<u32> = rendered[rendered.len().saturating_sub(16)..].to_vec();

        fn decode_n(
            m: &mut MlxQwen35Backend,
            seq: u64,
            first: u32,
            pos: usize,
            n: usize,
        ) -> Vec<u32> {
            let (mut last, mut pos) = (first, pos);
            let mut out = vec![first];
            for _ in 1..n {
                let (tok, p) = m.decode_step(seq, last, pos).expect("decode");
                out.push(tok);
                last = tok;
                pos = p;
            }
            out
        }

        // Arm C — what a session actually does: prefill, decode, then extend.
        let (first, pos) = m.prefill(1, &p).expect("prefill P");
        let g = decode_n(m, 1, first, pos, n_gen);
        // `decode_n` returns the token it generated last without feeding it, so the extend
        // feeds that token ahead of the suffix: the cache then holds P + G + S, as in A and B.
        let mut tail = vec![*g.last().expect("generated tokens")];
        tail.extend_from_slice(&s);
        let (cf, cp) = m.runner.extend(1, &tail).expect("extend after decode");
        let c = decode_n(m, 1, cf, cp, n_gen);
        m.remove_seq(1).ok();

        let mut p_plus_g = p.clone();
        p_plus_g.extend_from_slice(&g);
        let mut full = p_plus_g.clone();
        full.extend_from_slice(&s);

        // Arm A — the same tokens, cold.
        let (af, ap) = m.prefill(2, &full).expect("prefill full");
        let a = decode_n(m, 2, af, ap, n_gen);
        m.remove_seq(2).ok();

        // Arm B — bulk prefill up to the suffix, then extend. Isolates `extend`
        // from the single-token decode path.
        let (_bf, _bp) = m.prefill(3, &p_plus_g).expect("prefill P+G");
        let (bf, bp) = m.runner.extend(3, &s).expect("extend after bulk");
        let b = decode_n(m, 3, bf, bp, n_gen);
        m.remove_seq(3).ok();

        let diff = |x: &[u32], y: &[u32]| x.iter().zip(y).position(|(i, j)| i != j);
        let ab = diff(&a, &b);
        let ac = diff(&a, &c);
        eprintln!("prompt={} gen={} suffix={}", p.len(), g.len(), s.len());
        eprintln!("  A cold    {:?}", &a[..a.len().min(10)]);
        eprintln!("  B extend  {:?}", &b[..b.len().min(10)]);
        eprintln!("  C session {:?}", &c[..c.len().min(10)]);
        eprintln!("  A vs B: {ab:?}   A vs C: {ac:?}");
        eprintln!(
            "  verdict: {}",
            match (ab, ac) {
                (None, None) => "reuse is exact",
                (None, Some(_)) => "the single-token DECODE path is not bulk-equivalent",
                (Some(_), _) => "`extend` itself diverges from prefill",
            }
        );
        // `extend` is exact and must stay that way — this is the invariant
        // worth guarding, and it held: A and B were bit-identical.
        assert_eq!(ab, None, "extend must reproduce a bulk prefill exactly");
        // The session arm is not asserted equal: its generated tokens' cache
        // came from decode steps, a different matmul than a prefill's, so a
        // near-tie could flip on some prompt. None did: all 48 tokens equal
        // the cold prefill's on Qwen3.6-35B-A3B, Qwen3.6-27B and Qwen3.8-27B.
        //
        // What IS asserted is that the immediate next-token prediction agrees.
        // A cache that had genuinely diverged (a token fed twice, or skipped,
        // as the session store once skipped one) does not survive one token,
        // so this separates float drift from a wrong KV without a threshold.
        assert!(
            ac.is_none_or(|i| i > 0),
            "the first token after reuse must match a cold prefill; \
             diverging immediately means the reused KV is wrong, not imprecise"
        );
    }

    /// A completion that continues the previous one's prompt and reply extends that session, and
    /// must answer as a cold prefill of the same prompt does. The previous turn's last token was
    /// returned but never fed (each decode step feeds the token before the one it returns), so the
    /// session may only claim the tokens before it; the next turn then feeds it.
    #[test]
    #[ignore = "needs a real Qwen checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn a_completion_continuing_its_reply_equals_a_cold_one() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            return;
        };
        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let MlxBackend::Qwen35Family(m) = &mut backend else {
            panic!("this equivalence only concerns the Qwen path");
        };
        let user = |text: &str| [("user".to_string(), text.to_string())];
        let p = m
            .build_chat_input(
                &user("Summarize the history of the printing press."),
                false,
                None,
            )
            .expect("prompt");
        let reply = m.completion_session(&p, 24, Some("turn")).expect("turn 1");
        let rendered = m
            .build_chat_input(&user("And another one."), false, None)
            .expect("suffix");
        let mut next = p;
        next.extend_from_slice(&reply);
        next.extend_from_slice(&rendered[rendered.len().saturating_sub(16)..]);
        let warm = m
            .completion_session(&next, 24, Some("turn"))
            .expect("turn 2");
        let cold = m.completion_session(&next, 24, Some("cold")).expect("cold");
        assert_eq!(
            warm, cold,
            "the extended session must answer as a cold prefill"
        );
    }

    /// With an MTP head installed, a chat turn decodes through MTP cycles, answers as the plain
    /// greedy decode does, and leaves the session holding what the cycles fed: the next turn,
    /// continuing it, answers as a cold prefill of the same conversation does.
    ///
    /// A cycle commits one or two tokens (K=1) and feeds all but the last, so a token limit that
    /// falls inside a cycle leaves a fed token past the answer, which the session must hold. The
    /// limits below are swept until one does, and that turn is the one continued.
    #[test]
    #[ignore = "needs a Qwen checkpoint with an MTP head; set LUMEN_QWEN35_MODEL_DIR"]
    fn an_mtp_session_turn_answers_and_holds_as_the_plain_decode() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            return;
        };
        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let MlxBackend::Qwen35Family(m) = &mut backend else {
            panic!("MTP only concerns the Qwen path");
        };
        assert!(
            m.mtp_draft_count().is_some(),
            "the checkpoint must carry an MTP head and the request must take MTP"
        );
        let msg = |role: &str, text: &str| (role.to_string(), text.to_string());
        let q1 = [msg("user", "Summarize the history of the printing press.")];
        let prompt = m.build_chat_input(&q1, false, None).expect("prompt");

        // The plain greedy reply, long enough for every limit below.
        let seq = m.alloc_seq_id();
        let (mut last, mut pos) = m.prefill(seq, &prompt).expect("prefill");
        let mut plain = vec![last];
        while plain.len() < 40 && !m.eos_tokens.contains(&last) {
            (last, pos) = m.decode_step(seq, last, pos).expect("decode");
            plain.push(last);
        }
        m.remove_seq(seq).ok();
        assert_eq!(
            plain.len(),
            40,
            "the reply must not end before the limits swept"
        );

        let mut overfed = None;
        for n in 24..=36 {
            let id = format!("mtp{n}");
            let reply = m
                .chat_streaming_session(
                    &q1,
                    n,
                    false,
                    Some(&id),
                    |_| ControlFlow::Continue(()),
                    None,
                )
                .expect("turn 1");
            assert_eq!(
                reply,
                m.decode(&plain[..n]).expect("detokenize"),
                "limit {n}: MTP must answer as the plain greedy decode"
            );
            // The answer's last token is never fed; a cycle crossing the limit fed more.
            let held = m.sessions.get(&id).expect("session").tokens.len();
            assert!(
                held >= prompt.len() + n - 1,
                "limit {n}: the session holds too little"
            );
            if held > prompt.len() + n - 1 {
                overfed = Some((n, reply));
                break;
            }
        }
        let (n, reply) = overfed.expect("some limit must fall inside a cycle");

        let conversation = [
            q1[0].clone(),
            msg("assistant", &reply),
            msg("user", "Now its effect on science, in two sentences."),
        ];
        let warm = m
            .chat_streaming_session(
                &conversation,
                24,
                false,
                Some(&format!("mtp{n}")),
                |_| ControlFlow::Continue(()),
                None,
            )
            .expect("turn 2");
        let cold = m
            .chat_streaming_session(
                &conversation,
                24,
                false,
                Some("cold"),
                |_| ControlFlow::Continue(()),
                None,
            )
            .expect("cold");
        assert_eq!(
            warm, cold,
            "a session continued after a cycle that crossed the limit must answer as a cold prefill"
        );
    }

    /// A rollback point must not change a single token — neither in the turn
    /// that places it nor in the turn that resumes from it.
    ///
    /// The point is placed by cutting the prefill, and `session_feed` only cuts
    /// on the bulk pass's own chunk grid. That is an argument about how the
    /// runner feeds chunks; this is the measurement.
    /// Turn one with points on must equal turn one with them off, and a resumed
    /// turn two must equal a cold prefill of the same prompt. The lengths put
    /// the prefill's last chunk at 4, 20 and 50 rows (short, inside the
    /// small-row kernel range, and bulk), at a full grid of two chunks, and at
    /// one short prompt, so each branch of the planner is taken. Run it on a
    /// dense and a mixture-of-experts checkpoint, and again after every MLX
    /// bump: a dense cut inside a chunk passed this on MLX 0.30 and failed it
    /// on 0.32, when split-K made a call's sums depend on its row count.
    #[test]
    #[ignore = "needs a real Qwen checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn a_rollback_point_changes_no_token() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            return;
        };
        let n_gen = 48;
        let user = "Summarize the text above in two sentences.";
        let sentence = "The printing press changed how ideas spread across Europe.";

        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let MlxBackend::Qwen35Family(m) = &mut backend else {
            panic!("rollback points only concern the Qwen path");
        };
        let as_owned = |msgs: &[(&str, &str)]| -> Vec<(String, String)> {
            msgs.iter()
                .map(|(r, c)| (r.to_string(), c.to_string()))
                .collect()
        };
        let run = |m: &mut MlxQwen35Backend, on: bool, msgs: &[(String, String)], sid: &str| {
            session_rollback_enabled::with(on, || {
                m.chat_streaming_session(
                    msgs,
                    n_gen,
                    false,
                    Some(sid),
                    |_| ControlFlow::Continue(()),
                    None,
                )
                .expect("chat turn")
            })
        };

        let grid = m
            .runner
            .prefill_grid()
            .expect("native runner reports its grid");
        let chunk = grid.requested();
        eprintln!("chunk={chunk}");
        for target in [
            600,
            2 * chunk + 4,
            2 * chunk + 20,
            2 * chunk + 50,
            2 * chunk,
        ] {
            // Grow the system prompt to the target length, a sentence at a time
            // while far off and a word at a time close by.
            let mut system = sentence.to_string();
            let n = loop {
                let msgs = as_owned(&[("system", &system), ("user", user)]);
                let n = m
                    .build_chat_input(&msgs, false, None)
                    .expect("prompt")
                    .len();
                if n >= target {
                    break n;
                }
                system.push_str(if target - n > 40 {
                    " The press spread ideas."
                } else {
                    " ok"
                });
            };
            let turn1 = as_owned(&[("system", &system), ("user", user)]);

            let off1 = run(m, false, &turn1, "off");
            let on1 = run(m, true, &turn1, "on");
            let point = m.sessions.get("on").and_then(|s| s.rollback_len);
            eprintln!("prompt={n} last-chunk={} point={point:?}", n % chunk);
            assert_eq!(
                on1, off1,
                "turn one changed with a rollback point (prompt {n})"
            );

            let mut turn2 = turn1.clone();
            turn2.push(("assistant".into(), on1.clone()));
            turn2.push(("user".into(), "Now say it in one sentence.".into()));
            let p2 = m.build_chat_input(&turn2, false, None).expect("prompt 2");
            let session = m.sessions.get("on").expect("session kept");
            if point.is_none() {
                // Points go on chunk boundaries, so only a prompt shorter
                // than a chunk may lack one.
                assert!(n < chunk, "no rollback point placed (prompt {n})");
                eprintln!("  no chunk boundary before the header; nothing to resume");
            } else if session.extends(&p2) {
                eprintln!("  turn two extends the whole session; not a resume");
            } else {
                assert!(
                    session.resumes_at(&p2).is_some(),
                    "turn two must be able to resume (prompt {n}, point {point:?})"
                );
                let cold2 = run(m, false, &turn2, "cold");
                let resumed2 = run(m, true, &turn2, "on");
                assert_eq!(
                    resumed2, cold2,
                    "a resumed turn must equal a cold prefill (prompt {n}, point {point:?})"
                );
            }
            for sid in ["off", "on", "cold"] {
                m.drop_session(sid);
            }
        }
    }

    /// What the prefill guard lets go of on the real checkpoint: the sessions and prefix snapshots
    /// a few long turns leave behind hold memory, each step gives some back, and the next request
    /// still answers (from nothing). `LUMEN_QWEN35_MODEL_DIR` is the checkpoint folder (a Hub
    /// snapshot of links counts: the weights are read through them).
    #[cfg(feature = "mlx-native")]
    #[test]
    #[ignore = "needs a real Qwen checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn shedding_gives_back_what_the_sessions_and_snapshots_held() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            return;
        };
        let active = || metal_memory::get_active_memory().expect("active memory") as u64;
        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let MlxBackend::Qwen35Family(m) = &mut backend else {
            panic!("this concerns the Qwen path");
        };
        m.prefix_store = prefix_cache::PrefixCacheStore::with_incremental(true, 4, false);
        // MLX maps the weights lazily: active memory reads ~0 until the first forward, which is
        // why the guard takes the larger of it and the weight files. One short turn first, so
        // what is measured against is the loaded model.
        let warm = vec![("user".to_string(), "Hi".to_string())];
        session_rollback_enabled::with(true, || {
            m.chat_streaming_session(
                &warm,
                4,
                false,
                Some("warm"),
                |_| ControlFlow::Continue(()),
                None,
            )
        })
        .expect("a warm-up turn");
        m.drop_session("warm");
        let at_load = active();
        assert!(
            at_load > m.weight_file_bytes / 2,
            "resident {at_load} B after a forward against weight files of {} B",
            m.weight_file_bytes
        );

        // Three conversations of about two thousand tokens, each its own session.
        let words = |seed: usize| -> String {
            (0..1400)
                .map(|i| format!("w{}", (i * 31 + seed * 7919) % 997))
                .collect::<Vec<_>>()
                .join(" ")
        };
        for (i, sid) in ["g1", "g2", "g3"].into_iter().enumerate() {
            let msgs = vec![(
                "user".to_string(),
                format!("Count the words you are given, then say OK. {}", words(i)),
            )];
            session_rollback_enabled::with(true, || {
                m.chat_streaming_session(
                    &msgs,
                    8,
                    false,
                    Some(sid),
                    |_| ControlFlow::Continue(()),
                    None,
                )
            })
            .expect("a turn");
        }
        // And two through the prefix cache: a snapshot each.
        for (i, user) in ["U one", "U two"].into_iter().enumerate() {
            let messages = vec![
                ("system".to_string(), format!("Be brief. {}", words(10 + i))),
                ("user".to_string(), user.to_string()),
            ];
            let seq = m.alloc_seq_id();
            m.chat_streaming_with_images(
                &messages,
                &[Vec::new(), Vec::new()],
                8,
                false,
                seq,
                |_| ControlFlow::Continue(()),
                None,
            )
            .expect("a prefix-cached turn");
        }
        let held = active();
        let (sessions, snapshots) = (m.session_count(), m.prefix_cache_count());
        assert!(
            sessions >= 1 && snapshots >= 1,
            "{sessions} sessions, {snapshots} snapshots"
        );
        assert!(
            held > at_load,
            "the retained state holds memory: {held} vs {at_load}"
        );

        // An overage of 0 is covered by whatever is in use: this is the steps, not the rule.
        let mut gave = Vec::new();
        let mut last = held;
        while m.shed(Shed::OlderPoints, 0) {
            let now = active();
            gave.push(("snapshot", last.saturating_sub(now)));
            last = now;
        }
        assert_eq!(
            m.prefix_cache_count(),
            0,
            "every snapshot was let go of, one a step"
        );
        let after_snapshots = last;
        assert!(
            after_snapshots < held,
            "the snapshots held memory: {after_snapshots} vs {held}"
        );
        while m.shed(Shed::Conversation, 0) {
            let now = active();
            gave.push(("session", last.saturating_sub(now)));
            last = now;
        }
        assert_eq!(
            m.session_count(),
            0,
            "every session was let go of, one a step"
        );
        assert!(
            last < after_snapshots,
            "the sessions held memory: {last} vs {after_snapshots}"
        );
        eprintln!(
            "[shed] load {at_load} B, held {held} B ({sessions} sessions, {snapshots} snapshots), \
             snapshots shed {after_snapshots} B, sessions shed {last} B, weight files {} B; \
             steps {gave:?}",
            m.weight_file_bytes
        );

        // More than all of it could cover is not let go of (there is nothing left here, so ask
        // again with state), and the next request starts from nothing and answers.
        let msgs = vec![(
            "user".to_string(),
            "Name one primary color. One word.".to_string(),
        )];
        let reply = session_rollback_enabled::with(true, || {
            m.chat_streaming_session(
                &msgs,
                8,
                false,
                Some("after"),
                |_| ControlFlow::Continue(()),
                None,
            )
        })
        .expect("a turn after");
        assert!(!reply.trim().is_empty(), "no reply after the sessions went");
        assert_eq!(m.session_count(), 1);
        assert!(
            !m.shed(Shed::Conversation, u64::MAX),
            "an overage the weights-excluded memory cannot cover is not worth a session"
        );
        assert_eq!(m.session_count(), 1);
        m.drop_session("after");
    }

    /// Flash-Next on the shared guard: the backend answers a prediction at all (a `None` there is
    /// a guard that never runs), it counts what the plan holds as resident rather than the
    /// checkpoint's files (which are mostly experts on the SSD), and what retained state could
    /// give back is what is in use beyond that.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn flash_next_is_measured_against_what_its_plan_holds_not_its_files() {
        const GB: u64 = 1_000_000_000;
        let runner =
            RunnerImpl::Qwen4Exp(Box::new(crate::qwen4_exp::runner::tests::planned_to_hold(
                crate::qwen4_exp::runner::tests::tiny_runner(16),
                10 * GB,
            )));
        let files = 400 * GB;
        assert_eq!(runner_held_bytes(&runner, files), 10 * GB);
        let peak = runner_prefill_peak(&runner, files, 4 * GB, 100, 30 * GB)
            .expect("Flash-Next answers a prediction");
        assert_eq!(
            peak.resident,
            10 * GB,
            "the plan's trunk and pool, not 400 GB of files"
        );
        assert!(!peak.exceeds());
        // Retained state crowds the plan: in use past what it holds, so the prompt's reserve no
        // longer fits under the working set. The line is exactly the working set.
        let reserve = runner_prefill_peak(&runner, files, 0, 5_000, 30 * GB)
            .expect("a prediction")
            .transient;
        let at = |active: u64| runner_prefill_peak(&runner, files, active, 5_000, 30 * GB);
        assert!(!at(30 * GB - reserve).expect("a prediction").exceeds());
        assert!(at(30 * GB - reserve + 1).expect("a prediction").exceeds());
        // What letting go of state could give back is what is in use beyond the plan's figure:
        // against the files it would never be anything.
        assert!(retained::could_cover(
            GB,
            12 * GB,
            runner_held_bytes(&runner, files)
        ));
        assert!(!retained::could_cover(GB, 12 * GB, files));
    }

    /// What the prefill guard sees and lets go of on a real Gemma 4: the backend answers a
    /// prediction at all (a `None` there is a guard that never runs), the snapshots a few long
    /// turns leave behind hold memory, each step gives some back, and the next request still
    /// answers (from nothing). `LUMEN_GEMMA4_MODEL_DIR` is the checkpoint folder.
    #[cfg(feature = "mlx-native")]
    #[test]
    #[ignore = "needs a real Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn the_guard_reaches_gemma_and_shedding_gives_back_what_the_snapshots_held() {
        let Ok(dir) = std::env::var("LUMEN_GEMMA4_MODEL_DIR") else {
            return;
        };
        let active = || metal_memory::get_active_memory().expect("active memory") as u64;
        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let ask = |b: &mut MlxBackend, key: &str, system: String| {
            b.as_gemma4_mut()
                .expect("a Gemma 4 backend")
                .chat_with_prefix_cache(
                    &[
                        ("system".to_string(), system),
                        (
                            "user".to_string(),
                            "Name one primary color. One word.".to_string(),
                        ),
                    ],
                    8,
                    0.0,
                    1.0,
                    &SamplingOverrides::default(),
                    false,
                    key,
                    &[],
                    &chat_io::ResolvedToolChoice::Auto,
                )
                .expect("a Gemma turn")
        };
        // Right after the load the weights are not mapped: little is in use, and the guard counts
        // the files in their place rather than measure the first request against an empty machine.
        let before_any_forward = backend
            .prefill_peak(4096)
            .expect("the guard predicts for Gemma 4");
        let files = retained::weight_bytes_in(std::path::Path::new(&dir));
        assert!(
            before_any_forward.resident >= files / 2,
            "resident {} B before the first forward against weight files of {files} B (in use {} B)",
            before_any_forward.resident,
            active()
        );
        // Weights map lazily: one short turn first, so what is measured against is the loaded model.
        ask(&mut backend, "warm", "Be terse.".to_string());
        backend.as_gemma4_mut().unwrap().drop_prefix_cache("warm");
        let at_load = active();

        let peak = backend
            .prefill_peak(4096)
            .expect("the guard predicts for Gemma 4");
        assert!(!peak.exceeds(), "a 4K prompt on a quiet machine is refused");
        assert!(
            peak.resident >= at_load,
            "resident {} B is under what is in use {at_load} B",
            peak.resident
        );

        // Three keys, each a ~5K-token system prompt of its own: a snapshot (or two) each.
        for i in 0..3 {
            let filler = format!(
                "Document {i}. {}",
                "The quick brown fox jumps over the lazy dog. ".repeat(500)
            );
            ask(&mut backend, &format!("shed-{i}"), filler);
        }
        let held_count = backend.as_gemma4().unwrap().prefix_cache_count();
        let held = active();
        assert!(held_count >= 3, "snapshots were kept: {held_count}");
        assert!(held > at_load, "snapshots hold memory: {held} vs {at_load}");

        let mut steps = 0;
        while backend.shed_retained(Shed::OlderPoints, 0) {
            steps += 1;
            assert!(steps <= held_count, "more steps than snapshots");
        }
        let after_older = active();
        assert_eq!(
            backend.as_gemma4().unwrap().prefix_cache_count(),
            1,
            "the newest is the conversation: the older points go, it stays"
        );
        assert_eq!(steps, held_count - 1);
        assert!(
            after_older < held,
            "the older snapshots held memory: {after_older} vs {held}"
        );

        assert!(backend.shed_retained(Shed::Conversation, 0));
        let last = active();
        assert_eq!(backend.as_gemma4().unwrap().prefix_cache_count(), 0);
        assert!(
            last < after_older,
            "the last snapshot held memory: {last} vs {after_older}"
        );
        eprintln!(
            "[shed] load {at_load} B, held {held} B ({held_count} snapshots), older shed {after_older} B, \
             last shed {last} B; predicted resident {} B, 4K peak adds {} B",
            peak.resident, peak.transient
        );

        // The next request starts from nothing and answers; with nothing left there is nothing
        // to let go of, however much would be needed.
        let reply = ask(&mut backend, "after", "Be terse.".to_string());
        assert!(
            !(reply.visible.trim().is_empty() && reply.reasoning.trim().is_empty()),
            "no reply after the snapshots went"
        );
        backend.as_gemma4_mut().unwrap().drop_prefix_cache("after");
        assert!(!backend.shed_retained(Shed::Conversation, u64::MAX));
    }

    /// A conversation state restored from disk must not change a single token.
    ///
    /// The disk tier stores a turn's rollback point — a state at a cut of the
    /// prefill — and a later process restores it into a fresh sequence and
    /// feeds the rest on the same cuts. That is the in-RAM resume, with a
    /// write and a read in between, so the reply must equal a cold prefill of
    /// the same prompt token for token. The RAM copy is dropped before the
    /// second turn, so the only way to reuse anything is the disk.
    #[test]
    #[ignore = "needs a real Qwen checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn a_disk_restored_state_changes_no_token() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            return;
        };
        let n_gen = 48;
        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let MlxBackend::Qwen35Family(m) = &mut backend else {
            panic!("the session disk tier concerns the Qwen path");
        };
        let run = |m: &mut MlxQwen35Backend, msgs: &[(String, String)], sid: &str| {
            session_rollback_enabled::with(true, || {
                m.chat_streaming_session(
                    msgs,
                    n_gen,
                    false,
                    Some(sid),
                    |_| ControlFlow::Continue(()),
                    None,
                )
                .expect("chat turn")
            })
        };
        fn native(m: &mut MlxQwen35Backend) -> &mut NativeMlxRunner {
            m.runner.native_mut().expect("native runner")
        }

        // A system prompt two chunks and a bit long, so the point lands on the
        // second grid boundary and the restored state spans more than one chunk.
        let chunk = m.runner.prefill_grid().expect("grid").requested();
        let mut system = String::from("The printing press changed how ideas spread across Europe.");
        let user = "Summarize the text above in two sentences.";
        while m
            .build_chat_input(
                &[
                    ("system".into(), system.clone()),
                    ("user".into(), user.into()),
                ],
                false,
                None,
            )
            .expect("prompt")
            .len()
            < 2 * chunk + 50
        {
            system.push_str(" The press spread ideas.");
        }
        let turn1 = vec![
            ("system".to_string(), system),
            ("user".to_string(), user.to_string()),
        ];

        // Reference: both turns with no disk tier.
        native(m).set_disk_root_for_test(None);
        let reply1 = run(m, &turn1, "cold1");
        let mut turn2 = turn1.clone();
        turn2.push(("assistant".into(), reply1.clone()));
        turn2.push(("user".into(), "Now say it in one sentence.".into()));
        let cold2 = run(m, &turn2, "cold2");
        m.drop_session("cold1");
        m.drop_session("cold2");

        // Turn one with the tier on persists its point.
        let tmp = tempfile::tempdir().expect("tempdir");
        native(m).set_disk_root_for_test(Some(tmp.path()));
        assert_eq!(
            run(m, &turn1, "a"),
            reply1,
            "turn one changed with the disk tier on"
        );
        let point = m
            .sessions
            .get("a")
            .and_then(|s| s.rollback_len)
            .expect("a rollback point");
        assert_eq!(
            native(m).disk_entries_for_test(),
            1,
            "the point was not persisted"
        );
        m.drop_session("a");

        // Nothing in RAM: turn two can only reuse through the disk.
        let p2 = m.build_chat_input(&turn2, false, None).expect("prompt 2");
        let probe = 1_000_000;
        let turns = m.session_turns(&p2);
        let restored = native(m)
            .restore_point(probe, &p2, &turns)
            .expect("restore");
        assert_eq!(
            restored,
            Some(point),
            "turn two must restore the persisted point"
        );
        native(m).remove_seq(probe).expect("drop probe");
        let resumed2 = run(m, &turn2, "b");
        assert_eq!(
            resumed2, cold2,
            "a turn restored from disk must equal a cold prefill (point {point})"
        );
        m.drop_session("b");
        native(m).set_disk_root_for_test(None);
    }

    /// A long conversation resumes from its rollback point, in RAM and from
    /// disk, exactly as its next turn prefills cold.
    ///
    /// Past where the scores budget binds (about 61K tokens at 16 heads, 41K at
    /// 24) the chunks shrink. When they shrank by the prompt's whole length,
    /// each turn of a long conversation was cut on its own grid: the point turn
    /// one left was not a cut of turn two's cold prefill, a resume from it fed
    /// the prefix in other chunks than a cold run, and its disk key, which names
    /// the grid, was never looked up again. Turn one here is ~66K tokens.
    #[test]
    #[ignore = "needs a real Qwen checkpoint; set LUMEN_QWEN35_MODEL_DIR"]
    fn a_long_conversation_resumes_on_the_grid_of_its_cold_prefill() {
        let Ok(dir) = std::env::var("LUMEN_QWEN35_MODEL_DIR") else {
            return;
        };
        let target: usize = std::env::var("LUMEN_TEST_LONG_PROMPT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(66_000);
        let n_gen = 48;
        let mut backend = MlxBackend::load(&dir).expect("load checkpoint");
        let MlxBackend::Qwen35Family(m) = &mut backend else {
            panic!("the session grid concerns the Qwen path");
        };
        let run = |m: &mut MlxQwen35Backend, msgs: &[(String, String)], sid: &str| {
            session_rollback_enabled::with(true, || {
                m.chat_streaming_session(
                    msgs,
                    n_gen,
                    false,
                    Some(sid),
                    |_| ControlFlow::Continue(()),
                    None,
                )
                .expect("chat turn")
            })
        };
        fn native(m: &mut MlxQwen35Backend) -> &mut NativeMlxRunner {
            m.runner.native_mut().expect("native runner")
        }

        // A system prompt of `target` tokens, sized from a measured repeat.
        let user = "Summarize the text above in two sentences.";
        let unit = " The printing press changed how ideas spread across the cities of Europe.";
        let len_of = |m: &MlxQwen35Backend, system: &str| {
            m.build_chat_input(
                &[
                    ("system".into(), system.to_string()),
                    ("user".into(), user.into()),
                ],
                false,
                None,
            )
            .expect("prompt")
            .len()
        };
        let mut reps = target / 12;
        let system = loop {
            let system = unit.repeat(reps);
            let n = len_of(m, &system);
            if n >= target {
                break system;
            }
            reps = reps * target / n.max(1) + 8;
        };
        let turn1 = vec![
            ("system".to_string(), system),
            ("user".to_string(), user.to_string()),
        ];
        eprintln!("turn one: {} tokens", len_of(m, &turn1[0].1));

        // Turn two cold, and turn two resumed in RAM from turn one's point.
        native(m).set_disk_root_for_test(None);
        let reply1 = run(m, &turn1, "warm");
        let point = m
            .sessions
            .get("warm")
            .and_then(|s| s.rollback_len)
            .expect("a rollback point");
        let mut turn2 = turn1.clone();
        turn2.push(("assistant".into(), reply1.clone()));
        turn2.push(("user".into(), "Now say it in one sentence.".into()));
        let cold2 = run(m, &turn2, "cold");
        m.drop_session("cold");
        let p2 = m.build_chat_input(&turn2, false, None).expect("prompt 2");
        assert!(
            m.sessions
                .get("warm")
                .expect("session kept")
                .resumes_at(&p2)
                == Some(point),
            "turn two must continue turn one's point ({point})"
        );
        let resumed2 = run(m, &turn2, "warm");
        m.drop_session("warm");
        assert_eq!(
            resumed2, cold2,
            "a resumed long turn must equal its cold prefill (point {point})"
        );

        // Turn one with the disk tier on persists its point, and turn two,
        // with nothing in RAM, restores it and answers as cold.
        let tmp = tempfile::tempdir().expect("tempdir");
        native(m).set_disk_root_for_test(Some(tmp.path()));
        assert_eq!(
            run(m, &turn1, "a"),
            reply1,
            "turn one changed with the disk tier on"
        );
        m.drop_session("a");
        let probe = 1_000_000;
        let turns = m.session_turns(&p2);
        let restored = native(m)
            .restore_point(probe, &p2, &turns)
            .expect("restore");
        native(m).remove_seq(probe).ok();
        assert_eq!(
            restored,
            Some(point),
            "turn two must restore the point turn one persisted"
        );
        assert_eq!(
            run(m, &turn2, "b"),
            cold2,
            "a long turn restored from disk must equal its cold prefill (point {point})"
        );
        m.drop_session("b");
        native(m).set_disk_root_for_test(None);
    }

    /// The same property, for a turn that was generated with thinking ON.
    ///
    /// A `thinking:true` generation prompt ends at `<think>\n` and the model
    /// writes the trace itself, so the tokens in the KV contain reasoning that
    /// an empty block cannot reproduce. Returning the trace — as
    /// `reasoning_content`, as `reasoning`, or inside `content` — is the only
    /// way the replay can be a prefix of the KV it wants to extend.
    #[test]
    fn a_replayed_thinking_turn_matches_what_the_model_was_fed() {
        use crate::chat_io::join_reasoning_envelope;

        // Turn 1: prompt the model actually saw, thinking ON.
        let turn1 = [
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
        ];
        let turn1_prompt = format_qwen3_chat(&turn1, &[], true, None, true);
        assert!(
            turn1_prompt.ends_with("<|im_start|>assistant\n<think>\n"),
            "thinking-on generation prompt stops at the open block:\n{turn1_prompt:?}",
        );
        // …and what the model then produced, verbatim.
        let generated = "let me work it out\n</think>\n\nA1<|im_end|>";
        let kv = format!("{turn1_prompt}{generated}");

        // Turn 2: the client returns the trace, so the turn re-renders as the
        // exact bytes above plus the new user turn.
        let convo = [
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
            (
                "assistant".to_string(),
                join_reasoning_envelope("let me work it out", "A1"),
            ),
            ("user".to_string(), "U2".to_string()),
        ];
        let turn2 = format_qwen3_chat(&convo, &[], true, None, true);
        assert!(
            turn2.starts_with(&format!("{kv}\n")),
            "a returned trace must reproduce the generated tokens:\nkv  ={kv:?}\nturn2={turn2:?}",
        );

        // Without the trace the replay diverges inside the block — correct
        // output still, but every token after it has to be prefilled again.
        let without = [
            convo[0].clone(),
            convo[1].clone(),
            ("assistant".to_string(), "A1".to_string()),
            convo[3].clone(),
        ];
        let turn2_no_trace = format_qwen3_chat(&without, &[], true, None, true);
        assert!(
            !turn2_no_trace.starts_with(&format!("{kv}\n")),
            "this is the state being fixed; if it now matches, the test lost its point",
        );
    }

    /// The speculative path may only serve sampling it can reproduce exactly.
    ///
    /// MTP used to rebuild its `SamplingConfig` from a few scalars with
    /// `..default()`, which silently dropped `top_k`, `min_p` and every penalty
    /// — and since MTP auto-enables on a checkpoint that ships an MTP head,
    /// that was the live path. Measured on Qwen3.8-27B: `top_k: 1` at
    /// temperature 1.5 returned 3/3 distinct garbled replies instead of
    /// collapsing to the argmax, and `repeat_penalty: 1.8` changed nothing.
    ///
    /// Passing the whole struct fixes the position-independent knobs. The
    /// penalties are different in kind: they depend on the tokens emitted
    /// before the position being sampled, and inside a speculative cycle each
    /// draft position has a different history depending on how many earlier
    /// drafts were accepted. Getting that window wrong would not just weaken
    /// the penalty, it would make `p` and `q` disagree about which distribution
    /// they are — and Leviathan acceptance only guarantees the committed stream
    /// is distributed as `p` when both are the real ones. So those requests
    /// leave the speculative path instead.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn speculative_decode_refuses_sampling_it_cannot_reproduce() {
        use lumen_core::sampling::SamplingConfig;

        // Greedy and the position-independent knobs are all reproducible by the
        // drafter, so they stay on the fast path.
        assert!(mtp_sampling_is_supported(None), "greedy is fine");
        for cfg in [
            SamplingConfig {
                temperature: 1.2,
                ..Default::default()
            },
            SamplingConfig {
                temperature: 1.0,
                top_p: 0.9,
                top_k: 40,
                min_p: 0.05,
                ..Default::default()
            },
        ] {
            assert!(
                mtp_sampling_is_supported(Some(&cfg)),
                "temperature/top_p/top_k/min_p are per-position and must not \
                 cost the speculative path",
            );
        }

        // Each history-dependent penalty must take the request off it.
        for (name, cfg) in [
            (
                "repeat_penalty",
                SamplingConfig {
                    repeat_penalty: 1.1,
                    ..Default::default()
                },
            ),
            (
                "presence_penalty",
                SamplingConfig {
                    presence_penalty: 0.5,
                    ..Default::default()
                },
            ),
            (
                "frequency_penalty",
                SamplingConfig {
                    frequency_penalty: 0.5,
                    ..Default::default()
                },
            ),
        ] {
            assert!(
                !mtp_sampling_is_supported(Some(&cfg)),
                "{name} depends on emitted history, which a speculative cycle \
                 cannot reproduce per draft position",
            );
        }
    }

    /// `usage.prompt_tokens` has to count the tool block, because the model was
    /// shown it.
    ///
    /// Measured on Qwen3.8-27B before this landed: a one-tool request reported
    /// **39** prompt tokens against a **279**-token prefill, and the Anthropic
    /// path 20 against 259. Neither renderer was wrong — the counter simply
    /// called the tool-free one, so the error was zero at zero tools and grew
    /// with the client's schema. An agentic client shipping thirty tools is
    /// billed for a fraction of its prompt and admitted past a context guard
    /// reading the same fraction.
    ///
    /// Three things are pinned here, and the middle one is the point: the count
    /// is not merely *larger* with tools, it is byte-for-byte the sequence the
    /// decode path prefills.
    #[test]
    fn the_prompt_count_renders_the_tool_block_the_model_is_shown() {
        use crate::chat_io::{ResolvedToolChoice, ToolDef};
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(SCRIPT_TOKENIZER).expect("tokenizer");
        let backend = MlxQwen35Backend::with_token_script(vec![], 0, tokenizer, 11);
        let msgs = vec![("user".to_string(), "weather?".to_string())];
        let params = serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        });
        let tools = vec![ToolDef {
            name: "get_weather",
            description: Some("Current conditions for a city"),
            parameters: Some(&params),
            response: None,
        }];

        // What the decode path renders, taken from the decode path itself:
        // `chat_with_tools_impl` builds through the split variant. The count
        // builds through `build_chat_input_with_tools`, which skips the split's
        // second encode — so pin that the shortcut lands on the same ids for
        // every choice that appends a prefill, not just `Auto`.
        let decode_ids = |choice: &ResolvedToolChoice<'_>| {
            backend
                .build_chat_input_with_tools_split(&msgs, false, &tools, choice, None)
                .expect("tool render")
                .0
        };
        let decode_auto = decode_ids(&ResolvedToolChoice::Auto);
        let decode_required = decode_ids(&ResolvedToolChoice::Required);
        let decode_named = decode_ids(&ResolvedToolChoice::Tool("get_weather"));

        let backend = MlxBackend::Qwen35Family(backend);
        let bare = backend.build_chat_input(&msgs, false, None).expect("bare");
        let counted = backend
            .build_chat_input_prefilled(
                &msgs,
                false,
                &tools,
                &ResolvedToolChoice::Auto,
                false,
                None,
            )
            .expect("counted");

        // Same messages either way, so every extra token is schema.
        assert!(
            counted.len() > bare.len() + 20,
            "the tool block has to show up in the count: {} tools vs {} bare",
            counted.len(),
            bare.len(),
        );
        assert_eq!(
            counted, decode_auto,
            "the count must be the prefill, not an approximation of it",
        );

        // `Required` appends `<tool_call>\n<function=` to the prompt — tokens
        // the model is fed, so tokens the client is told about.
        let required = backend
            .build_chat_input_prefilled(
                &msgs,
                false,
                &tools,
                &ResolvedToolChoice::Required,
                false,
                None,
            )
            .expect("required");
        assert!(
            required.len() > counted.len(),
            "the tool_choice prefill is part of the prompt: {} required vs {} auto",
            required.len(),
            counted.len(),
        );
        assert_eq!(required, decode_required, "Required: count != prefill");
        let named = backend
            .build_chat_input_prefilled(
                &msgs,
                false,
                &tools,
                &ResolvedToolChoice::Tool("get_weather"),
                false,
                None,
            )
            .expect("named");
        assert_eq!(named, decode_named, "Tool(name): count != prefill");

        // `response_format` routes Qwen through `chat_response_format`, which
        // renders with no tool block at all. Counting the tools there would be
        // the same defect with the sign flipped.
        let structured = backend
            .build_chat_input_prefilled(&msgs, false, &tools, &ResolvedToolChoice::Auto, true, None)
            .expect("structured");
        assert_eq!(
            structured, bare,
            "response_format drops the tool block on Qwen; the count has to drop it too",
        );
    }

    /// A request carrying tool history decodes from its `ChatTurn`s — the
    /// earlier call and its result included — so its count has to render
    /// those turns as well.
    ///
    /// It used to count the flattened `(role, content)` pairs, and the flat
    /// renderer drops `role:"tool"` turns and every `tool_calls` block. That
    /// was documented as a turn-framing gap of "tens of tokens"; measured on
    /// Qwen3.5-9B it was the whole tool result (a 34.8K-token prefill reported
    /// as 32.7K), and the same figure is what the context guard admits on.
    #[test]
    fn the_history_count_renders_the_tool_turns_the_model_is_shown() {
        use crate::chat_io::{AssistantToolCall, ChatTurn, ResolvedToolChoice, ToolDef};
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(SCRIPT_TOKENIZER).expect("tokenizer");
        let backend = MlxQwen35Backend::with_token_script(vec![], 0, tokenizer, 11);
        let params = serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        });
        let tools = vec![ToolDef {
            name: "get_weather",
            description: Some("Current conditions for a city"),
            parameters: Some(&params),
            response: None,
        }];
        let args = serde_json::json!({"city": "Seoul"});
        let calls = [AssistantToolCall {
            id: "call_1",
            name: "get_weather",
            arguments: &args,
        }];
        let result = "Seoul is 21 degrees and clear with a light westerly wind all afternoon";
        let turns = [
            ChatTurn::System("be brief"),
            ChatTurn::User("weather in Seoul?"),
            ChatTurn::Assistant {
                text: "",
                tool_calls: &calls,
            },
            ChatTurn::Tool {
                tool_call_id: "call_1",
                name: Some("get_weather"),
                content: result,
            },
            ChatTurn::User("and tomorrow?"),
        ];

        // What each history decode route prefills, from the routes' own builders.
        let decode = |tools: &[ToolDef<'_>], choice: &ResolvedToolChoice<'_>| {
            backend
                .build_chat_input_with_tools_from_history_split(&turns, false, tools, choice, None)
                .expect("history render")
                .0
        };
        let cases = [
            ResolvedToolChoice::Auto,
            ResolvedToolChoice::Required,
            ResolvedToolChoice::Tool("get_weather"),
        ];
        let expected: Vec<Vec<u32>> = cases.iter().map(|c| decode(&tools, c)).collect();
        let (response_format, _images) = backend
            .build_response_format_input(PromptSource::History(&turns), &[], false, None)
            .expect("response_format render");
        // The flattened pairs the engine counted before.
        let flat: Vec<(String, String)> = [
            ("system", "be brief"),
            ("user", "weather in Seoul?"),
            ("assistant", ""),
            ("tool", result),
            ("user", "and tomorrow?"),
        ]
        .iter()
        .map(|(r, c)| (r.to_string(), c.to_string()))
        .collect();

        let backend = MlxBackend::Qwen35Family(backend);
        for (choice, want) in cases.iter().zip(&expected) {
            let counted = backend
                .build_chat_input_prefilled_from_history(&turns, false, &tools, choice, false, None)
                .expect("history count");
            assert_eq!(&counted, want, "{choice:?}: the count must be the prefill");
        }
        let counted_rf = backend
            .build_chat_input_prefilled_from_history(
                &turns,
                false,
                &tools,
                &ResolvedToolChoice::Auto,
                true,
                None,
            )
            .expect("response_format count");
        assert_eq!(
            counted_rf, response_format,
            "response_format renders the history with no tools; the count has to as well",
        );

        // And the size of what the flat count left out: every word of the tool
        // result is a token here, and it is all missing from the flat figure.
        let flat_count = backend
            .build_chat_input_prefilled(
                &flat,
                false,
                &tools,
                &ResolvedToolChoice::Auto,
                false,
                None,
            )
            .expect("flat count")
            .len();
        let words_in_result = result.split_whitespace().count();
        assert!(
            expected[0].len() >= flat_count + words_in_result,
            "the tool result ({words_in_result} words) must be counted: history {} vs flat {flat_count}",
            expected[0].len(),
        );
    }

    /// The wiring, not the policy: `chat_with_tools_impl` must actually consult
    /// `ToolCalls`.
    ///
    /// This is the guard that did not exist when the defect shipped. The policy
    /// method and the parser count were both correct in isolation the whole
    /// time — what was missing was the decode loop asking. A test that only
    /// exercises the two pure pieces passes either way, which is exactly how
    /// `parallel_tool_calls: false` reached production accepted-and-ignored on
    /// the entire Qwen family.
    ///
    /// Grammar is `None` here on purpose: that is `tool_choice: auto`, and the
    /// case where hanging the cap off the grammar would have gone quietly
    /// inert.
    #[test]
    fn the_tool_decode_loop_consults_parallel_tool_calls() {
        let (one, consumed_one) = run_tool_loop(crate::grammar::ToolCalls::ExactlyOne);
        assert_eq!(
            one.tool_calls.len(),
            1,
            "ExactlyOne must cut the turn after the first completed call"
        );
        assert_eq!(one.tool_calls[0].name, "get_weather");
        assert_eq!(
            one.tool_calls[0]
                .arguments
                .get("city")
                .and_then(|v| v.as_str()),
            Some("Seoul")
        );

        let (many, consumed_many) = run_tool_loop(crate::grammar::ToolCalls::OneOrMore);
        assert_eq!(
            many.tool_calls.len(),
            2,
            "OneOrMore must let the model keep calling"
        );
        assert_eq!(many.tool_calls[1].name, "get_weather");
        assert_eq!(
            many.tool_calls[1]
                .arguments
                .get("city")
                .and_then(|v| v.as_str()),
            Some("Tokyo")
        );

        // Stopping EARLY is the point — the cap must save the decode, not just
        // trim the result afterwards. Both arms see the identical script.
        assert!(
            consumed_one < consumed_many,
            "ExactlyOne consumed {consumed_one} tokens and OneOrMore {consumed_many}: \
             the cap has to end the turn, not filter the output"
        );
    }

    // ───────── why a decode loop stopped (finish_reason "length") ─────────

    /// A plain chat — no tools, no schema — through the real [`MlxBackend`]
    /// dispatch that both `/v1/chat/completions` and `/v1/messages` call, with
    /// the reply scripted token by token.
    fn plain_chat(
        script: Vec<u32>,
        max_tokens: usize,
        stream: bool,
    ) -> crate::chat_io::ParsedResponse {
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(CHAT_TOKENIZER).expect("chat tokenizer");
        let mut b = MlxBackend::Qwen35Family(MlxQwen35Backend::with_token_script(
            script,
            CHAT_IM_END,
            tokenizer,
            12,
        ));
        let messages = vec![("user".to_string(), "U1".to_string())];
        let ov = SamplingOverrides::default();
        let auto = crate::chat_io::ResolvedToolChoice::Auto;
        let parsed = if stream {
            b.chat_streaming(
                &messages,
                max_tokens,
                0.0,
                1.0,
                &ov,
                false,
                None,
                &[],
                &auto,
                None,
                |_| Ok(()),
            )
        } else {
            b.chat(
                &messages,
                max_tokens,
                0.0,
                1.0,
                &ov,
                false,
                None,
                &[],
                &auto,
                None,
            )
        };
        parsed.expect("scripted chat")
    }

    /// RED before the cause was plumbed: every reply came back as a finished
    /// turn, so a client could not tell this one was cut.
    #[test]
    fn a_plain_reply_cut_by_the_budget_reports_max_tokens() {
        use crate::chat_io::StopCause;
        for stream in [false, true] {
            let parsed = plain_chat(vec![CHAT_BLUE; 8], 4, stream);
            assert_eq!(parsed.visible, "BlueBlueBlueBlue", "stream={stream}");
            assert_eq!(parsed.stop, StopCause::MaxTokens, "stream={stream}");
        }
    }

    #[test]
    fn a_plain_reply_the_model_ends_reports_end_of_turn() {
        use crate::chat_io::StopCause;
        for stream in [false, true] {
            let early = plain_chat(vec![CHAT_BLUE, CHAT_IM_END], 4, stream);
            assert_eq!(early.stop, StopCause::EndOfTurn, "stream={stream}");
            // EOS as the max_tokens-th token is a finished answer, not a cut.
            let on_the_last_token = plain_chat(
                vec![CHAT_BLUE, CHAT_BLUE, CHAT_BLUE, CHAT_IM_END],
                4,
                stream,
            );
            assert_eq!(
                on_the_last_token.stop,
                StopCause::EndOfTurn,
                "stream={stream}"
            );
        }
    }

    /// The bare-text loops hand their cause over through a field. Reading it
    /// resets it, so a later request can never report an earlier one's cut.
    #[test]
    fn a_reported_stop_is_read_once() {
        use crate::chat_io::StopCause;
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(CHAT_TOKENIZER).expect("chat tokenizer");
        let mut b = MlxQwen35Backend::with_token_script(vec![], CHAT_IM_END, tokenizer, 12);
        b.note_stop(&[CHAT_BLUE, CHAT_BLUE], 2);
        assert_eq!(b.take_stop(), StopCause::MaxTokens);
        assert_eq!(b.take_stop(), StopCause::EndOfTurn);
    }

    /// Tools offered, the model answers in prose and runs out of budget: the
    /// most common "length" an agent sees.
    #[test]
    fn a_tool_turn_answered_in_prose_and_cut_reports_max_tokens() {
        use crate::chat_io::StopCause;
        // `Seoul Tokyo …` never ends; the budget does.
        let (parsed, consumed) = tool_loop(
            vec![5, 6, 5, 6, 5, 6, 5, 6],
            crate::grammar::ToolCalls::OneOrMore,
            4,
        );
        assert_eq!(consumed, 4);
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(parsed.stop, StopCause::MaxTokens);
    }

    #[test]
    fn a_tool_call_cut_open_by_the_budget_reports_max_tokens() {
        use crate::chat_io::StopCause;
        // Six tokens into a thirteen-token call: no call parses.
        let (parsed, _) = tool_loop(scripted_call(5), crate::grammar::ToolCalls::OneOrMore, 6);
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(parsed.stop, StopCause::MaxTokens);
    }

    /// A complete call, then a second one the budget cuts: the turn is not
    /// the calls it reports, so it reports the cut. A budget that runs out
    /// right after the last call closes still reports the calls.
    #[test]
    fn a_later_call_cut_by_the_budget_is_a_cut_turn() {
        use crate::chat_io::StopCause;
        let mut script = scripted_call(5);
        script.push(2);
        script.extend(scripted_call(6));
        let first_and_a_half = scripted_call(5).len() + 1 + 6;
        let (cut, _) = tool_loop(
            script.clone(),
            crate::grammar::ToolCalls::OneOrMore,
            first_and_a_half,
        );
        assert_eq!(cut.tool_calls.len(), 1);
        assert_eq!(cut.stop, StopCause::MaxTokens);
        assert!(cut.cut_call);
        assert!(!cut.reports_tool_calls());

        let (closed, _) = tool_loop(
            script.clone(),
            crate::grammar::ToolCalls::OneOrMore,
            script.len(),
        );
        assert_eq!(closed.tool_calls.len(), 2);
        assert_eq!(closed.stop, StopCause::MaxTokens);
        assert!(!closed.cut_call);
        assert!(closed.reports_tool_calls());
    }

    #[test]
    fn a_tool_turn_the_model_or_the_call_cap_ends_reports_end_of_turn() {
        use crate::chat_io::StopCause;
        // The model ends the turn with `<eos>` inside the budget.
        let (many, _) = run_tool_loop(crate::grammar::ToolCalls::OneOrMore);
        assert_eq!(many.stop, StopCause::EndOfTurn);
        // `parallel_tool_calls: false` ends it after one call, no `<eos>`.
        let (one, _) = run_tool_loop(crate::grammar::ToolCalls::ExactlyOne);
        assert_eq!(one.tool_calls.len(), 1);
        assert_eq!(one.stop, StopCause::EndOfTurn);
    }

    /// The `response_format` loop, which builds its own `ParsedResponse`.
    #[test]
    fn the_response_format_loop_reports_why_it_stopped() {
        use crate::chat_io::StopCause;
        let run = |script: Vec<u32>, max_tokens: usize| {
            let tokenizer = <Tokenizer as std::str::FromStr>::from_str(SCRIPT_TOKENIZER)
                .expect("script tokenizer");
            let mut b = MlxQwen35Backend::with_token_script(script, SCRIPT_EOS, tokenizer, 11);
            b.chat_response_format_impl(vec![42], Vec::new(), None, max_tokens, 7, |_| {
                ControlFlow::Continue(())
            })
            .expect("response_format loop")
            .stop
        };
        assert_eq!(run(vec![5, 6, 5, 6, 5], 3), StopCause::MaxTokens);
        assert_eq!(run(vec![5, 6, SCRIPT_EOS], 3), StopCause::EndOfTurn);
        assert_eq!(run(vec![SCRIPT_EOS], 3), StopCause::EndOfTurn);
    }

    // ───────── a reply stuck in a loop ends ─────────

    /// How many tokens of `script` each loop a server route decodes in takes under `budget`, and why it
    /// says it stopped. With `thinking` the prompt of the chat loops leaves the reasoning open.
    fn loop_ends(
        qwen4: bool,
        thinking: bool,
        script: &[u32],
        budget: usize,
    ) -> [(&'static str, usize, crate::chat_io::StopCause); 5] {
        type Run<'a> = &'a dyn Fn(&mut MlxQwen35Backend) -> crate::chat_io::StopCause;
        let messages = [("user".to_string(), "Seoul".to_string())];
        let on = |_: &str| ControlFlow::Continue(());
        let runs: [(&'static str, Run<'_>); 5] = [
            ("chat", &|b| {
                b.chat_streaming_session(&messages, budget, thinking, None, on, None)
                    .unwrap();
                b.take_stop()
            }),
            ("chat with images", &|b| {
                b.chat_streaming_with_images(&messages, &[], budget, thinking, 7, on, None)
                    .unwrap();
                b.take_stop()
            }),
            ("chat with tools", &|b| {
                let calls = crate::grammar::ToolCalls::OneOrMore;
                tool_loop_on(b, calls, budget, thinking, |_| Ok(()))
                    .unwrap()
                    .stop
            }),
            ("completions", &|b| {
                let ids = b.completion_session(&[42], budget, None).unwrap();
                crate::chat_io::StopCause::after_decode(&ids, budget, &b.eos_tokens)
            }),
            ("response_format", &|b| {
                b.chat_response_format_impl(vec![42], Vec::new(), None, budget, 7, on)
                    .unwrap()
                    .stop
            }),
        ];
        runs.map(|(path, run)| {
            let mut b = script_backend(script.to_vec());
            b.qwen4_chat = qwen4;
            let stop = run(&mut b);
            (path, b.scripted_tokens_consumed(), stop)
        })
    }

    /// `usage` reports the difference of [`crate::decoded_tokens`] around a decode, so each loop has
    /// to count every token it takes, once: the reasoning, the tag that closes it, the markup of a
    /// call, a call the budget cuts, and the end-of-turn token.
    #[test]
    fn every_loop_counts_every_token_it_takes() {
        let reasoned = vec![6, 2, 11, 5, SCRIPT_EOS];
        let called = [scripted_call(5), vec![SCRIPT_EOS]].concat();
        for (script, thinking, budget) in [
            (&reasoned, true, 64),
            (&reasoned, true, 2),
            (&called, false, 64),
            (&called, false, 6),
        ] {
            let before = crate::decoded_tokens();
            let ends = loop_ends(true, thinking, script, budget);
            let expected = script.len().min(budget);
            for (path, taken, _) in &ends {
                assert_eq!(*taken, expected, "{path}: {script:?} under {budget}");
            }
            let counted = crate::decoded_tokens() - before;
            assert_eq!(counted, (expected * ends.len()) as u64, "{script:?}");
        }
    }

    /// `LUMEN_QWEN35_FORCE_REQUIRED_PARAMS` writes the opener of a missing parameter itself: those
    /// tokens are not the model's, the one it answers with is.
    #[test]
    fn a_forced_parameter_opener_is_not_counted_as_the_models() {
        let script = vec![1, 2, 3, 5, 2, 7, 2, 8, 2, 9, SCRIPT_EOS];
        let mut b = script_backend(script.clone());
        let before = crate::decoded_tokens();
        let parsed = b
            .chat_with_tools_impl(
                vec![42],
                String::new(),
                Vec::new(),
                None,
                crate::grammar::ToolCalls::OneOrMore,
                64,
                7,
                None,
                None,
                [("get_weather".to_string(), vec!["city".to_string()])].into(),
                Default::default(),
                Vec::new(),
                false,
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(parsed.tool_calls[0].arguments["city"], "Seoul");
        assert_eq!(b.scripted_tokens_consumed(), script.len());
        assert_eq!(crate::decoded_tokens() - before, script.len() as u64);
    }

    /// RED before: every one of them ran to the token limit. A prose reply that is ended is a
    /// finished turn, so an agent does not ask for the rest of the loop. A `response_format` value
    /// is still open, which the client has to hear. The guard came with Qwen4 and left the rest of
    /// the family out, so each test here runs as Qwen4 and as the others.
    #[test]
    fn a_reply_stuck_in_a_loop_ends_in_every_loop_that_serves_it() {
        use crate::chat_io::StopCause::{EndOfTurn, MaxTokens};
        let script = [vec![6, 2], vec![5; 4000]].concat();
        for qwen4 in [true, false] {
            for (path, tokens, stop) in loop_ends(qwen4, false, &script, 3000) {
                let open_json = path == "response_format";
                let expected = if open_json { MaxTokens } else { EndOfTurn };
                let ended = (2 + LOOP_ROUNDS, expected);
                assert_eq!((tokens, stop), ended, "{path}, qwen4 {qwen4}");
            }
            // The batched scheduler asks through its driver.
            let mut b = script_backend(vec![]);
            b.qwen4_chat = qwen4;
            let driver: &dyn MlxBatchedSeqDriver = &b;
            assert!(driver.stuck_in_a_loop(7, &[5; LOOP_ROUNDS]));
            assert!(!driver.stuck_in_a_loop(7, &[5; LOOP_ROUNDS - 1]));
        }
    }

    /// A loop in the reasoning leaves no answer, and `stop` would hand the client an empty one as a
    /// finished turn. So does a loop on the tag that closes it. Once the answer has begun, the turn
    /// is a finished one like any other.
    #[test]
    fn a_reply_stuck_in_its_reasoning_is_a_cut_one() {
        use crate::chat_io::StopCause::{EndOfTurn, MaxTokens};
        for (before, token, expected) in [
            (vec![6, 2], 5, MaxTokens),
            (vec![6, 2], 11, MaxTokens),
            (vec![6, 11, 6, 2], 5, EndOfTurn),
        ] {
            let script = [&before[..], &[token; 4000]].concat();
            for qwen4 in [true, false] {
                for (path, tokens, stop) in &loop_ends(qwen4, true, &script, 3000)[..3] {
                    let ended = (before.len() + LOOP_ROUNDS, expected);
                    let what = format!("{path}: {before:?}, then {token}, qwen4 {qwen4}");
                    assert_eq!((*tokens, *stop), ended, "{what}");
                }
            }
        }
    }

    /// A loop inside a call: its first arguments are on the stream already, so the turn is a cut
    /// one, as when the budget cuts a call. A loop after a whole call leaves that call standing. A
    /// loop of whole calls is a cut turn too, or an agent makes the same call 513 times.
    #[test]
    fn a_tool_call_stuck_in_a_loop_is_a_cut_call() {
        use crate::chat_io::StopCause;
        for qwen4 in [true, false] {
            let run = |script: Vec<u32>, budget: usize| {
                let mut b = script_backend(script);
                b.qwen4_chat = qwen4;
                let calls = crate::grammar::ToolCalls::OneOrMore;
                let parsed = tool_loop_on(&mut b, calls, budget, false, |_| Ok(())).unwrap();
                (parsed, b.scripted_tokens_consumed())
            };
            let value_opens = &scripted_call(5)[..6];
            let (cut, tokens) = run([value_opens, &[5; 4000]].concat(), 3000);
            assert_eq!(tokens, 6 + LOOP_ROUNDS, "qwen4 {qwen4}");
            assert!(cut.cut_call && cut.tool_calls.is_empty());
            assert_eq!(cut.stop, StopCause::MaxTokens);

            let (called, tokens) = run([scripted_call(5), vec![6; 4000]].concat(), 3000);
            assert_eq!(tokens, 13 + LOOP_ROUNDS, "qwen4 {qwen4}");
            assert!(!called.cut_call && called.reports_tool_calls());
            assert_eq!(called.stop, StopCause::EndOfTurn);

            let again = [scripted_call(5), vec![2]].concat();
            let (calls, tokens) = run(again.repeat(600), 9000);
            assert_eq!(tokens, LOOP_ROUNDS * 14, "qwen4 {qwen4}");
            assert_eq!(calls.tool_calls.len(), LOOP_ROUNDS);
            assert!(!calls.reports_tool_calls());
            assert_eq!(calls.stop, StopCause::MaxTokens);
        }
    }

    // ───────── an image request never takes the text-only prefix cache ─────────

    /// A Qwen backend with the prefix cache on, as it is by default, behind the
    /// [`MlxBackend`] dispatch the server calls. The scripted runner has no
    /// vision tower, so a request that really reaches the image path fails — the
    /// same refusal a checkpoint without `LUMEN_VISION=1` gives.
    fn qwen_with_prefix_cache() -> MlxBackend {
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(CHAT_TOKENIZER).expect("chat tokenizer");
        let mut b =
            MlxQwen35Backend::with_token_script(vec![CHAT_BLUE; 8], CHAT_IM_END, tokenizer, 12);
        b.prefix_store = prefix_cache::PrefixCacheStore::with_incremental(true, 4, false);
        MlxBackend::Qwen35Family(b)
    }

    fn image_chat(
        b: &mut MlxBackend,
        messages: &[(&str, &str)],
        images: &[Vec<Vec<u8>>],
        stream: bool,
    ) -> Result<crate::chat_io::ParsedResponse> {
        let messages: Vec<(String, String)> = messages
            .iter()
            .map(|(r, c)| (r.to_string(), c.to_string()))
            .collect();
        let ov = SamplingOverrides::default();
        let auto = crate::chat_io::ResolvedToolChoice::Auto;
        if stream {
            b.chat_streaming_with_images(
                &messages,
                images,
                4,
                0.0,
                1.0,
                &ov,
                false,
                None,
                &[],
                &auto,
                None,
                |_| Ok(()),
            )
        } else {
            b.chat_with_images(
                &messages,
                images,
                4,
                0.0,
                1.0,
                &ov,
                false,
                None,
                &[],
                &auto,
                None,
            )
        }
    }

    fn qwen(b: &mut MlxBackend) -> &mut MlxQwen35Backend {
        match b {
            MlxBackend::Qwen35Family(m) => m,
            #[allow(unreachable_patterns)]
            _ => unreachable!("built as Qwen"),
        }
    }

    /// RED before: with a system message the request took the prefix-cache
    /// path, which renders text only, so the model answered `Blue` without ever
    /// seeing the image — and without the vision tower this backend lacks.
    #[test]
    fn an_image_request_with_a_system_message_is_not_answered_without_its_image() {
        let images = vec![Vec::new(), vec![b"not really a png".to_vec()]];
        for stream in [false, true] {
            let mut b = qwen_with_prefix_cache();
            let r = image_chat(&mut b, &[("system", "S"), ("user", "U1")], &images, stream);
            assert!(
                r.is_err(),
                "stream={stream}: the image path must be taken (and refuse here), \
                 got a text-only answer {:?}",
                r.map(|p| p.visible)
            );
            let q = qwen(&mut b);
            assert!(
                q.script_runner().feeds.is_empty(),
                "stream={stream}: nothing may be prefilled without the image"
            );
            assert_eq!(q.prefix_cache_count(), 0, "stream={stream}");

            // The control: no system message, so no prefix key — already refused.
            let mut b = qwen_with_prefix_cache();
            let r = image_chat(&mut b, &[("system", ""), ("user", "U1")], &images, stream);
            assert!(r.is_err(), "stream={stream}");
        }
    }

    /// RED before: an image request without tools handed the client everything the model wrote as
    /// the answer, so with thinking on `content` was the trace, a bare `</think>` and then the
    /// reply. The same script has to come back the same way with and without a picture, whole and
    /// streamed.
    #[test]
    #[cfg(feature = "mlx-native")]
    fn an_image_reply_keeps_its_reasoning_out_of_the_answer_as_a_text_one_does() {
        use crate::chat_io::{BackendStreamEvent, ResolvedToolChoice};
        const U1: u32 = 9;
        const THINK_CLOSE: u32 = 4;
        let messages = [("user".to_string(), "U1".to_string())];
        let ov = SamplingOverrides::default();
        let auto = ResolvedToolChoice::Auto;
        for (thinking, script, reasoning, answer) in [
            (
                true,
                vec![U1, THINK_CLOSE, CHAT_BLUE, CHAT_IM_END],
                "U1",
                "Blue",
            ),
            // The budget ran out inside the trace: there is no answer, and it does not pass for one.
            (true, vec![U1; 8], "U1U1U1U1", ""),
            // The prompt closed the block already: a stray close is dropped, nothing is a trace.
            (
                false,
                vec![CHAT_BLUE, THINK_CLOSE, U1, CHAT_IM_END],
                "",
                "BlueU1",
            ),
        ] {
            for (images, stream) in [(0, false), (1, false), (0, true), (1, true)] {
                let mut b = image_chat_backend(true);
                b.script_runner().script = script.clone();
                let mut b = MlxBackend::Qwen35Family(b);
                let images = vec![vec![vec![0u8]; images]];
                let (mut trace, mut text) = (String::new(), String::new());
                let parsed = if stream {
                    b.chat_streaming_with_images(
                        &messages,
                        &images,
                        4,
                        0.0,
                        1.0,
                        &ov,
                        thinking,
                        None,
                        &[],
                        &auto,
                        None,
                        |event| {
                            match event {
                                BackendStreamEvent::Reasoning(t) => trace.push_str(t),
                                BackendStreamEvent::Text(t) => text.push_str(t),
                                _ => panic!("no tools were offered"),
                            }
                            Ok(())
                        },
                    )
                } else {
                    b.chat_with_images(
                        &messages,
                        &images,
                        4,
                        0.0,
                        1.0,
                        &ov,
                        thinking,
                        None,
                        &[],
                        &auto,
                        None,
                    )
                }
                .expect("a scripted reply");
                let case = format!("images={images:?} stream={stream} script={script:?}");
                assert_eq!(parsed.reasoning, reasoning, "{case}");
                assert_eq!(parsed.visible, answer, "{case}");
                if stream {
                    assert_eq!(
                        (trace.as_str(), text.as_str()),
                        (reasoning, answer),
                        "{case}"
                    );
                }
            }
        }
    }

    /// RED before: the four image entry points never installed the request's
    /// sampling, while their decode steps read it, so an image request decoded
    /// with the previous request's temperature and seed (and a sampled image
    /// request after a greedy one decoded greedily). The scripted runner has no
    /// vision tower, so each call refuses after dispatch; what it installed
    /// stays visible.
    #[test]
    fn an_image_request_decodes_with_its_own_sampling() {
        use crate::chat_io::{ChatTurn, ResolvedToolChoice};
        let images = vec![Vec::new(), vec![b"not really a png".to_vec()]];
        let messages = vec![
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
        ];
        let turns = [ChatTurn::System("S"), ChatTurn::User("U1")];
        let ov = SamplingOverrides::default();
        let auto = ResolvedToolChoice::Auto;
        let leftover = MlxQwen35Backend::qwen_sampling_config(1.5, 0.9, &ov);
        for entry in 0..4 {
            for (temperature, sampled) in [(0.0, false), (0.8, true)] {
                let mut b = qwen_with_prefix_cache();
                qwen(&mut b).set_sampling(leftover);
                let _ = match entry {
                    0 => b.chat_with_images(
                        &messages,
                        &images,
                        4,
                        temperature,
                        1.0,
                        &ov,
                        false,
                        None,
                        &[],
                        &auto,
                        None,
                    ),
                    1 => b.chat_streaming_with_images(
                        &messages,
                        &images,
                        4,
                        temperature,
                        1.0,
                        &ov,
                        false,
                        None,
                        &[],
                        &auto,
                        None,
                        |_| Ok(()),
                    ),
                    2 => b.chat_from_history_with_images(
                        &turns,
                        &images,
                        4,
                        temperature,
                        1.0,
                        &ov,
                        false,
                        None,
                        &[],
                        &auto,
                        None,
                    ),
                    _ => b.chat_streaming_from_history_with_images(
                        &turns,
                        &images,
                        4,
                        temperature,
                        1.0,
                        &ov,
                        false,
                        None,
                        &[],
                        &auto,
                        None,
                        |_| Ok(()),
                    ),
                };
                let installed = qwen(&mut b).sampling;
                assert_eq!(
                    installed.map(|c| c.temperature),
                    sampled.then_some(temperature),
                    "entry {entry}, temperature {temperature}: the previous request's \
                     sampling must not survive"
                );
            }
        }
    }

    /// RED before: `/v1/completions` dropped the request's `temperature` and
    /// `top_p` on Qwen and installed nothing, while its decode steps read the
    /// installed sampling, so a completion decoded greedily when it asked to
    /// sample, and with the previous request's temperature and seed when it
    /// asked for greedy. Under `mlx-native` the scripted runner refuses to
    /// sample, so a sampled completion fails after dispatch; what it
    /// installed stays visible, as in the image test above.
    #[test]
    fn a_completion_decodes_with_its_own_sampling() {
        let ov = SamplingOverrides::default();
        let leftover = MlxQwen35Backend::qwen_sampling_config(1.5, 0.9, &ov);
        for (temperature, sampled) in [(0.0, false), (0.8, true)] {
            let mut b = qwen_with_prefix_cache();
            qwen(&mut b).set_sampling(leftover);
            let decoded = b.generate(&[CHAT_BLUE, CHAT_BLUE], 4, temperature, 1.0, &ov, None);
            if !sampled {
                decoded.expect("a scripted greedy completion");
            }
            assert_eq!(
                qwen(&mut b).sampling.map(|c| c.temperature),
                sampled.then_some(temperature),
                "temperature {temperature}: the completion must decode with its own sampling"
            );
        }
    }

    /// RED before: the plain Qwen loops ignored the sink's `Err`, so a reply a
    /// client stop sequence had already ended went on decoding to `max_tokens`
    /// (the text after the stop was only dropped). The server's sink answers
    /// `Err` once a stop sequence completes; the loop must end right there.
    #[test]
    fn a_plain_reply_stops_decoding_when_the_sink_has_what_it_needs() {
        use crate::chat_io::{BackendStreamEvent, ResolvedToolChoice};
        let messages = vec![
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
        ];
        let ov = SamplingOverrides::default();
        let auto = ResolvedToolChoice::Auto;
        for (cut_after, decoded) in [(None, 12), (Some(1), 1), (Some(3), 3)] {
            let tokenizer =
                <Tokenizer as std::str::FromStr>::from_str(CHAT_TOKENIZER).expect("chat tokenizer");
            let mut b = MlxBackend::Qwen35Family(MlxQwen35Backend::with_token_script(
                vec![CHAT_BLUE; 16],
                CHAT_IM_END,
                tokenizer,
                12,
            ));
            let mut texts = 0;
            let parsed = b
                .chat_streaming(
                    &messages,
                    12,
                    0.0,
                    1.0,
                    &ov,
                    false,
                    None,
                    &[],
                    &auto,
                    None,
                    |ev| {
                        if let BackendStreamEvent::Text(_) = ev {
                            texts += 1;
                            if cut_after.is_some_and(|n| texts >= n) {
                                return Err(anyhow!("stop sequence"));
                            }
                        }
                        Ok(())
                    },
                )
                .expect("a stop sequence is not an error");
            assert_eq!(
                qwen(&mut b).scripted_tokens_consumed(),
                decoded,
                "cut after {cut_after:?} text pieces"
            );
            assert_eq!(parsed.visible, "Blue".repeat(decoded));
        }

        // The `response_format` loop takes the same signal (the server's sink
        // sends it at the end of the first complete JSON value).
        let tokenizer =
            <Tokenizer as std::str::FromStr>::from_str(SCRIPT_TOKENIZER).expect("script tokenizer");
        let mut b =
            MlxQwen35Backend::with_token_script(vec![5, 6, 5, 6, 5], SCRIPT_EOS, tokenizer, 11);
        let mut pieces = 0;
        b.chat_response_format_impl(vec![42], Vec::new(), None, 5, 7, |_| {
            pieces += 1;
            if pieces == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .expect("response_format loop");
        assert_eq!(b.scripted_tokens_consumed(), 2);
    }

    /// RED before: a non-streaming plain reply decoded to `max_tokens` whatever stop sequence the
    /// request named (the server trimmed the text afterwards). It now ends at the first one in
    /// the visible text, and a request without stops still runs to its end.
    #[test]
    fn a_non_streaming_reply_stops_decoding_at_a_stop_sequence() {
        use crate::chat_io::ResolvedToolChoice;
        let messages = vec![
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
        ];
        let auto = ResolvedToolChoice::Auto;
        for (stop, decoded) in [(Vec::new(), 12), (vec!["BlueBlueBlue".to_string()], 3)] {
            let tokenizer =
                <Tokenizer as std::str::FromStr>::from_str(CHAT_TOKENIZER).expect("chat tokenizer");
            let mut b = MlxBackend::Qwen35Family(MlxQwen35Backend::with_token_script(
                vec![CHAT_BLUE; 16],
                CHAT_IM_END,
                tokenizer,
                12,
            ));
            let ov = SamplingOverrides {
                stop: stop.clone(),
                ..Default::default()
            };
            let parsed = b
                .chat(&messages, 12, 0.0, 1.0, &ov, false, None, &[], &auto, None)
                .expect("chat");
            assert_eq!(
                qwen(&mut b).scripted_tokens_consumed(),
                decoded,
                "stop {stop:?}"
            );
            assert_eq!(parsed.visible, "Blue".repeat(decoded));
        }
    }

    /// RED before: a non-streaming `response_format` reply decoded on past its value, to
    /// `max_tokens` if the model had more to say. The server dropped that text but `usage` counted
    /// it. It now ends where the server cuts the text, or at a stop sequence inside the value.
    #[test]
    fn a_non_streaming_json_reply_ends_with_its_value() {
        use crate::chat_io::{ChatTurn, ResolvedToolChoice};
        const OPEN: u32 = 10;
        const CLOSE: u32 = 11;
        let vocab = CHAT_TOKENIZER.replace(
            r#""U2": 10, "Blue": 11"#,
            r#""{\"a\": {\"}\": ": 10, "1}} ": 11"#,
        );
        assert_ne!(vocab, CHAT_TOKENIZER);
        let messages = vec![("user".to_string(), "U1".to_string())];
        let turns = [ChatTurn::User("U1")];
        let auto = ResolvedToolChoice::Auto;
        let schema = serde_json::json!({"type": "object"});
        let value = r#"{"a": {"}": 1}} "#;
        for (script, stop, decoded) in [
            (vec![OPEN, CLOSE, CLOSE, CLOSE], None, 2),
            (vec![CHAT_IM_END, OPEN], None, 1),
            (vec![OPEN, CLOSE, CLOSE, CLOSE], Some("a"), 1),
            // Never closed: the budget ends it.
            (vec![OPEN; 9], None, 8),
        ] {
            for history in [false, true] {
                let tokenizer =
                    <Tokenizer as std::str::FromStr>::from_str(&vocab).expect("tokenizer");
                let mut b = MlxBackend::Qwen35Family(MlxQwen35Backend::with_token_script(
                    script.clone(),
                    CHAT_IM_END,
                    tokenizer,
                    12,
                ));
                // No grammar, and no look for its tokenizer file on the Hub.
                #[cfg(feature = "mlx-native")]
                assert!(qwen(&mut b).grammar_factory.set(None).is_ok());
                let ov = SamplingOverrides {
                    stop: stop.into_iter().map(String::from).collect(),
                    ..Default::default()
                };
                let form = Some(&schema);
                let parsed = if history {
                    b.chat_from_history(&turns, 8, 0.0, 1.0, &ov, false, None, &[], &auto, form)
                } else {
                    b.chat(&messages, 8, 0.0, 1.0, &ov, false, None, &[], &auto, form)
                }
                .expect("the end of the value is not an error");
                let context = format!("{script:?}, stop {stop:?}, history {history}");
                assert_eq!(
                    qwen(&mut b).scripted_tokens_consumed(),
                    decoded,
                    "{context}"
                );
                if decoded == 2 {
                    assert_eq!(parsed.visible, value, "{context}");
                }
            }
        }
    }

    /// RED before: the value ended a Gemma 4 decode with tools attached too, and a call the model
    /// wrote after it was never decoded.
    #[test]
    fn a_json_value_ends_a_gemma_decode_only_without_tools() {
        use crate::chat_io::{BackendStreamEvent, ToolDef};
        let schema = serde_json::json!({"type": "object"});
        let tool = ToolDef {
            name: "get_weather",
            description: None,
            parameters: None,
            response: None,
        };
        let ov = SamplingOverrides {
            stop: vec!["END".to_string()],
            ..Default::default()
        };
        for (form, tools, runs_on) in [
            (Some(&schema), &[][..], false),
            (Some(&schema), std::slice::from_ref(&tool), true),
            (None, &[][..], true),
        ] {
            let mut sink = gemma4_sink(&ov, form, tools);
            let context = format!("schema {}, {} tools", form.is_some(), tools.len());
            assert!(
                sink(BackendStreamEvent::Text("{\"a\": ")).is_ok(),
                "{context}"
            );
            let closed = sink(BackendStreamEvent::Text("1}"));
            assert_eq!(closed.is_ok(), runs_on, "{context}");
            let stopped = sink(BackendStreamEvent::Text(" END"));
            assert!(
                stopped.is_err(),
                "{context}: a stop sequence always ends it"
            );
        }
    }

    /// RED before: the tool loop passed the sink's `Err` up with `?`, past `remove_seq`. A
    /// streaming tool request that ended on a stop sequence, or on a client gone, left its whole
    /// KV in the runner for the life of the process, and took its parse with it, so the stream
    /// finished with `completion_tokens: 0`. The loop now ends and finishes the turn, as the
    /// plain loops do. Covers a sink done on the first token, which comes out ahead of the loop.
    #[test]
    fn a_sink_ends_the_tool_loop_and_the_turn_still_finishes() {
        use crate::chat_io::BackendStreamEvent;
        use crate::grammar::ToolCalls;
        for (cut_after, visible) in [(None, 8), (Some(1), 1), (Some(3), 3)] {
            let mut texts = 0;
            let script = [5, 6].repeat(4);
            let (parsed, mut backend) = tool_loop_into(script, ToolCalls::OneOrMore, 8, |ev| {
                if let BackendStreamEvent::Text(_) = ev {
                    texts += 1;
                    if cut_after.is_some_and(|n| texts >= n) {
                        return Err(anyhow!("stop sequence"));
                    }
                }
                Ok(())
            });
            let parsed = parsed.expect("a stop sequence is not an error");
            assert_eq!(backend.scripted_tokens_consumed(), visible, "{cut_after:?}");
            assert_eq!(texts, visible, "the sink hears nothing after its `Err`");
            assert_eq!(parsed.visible.matches(['S', 'T']).count(), visible);
            assert_eq!(backend.script_runner().live_seqs(), 0, "{cut_after:?}");
        }
    }

    /// RED before: Gemma's streaming decode passed the sink's `Err` up with `?`, so a stream that
    /// ended early lost its parse, and a non-streaming reply never looked at `stop`: `generate()`
    /// has no per-token hook. Both now end the decode and finish the turn, greedy and sampled.
    #[cfg(feature = "mlx-native")]
    #[test]
    #[ignore = "requires a Gemma 4 checkpoint; set LUMEN_GEMMA4_MODEL_DIR"]
    fn a_gemma_decode_ends_where_its_sink_says() {
        use crate::chat_io::{BackendStreamEvent, ResolvedToolChoice};
        let Ok(dir) = std::env::var("LUMEN_GEMMA4_MODEL_DIR") else {
            eprintln!("skip: set LUMEN_GEMMA4_MODEL_DIR to a Gemma 4 checkpoint");
            return;
        };
        let mut b = MlxBackend::load(&dir).expect("load checkpoint");
        let messages = vec![(
            "user".to_string(),
            "Count from one to fifty in words, one number per line.".to_string(),
        )];
        let auto = ResolvedToolChoice::Auto;
        // The sampled path defers each token's emit by one step, so the reply may run a token or
        // two past the sink. A decode that ignored it would write the whole count.
        const FAR_PAST_THE_STOP: usize = 40;
        // Gemma's default repeat penalty is 1.1, which takes the sampled path even at temperature
        // 0. Only a penalty of 1 reaches the greedy loop.
        for (temperature, repeat_penalty) in [(0.0, Some(1.0)), (0.7, None)] {
            let ov = SamplingOverrides {
                repeat_penalty,
                ..Default::default()
            };
            let mut texts = 0;
            let parsed = b
                .chat_streaming(
                    &messages,
                    200,
                    temperature,
                    1.0,
                    &ov,
                    false,
                    None,
                    &[],
                    &auto,
                    None,
                    |ev| {
                        if let BackendStreamEvent::Text(_) = ev {
                            texts += 1;
                            if texts == 4 {
                                return Err(anyhow!("stop sequence"));
                            }
                        }
                        Ok(())
                    },
                )
                .expect("a stop sequence is not an error");
            assert_eq!(texts, 4, "the sink hears nothing after its `Err`");
            assert!(
                parsed.visible.len() < FAR_PAST_THE_STOP,
                "temperature {temperature}: {:?}",
                parsed.visible,
            );
        }
        let ov = SamplingOverrides {
            stop: vec!["three".to_string()],
            repeat_penalty: Some(1.0),
            ..Default::default()
        };
        let parsed = b
            .chat(&messages, 200, 0.0, 1.0, &ov, false, None, &[], &auto, None)
            .expect("chat");
        assert!(parsed.visible.contains("three"), "{:?}", parsed.visible);
        assert!(
            parsed.visible.len() < FAR_PAST_THE_STOP,
            "{:?}",
            parsed.visible,
        );
        // A `response_format` reply ends with its value, not with the prose asked for after it.
        let ask = "Give the capital of France as a JSON object with the key city, then explain in \
                   three long paragraphs why it is the capital.";
        let user = ("user".to_string(), ask.to_string());
        // A system turn gives the request a prefix-cache key, and with it the cached route.
        let system = ("system".to_string(), "Answer in English.".to_string());
        let schema = serde_json::json!({"type": "object"});
        for (messages, repeat_penalty) in [
            (vec![user.clone()], Some(1.0)),
            (vec![user.clone()], None),
            (vec![system, user], Some(1.0)),
        ] {
            let ov = SamplingOverrides {
                repeat_penalty,
                ..Default::default()
            };
            let form = Some(&schema);
            let before = crate::decoded_tokens();
            let parsed = b
                .chat(&messages, 200, 0.0, 1.0, &ov, false, None, &[], &auto, form)
                .expect("chat");
            assert!(parsed.visible.contains('}'), "{:?}", parsed.visible);
            let took = crate::decoded_tokens() - before;
            assert!(took < 40, "{took} tokens: {:?}", parsed.visible);
        }
    }

    /// A call after a stop sequence must not reach the client: past its `Err` a sink hears
    /// nothing, the rest of the feed or the text the parser let go of at the end.
    #[test]
    fn a_tool_sink_hears_nothing_after_its_err() {
        use crate::qwen3_5_tools::Qwen35ParseEvent::Text;
        let mut heard = 0;
        let mut sink = ToolEventSink::new(|_| {
            heard += 1;
            Err(anyhow!("stop sequence"))
        });
        sink.forward(vec![Text("a".into()), Text("b".into())]);
        sink.forward(vec![Text("c".into())]);
        assert!(sink.done);
        assert_eq!(heard, 1);
    }

    /// RED before: every non-streaming tool entry passed a sink that never ended the decode,
    /// because the loop would have failed the request if it had. It now ends at the first stop
    /// sequence in the answer, not in the reasoning, the way the stream does.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn a_non_streaming_tool_reply_stops_decoding_at_a_stop_sequence() {
        use crate::chat_io::{ChatTurn, ResolvedToolChoice};
        let params = weather_params();
        let tools = weather_tool(&params);
        let auto = ResolvedToolChoice::Auto;
        let messages = vec![("user".to_string(), "weather?".to_string())];
        let turns = [ChatTurn::User("weather?")];
        let stop = |s: &[&str]| s.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // The trace spells the stop too; the answer is what it is watched in.
        let traced = vec![5, 6, 12, 5, 5, 6, 6, 6];
        for (script, thinking, stops, decoded) in [
            ([5, 6].repeat(4), false, stop(&[]), 8),
            ([5, 6].repeat(4), false, stop(&["TokyoSeoul"]), 3),
            (traced.clone(), true, stop(&[]), 8),
            (traced, true, stop(&["SeoulTokyo"]), 6),
        ] {
            for history in [false, true] {
                let mut b = MlxBackend::Qwen35Family(marker_backend(script.clone()));
                let ov = SamplingOverrides {
                    stop: stops.clone(),
                    ..Default::default()
                };
                let parsed = if history {
                    b.chat_from_history(
                        &turns, 8, 0.0, 1.0, &ov, thinking, None, &tools, &auto, None,
                    )
                } else {
                    b.chat(
                        &messages, 8, 0.0, 1.0, &ov, thinking, None, &tools, &auto, None,
                    )
                }
                .expect("a stop sequence is not an error");
                let context = format!("stops {stops:?}, thinking {thinking}, history {history}");
                assert_eq!(
                    qwen(&mut b).scripted_tokens_consumed(),
                    decoded,
                    "{context}"
                );
                assert_eq!(qwen(&mut b).script_runner().live_seqs(), 0, "{context}");
                assert!(parsed.tool_calls.is_empty(), "{context}");
            }
        }
    }

    /// RED before: a request with no tools was counted through the tool renderer, which writes
    /// an empty think block on every replayed assistant turn. Decode renders with
    /// `format_qwen3_chat`, which drops it where the template does (3.5, 3.6): four tokens a
    /// turn, in `usage.prompt_tokens` and in the context guard.
    #[test]
    fn a_plain_request_counts_what_it_feeds() {
        use crate::chat_io::ResolvedToolChoice;
        let messages: Vec<_> = [
            ("system", "S"),
            ("user", "U1"),
            ("assistant", "Blue"),
            ("user", "U2"),
            ("assistant", "Blue"),
            ("user", "U1"),
        ]
        .iter()
        .map(|(role, text)| (role.to_string(), text.to_string()))
        .collect();
        let ov = SamplingOverrides::default();
        for preserves_thinking in [false, true] {
            for thinking in [false, true] {
                for choice in [ResolvedToolChoice::Auto, ResolvedToolChoice::Required] {
                    let mut b = MlxBackend::Qwen35Family(chat_backend(preserves_thinking));
                    let counted = b
                        .build_chat_input_prefilled(&messages, thinking, &[], &choice, false, None)
                        .expect("count");
                    b.chat(
                        &messages,
                        4,
                        0.0,
                        1.0,
                        &ov,
                        thinking,
                        None,
                        &[],
                        &choice,
                        None,
                    )
                    .expect("chat");
                    let fed: usize = std::mem::take(&mut qwen(&mut b).script_runner().feeds)
                        .into_iter()
                        .map(|feed| match feed {
                            ScriptFeed::Prefill(n) | ScriptFeed::Extend(n) => n,
                            ScriptFeed::Mark(_) | ScriptFeed::Rollback(_) => 0,
                        })
                        .sum();
                    assert_eq!(
                        counted.len(),
                        fed,
                        "preserves {preserves_thinking}, thinking {thinking}, {choice:?}",
                    );
                }
            }
        }
    }

    /// The guard is on images only: the same loop given no image still reuses
    /// the system prompt. (The dispatch sends text-only requests to the session
    /// path instead, so this calls the loop the image requests reach.)
    #[test]
    fn the_image_loop_without_an_image_still_uses_the_prefix_cache() {
        let mut b = qwen_with_prefix_cache();
        let q = qwen(&mut b);
        let messages = vec![
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
        ];
        let seq = q.alloc_seq_id();
        let visible = q
            .chat_streaming_with_images(
                &messages,
                &[Vec::new(), Vec::new()],
                4,
                false,
                seq,
                |_| ControlFlow::Continue(()),
                None,
            )
            .expect("text chat");
        assert_eq!(visible, "BlueBlueBlueBlue");
        assert_eq!(q.prefix_cache_count(), 1);
    }

    /// One text chat through the prefix-cache path: leaves a snapshot behind.
    fn chat_into_the_prefix_cache(b: &mut MlxBackend) {
        let q = qwen(b);
        let messages = vec![
            ("system".to_string(), "S".to_string()),
            ("user".to_string(), "U1".to_string()),
        ];
        let seq = q.alloc_seq_id();
        q.chat_streaming_with_images(
            &messages,
            &[Vec::new(), Vec::new()],
            4,
            false,
            seq,
            |_| ControlFlow::Continue(()),
            None,
        )
        .expect("text chat");
    }

    /// The prefill guard's first step on this family is a prefix snapshot, and only when letting go
    /// of everything beyond the weights could cover the overage (here the weights count as 0, so
    /// that is what is in use): a prompt too large for the machine anyway costs the cache nothing.
    #[test]
    fn the_prefill_guard_lets_go_of_a_snapshot_a_step_and_only_when_it_could_cover_the_overage() {
        let mut b = qwen_with_prefix_cache();
        chat_into_the_prefix_cache(&mut b);
        let q = qwen(&mut b);
        assert_eq!((q.prefix_cache_count(), q.session_count()), (1, 0));

        assert!(!q.shed_given(Shed::OlderPoints, 0, None), "not measured");
        assert!(
            !q.shed_given(Shed::OlderPoints, 5, Some(4)),
            "4 in use cannot cover 5"
        );
        assert_eq!(q.prefix_cache_count(), 1);
        assert!(
            !q.shed_given(Shed::Conversation, 4, Some(4)),
            "the snapshot is not a session, and there is none"
        );
        assert_eq!(q.prefix_cache_count(), 1);

        assert!(q.shed_given(Shed::OlderPoints, 4, Some(4)));
        assert_eq!(q.prefix_cache_count(), 0);
        assert!(!q.shed_given(Shed::OlderPoints, 4, Some(4)), "none left");
    }

    /// And its second is a session, the least recently used, one a step.
    #[test]
    fn the_prefill_guard_lets_go_of_a_session_a_step_and_only_when_it_could_cover_the_overage() {
        let mut b = chat_backend(false);
        chat_turn(&mut b, &[("user", "U1")]);
        chat_turn(&mut b, &[("user", "U2")]);
        assert_eq!((b.session_count(), b.prefix_cache_count()), (2, 0));

        assert!(!b.shed_given(Shed::Conversation, 0, None), "not measured");
        assert!(
            !b.shed_given(Shed::Conversation, 5, Some(4)),
            "4 in use cannot cover 5"
        );
        assert_eq!(b.session_count(), 2);
        assert!(
            !b.shed_given(Shed::OlderPoints, 4, Some(4)),
            "a session is not a snapshot, and there is none"
        );
        assert_eq!(b.session_count(), 2);

        assert!(b.shed_given(Shed::Conversation, 4, Some(4)));
        assert_eq!(b.session_count(), 1);
        assert!(b.shed_given(Shed::Conversation, 4, Some(4)));
        assert_eq!(b.session_count(), 0);
        assert!(!b.shed_given(Shed::Conversation, 4, Some(4)), "none left");
    }

    /// The server asks through [`MlxBackend::shed_retained`], and the Qwen family answers it.
    #[cfg(feature = "mlx-native")]
    #[test]
    fn the_server_reaches_the_qwen_snapshots_through_the_backend() {
        let mut b = qwen_with_prefix_cache();
        chat_into_the_prefix_cache(&mut b);
        assert_eq!(qwen(&mut b).prefix_cache_count(), 1);
        // A zero overage is covered by whatever is in use, so this is the reach, not the rule.
        assert!(b.shed_retained(Shed::OlderPoints, 0));
        assert_eq!(qwen(&mut b).prefix_cache_count(), 0);
    }

    #[derive(Default)]
    struct ScriptedRunner {
        removed: bool,
    }

    impl Runner for ScriptedRunner {
        fn name(&self) -> &'static str {
            "scripted"
        }

        fn prefill(&mut self, _seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
            Ok((101, tokens.len()))
        }

        fn decode_step(
            &mut self,
            _seq_id: u64,
            last_token: u32,
            position: usize,
        ) -> Result<(u32, usize)> {
            Ok((last_token + 1, position + 1))
        }

        fn remove_seq(&mut self, _seq_id: u64) -> Result<()> {
            self.removed = true;
            Ok(())
        }

        fn extend(&mut self, _seq_id: u64, tokens: &[u32]) -> Result<(u32, usize)> {
            Ok((tokens.last().copied().unwrap_or(0) + 1, tokens.len()))
        }

        fn forward_probe(&mut self, _seq_id: u64, tokens: &[u32]) -> Result<ProbeRows> {
            let row_argmaxes: Vec<u32> = tokens.iter().map(|t| t + 1).collect();
            let row_max_abs = vec![1.0_f32; tokens.len()];
            // A wide, uniform gap: this fake never produces a near-tie, so a
            // consumer that treats small gaps specially takes its ordinary path.
            let row_top2_gap = vec![1.0_f32; tokens.len()];
            Ok(ProbeRows {
                row_argmaxes,
                row_max_abs,
                row_top2_gap,
                position: tokens.len(),
            })
        }

        fn snapshot_state(&mut self, _seq_id: u64) -> Result<u64> {
            Ok(1)
        }

        fn restore_state(&mut self, _seq_id: u64, _snapshot_id: u64) -> Result<usize> {
            Ok(0)
        }

        fn release_snapshot(&mut self, _snapshot_id: u64) -> Result<()> {
            Ok(())
        }

        fn snapshot_state_deep(&mut self, _seq_id: u64) -> Result<(u64, usize)> {
            Ok((1, 0))
        }

        fn fork_from_snapshot(&mut self, _snapshot_id: u64, _dst_seq_id: u64) -> Result<usize> {
            Ok(0)
        }
    }

    #[test]
    fn decode_step_batch_default_loops_per_seq() {
        // The default `decode_step_batch` must equal N independent `decode_step`
        // calls. ScriptedRunner::decode_step returns (last_token+1, position+1),
        // so a 3-seq batch maps each (last, pos) -> (last+1, pos+1) in order.
        let mut r = ScriptedRunner::default();
        let got = r
            .decode_step_batch(&[1, 2, 3], &[10, 20, 30], &[5, 6, 7])
            .unwrap();
        assert_eq!(got, vec![(11, 6), (21, 7), (31, 8)]);

        // Equivalence: the batch result equals calling decode_step per seq.
        let mut r2 = ScriptedRunner::default();
        let seq_ids = [7u64, 8, 9];
        let last = [100u32, 200, 300];
        let pos = [1usize, 2, 3];
        let per_seq: Vec<(u32, usize)> = seq_ids
            .iter()
            .zip(last.iter())
            .zip(pos.iter())
            .map(|((&s, &l), &p)| r2.decode_step(s, l, p).unwrap())
            .collect();
        let mut r3 = ScriptedRunner::default();
        let batched = r3.decode_step_batch(&seq_ids, &last, &pos).unwrap();
        assert_eq!(batched, per_seq);
    }

    #[test]
    fn decode_step_batch_rejects_mismatched_lengths() {
        let mut r = ScriptedRunner::default();
        assert!(
            r.decode_step_batch(&[1, 2], &[10], &[5, 6]).is_err(),
            "mismatched token length must error"
        );
        assert!(
            r.decode_step_batch(&[1, 2], &[10, 20], &[5]).is_err(),
            "mismatched position length must error"
        );
        // Empty batch is a valid no-op.
        assert_eq!(r.decode_step_batch(&[], &[], &[]).unwrap(), vec![]);
    }
}

/// Which family a model id or directory loads as.
#[cfg(all(test, feature = "mlx-native"))]
mod family_detection_tests {
    use super::*;

    #[test]
    fn an_inkling2_id_loads_as_inkling2_and_the_neighbours_keep_theirs() {
        for id in [
            "mlx-community/Inkling-2-Mini-oQ4e-mtp",
            "thinkingmachines/Inkling-2-Mini",
            "/models/my_inkling_2_copy",
        ] {
            assert_eq!(detect_mlx_family(id), MlxFamily::Inkling2, "{id}");
        }
        assert_eq!(
            detect_mlx_family("mlx-community/gemma-4-26b-a4b-it-nvfp4"),
            MlxFamily::Gemma4
        );
        assert_eq!(
            detect_mlx_family("mlx-community/Qwen3.6-35B-A3B-mxfp4"),
            MlxFamily::Qwen35
        );
    }

    #[test]
    fn a_directory_is_judged_by_its_own_config_not_its_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("some-neutral-name");
        std::fs::create_dir(&path).unwrap();
        let id = path.to_str().unwrap();
        assert_ne!(detect_mlx_family(id), MlxFamily::Inkling2);
        std::fs::write(
            path.join("config.json"),
            r#"{"model_type":"inkling2_loop"}"#,
        )
        .unwrap();
        assert_eq!(detect_mlx_family(id), MlxFamily::Inkling2);
        std::fs::write(path.join("config.json"), r#"{"model_type":"qwen3_5_moe"}"#).unwrap();
        assert_ne!(detect_mlx_family(id), MlxFamily::Inkling2);
    }

    #[test]
    fn the_effort_a_client_spelled_is_the_level_the_counters_and_the_renderer_share() {
        let ov = SamplingOverrides {
            reasoning_effort_raw: Some("max".into()),
            ..Default::default()
        };
        let named = crate::inkling2::named_effort(&ov).expect("max is a level");
        assert_eq!(named.basis_points(), 9900);
        assert_eq!(
            crate::inkling2::Effort::from_basis_points(named.basis_points()),
            named
        );
        // A spelling that is not a level is not an effort (the default applies).
        let ov = SamplingOverrides {
            reasoning_effort_raw: Some("ludicrous".into()),
            ..Default::default()
        };
        assert!(crate::inkling2::named_effort(&ov).is_none());
    }
}

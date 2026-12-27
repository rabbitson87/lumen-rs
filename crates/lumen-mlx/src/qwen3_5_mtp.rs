//! Multi-Token Prediction (MTP) head for Qwen3.5/3.6 — mlx-native port.
//!
//! Phase 2 Session 1 of the MTP rework: defines the block structure +
//! `MtpBlock::forward` on the mlx-native runner. Runner integration
//! (`mtp_step` orchestration in `qwen3_5_moe.rs`), the HF-native loader, and
//! the drafter lifecycle land in subsequent sessions.
//!
//! ## Architecture (HF original Qwen3.6 `mtp.*` namespace)
//!
//! ```text
//!   tok_embd = embed_tokens(x_{p+1})           ── caller-supplied (trunk's)
//!   e_norm   = enorm(tok_embd)
//!   h_norm   = hnorm(h_p)                      ── trunk's pre-final-norm
//!   concat   = cat([e_norm, h_norm], -1)       ── [B, T, 2*hidden]
//!   cur      = eh_proj @ concat                ── [B, T, hidden]
//!   res_attn = cur
//!   cur      = input_layernorm(cur)
//!   cur      = self_attention(cur)             ── owns its OWN KV cache
//!   cur     += res_attn
//!   res_ffn  = cur
//!   cur      = mlp(post_attention_layernorm(cur))
//!   cur     += res_ffn
//!   new_h_pre = cur                            ── seeds next AR draft step
//!   norm_out = (shared_head_norm || trunk_final_norm)(cur)
//!   logits   = trunk_lm_head(norm_out)         ── always shared on Qwen3.6
//! ```
//!
//! Differences from `gemma4_mtp.rs`:
//! - Qwen3.6 MTP has its **own** full self-attention with **its own KV
//!   cache** (Gemma4's drafter shares the trunk's KV via Q-only attention).
//! - eh_proj reduces `2*hidden -> hidden` (Gemma4's pre_proj goes from
//!   `drafter_hidden*2 -> drafter_hidden` where drafter_hidden differs from
//!   trunk hidden).
//! - Output head always shares trunk's `lm_head` on the Qwen3.6 checkpoints
//!   we ship (`mtp_use_dedicated_embeddings=false`).

use anyhow::{Context, Result, anyhow};
use mlx_rs::Array;
use std::ffi::CStr;

use crate::native_attention::sdpa;
use crate::native_cache::NativeKvCache;
use crate::native_norm::rms_norm;
use crate::native_rope::rope;
use crate::qwen3_5_moe::ResolvedLinear;

// ─────────────────────────────────────────────────────────────────────────────
// Config + weight bundles
// ─────────────────────────────────────────────────────────────────────────────

/// Static dimensions sourced from the trunk's `text_config` plus the MTP head
/// specifics. The MTP block reuses trunk attention dims (num_heads, num_kv,
/// head_dim) — `mtp.layers.0.self_attn.*` weights are validated against these
/// at load time.
#[derive(Debug, Clone, Copy)]
pub struct Qwen35MtpDims {
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// Same as trunk's. RoPE base.
    pub rope_theta: f32,
    /// `partial_rotary_factor * head_dim`. Qwen3.6 uses partial-rotary
    /// GPT-NeoX RoPE — only the first `rope_dim` features rotate.
    pub rope_dim: usize,
    pub rms_norm_eps: f32,
    /// True when the trunk Q proj has the doubled output (queries+gate
    /// halves) and an output gate is applied. Same convention as
    /// `qwen3_5_moe.rs` full-attn layer.
    pub attn_output_gate: bool,
}

/// Self-attention weights for the MTP layer. Layout matches the trunk's
/// full-attn layer — `mtp.layers.0.self_attn.{q,k,v,o}_proj.weight` plus
/// per-head q_norm / k_norm.
pub struct Qwen35MtpAttnWeights {
    pub q_proj: ResolvedLinear,
    pub k_proj: ResolvedLinear,
    pub v_proj: ResolvedLinear,
    pub o_proj: ResolvedLinear,
    pub q_norm_weight: Array, // [head_dim]
    pub k_norm_weight: Array, // [head_dim]
}

/// Dense MLP weights — SwiGLU with separate gate/up projections.
///
/// 27B Qwen3.6 uses Dense in the MTP block (and in every trunk layer).
pub struct Qwen35MtpDenseMlp {
    pub gate_proj: ResolvedLinear,
    pub up_proj: ResolvedLinear,
    pub down_proj: ResolvedLinear,
}

/// MoE MLP weights — `gate` router + per-expert switch_glu tiles + a dense
/// `shared_expert` with its own sigmoid gating. Layout mirrors the trunk's
/// `ResolvedMoeWeights` so we can hand a `MoeBlockWeights<'_>` view to
/// `native_moe::moe_block_forward`.
///
/// Used by Qwen3.6-35B-A3B (`mtp.layers.0.mlp.experts.gate_up_proj` etc).
pub struct Qwen35MtpMoeMlp {
    // Router gate (AFFINE 8-bit, with biases — convention from native_moe).
    pub gate_w: Array,
    pub gate_s: Array,
    pub gate_b: Array,
    pub gate_gs: i32,
    pub gate_bits: i32,
    // Shared expert sigmoid gate (AFFINE 8-bit, with biases).
    pub sg_w: Array,
    pub sg_s: Array,
    pub sg_b: Array,
    pub sg_gs: i32,
    pub sg_bits: i32,
    // Switch GLU experts — 3D quantized [E, I, H_packed].
    pub sw_gate_w: Array,
    pub sw_gate_s: Array,
    pub sw_up_w: Array,
    pub sw_up_s: Array,
    pub sw_down_w: Array,
    pub sw_down_s: Array,
    // Optional affine biases (Some for MTPLX-format affine-4bit experts,
    // None for MXFP4 which is bias-free).
    pub sw_gate_b: Option<Array>,
    pub sw_up_b: Option<Array>,
    pub sw_down_b: Option<Array>,
    pub sw_gs: i32,
    pub sw_bits: i32,
    pub sw_mode: &'static CStr,
    // Shared dense expert (MXFP4 group 32 — matches trunk).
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
    // Routing meta.
    pub top_k: i32,
    pub norm_topk_prob: bool,
}

/// MLP variant. Dense for 27B Qwen3.6, MoE for 35B-A3B.
pub enum Qwen35MtpMlp {
    Dense(Qwen35MtpDenseMlp),
    Moe(Qwen35MtpMoeMlp),
}

/// Config for the MoE MTP variant — passed by the caller (parsed from
/// `config.json` text_config).
#[derive(Debug, Clone, Copy)]
pub struct MtpMoeConfig {
    pub num_experts: i32,
    pub num_experts_per_tok: i32,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
}

/// MLP topology + size config for `load_block_from_hf`. Dense for 27B, MoE
/// for 35B-A3B.
#[derive(Debug, Clone, Copy)]
pub enum MtpMlpConfig {
    Dense { intermediate_size: usize },
    Moe(MtpMoeConfig),
}

/// Derive the MTP head's shape from the **trunk's** `text_config`.
///
/// The head reuses the trunk's attention dims and MLP topology, so every value
/// here is already in the parsed config — there is nothing to infer from the
/// model id. Callers previously selected between two hardcoded structs by
/// testing the id for `"qwen3.6" | "qwen3_5"`, which silently picked the wrong
/// shape for any id outside that spelling (a Qwen3.8 repo fell into the 35B-A3B
/// MoE branch). Deriving instead means a new family member needs no code.
///
/// `attn_output_gate` stays `true`: the whole qwen3_5 family ships the doubled
/// Q projection (`q_proj` out = `num_heads · head_dim · 2`), and the trunk's own
/// full-attn layer assumes the same. `load_block_from_hf` validates the loaded
/// `q_proj` against the shape this implies, so a checkpoint that ever breaks the
/// assumption fails loudly at load rather than computing something plausible.
pub fn mtp_shape_from_text_config(
    tc: &crate::qwen35_config::NativeTextConfig,
) -> Result<(Qwen35MtpDims, MtpMlpConfig)> {
    use crate::qwen35_config::MlpKind;

    let dims = Qwen35MtpDims {
        hidden_size: tc.hidden_size,
        num_attention_heads: tc.num_attention_heads,
        num_key_value_heads: tc.num_key_value_heads,
        head_dim: tc.head_dim,
        rope_theta: tc.rope_theta,
        rope_dim: tc.rope_dim(),
        rms_norm_eps: tc.rms_norm_eps,
        attn_output_gate: true,
    };

    let mlp = match tc.mlp_kind() {
        MlpKind::Dense => {
            if tc.intermediate_size == 0 {
                return Err(anyhow!(
                    "mtp_shape_from_text_config: dense trunk has intermediate_size=0 \
                     (expected e.g. 17408 for the 27B)"
                ));
            }
            MtpMlpConfig::Dense {
                intermediate_size: tc.intermediate_size,
            }
        }
        MlpKind::Moe => MtpMlpConfig::Moe(MtpMoeConfig {
            num_experts: tc.num_experts as i32,
            num_experts_per_tok: tc.num_experts_per_tok as i32,
            moe_intermediate_size: tc.moe_intermediate_size,
            shared_expert_intermediate_size: tc.shared_expert_intermediate_size,
            norm_topk_prob: tc.norm_topk_prob,
        }),
    };

    Ok((dims, mlp))
}

/// Full resolved MTP block — input, attention, MLP, output norm/head.
/// Constructed once at server startup by the loader from the HF-original
/// `mtp.*` shards (see future `qwen3_5_mtp_loader.rs`).
pub struct Qwen35MtpBlock {
    pub dims: Qwen35MtpDims,
    // ── MTP-specific projections + norms (pre-attention) ─────────────────
    /// `mtp.fc.weight` — [hidden, 2*hidden]. concat(e_norm,h_norm) -> hidden.
    pub eh_proj: ResolvedLinear,
    /// `mtp.pre_fc_norm_embedding.weight` — [hidden]
    pub enorm: Array,
    /// `mtp.pre_fc_norm_hidden.weight` — [hidden]
    pub hnorm: Array,
    // ── Standard decoder block (1 layer) ─────────────────────────────────
    /// `mtp.layers.0.input_layernorm.weight` — [hidden]
    pub input_layernorm: Array,
    pub attention: Qwen35MtpAttnWeights,
    /// `mtp.layers.0.post_attention_layernorm.weight` — [hidden]
    pub post_attention_layernorm: Array,
    pub mlp: Qwen35MtpMlp,
    // ── Output head ──────────────────────────────────────────────────────
    /// `mtp.norm.weight` — [hidden] — used instead of trunk's final_norm
    /// when the checkpoint provides it. `None` falls back to trunk's.
    pub shared_head_norm: Option<Array>,
    // shared_head_head is **always** the trunk's lm_head on Qwen3.6 —
    // the checkpoint never ships `mtp.shared_head_head.*`. Caller threads
    // the trunk's lm_head through `forward()`.
    /// Which trunk hidden the head reads.
    pub trunk_hidden: TrunkHidden,
}

impl Qwen35MtpBlock {
    /// Adds every array of the head to `out`. The patterns name each field, so a new weight does
    /// not compile until it is listed here.
    pub(crate) fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        let Self {
            dims: _,
            eh_proj,
            enorm,
            hnorm,
            input_layernorm,
            attention,
            post_attention_layernorm,
            mlp,
            shared_head_norm,
            trunk_hidden: _,
        } = self;
        let Qwen35MtpAttnWeights {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm_weight,
            k_norm_weight,
        } = attention;
        let linears = [eh_proj, q_proj, k_proj, v_proj, o_proj];
        out.extend(linears.into_iter().flat_map(|l| l.arrays()));
        out.extend([
            enorm,
            hnorm,
            input_layernorm,
            post_attention_layernorm,
            q_norm_weight,
            k_norm_weight,
        ]);
        out.extend(shared_head_norm);
        match mlp {
            Qwen35MtpMlp::Dense(Qwen35MtpDenseMlp {
                gate_proj,
                up_proj,
                down_proj,
            }) => {
                let linears = [gate_proj, up_proj, down_proj];
                out.extend(linears.into_iter().flat_map(|l| l.arrays()));
            }
            Qwen35MtpMlp::Moe(moe) => moe.arrays(out),
        }
    }
}

impl Qwen35MtpMoeMlp {
    /// See [`Qwen35MtpBlock::arrays`].
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        let Self {
            gate_w,
            gate_s,
            gate_b,
            gate_gs: _,
            gate_bits: _,
            sg_w,
            sg_s,
            sg_b,
            sg_gs: _,
            sg_bits: _,
            sw_gate_w,
            sw_gate_s,
            sw_up_w,
            sw_up_s,
            sw_down_w,
            sw_down_s,
            sw_gate_b,
            sw_up_b,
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
            top_k: _,
            norm_topk_prob: _,
        } = self;
        out.extend([gate_w, gate_s, gate_b, sg_w, sg_s, sg_b]);
        out.extend([sw_gate_w, sw_gate_s, sw_up_w, sw_up_s, sw_down_w, sw_down_s]);
        out.extend([se_gate_w, se_gate_s, se_up_w, se_up_s, se_down_w, se_down_s]);
        let biases = [sw_gate_b, sw_up_b, sw_down_b, se_gate_b, se_up_b, se_down_b];
        out.extend(biases.into_iter().flatten());
    }
}

/// The trunk hidden an MTP head was trained or calibrated on: the last layer's residual, or that
/// after the trunk's final norm (what vLLM hands Qwen3-Next-style heads, its model output). The
/// head's own `pre_fc_norm_hidden` follows either way, so the two differ by the final norm's
/// per-channel gain. MTPLX records it as `mtp_contract.base_hidden_variant`.
///
/// Measured, greedy, five prompts paired, Qwen3.6-27B-MTPLX (no contract): after the norm is
/// ahead by +0.034 acceptance at K=1 and +0.053 at K=2, 4 of 5 prompts each, one tie. The
/// 35B-A3B head's contract says before, and there the math prompt drops 0.639 -> 0.574 after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrunkHidden {
    BeforeFinalNorm,
    AfterFinalNorm,
}

impl TrunkHidden {
    /// From a head's `mtplx_runtime.json` (`mtp_contract`, at the top or under
    /// `forge_provenance`): `pre_norm` / `post_norm`; without a contract, after the norm.
    fn from_runtime(runtime: Option<&serde_json::Value>) -> Result<Self> {
        let contract = runtime.and_then(|r| {
            r.get("mtp_contract").or_else(|| {
                r.get("forge_provenance")
                    .and_then(|f| f.get("mtp_contract"))
            })
        });
        match contract.and_then(|c| c.get("base_hidden_variant")) {
            None => Ok(Self::AfterFinalNorm),
            Some(v) => match v.as_str() {
                Some("pre_norm") => Ok(Self::BeforeFinalNorm),
                Some("post_norm") => Ok(Self::AfterFinalNorm),
                _ => Err(anyhow!(
                    "mtplx_runtime.json: base_hidden_variant {v} is neither pre_norm nor post_norm"
                )),
            },
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Forward
// ─────────────────────────────────────────────────────────────────────────────

impl Qwen35MtpBlock {
    /// One MTP block forward pass.
    ///
    /// * `embeds`     — `embed_tokens(x_{p+1})`, shape `[B, T, hidden]`. Caller
    ///   pre-embeds via the trunk's embedding table.
    /// * `h_pre`      — the trunk hidden the head reads ([`TrunkHidden`]) at the
    ///   same T positions, shape `[B, T, hidden]`. Same dtype as `embeds`.
    /// * `cache`      — the MTP block's own KV cache (lifetime: per seq).
    ///   Position offset is read from `cache.offset()`.
    /// * `causal`     — `true` when `T > 1` (verify-batch or prefill-mirror);
    ///   `false` for AR decode (single-row queries).
    /// * `trunk_final_norm_weight` — trunk's `final_norm.weight`, used iff
    ///   this block lacks its own `shared_head_norm`.
    /// * `trunk_lm_head` — trunk's lm_head linear. Always used (Qwen3.6
    ///   doesn't ship a dedicated MTP head).
    ///
    /// Returns `(logits, new_h_pre)`:
    ///   * `logits[..., :, :vocab]` — predictions for `x_{p+2}` per row.
    ///   * `new_h_pre[..., :, hidden]` — post-residual hidden that becomes the
    ///     next `h_p` for the AR draft loop.
    pub fn forward(
        &self,
        embeds: &Array,
        h_pre: &Array,
        cache: &mut NativeKvCache,
        causal: bool,
        trunk_final_norm_weight: &Array,
        trunk_lm_head: &ResolvedLinear,
    ) -> Result<(Array, Array)> {
        let cur = self.body(embeds, h_pre, cache, causal)?;
        self.head(cur, trunk_final_norm_weight, trunk_lm_head)
    }

    /// Steps 1-4 of [`Self::forward`]: the block's output for every row, `[B, T, hidden]`.
    fn body(
        &self,
        embeds: &Array,
        h_pre: &Array,
        cache: &mut NativeKvCache,
        causal: bool,
    ) -> Result<Array> {
        // ── shape sanity ─────────────────────────────────────────────────
        let e_shape = embeds.shape();
        let h_shape = h_pre.shape();
        if e_shape != h_shape {
            return Err(anyhow!(
                "Qwen35MtpBlock::forward: embeds.shape {:?} != h_pre.shape {:?}",
                e_shape,
                h_shape,
            ));
        }
        if embeds.ndim() != 3 {
            return Err(anyhow!(
                "Qwen35MtpBlock::forward: expected rank-3 [B, T, hidden], got ndim={}",
                embeds.ndim(),
            ));
        }
        let b = embeds.shape()[0];
        let t = embeds.shape()[1];
        let hidden = self.dims.hidden_size as i32;
        let eps = self.dims.rms_norm_eps;

        let dbg = std::env::var("LUMEN_MTP_DEBUG")
            .map(|v| v == "1")
            .unwrap_or(false);
        let stat = |tag: &str, a: &Array| {
            if !dbg {
                return;
            }
            let f = a.as_dtype(mlx_rs::Dtype::Float32).unwrap();
            let amax = mlx_rs::ops::abs(&f).unwrap().max(None).unwrap();
            let amean = mlx_rs::ops::abs(&f).unwrap().mean(None).unwrap();
            amax.eval().ok();
            amean.eval().ok();
            eprintln!(
                "[mtp.block] {tag:<16} shape={:?} |max|={:.4} |mean|={:.4}",
                a.shape(),
                amax.as_slice::<f32>()[0],
                amean.as_slice::<f32>()[0]
            );
        };

        // ── (1) enorm + hnorm + concat ───────────────────────────────────
        stat("embeds", embeds);
        stat("h_pre", h_pre);
        let e_n = rms_norm(embeds, &self.enorm, eps).context("Qwen35MtpBlock: enorm failed")?;
        let h_n = rms_norm(h_pre, &self.hnorm, eps).context("Qwen35MtpBlock: hnorm failed")?;
        stat("e_n", &e_n);
        stat("h_n", &h_n);
        // DeepSeek-V3 / Qwen3.6 convention: [embed_norm, hidden_norm].
        let concat = mlx_rs::ops::concatenate(&[&e_n, &h_n], -1)
            .context("Qwen35MtpBlock: concat(e_norm, h_norm) failed")?;

        // ── (2) eh_proj: [2*hidden] -> [hidden] ──────────────────────────
        stat("concat", &concat);
        let mut cur = self
            .eh_proj
            .apply(&concat)
            .context("Qwen35MtpBlock: eh_proj failed")?;
        cur = self.to_f32(cur, "eh_proj_out")?;
        stat("after_eh_proj", &cur);

        // ── (3) attention sub-block: pre-norm + self_attn + residual ─────
        let res_attn = cur.clone();
        let cur_n = rms_norm(&cur, &self.input_layernorm, eps)
            .context("Qwen35MtpBlock: input_layernorm failed")?;
        let attn_out = self
            .self_attention_forward(&cur_n, b, t, causal, cache)
            .context("Qwen35MtpBlock: self_attention_forward failed")?;
        stat("attn_out", &attn_out);
        cur = mlx_rs::ops::add(&attn_out, &res_attn)
            .context("Qwen35MtpBlock: residual add (attn) failed")?;

        // ── (4) MLP sub-block: pre-norm + mlp + residual ─────────────────
        let res_ffn = cur.clone();
        let cur_n = rms_norm(&cur, &self.post_attention_layernorm, eps)
            .context("Qwen35MtpBlock: post_attention_layernorm failed")?;
        let mlp_out = match &self.mlp {
            Qwen35MtpMlp::Dense(d) => self
                .dense_mlp_forward(&cur_n, d)
                .context("Qwen35MtpBlock: dense_mlp_forward failed")?,
            Qwen35MtpMlp::Moe(m) => self
                .moe_mlp_forward(&cur_n, m)
                .context("Qwen35MtpBlock: moe_mlp_forward failed")?,
        };
        stat("mlp_out", &mlp_out);
        cur = mlx_rs::ops::add(&mlp_out, &res_ffn)
            .context("Qwen35MtpBlock: residual add (ffn) failed")?;

        let _ = hidden; // dims sanity check above already locked it
        Ok(cur)
    }

    /// The head of [`Self::forward`] on the block's output `cur`: the head norm, the lm_head, and
    /// the hidden the next chained draft reads.
    fn head(
        &self,
        cur: Array,
        trunk_final_norm_weight: &Array,
        trunk_lm_head: &ResolvedLinear,
    ) -> Result<(Array, Array)> {
        let eps = self.dims.rms_norm_eps;
        let dbg = std::env::var("LUMEN_MTP_DEBUG")
            .map(|v| v == "1")
            .unwrap_or(false);
        let stat = |tag: &str, a: &Array| {
            if !dbg {
                return;
            }
            let f = a.as_dtype(mlx_rs::Dtype::Float32).unwrap();
            let amax = mlx_rs::ops::abs(&f).unwrap().max(None).unwrap();
            let amean = mlx_rs::ops::abs(&f).unwrap().mean(None).unwrap();
            amax.eval().ok();
            amean.eval().ok();
            eprintln!(
                "[mtp.block] {tag:<16} shape={:?} |max|={:.4} |mean|={:.4}",
                a.shape(),
                amax.as_slice::<f32>()[0],
                amean.as_slice::<f32>()[0]
            );
        };
        // ── (5) stash new_h_pre BEFORE head norm ─────────────────────────
        // The AR draft loop pairs this with the next sampled token id.
        let new_h_pre = cur.clone();

        // ── (6) head norm + lm_head ──────────────────────────────────────
        let norm_w = match &self.shared_head_norm {
            Some(w) => w,
            None => trunk_final_norm_weight,
        };
        let norm_out = rms_norm(&cur, norm_w, eps).context("Qwen35MtpBlock: head norm failed")?;
        stat("norm_out", &norm_out);
        let logits = trunk_lm_head
            .apply(&norm_out)
            .context("Qwen35MtpBlock: lm_head failed")?;
        stat("logits", &logits);

        // Chained hidden for the next draft (k>=1). MTPLX's `_mtp_core` with
        // mtp_hidden_variant="post_norm" feeds the NEXT draft the post-head-norm
        // hidden (`mtp.norm(x)`), not the pre-norm residual. lumen historically
        // returned pre-norm `cur`. Gated for A/B (LUMEN_MTP_CHAINED_POSTNORM).
        // Default ON: A/B showed accept 0.333->0.362, speedup 0.845->0.873.
        let chained_hidden = if std::env::var("LUMEN_MTP_CHAINED_POSTNORM")
            .map(|v| v != "0")
            .unwrap_or(true)
        {
            norm_out.clone()
        } else {
            new_h_pre
        };

        Ok((logits, chained_hidden))
    }

    /// [`Self::forward`] with the head on the last row only: `T` pairs enter the block's cache
    /// (a fold of the trunk's history), and the logits and chained hidden of the last row come
    /// back, `[B, 1, ...]`. `head = false` skips the head (a prompt fold reads no logits).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_last(
        &self,
        embeds: &Array,
        h_pre: &Array,
        cache: &mut NativeKvCache,
        causal: bool,
        trunk_final_norm_weight: &Array,
        trunk_lm_head: &ResolvedLinear,
        head: bool,
    ) -> Result<Option<(Array, Array)>> {
        let cur = self.body(embeds, h_pre, cache, causal)?;
        if !head {
            return Ok(None);
        }
        let t = cur.shape()[1];
        let last = if t > 1 {
            cur.take_axis(Array::from_slice(&[t - 1], &[1]), 1)
                .context("Qwen35MtpBlock: last row")?
        } else {
            cur
        };
        self.head(last, trunk_final_norm_weight, trunk_lm_head)
            .map(Some)
    }

    /// Self-attention with the block's own KV cache. Same structure as the
    /// trunk's `layer_full_attn_forward` in `qwen3_5_moe.rs` — same q/gate
    /// split + q_norm/k_norm + partial-rotary RoPE + GQA SDPA.
    fn self_attention_forward(
        &self,
        x: &Array,
        b: i32,
        t: i32,
        causal: bool,
        cache: &mut NativeKvCache,
    ) -> Result<Array> {
        let num_heads = self.dims.num_attention_heads as i32;
        let num_kv = self.dims.num_key_value_heads as i32;
        let head_dim = self.dims.head_dim as i32;
        let rope_dim = self.dims.rope_dim as i32;
        let scale = (self.dims.head_dim as f32).powf(-0.5);
        let base_theta = self.dims.rope_theta;
        let eps = self.dims.rms_norm_eps;
        let attn = &self.attention;

        // (1) q/k/v projections.
        let q_proj_raw = attn.q_proj.apply(x)?;
        let q_proj = self.to_f32(q_proj_raw, "mtp.q_proj")?;
        let k_proj_raw = attn.k_proj.apply(x)?;
        let k_proj = self.to_f32(k_proj_raw, "mtp.k_proj")?;
        let v_proj_raw = attn.v_proj.apply(x)?;
        let v_proj = self.to_f32(v_proj_raw, "mtp.v_proj")?;

        // (2a) Reshape q to [B, T, num_heads, head_dim * (gate?2:1)] and
        //      split into (queries, gate) when attn_output_gate is on.
        let q_last_dim = if self.dims.attn_output_gate {
            head_dim * 2
        } else {
            head_dim
        };
        let q_4d = mlx_rs::ops::reshape(&q_proj, &[b, t, num_heads, q_last_dim])
            .context("mtp.q reshape")?;
        let (queries, gate_opt) = if self.dims.attn_output_gate {
            let parts =
                mlx_rs::ops::split_equal(&q_4d, 2, -1).context("mtp.q split (queries|gate)")?;
            if parts.len() != 2 {
                return Err(anyhow!(
                    "mtp.q split returned {} parts (want 2)",
                    parts.len()
                ));
            }
            let mut it = parts.into_iter();
            let q = it.next().expect("mtp.q split[0] missing");
            let g_4d = it.next().expect("mtp.q split[1] missing");
            let g = mlx_rs::ops::reshape(&g_4d, &[b, t, num_heads * head_dim])
                .context("mtp.gate reshape")?;
            (q, Some(g))
        } else {
            (q_4d, None)
        };

        // (3) Per-head q_norm + transpose to [B, num_heads, T, head_dim].
        let queries_n = rms_norm(&queries, &attn.q_norm_weight, eps)?;
        let queries_t = mlx_rs::ops::transpose_axes(&queries_n, &[0, 2, 1, 3])
            .context("mtp.queries transpose")?;

        // (2b) k/v: [B, T, num_kv, head_dim] -> k_norm -> transpose.
        let k_4d =
            mlx_rs::ops::reshape(&k_proj, &[b, t, num_kv, head_dim]).context("mtp.k reshape")?;
        let k_n = rms_norm(&k_4d, &attn.k_norm_weight, eps)?;
        let k_t = mlx_rs::ops::transpose_axes(&k_n, &[0, 2, 1, 3]).context("mtp.k transpose")?;

        let v_4d =
            mlx_rs::ops::reshape(&v_proj, &[b, t, num_kv, head_dim]).context("mtp.v reshape")?;
        let v_t = mlx_rs::ops::transpose_axes(&v_4d, &[0, 2, 1, 3]).context("mtp.v transpose")?;

        // (4) Partial-rotary RoPE on queries + keys.
        let offset = cache.offset() as i32;
        let q_rope = rope(&queries_t, rope_dim, false, base_theta, 1.0, offset)?;
        let k_rope = rope(&k_t, rope_dim, false, base_theta, 1.0, offset)?;

        // (5) Append to MTP block's own KV cache + fetch full history.
        let (k_full, v_full) = cache.update_and_fetch(&k_rope, &v_t)?;

        // (6) GQA SDPA.
        let attn_out = sdpa(&q_rope, &k_full, &v_full, scale, causal)?;

        // (7) Reshape to [B, T, num_heads * head_dim] and apply optional gate.
        let attn_back = mlx_rs::ops::transpose_axes(&attn_out, &[0, 2, 1, 3])
            .context("mtp.attn_out transpose")?;
        let attn_flat = mlx_rs::ops::reshape(&attn_back, &[b, t, num_heads * head_dim])
            .context("mtp.attn_out reshape")?;
        let gated = match gate_opt {
            Some(gate) => {
                let gate_sig = mlx_rs::ops::sigmoid(&gate).context("mtp.sigmoid(gate)")?;
                mlx_rs::ops::multiply(&attn_flat, &gate_sig).context("mtp.gated multiply")?
            }
            None => attn_flat,
        };

        // (8) o_proj.
        let o_proj_raw = attn.o_proj.apply(&gated)?;
        self.to_f32(o_proj_raw, "mtp.o_proj")
    }

    /// Dense SwiGLU MLP. Same dispatch shape as the trunk's `shared_mlp`
    /// path in `native_moe::shared_mlp`: separate gate_proj + up_proj +
    /// silu(gate) * up + down_proj.
    fn dense_mlp_forward(&self, x: &Array, w: &Qwen35MtpDenseMlp) -> Result<Array> {
        let gate = w.gate_proj.apply(x)?;
        let gate = self.to_f32(gate, "mtp.mlp.gate")?;
        let up = w.up_proj.apply(x)?;
        let up = self.to_f32(up, "mtp.mlp.up")?;
        // SwiGLU: silu(gate) * up == sigmoid(gate) * gate * up. Mirrors the
        // expansion used in `native_moe::swiglu_compiled_inner` so a future
        // fuse pass can swap in the compiled-graph variant trivially.
        let sig = mlx_rs::ops::sigmoid(&gate).context("mtp.mlp sigmoid(gate)")?;
        let silu_gate = mlx_rs::ops::multiply(&gate, &sig).context("mtp.mlp gate * sig")?;
        let activated =
            mlx_rs::ops::multiply(&silu_gate, &up).context("mtp.mlp silu(gate) * up")?;
        let down = w.down_proj.apply(&activated)?;
        self.to_f32(down, "mtp.mlp.down")
    }

    /// MoE MLP — wraps `native_moe::moe_block_forward` with the MTP block's
    /// resolved weights. Matches the trunk's middle-layer MoE dispatch.
    fn moe_mlp_forward(&self, x: &Array, w: &Qwen35MtpMoeMlp) -> Result<Array> {
        use crate::native_moe::{
            AffineGateWeights, GateProj, GateUpWeights, MoeBlockWeights, SharedMlpWeights,
            SwitchExpertWeights, SwitchGluWeights, moe_block_forward,
        };
        let view = MoeBlockWeights {
            gate: GateProj::Affine(AffineGateWeights {
                weight: &w.gate_w,
                scales: &w.gate_s,
                biases: &w.gate_b,
                group_size: w.gate_gs,
                bits: w.gate_bits,
            }),
            switch_glu: SwitchGluWeights {
                gate_up: GateUpWeights::Split {
                    gate: SwitchExpertWeights {
                        weight: &w.sw_gate_w,
                        scales: &w.sw_gate_s,
                        biases: w.sw_gate_b.as_ref(),
                    },
                    up: SwitchExpertWeights {
                        weight: &w.sw_up_w,
                        scales: &w.sw_up_s,
                        biases: w.sw_up_b.as_ref(),
                    },
                },
                down_proj: SwitchExpertWeights {
                    weight: &w.sw_down_w,
                    scales: &w.sw_down_s,
                    biases: w.sw_down_b.as_ref(),
                },
                group_size: w.sw_gs,
                bits: w.sw_bits,
                mode: w.sw_mode,
                decode_views: None,
            },
            shared_expert: SharedMlpWeights {
                gate_proj_w: &w.se_gate_w,
                gate_proj_s: &w.se_gate_s,
                gate_proj_b: None,
                up_proj_w: &w.se_up_w,
                up_proj_s: &w.se_up_s,
                up_proj_b: None,
                down_proj_w: &w.se_down_w,
                down_proj_s: &w.se_down_s,
                down_proj_b: None,
                group_size: w.se_gs,
                bits: w.se_bits,
                mode: w.se_mode,
            },
            shared_gate: GateProj::Affine(AffineGateWeights {
                weight: &w.sg_w,
                scales: &w.sg_s,
                biases: &w.sg_b,
                group_size: w.sg_gs,
                bits: w.sg_bits,
            }),
            top_k: w.top_k,
            norm_topk_prob: w.norm_topk_prob,
            experts_in_scale_dtype: false,
            fused_decode: false,
            route_kernels: false,
            gate_rows_exact: false,
            offload: None,
        };
        moe_block_forward(x, &view)
    }

    /// Debug: run the FULL block forward on explicit (embeds, h_pre) and
    /// return every intermediate stage, for layer-by-layer comparison against
    /// the mlx Python reference. Mirrors `forward` exactly (steps 1-6) but uses
    /// a fresh internal KV cache (offset 0, like a first draft). Order:
    /// [e_n, h_n, fc_out, attn_out, post_attn, mlp_out, post_mlp, norm_out].
    pub fn debug_block_stages(
        &self,
        embeds: &Array,
        h_pre: &Array,
    ) -> Result<Vec<(&'static str, Array)>> {
        let eps = self.dims.rms_norm_eps;
        let mut cache = crate::native_cache::NativeKvCache::new();

        let e_n = rms_norm(embeds, &self.enorm, eps)?;
        let h_n = rms_norm(h_pre, &self.hnorm, eps)?;
        let concat = mlx_rs::ops::concatenate(&[&e_n, &h_n], -1)?;
        let fc_out = self.to_f32(self.eh_proj.apply(&concat)?, "dbg.fc")?;

        let b = embeds.shape()[0];
        let t = embeds.shape()[1];

        let res_attn = fc_out.clone();
        let cur_n = rms_norm(&fc_out, &self.input_layernorm, eps)?;
        let attn_out = self.self_attention_forward(&cur_n, b, t, false, &mut cache)?;
        let post_attn = mlx_rs::ops::add(&attn_out, &res_attn)?;

        let res_ffn = post_attn.clone();
        let cur_n2 = rms_norm(&post_attn, &self.post_attention_layernorm, eps)?;
        let mlp_out = match &self.mlp {
            Qwen35MtpMlp::Dense(d) => self.dense_mlp_forward(&cur_n2, d)?,
            Qwen35MtpMlp::Moe(m) => self.moe_mlp_forward(&cur_n2, m)?,
        };
        let post_mlp = mlx_rs::ops::add(&mlp_out, &res_ffn)?;

        let norm_w = self
            .shared_head_norm
            .as_ref()
            .ok_or_else(|| anyhow!("debug_block_stages: shared_head_norm (mtp.norm) not loaded"))?;
        let norm_out = rms_norm(&post_mlp, norm_w, eps)?;

        Ok(vec![
            ("e_n", e_n),
            ("h_n", h_n),
            ("fc_out", fc_out),
            ("attn_out", attn_out),
            ("post_attn", post_attn),
            ("mlp_out", mlp_out),
            ("post_mlp", post_mlp),
            ("norm_out", norm_out),
        ])
    }

    fn to_f32(&self, arr: Array, what: &str) -> Result<Array> {
        arr.as_dtype(mlx_rs::Dtype::Float32)
            .with_context(|| format!("{what}: cast to f32 failed"))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Drafter lifecycle — skeleton only (Phase 2 Session 2)
// ─────────────────────────────────────────────────────────────────────────────
//
// `Qwen35MtpDrafter` will drive the block across a sequence's lifetime:
// init_sequence -> ... -> process_after_trunk -> draft -> accept -> ...
// All state currently lives in the runner (per-seq KV cache + position) —
// the drafter only needs to track:
//   * its own per-seq KV cache (one `NativeKvCache` per active seq)
//   * `pending_h: HashMap<u64, Array>` — `[1, 1, hidden]` right-shift seed
//   * `verify_h: HashMap<u64, Array>` — `[T, hidden]` snapshot from the most
//     recent process_after_trunk, consulted by `accept(n_accepted)`
//   * `last_n_drafted: HashMap<u64, usize>` — rewind bookkeeping
//
// Mirrors `crates/lumen-model/src/qwen3_5_moe/mtp_drafter.rs` (Candle, now
// deleted at 8e3d495) — port the same state machine to mlx-native idioms in
// the next session.

#[allow(dead_code)]
pub struct Qwen35MtpDrafter {
    pub(crate) block: Qwen35MtpBlock,
    // Per-seq KV cache instances live here in a `HashMap<u64, NativeKvCache>`.
    // Filled in next session.
}

impl Qwen35MtpDrafter {
    #[allow(dead_code)] // no caller yet: per-seq KV for the drafter is unimplemented (see the field
    // comment), so nothing constructs one outside the loader.
    pub fn new(block: Qwen35MtpBlock) -> Self {
        Self { block }
    }

    #[allow(dead_code)] // no caller yet: per-seq drafter KV is unimplemented.
    pub fn block(&self) -> &Qwen35MtpBlock {
        &self.block
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// HF-native loader (Qwen3.6 `mtp.*` shards -> Qwen35MtpBlock)
// ─────────────────────────────────────────────────────────────────────────────
//
// The MLX-converted snapshots ship by mlx-community DROP the `mtp.*` tensors
// at conversion time (mlx-lm never wired MTP). To recover them we read from
// the HuggingFace original snapshot — the `Qwen/Qwen3.6-*` repos under the
// user's HF cache — which carries the 15 `mtp.*` tensors as bf16. We
// quantize at load time to match the trunk's quant convention (AFFINE
// 4-bit or MXFP4) so the dispatch graph in `Qwen35MtpBlock::forward`
// stays homogeneous.
//
// HF original tensor names (verified against Qwen/Qwen3.6-27B's
// model.safetensors.index.json):
//
//   mtp.fc.weight                                  [hidden, 2*hidden]   eh_proj
//   mtp.pre_fc_norm_embedding.weight               [hidden]             enorm
//   mtp.pre_fc_norm_hidden.weight                  [hidden]             hnorm
//   mtp.norm.weight                                [hidden]             shared_head_norm
//   mtp.layers.0.input_layernorm.weight            [hidden]             input_layernorm
//   mtp.layers.0.post_attention_layernorm.weight   [hidden]             post_attention_layernorm
//   mtp.layers.0.self_attn.q_proj.weight           [q_out, hidden]      attention.q_proj
//   mtp.layers.0.self_attn.k_proj.weight           [kv_out, hidden]     attention.k_proj
//   mtp.layers.0.self_attn.v_proj.weight           [kv_out, hidden]     attention.v_proj
//   mtp.layers.0.self_attn.o_proj.weight           [hidden, v_dim]      attention.o_proj
//   mtp.layers.0.self_attn.q_norm.weight           [head_dim]           attention.q_norm_weight
//   mtp.layers.0.self_attn.k_norm.weight           [head_dim]           attention.k_norm_weight
//   mtp.layers.0.mlp.gate_proj.weight              [intermediate, hidden] mlp.gate_proj
//   mtp.layers.0.mlp.up_proj.weight                [intermediate, hidden] mlp.up_proj
//   mtp.layers.0.mlp.down_proj.weight              [hidden, intermediate] mlp.down_proj
//
// where:
//   q_out = num_heads * head_dim * (attn_output_gate ? 2 : 1)
//   kv_out = num_kv_heads * head_dim
//   v_dim = num_heads * head_dim

/// Quant mode to use at load time when materializing `mtp.*` bf16 tensors
/// into mlx-native quantized linears.
///
/// `Mxfp4` matches the trunk's production quant — fastest at inference but
/// requires mlx-c's `mlx_quantize(mode=mxfp4)` to be available (lands in
/// mlx-rs >= 0.30). `Affine4` is the universal fallback (every mlx build
/// supports it) and matches the Phase 2 S1.5 synth bench numbers
/// (Step B = 2.12 ms).
#[derive(Debug, Clone, Copy)]
pub enum MtpLoadQuant {
    /// AFFINE 4-bit, group_size=64 (or 32 to halve scale memory).
    Affine4 { group_size: i32 },
    /// AFFINE 8-bit: a bf16 head at about half its bytes, closer to it than 4 bits.
    Affine8 { group_size: i32 },
    /// MXFP4 block-scaled exponents, group_size=32. Production trunk format.
    Mxfp4,
    /// Keep bf16. Slower per step but no quant-time at load.
    Bf16,
}

impl MtpLoadQuant {
    fn group_size(&self) -> i32 {
        match self {
            MtpLoadQuant::Affine4 { group_size } | MtpLoadQuant::Affine8 { group_size } => {
                *group_size
            }
            MtpLoadQuant::Mxfp4 => 32,
            MtpLoadQuant::Bf16 => 0,
        }
    }
    fn bits(&self) -> i32 {
        match self {
            MtpLoadQuant::Affine4 { .. } | MtpLoadQuant::Mxfp4 => 4,
            MtpLoadQuant::Affine8 { .. } => 8,
            MtpLoadQuant::Bf16 => 16,
        }
    }
    fn mode_cstr(&self) -> Option<&'static std::ffi::CStr> {
        use crate::native_quant::{MODE_AFFINE, MODE_MXFP4};
        match self {
            MtpLoadQuant::Affine4 { .. } | MtpLoadQuant::Affine8 { .. } => Some(MODE_AFFINE),
            MtpLoadQuant::Mxfp4 => Some(MODE_MXFP4),
            MtpLoadQuant::Bf16 => None,
        }
    }
}

/// The six `mtp.*` norms stored in the zero-centered-gamma convention.
///
/// `post_attention_layernorm` is deliberately absent: it ships absolute even in
/// the raw HF export (matched == raw, rel-MAE 0), so including it would drag the
/// statistic toward the wrong rung.
const MTP_FOLDED_NORM_KEYS: [&str; 6] = [
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.norm.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
];

/// Midpoint of the two observed rungs (~0.28 raw, ~1.28 already folded), which
/// are 1.0 apart by construction — the gap IS the fold. ~0.5 of margin either
/// way, so this is a separation, not a tuned constant.
const MTP_NORM_RUNG_THRESHOLD: f32 = 0.75;

/// The off-switch vocabulary used across this repo (`runaway.rs`,
/// `lumen_flags`): `0` / `false` / `off` / `no`, case-insensitive.
fn is_falsy(v: &str) -> bool {
    v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("no")
}

/// The on-switch counterpart. Separate from `!is_falsy` on purpose: this flag is
/// three-state, so "not off" is not the same as "on".
fn is_truthy(v: &str) -> bool {
    v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("yes")
}

/// Does a checkpoint whose folded norms average `mean_of_means` still need the
/// `+1`?
///
/// Split out from the Array plumbing so both rungs and the boundary are
/// testable without a checkpoint or a GPU.
pub fn mtp_norms_need_plus_one(mean_of_means: f32) -> bool {
    mean_of_means < MTP_NORM_RUNG_THRESHOLD
}

/// Mean of the per-tensor means over [`MTP_FOLDED_NORM_KEYS`], or `None` when
/// none of them is present.
///
/// Averages over whatever IS present — `mtp.norm.weight` is optional per the
/// llama.cpp / DeepSeek-V3 spec, and the rungs are 1.0 apart, so a missing
/// tensor cannot move the answer across the threshold.
fn mtp_norm_mean_of_means(tensors: &std::collections::HashMap<String, Array>) -> Option<f32> {
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for key in MTP_FOLDED_NORM_KEYS {
        let Some(arr) = tensors.get(key) else {
            continue;
        };
        let Ok(mean) = arr
            .as_dtype(mlx_rs::Dtype::Float32)
            .and_then(|a| a.mean(None))
            .map(|m| m.item_cast::<f32>())
        else {
            continue;
        };
        sum += mean;
        n += 1;
    }
    (n > 0).then(|| sum / n as f32)
}

/// Load a Qwen3.5/3.6 MTP block from an HF original snapshot directory.
///
/// `hf_dir` is the snapshot root holding `model.safetensors.index.json`
/// plus the multi-shard safetensors files. Typically:
///   `~/.cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots/<hash>`
///
/// `dims` describes the **target** trunk's attention shape — `mtp.*` tensors
/// are validated against these. For 35B-A3B the loader pairs the HF-original
/// `Qwen/Qwen3.6-35B-A3B` snapshot's bf16 mtp.* against the mlx-community
/// 35B-A3B-mxfp4 trunk dims.
///
/// `intermediate_size` and `vocab_size` come from the trunk's `text_config`.
///
/// `quant` controls the load-time quant. Phase 2 S2 ships with `Affine4 { 64 }`
/// because it's universally supported and matches the synth bench cost
/// estimate; users can flip to `Mxfp4` once the trunk path verifies it.
pub fn load_block_from_hf(
    hf_dir: &std::path::Path,
    dims: Qwen35MtpDims,
    mlp_config: MtpMlpConfig,
    quant: MtpLoadQuant,
) -> Result<Qwen35MtpBlock> {
    use crate::native_quant::quantize_with_mode;
    use std::collections::HashMap;

    // 1) Parse `model.safetensors.index.json` to find which shard holds each
    //    `mtp.*` tensor. The HF index also exists for some MLX-converted
    //    snapshots without mtp.* in which case we error out with a hint.
    let index_path = hf_dir.join("model.safetensors.index.json");
    let index_str = std::fs::read_to_string(&index_path).with_context(|| {
        format!(
            "load_block_from_hf: reading {} failed (does the HF original snapshot exist?)",
            index_path.display()
        )
    })?;
    let index: serde_json::Value = serde_json::from_str(&index_str)
        .with_context(|| format!("parse {} as JSON", index_path.display()))?;
    let weight_map = index
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("missing `weight_map` object in {}", index_path.display()))?;

    // MTPLX bundles describe the head in `mtplx_runtime.json` (sidecar file, hidden contract).
    let runtime: Option<serde_json::Value> =
        std::fs::read_to_string(hf_dir.join("mtplx_runtime.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
    let trunk_hidden = TrunkHidden::from_runtime(runtime.as_ref())?;
    eprintln!("[mtp] the head reads the trunk hidden {trunk_hidden:?}");

    let mut mtp_to_shard: HashMap<String, String> = HashMap::new();
    for (key, val) in weight_map {
        if key.starts_with("mtp.")
            && let Some(shard) = val.as_str()
        {
            mtp_to_shard.insert(key.clone(), shard.to_string());
        }
    }
    // 3) Load `mtp.*` tensors into a single key->Array map. Two layouts:
    //    (a) mtp.* listed in the index → load from the named shards.
    //    (b) standalone `mtp.safetensors` sidecar (MTPLX 9B/27B Speed bundles,
    //        and Forge heads) → load the whole file directly.
    let mut tensors: HashMap<String, Array> = HashMap::new();
    if !mtp_to_shard.is_empty() {
        // (a) Group keys by shard so we mmap each safetensors file exactly once.
        let mut shard_to_keys: HashMap<String, Vec<String>> = HashMap::new();
        for (key, shard) in &mtp_to_shard {
            shard_to_keys
                .entry(shard.clone())
                .or_default()
                .push(key.clone());
        }
        for (shard, keys) in shard_to_keys {
            let path = hf_dir.join(&shard);
            let map = Array::load_safetensors(&path)
                .map_err(|err| anyhow!("load_safetensors({}) failed: {err}", path.display()))?;
            for k in keys {
                if let Some(arr) = map.get(&k) {
                    tensors.insert(k, arr.clone());
                } else {
                    return Err(anyhow!(
                        "expected key `{k}` in {} (per index.json) but it was absent",
                        path.display(),
                    ));
                }
            }
        }
    } else {
        // (b) Standalone sidecar. MTPLX bundles ship the head as either a flat
        //     `mtp.safetensors` (9B) or an `mtp/weights.safetensors` subdir
        //     (27B); `mtplx_runtime.json.mtp_file` names the latter.
        let mut candidates = vec![
            hf_dir.join("mtp.safetensors"),
            hf_dir.join("mtp").join("weights.safetensors"),
        ];
        if let Some(f) = runtime
            .as_ref()
            .and_then(|v| v.get("mtp_file"))
            .and_then(|x| x.as_str())
        {
            candidates.insert(0, hf_dir.join(f));
        }
        let sidecar = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                anyhow!(
                    "no `mtp.*` in {} and no sidecar (mtp.safetensors / mtp/weights.safetensors) in {}",
                    index_path.display(),
                    hf_dir.display()
                )
            })?;
        let map = Array::load_safetensors(&sidecar)
            .map_err(|err| anyhow!("load_safetensors({}) failed: {err}", sidecar.display()))?;
        for (k, arr) in map.iter() {
            if k.starts_with("mtp.") {
                tensors.insert(k.to_string(), arr.clone());
            }
        }
        if tensors.is_empty() {
            return Err(anyhow!(
                "standalone {} held no `mtp.*` tensors",
                sidecar.display()
            ));
        }
    }

    // 4) Helpers for fetching + validating named tensors.
    let take_tensor =
        |tensors: &mut HashMap<String, Array>, name: &str, expect_shape: &[i32]| -> Result<Array> {
            let arr = tensors
                .remove(name)
                .ok_or_else(|| anyhow!("HF mtp.* missing key `{name}`"))?;
            let got: Vec<i32> = arr.shape().to_vec();
            if got != expect_shape {
                return Err(anyhow!(
                    "{name}: shape mismatch (got {got:?}, want {expect_shape:?})"
                ));
            }
            Ok(arr)
        };

    // Norm tensors stay bf16 (or whatever the original ships) -- no quant.
    let take_norm = |tensors: &mut HashMap<String, Array>, name: &str, dim: i32| -> Result<Array> {
        let arr = take_tensor(tensors, name, &[dim])?;
        Ok(arr)
    };

    // Linear tensors: bf16 -> mlx_rs::ops::quantize at requested mode.
    // `expect_shape` is the f32 logical shape [out, in].
    let take_linear = |tensors: &mut HashMap<String, Array>,
                       name: &str,
                       expect_shape: [i32; 2]|
     -> Result<ResolvedLinear> {
        use crate::native_quant::MODE_AFFINE;
        // Pre-quantized affine head (27B Speed): the weight ships packed (U32)
        // alongside `.scales` + `.biases`. Load directly and infer the layout
        // from shapes instead of quantizing a bf16 weight. `name` ends in
        // `.weight`; the sibling keys swap the suffix.
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let scales_key = format!("{base}.scales");
        if tensors.contains_key(&scales_key) {
            let weight = tensors
                .remove(name)
                .ok_or_else(|| anyhow!("prequant mtp.* missing `{name}`"))?;
            let scales = tensors
                .remove(&scales_key)
                .ok_or_else(|| anyhow!("prequant mtp.* missing `{scales_key}`"))?;
            let biases = tensors.remove(&format!("{base}.biases"));
            let out = expect_shape[0];
            let in_features = expect_shape[1];
            if weight.shape()[0] != out {
                return Err(anyhow!(
                    "{name}: prequant out-dim {} != expected {out}",
                    weight.shape()[0]
                ));
            }
            // packed_in = in * bits / 32 ; n_groups = in / group_size.
            let packed_in = weight.shape()[1];
            let bits = (32 * packed_in) / in_features.max(1);
            let n_groups = scales.shape()[1];
            let group_size = in_features / n_groups.max(1);
            return Ok(ResolvedLinear {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode: MODE_AFFINE,
            });
        }
        let w = take_tensor(tensors, name, &expect_shape)?;
        if let Some(mode) = quant.mode_cstr() {
            let (packed, scales, biases) =
                quantize_with_mode(&w, quant.group_size(), quant.bits(), mode)
                    .with_context(|| format!("{name}: quantize at load failed"))?;
            Ok(ResolvedLinear {
                weight: packed,
                scales,
                biases,
                group_size: quant.group_size(),
                bits: quant.bits(),
                mode,
            })
        } else {
            Err(anyhow!(
                "load_block_from_hf: Bf16 carrier path not yet implemented \
                 (ResolvedLinear assumes a quantized weight layout); use \
                 Affine4 or Mxfp4"
            ))
        }
    };

    let hidden = dims.hidden_size as i32;
    let num_heads = dims.num_attention_heads as i32;
    let num_kv = dims.num_key_value_heads as i32;
    let head_dim = dims.head_dim as i32;
    let q_out = num_heads * head_dim * if dims.attn_output_gate { 2 } else { 1 };
    let kv_out = num_kv * head_dim;
    let v_dim = num_heads * head_dim;

    // 5) Build linears + norms.
    //
    // ── RMSNorm (1 + weight) convention fix ──────────────────────────────
    // The HF-original Qwen3.6 `mtp.*` snapshot stores RMSNorm weights in the
    // `(1 + w)` convention (effective scale = 1 + w). lumen's `rms_norm`
    // applies the weight directly, so we must fold `+1` at load. Confirmed
    // empirically against the MTPLX Forge-matched head (`mtp.safetensors`):
    // matched == raw + 1 to rel-MAE ~1e-4 for pre_fc_norm_{embedding,hidden},
    // mtp.norm, input_layernorm, q_norm, k_norm — but NOT
    // post_attention_layernorm (already folded in the HF export). The mxfp4
    // trunk works without this because mlx-community's conversion already
    // folded the trunk norms. Without the fold, e.g. pre_fc_norm_embedding
    // (raw mean -0.73) multiplies by a negative scale → garbage drafts,
    // 0% accept.
    //
    // But the MTPLX bundles ship the head with the `+1` ALREADY folded in, and
    // folding unconditionally therefore double-folds every checkpoint most
    // users actually run. That does not produce garbage — 1.28 + 1 is a bounded
    // scale change, not the sign inversion above — which is exactly why it hid:
    // output stays bit-exact lossless and only the accept rate drops. Measured,
    // 5 prompts paired per model, K=2 GEN=320 greedy:
    //
    //   Qwen3.8-27B-MTPLX  fold OFF beats ON on 5/5 prompts, mean +0.055 accept
    //                      (sd 0.010, t=12.1) — btree/rust/math/hist/dialog all
    //   Qwen3.6-27B-MTPLX  4/5, mean +0.046 (sd 0.052, t=1.95; one tie, one -0.022)
    //
    // A single prompt is not enough to see this: the one 3.8 prompt measured
    // during the 3.8 port came out +0.018 the OTHER way, and that lone number
    // was read as "no signal" and shipped.
    //
    // So decide it from the weights instead of assuming. Mean-of-means over the
    // folded norms lands on a ladder exactly 1.0 apart — raw HF ≈ 0.28,
    // already-folded MTPLX ≈ 1.28 — because that is what the difference IS.
    let norm_mean = mtp_norm_mean_of_means(&tensors);
    let detected = norm_mean.is_none_or(mtp_norms_need_plus_one);
    // Both old behaviours stay reachable for A/B. The vocabulary is the repo's,
    // not this call site's: matching only `"0"`/`"1"` would read `=false` as
    // "not 0, so detect" and `=off` the same way, which is the `=0`-means-on
    // class of bug already in the red-green catalogue
    // (`no-overlap-keyed-on-presence`).
    let fold_plus_one = match std::env::var("LUMEN_MTP_NORM_PLUS_ONE") {
        Err(_) => detected,
        Ok(raw) => match raw.trim() {
            "" => detected,
            v if is_falsy(v) => false,
            v if is_truthy(v) => true,
            v => {
                eprintln!(
                    "[mtp-norm] LUMEN_MTP_NORM_PLUS_ONE={v:?} is neither on nor off — detecting \
                     from the weights instead"
                );
                detected
            }
        },
    };
    match norm_mean {
        Some(m) => eprintln!(
            "[mtp-norm] mean-of-means {m:.3} → {} rung; fold(+1)={fold_plus_one}",
            if mtp_norms_need_plus_one(m) {
                "raw"
            } else {
                "already-folded"
            }
        ),
        // Not a silent auto-decision: a path whose failure is invisible must say
        // which way it went and why.
        None => eprintln!(
            "[mtp-norm] no norm tensors to measure — defaulting to fold(+1)={fold_plus_one}"
        ),
    }
    let p1 = |a: Array| -> Result<Array> {
        if fold_plus_one {
            let one = Array::from_f32(1.0).as_dtype(a.dtype())?;
            Ok(mlx_rs::ops::add(&a, &one)?)
        } else {
            Ok(a)
        }
    };

    let eh_proj = take_linear(&mut tensors, "mtp.fc.weight", [hidden, 2 * hidden])?;
    let enorm = p1(take_norm(
        &mut tensors,
        "mtp.pre_fc_norm_embedding.weight",
        hidden,
    )?)?;
    let hnorm = p1(take_norm(
        &mut tensors,
        "mtp.pre_fc_norm_hidden.weight",
        hidden,
    )?)?;
    let shared_head_norm = match take_norm(&mut tensors, "mtp.norm.weight", hidden) {
        Ok(t) => Some(p1(t)?),
        // `mtp.norm.weight` is optional per llama.cpp / DeepSeek-V3 spec; if
        // the checkpoint omits it the block falls back to trunk's final_norm.
        Err(_) => None,
    };
    let input_layernorm = p1(take_norm(
        &mut tensors,
        "mtp.layers.0.input_layernorm.weight",
        hidden,
    )?)?;
    // NOTE: post_attention_layernorm is NOT folded — already absolute in the
    // HF export (matched == raw, rel-MAE 0).
    let post_attention_layernorm = take_norm(
        &mut tensors,
        "mtp.layers.0.post_attention_layernorm.weight",
        hidden,
    )?;

    let attention = Qwen35MtpAttnWeights {
        q_proj: take_linear(
            &mut tensors,
            "mtp.layers.0.self_attn.q_proj.weight",
            [q_out, hidden],
        )?,
        k_proj: take_linear(
            &mut tensors,
            "mtp.layers.0.self_attn.k_proj.weight",
            [kv_out, hidden],
        )?,
        v_proj: take_linear(
            &mut tensors,
            "mtp.layers.0.self_attn.v_proj.weight",
            [kv_out, hidden],
        )?,
        o_proj: take_linear(
            &mut tensors,
            "mtp.layers.0.self_attn.o_proj.weight",
            [hidden, v_dim],
        )?,
        q_norm_weight: p1(take_norm(
            &mut tensors,
            "mtp.layers.0.self_attn.q_norm.weight",
            head_dim,
        )?)?,
        k_norm_weight: p1(take_norm(
            &mut tensors,
            "mtp.layers.0.self_attn.k_norm.weight",
            head_dim,
        )?)?,
    };

    let mlp = match mlp_config {
        MtpMlpConfig::Dense { intermediate_size } => {
            let inter = intermediate_size as i32;
            Qwen35MtpMlp::Dense(Qwen35MtpDenseMlp {
                gate_proj: take_linear(
                    &mut tensors,
                    "mtp.layers.0.mlp.gate_proj.weight",
                    [inter, hidden],
                )?,
                up_proj: take_linear(
                    &mut tensors,
                    "mtp.layers.0.mlp.up_proj.weight",
                    [inter, hidden],
                )?,
                down_proj: take_linear(
                    &mut tensors,
                    "mtp.layers.0.mlp.down_proj.weight",
                    [hidden, inter],
                )?,
            })
        }
        MtpMlpConfig::Moe(moe) => {
            Qwen35MtpMlp::Moe(load_moe_mlp_from_tensors(&mut tensors, hidden, moe)?)
        }
    };

    // 6) Drain check: if any mtp.* tensors are left over we likely missed
    //    an intentionally optional field — warn but don't fail.
    if !tensors.is_empty() {
        let leftover: Vec<&str> = tensors.keys().map(String::as_str).collect();
        eprintln!(
            "[qwen3_5_mtp loader] note: {} unused mtp.* tensors in checkpoint: {leftover:?}",
            leftover.len()
        );
    }

    Ok(Qwen35MtpBlock {
        dims,
        eh_proj,
        enorm,
        hnorm,
        input_layernorm,
        attention,
        post_attention_layernorm,
        mlp,
        shared_head_norm,
        trunk_hidden,
    })
}

/// One projection of every routed expert, stacked `[E, out, in_packed]` for `gather_qmm`.
struct QuantizedExperts {
    weight: Array,
    scales: Array,
    biases: Option<Array>,
}

/// The routed experts' three projections and their shared quantization.
struct RoutedExperts {
    gate: QuantizedExperts,
    up: QuantizedExperts,
    down: QuantizedExperts,
    group_size: i32,
    bits: i32,
    mode: &'static CStr,
}

fn expert_key(expert: i32, proj: &str, part: &str) -> String {
    format!("mtp.layers.0.mlp.experts.{expert}.{proj}.{part}")
}

/// The routed experts of a head that ships them quantized one expert at a time
/// (`mtp.layers.0.mlp.experts.{i}.{gate,up,down}_proj.{weight,scales,biases}`, affine; MTPLX's
/// Qwen3.6-35B-A3B head is 4-bit group 32), stacked into the layout the bf16 path quantizes to.
/// Bits and group size are read off the shapes, and every expert and projection must agree on
/// them: `gather_qmm` takes one of each for the whole stack.
fn stack_prequantized_experts(
    tensors: &mut std::collections::HashMap<String, Array>,
    experts: i32,
    inter: i32,
    hidden: i32,
) -> Result<RoutedExperts> {
    use crate::native_quant::MODE_AFFINE;
    let mut layout: Option<(i32, i32)> = None;
    let mut stack = |proj: &str, out: i32, inputs: i32| -> Result<QuantizedExperts> {
        let mut parts: [Vec<Array>; 3] = Default::default();
        for i in 0..experts {
            let [w, s, b] = ["weight", "scales", "biases"].map(|part| {
                let key = expert_key(i, proj, part);
                tensors
                    .remove(&key)
                    .ok_or_else(|| anyhow!("MoE MTP loader: missing key `{key}`"))
            });
            let (w, s, b) = (w?, s?, b?);
            let (packed, groups) = (w.shape().get(1).copied(), s.shape().get(1).copied());
            let (Some(packed), Some(groups)) = (packed, groups) else {
                return Err(anyhow!("{}: not a matrix", expert_key(i, proj, "weight")));
            };
            let found = (32 * packed / inputs.max(1), inputs / groups.max(1));
            let exact = w.dtype() == mlx_rs::Dtype::Uint32
                && w.shape() == [out, packed]
                && s.shape() == [out, groups]
                && b.shape() == s.shape()
                && found.0 * inputs == 32 * packed
                && found.1 * groups == inputs;
            if !exact {
                return Err(anyhow!(
                    "{}: weight {:?} {:?}, scales {:?}, biases {:?} do not quantize [{out}, {inputs}]",
                    expert_key(i, proj, "*"),
                    w.dtype(),
                    w.shape(),
                    s.shape(),
                    b.shape()
                ));
            }
            match layout {
                None => layout = Some(found),
                Some(l) if l != found => {
                    return Err(anyhow!(
                        "{}: {} bits, group {} where the others have {} bits, group {}",
                        expert_key(i, proj, "*"),
                        found.0,
                        found.1,
                        l.0,
                        l.1
                    ));
                }
                Some(_) => {}
            }
            for (stack, a) in parts.iter_mut().zip([w, s, b]) {
                stack.push(a);
            }
        }
        let [w, s, b] = parts.map(|p| mlx_rs::ops::stack(&p, 0));
        let (weight, scales, biases) = (w?, s?, b?);
        mlx_rs::transforms::eval([&weight, &scales, &biases])
            .with_context(|| format!("MoE MTP: stack experts.{proj}"))?;
        Ok(QuantizedExperts {
            weight,
            scales,
            biases: Some(biases),
        })
    };
    let gate = stack("gate_proj", inter, hidden)?;
    let up = stack("up_proj", inter, hidden)?;
    let down = stack("down_proj", hidden, inter)?;
    let (bits, group_size) = layout.ok_or_else(|| anyhow!("MoE MTP loader: no experts"))?;
    Ok(RoutedExperts {
        gate,
        up,
        down,
        group_size,
        bits,
        mode: MODE_AFFINE,
    })
}

/// Helper for `load_block_from_hf`: pull the MoE MTP tensors out of the
/// `mtp.*` bag, quantize the bf16 originals into trunk-matching layouts, and
/// produce a `Qwen35MtpMoeMlp` ready for `moe_block_forward`.
///
/// Conventions (matching the trunk's middle-layer MoE in `qwen3_5_moe.rs`):
///   * `mtp.layers.0.mlp.gate` + `shared_expert_gate` — AFFINE 8-bit, group 64,
///     biases generated by `mlx_quantize`.
///   * `mtp.layers.0.mlp.shared_expert.{gate,up,down}_proj` — MXFP4 group 32.
///   * `mtp.layers.0.mlp.experts.gate_up_proj` — bf16 fused
///     `[E, 2*I, H]`; split along axis 1 into 2x `[E, I, H]` then MXFP4 group 32.
///   * `mtp.layers.0.mlp.experts.down_proj` — bf16 `[E, H, I]`; MXFP4 group 32.
///   * or the experts quantized one at a time, kept as they ship
///     ([`stack_prequantized_experts`]).
fn load_moe_mlp_from_tensors(
    tensors: &mut std::collections::HashMap<String, Array>,
    hidden: i32,
    moe: MtpMoeConfig,
) -> Result<Qwen35MtpMoeMlp> {
    use crate::native_quant::{MODE_AFFINE, MODE_MXFP4, quantize_with_mode};

    let e = moe.num_experts;
    let i_per_expert = moe.moe_intermediate_size as i32;
    let i_shared = moe.shared_expert_intermediate_size as i32;

    // Helpers for fetching/validating named tensors out of the bag.
    let take = |tensors: &mut std::collections::HashMap<String, Array>,
                name: &str,
                expect: &[i32]|
     -> Result<Array> {
        let arr = tensors
            .remove(name)
            .ok_or_else(|| anyhow!("MoE MTP loader: missing key `{name}`"))?;
        let got: Vec<i32> = arr.shape().to_vec();
        if got != expect {
            return Err(anyhow!(
                "{name}: shape mismatch (got {got:?}, want {expect:?})"
            ));
        }
        Ok(arr)
    };

    // ── Router gate (AFFINE 8-bit, group 64) ──────────────────────────────
    let gate_w_bf16 = take(tensors, "mtp.layers.0.mlp.gate.weight", &[e, hidden])?;
    let (gate_w, gate_s, gate_b_opt) = quantize_with_mode(&gate_w_bf16, 64, 8, MODE_AFFINE)
        .context("MoE MTP: quantize gate.weight")?;
    let gate_b = gate_b_opt
        .ok_or_else(|| anyhow!("MoE MTP: gate quant must produce biases (AFFINE mode)"))?;

    // ── Shared-expert sigmoid gate (AFFINE 8-bit, group 64, output 1) ─────
    let sg_w_bf16 = take(
        tensors,
        "mtp.layers.0.mlp.shared_expert_gate.weight",
        &[1, hidden],
    )?;
    let (sg_w, sg_s, sg_b_opt) = quantize_with_mode(&sg_w_bf16, 64, 8, MODE_AFFINE)
        .context("MoE MTP: quantize shared_expert_gate.weight")?;
    let sg_b =
        sg_b_opt.ok_or_else(|| anyhow!("MoE MTP: shared_expert_gate quant must produce biases"))?;

    // ── Switch GLU experts ────────────────────────────────────────────────
    let experts = if tensors.contains_key(&expert_key(0, "gate_proj", "weight")) {
        stack_prequantized_experts(tensors, e, i_per_expert, hidden)?
    } else {
        // Fused `experts.gate_up_proj` ships as bf16 [E, 2*I, H]. We split along
        // axis 1 — first I rows are gate_proj, next I rows are up_proj — then
        // quantize each 3D tile independently (MXFP4 group 32). Matches what
        // mlx-lm's sanitize() + MXFP4 conversion script would have produced for
        // the trunk's middle layers.
        let gu_fused_bf16 = take(
            tensors,
            "mtp.layers.0.mlp.experts.gate_up_proj",
            &[e, 2 * i_per_expert, hidden],
        )?;
        let halves = mlx_rs::ops::split_equal(&gu_fused_bf16, 2, 1)
            .context("MoE MTP: split fused gate_up_proj")?;
        if halves.len() != 2 {
            return Err(anyhow!(
                "MoE MTP: split(gate_up_proj) returned {} parts (want 2)",
                halves.len()
            ));
        }
        let mut halves_iter = halves.into_iter();
        let gate_tile_bf16 = halves_iter.next().expect("gate half present");
        let up_tile_bf16 = halves_iter.next().expect("up half present");
        let mxfp4 = |w: &Array, what: &str| -> Result<QuantizedExperts> {
            let (weight, scales, _) = quantize_with_mode(w, 32, 4, MODE_MXFP4)
                .with_context(|| format!("MoE MTP: quantize experts.{what} (MXFP4)"))?;
            Ok(QuantizedExperts {
                weight,
                scales,
                biases: None,
            })
        };
        let down_3d_bf16 = take(
            tensors,
            "mtp.layers.0.mlp.experts.down_proj",
            &[e, hidden, i_per_expert],
        )?;
        RoutedExperts {
            gate: mxfp4(&gate_tile_bf16, "gate tile")?,
            up: mxfp4(&up_tile_bf16, "up tile")?,
            down: mxfp4(&down_3d_bf16, "down")?,
            group_size: 32,
            bits: 4,
            mode: MODE_MXFP4,
        }
    };

    // ── Shared dense expert (MXFP4 group 32) ──────────────────────────────
    let se_gate_w_bf16 = take(
        tensors,
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        &[i_shared, hidden],
    )?;
    let se_up_w_bf16 = take(
        tensors,
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        &[i_shared, hidden],
    )?;
    let se_down_w_bf16 = take(
        tensors,
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        &[hidden, i_shared],
    )?;
    let (se_gate_w, se_gate_s, _) = quantize_with_mode(&se_gate_w_bf16, 32, 4, MODE_MXFP4)
        .context("MoE MTP: quantize shared_expert.gate_proj")?;
    let (se_up_w, se_up_s, _) = quantize_with_mode(&se_up_w_bf16, 32, 4, MODE_MXFP4)
        .context("MoE MTP: quantize shared_expert.up_proj")?;
    let (se_down_w, se_down_s, _) = quantize_with_mode(&se_down_w_bf16, 32, 4, MODE_MXFP4)
        .context("MoE MTP: quantize shared_expert.down_proj")?;

    Ok(Qwen35MtpMoeMlp {
        gate_w,
        gate_s,
        gate_b,
        gate_gs: 64,
        gate_bits: 8,
        sg_w,
        sg_s,
        sg_b,
        sg_gs: 64,
        sg_bits: 8,
        sw_gate_w: experts.gate.weight,
        sw_gate_s: experts.gate.scales,
        sw_up_w: experts.up.weight,
        sw_up_s: experts.up.scales,
        sw_down_w: experts.down.weight,
        sw_down_s: experts.down.scales,
        sw_gate_b: experts.gate.biases,
        sw_up_b: experts.up.biases,
        sw_down_b: experts.down.biases,
        sw_gs: experts.group_size,
        sw_bits: experts.bits,
        sw_mode: experts.mode,
        se_gate_w,
        se_gate_s,
        se_up_w,
        se_up_s,
        se_down_w,
        se_down_s,
        se_gate_b: None,
        se_up_b: None,
        se_down_b: None,
        se_gs: 32,
        se_bits: 4,
        se_mode: MODE_MXFP4,
        top_k: moe.num_experts_per_tok,
        norm_topk_prob: moe.norm_topk_prob,
    })
}

/// Smoke-test the MTP block forward with synthetic trunk inputs.
///
/// Used by `examples/bench_qwen35_mtp_loader_smoke.rs` to validate that a
/// real-weight `Qwen35MtpBlock` (constructed via [`load_block_from_hf`])
/// dispatches end-to-end without a trunk hookup. The trunk's `lm_head` +
/// `final_norm` are synthesized at the loader's quant convention so the
/// dispatch graph is realistic but the argmax content is arbitrary.
///
/// Returns `(argmax_token_id, max_logit_value)` for the last row at T=1.
pub fn smoke_forward_with_synth_trunk(
    block: &Qwen35MtpBlock,
    vocab_size: usize,
) -> Result<(u32, f32)> {
    use crate::native_cache::NativeKvCache;
    use crate::native_quant::{MODE_AFFINE, quantize_with_mode};

    let hidden = block.dims.hidden_size as i32;

    // Synthetic trunk lm_head at the block's quant convention (AFFINE 4-bit,
    // group_size matching eh_proj). For mature wiring the real trunk lm_head
    // gets threaded in here.
    let group_size = block.eh_proj.group_size;
    let lm_head_w_f32 =
        mlx_rs::random::uniform::<_, f32>(-0.05f32, 0.05f32, &[vocab_size as i32, hidden], None)
            .context("smoke_forward: random lm_head failed")?;
    let lm_head_w_bf16 = lm_head_w_f32
        .as_dtype(mlx_rs::Dtype::Bfloat16)
        .context("smoke_forward: bf16 cast")?;
    let (lm_packed, lm_scales, lm_biases) =
        quantize_with_mode(&lm_head_w_bf16, group_size, 4, MODE_AFFINE)
            .context("smoke_forward: quantize lm_head")?;
    let trunk_lm_head = ResolvedLinear {
        weight: lm_packed,
        scales: lm_scales,
        biases: lm_biases,
        group_size,
        bits: 4,
        mode: MODE_AFFINE,
    };
    let trunk_final_norm_w = mlx_rs::ops::ones::<f32>(&[hidden])
        .context("smoke_forward: ones final_norm")?
        .as_dtype(mlx_rs::Dtype::Bfloat16)
        .context("smoke_forward: final_norm bf16 cast")?;

    // Synthetic inputs at [1, 1, hidden].
    let embeds = mlx_rs::random::uniform::<_, f32>(-0.05f32, 0.05f32, &[1, 1, hidden], None)
        .context("smoke_forward: random embeds")?;
    let h_pre = mlx_rs::random::uniform::<_, f32>(-0.05f32, 0.05f32, &[1, 1, hidden], None)
        .context("smoke_forward: random h_pre")?;
    let mut cache = NativeKvCache::new();

    let (logits, _new_h) = block
        .forward(
            &embeds,
            &h_pre,
            &mut cache,
            false,
            &trunk_final_norm_w,
            &trunk_lm_head,
        )
        .context("smoke_forward: block.forward")?;
    logits.eval().context("smoke_forward: eval logits")?;

    // Pull max logit + argmax from the single output row.
    let logits_flat = logits
        .reshape(&[vocab_size as i32])
        .context("smoke_forward: reshape logits")?;
    let argmax = mlx_rs::ops::indexing::argmax_axis(&logits_flat, 0, false)
        .context("smoke_forward: argmax")?;
    argmax.eval().context("smoke_forward: argmax eval")?;
    let argmax_val: u32 = argmax
        .try_item_cast::<i32>()
        .context("smoke_forward: argmax item")? as u32;
    let max_val_arr =
        mlx_rs::ops::max_axis(&logits_flat, 0, false).context("smoke_forward: max")?;
    max_val_arr.eval().context("smoke_forward: max eval")?;
    let max_val: f32 = max_val_arr
        .try_item_cast::<f32>()
        .context("smoke_forward: max item")?;

    Ok((argmax_val, max_val))
}

// ─────────────────────────────────────────────────────────────────────────────
// Step B synthetic-weight microbench
// ─────────────────────────────────────────────────────────────────────────────
//
// Phase 1 (94ff5c2) measured trunk S-scaling at 1.12x and estimated Step B
// (MTP block forward) cost at ~10 ms. Step B is the swing factor for the K=2
// vs K=3 cycle decision:
//
//   K=2 cycle = trunk_decode(14.4) + mtp_draft(2 * step_B) + trunk_verify(19.2)
//             + ~3 (snap/restore/accept)
//             = ~47 ms + 2 * step_B_marginal
//   K=3 cycle = trunk_decode(14.4) + mtp_draft(3 * step_B) + trunk_verify(22.6)
//             + ~3
//             = ~50 ms + 3 * step_B_marginal
//
// where step_B_marginal is the AR-step cost (T=1 forward, post-warmup).
//
// This synth bench measures step_B at the real Qwen3.6-35B-A3B-mxfp4 shapes
// before we invest in the HF-native loader. Weights are random + MXFP4
// quantized via `mlx_rs::ops::quantize` (mode=MXFP4) — the dispatch graph
// matches the production block exactly; only the values differ.

/// Per-T benchmark result. `t` is the row count fed to `forward`; `median_ms`
/// is the post-warmup-drop median over `runs - 1` measurements.
#[derive(Debug, Clone)]
pub struct StepBBenchPoint {
    pub t: i32,
    pub min_ms: f64,
    pub median_ms: f64,
    pub max_ms: f64,
}

/// Run a synthetic-weight Step B latency probe at Qwen3.6-35B-A3B-mxfp4
/// shapes. Returns one [`StepBBenchPoint`] per requested `T` row count.
///
/// `t_values`: input row counts to probe. AR draft: T=1; verify-with-K=1: T=2.
/// `runs`: number of forward calls per T. First is dropped as warmup.
pub fn run_step_b_synthetic_bench(t_values: &[i32], runs: usize) -> Result<Vec<StepBBenchPoint>> {
    use crate::native_cache::NativeKvCache;
    use crate::native_quant::{MODE_AFFINE, quantize_with_mode};

    // Qwen3.6-35B-A3B-mxfp4 production dims (sourced from the HF config.json
    // text_config block at the snapshot we ship).
    let dims = Qwen35MtpDims {
        hidden_size: 2048,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        rope_theta: 10_000_000.0,
        rope_dim: 64, // partial_rotary_factor 0.25 * head_dim 256
        rms_norm_eps: 1e-6,
        attn_output_gate: true,
    };
    // intermediate_size from config.json is 4304 which isn't divisible by 64
    // (the AFFINE group_size). Pad up to 4352 (= 64*68 = 32*136) for the
    // synth bench -- adds <1.2% to MLP matmul cost vs. real 4304.
    let intermediate_size: usize = 4352;
    let vocab_size: usize = 248320;

    // NOTE: synthetic bench uses AFFINE 4-bit instead of the production MXFP4
    // because `mlx_quantize` with MXFP4 returns only 2 arrays (no biases),
    // which our `quantize_with_mode` wrapper currently asserts == 3. The
    // dispatch graph (one `quantized_matmul_with_mode` per linear) is the
    // same shape; only the mode bytes differ. Real-weight bench in Phase 2
    // S2+ will hit the production MXFP4 path.
    let group_size: i32 = 64;
    let bits: i32 = 4;
    let mode = MODE_AFFINE;

    let hidden = dims.hidden_size as i32;
    let num_heads = dims.num_attention_heads as i32;
    let num_kv = dims.num_key_value_heads as i32;
    let head_dim = dims.head_dim as i32;
    let q_out = num_heads * head_dim * if dims.attn_output_gate { 2 } else { 1 };
    let kv_out = num_kv * head_dim;
    let value_dim = num_heads * head_dim;
    let inter = intermediate_size as i32;

    // Helper: random f32 array of given shape -> quantized Linear at mode.
    let make_linear = |out: i32, in_: i32, label: &str| -> Result<ResolvedLinear> {
        // mlx_rs `random::uniform` returns a small-range array suitable as
        // a synthetic weight payload. The exact distribution doesn't affect
        // latency (FFI graph is shape-only) — but matching real-weight
        // magnitudes (small) avoids overflow paths in MXFP4 dequant.
        let w_f32 = mlx_rs::random::uniform::<_, f32>(-0.05f32, 0.05f32, &[out, in_], None)
            .with_context(|| format!("{label}: random.uniform failed"))?;
        let w_bf16 = w_f32
            .as_dtype(mlx_rs::Dtype::Bfloat16)
            .with_context(|| format!("{label}: cast bf16 failed"))?;
        let (packed, scales, biases) = quantize_with_mode(&w_bf16, group_size, bits, mode)
            .with_context(|| format!("{label}: quantize_with_mode failed"))?;
        Ok(ResolvedLinear {
            weight: packed,
            scales,
            biases,
            group_size,
            bits,
            mode,
        })
    };

    // Helper: bf16 ones vector for RMSNorm weights.
    let ones_bf16 = |dim: i32, label: &str| -> Result<Array> {
        let v =
            mlx_rs::ops::ones::<f32>(&[dim]).with_context(|| format!("{label}: ones failed"))?;
        v.as_dtype(mlx_rs::Dtype::Bfloat16)
            .with_context(|| format!("{label}: bf16 cast failed"))
    };

    // ── Build synthetic MTP block ─────────────────────────────────────────
    let eh_proj = make_linear(hidden, 2 * hidden, "eh_proj")?;
    let enorm = ones_bf16(hidden, "enorm")?;
    let hnorm = ones_bf16(hidden, "hnorm")?;
    let input_layernorm = ones_bf16(hidden, "input_layernorm")?;
    let post_attention_layernorm = ones_bf16(hidden, "post_attn_layernorm")?;
    let shared_head_norm = Some(ones_bf16(hidden, "shared_head_norm")?);

    let attention = Qwen35MtpAttnWeights {
        q_proj: make_linear(q_out, hidden, "q_proj")?,
        k_proj: make_linear(kv_out, hidden, "k_proj")?,
        v_proj: make_linear(kv_out, hidden, "v_proj")?,
        o_proj: make_linear(hidden, value_dim, "o_proj")?,
        q_norm_weight: ones_bf16(head_dim, "q_norm")?,
        k_norm_weight: ones_bf16(head_dim, "k_norm")?,
    };
    let mlp = Qwen35MtpMlp::Dense(Qwen35MtpDenseMlp {
        gate_proj: make_linear(inter, hidden, "gate_proj")?,
        up_proj: make_linear(inter, hidden, "up_proj")?,
        down_proj: make_linear(hidden, inter, "down_proj")?,
    });
    let block = Qwen35MtpBlock {
        dims,
        eh_proj,
        enorm,
        hnorm,
        input_layernorm,
        attention,
        post_attention_layernorm,
        mlp,
        shared_head_norm,
        trunk_hidden: TrunkHidden::AfterFinalNorm,
    };

    // trunk_lm_head is the largest matmul in Step B's output stage; synth at
    // real vocab size so cost matches production.
    let trunk_lm_head = make_linear(vocab_size as i32, hidden, "trunk_lm_head")?;
    let trunk_final_norm_w = ones_bf16(hidden, "trunk_final_norm")?;

    // ── Run probes ────────────────────────────────────────────────────────
    let mut report = Vec::with_capacity(t_values.len());
    for &t in t_values {
        // Fresh cache per T so the offset starts at 0 (deterministic input
        // shape). Cache lifetime is per-T inside this loop.
        let mut cache = NativeKvCache::new();

        // Random embeds + h_pre at [1, T, hidden]. f32 to match the trunk
        // hidden's working dtype (post mlx-fast.rms_norm).
        let embeds = mlx_rs::random::uniform::<_, f32>(-0.05f32, 0.05f32, &[1, t, hidden], None)
            .context("random embeds")?;
        let h_pre = mlx_rs::random::uniform::<_, f32>(-0.05f32, 0.05f32, &[1, t, hidden], None)
            .context("random h_pre")?;

        // causal=true when T>1 (matches the verify-batch path).
        let causal = t > 1;

        let mut times_ms = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = std::time::Instant::now();
            let (logits, _new_h) = block
                .forward(
                    &embeds,
                    &h_pre,
                    &mut cache,
                    causal,
                    &trunk_final_norm_w,
                    &trunk_lm_head,
                )
                .context("block.forward in bench")?;
            // Force eval — mlx is lazy; without this the timer measures
            // only graph construction, not execution.
            logits.eval().context("eval(logits)")?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            // Reset cache between iters so each call starts from offset=0
            // (otherwise position grows, KV length grows, latency drifts).
            cache = NativeKvCache::new();
        }
        // Drop first run as warmup; sort remaining and pick min/median/max.
        let warm = &times_ms[1..];
        let mut sorted: Vec<f64> = warm.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = sorted.len();
        report.push(StepBBenchPoint {
            t,
            min_ms: sorted[0],
            median_ms: sorted[n / 2],
            max_ms: sorted[n - 1],
        });
    }

    Ok(report)
}

// ─────────────────────────────────────────────────────────────────────────────
// Shape derivation regressions
// ─────────────────────────────────────────────────────────────────────────────

/// Guards for [`mtp_shape_from_text_config`].
///
/// The derivation replaced two hardcoded `Qwen35MtpDims` structs that were
/// selected by testing the model id for `"qwen3.6" | "qwen3_5"`. These tests pin
/// the derived values to exactly what those branches produced, so the refactor
/// is provably inert for the two shipped checkpoints before a third depends on
/// it — and then show the case the substring rule got wrong.
#[cfg(test)]
mod norm_convention_tests {
    use super::{MTP_NORM_RUNG_THRESHOLD, mtp_norms_need_plus_one};

    /// The two rungs, as measured — not as assumed.
    ///
    /// Read straight out of the safetensors of four checkpoints (and
    /// cross-checked against an independent Python read of the same bytes):
    /// raw HF `Qwen3.6-35B-A3B` mtp.* averages **0.351**, while every MTPLX
    /// Speed bundle averages **~1.37** (3.8-27B 1.373, 3.6-27B 1.367,
    /// 3.5-9B 1.387). They are ~1.0 apart because the gap IS the fold.
    #[test]
    fn the_two_rungs_are_classified_and_are_far_from_the_threshold() {
        assert!(
            mtp_norms_need_plus_one(0.351),
            "raw HF Qwen3.6-35B-A3B must still be folded"
        );
        for (label, m) in [("3.8-27B", 1.373), ("3.6-27B", 1.367), ("3.5-9B", 1.387)] {
            assert!(
                !mtp_norms_need_plus_one(m),
                "{label} ships pre-folded; folding again costs accept rate"
            );
        }
        // Margin, not a tuned constant: nothing observed sits near the line.
        for m in [0.351, 1.367, 1.373, 1.387] {
            assert!(
                (m - MTP_NORM_RUNG_THRESHOLD).abs() > 0.35,
                "{m} is within 0.35 of the threshold — the rungs are no longer separated"
            );
        }
    }

    /// Exactly at the threshold counts as already-folded. Stated so the
    /// boundary is a decision rather than an accident of `<` vs `<=`.
    #[test]
    fn the_boundary_is_pinned() {
        assert!(mtp_norms_need_plus_one(MTP_NORM_RUNG_THRESHOLD - 0.001));
        assert!(!mtp_norms_need_plus_one(MTP_NORM_RUNG_THRESHOLD));
        assert!(!mtp_norms_need_plus_one(MTP_NORM_RUNG_THRESHOLD + 0.001));
    }

    /// A raw checkpoint whose norms average NEGATIVE is the failure the fold
    /// exists for: `pre_fc_norm_embedding` at mean -0.73 multiplies by a
    /// negative scale, which inverts signs and gives 0% accept. Unlike the
    /// double-fold this one is loud, and it must stay on the fold side.
    /// Three states means the override cannot be parsed as "anything but 0".
    ///
    /// `=false` and `=off` must mean OFF, not "not the string 0, therefore
    /// detect" — the `=0`-turned-it-on class of bug this repo already has a
    /// red-green entry for. Unrecognised values fall back to detection, which
    /// is the safe reading, and say so rather than deciding silently.
    #[test]
    fn the_override_speaks_the_repos_on_off_vocabulary() {
        for v in ["0", "false", "FALSE", "Off", "no", " 0 "] {
            assert!(super::is_falsy(v.trim()), "{v:?} must read as off");
            assert!(!super::is_truthy(v.trim()), "{v:?} must not read as on");
        }
        for v in ["1", "true", "TRUE", "On", "yes", " 1 "] {
            assert!(super::is_truthy(v.trim()), "{v:?} must read as on");
            assert!(!super::is_falsy(v.trim()), "{v:?} must not read as off");
        }
        // Neither — these fall through to detection.
        for v in ["auto", "detect", "2", ""] {
            assert!(!super::is_falsy(v));
            assert!(!super::is_truthy(v));
        }
    }

    #[test]
    fn negative_means_are_raw() {
        for m in [-0.73, -0.1, 0.0] {
            assert!(mtp_norms_need_plus_one(m), "{m} must be treated as raw");
        }
    }
}

#[cfg(test)]
mod shape_derivation_tests {
    use super::{MtpMlpConfig, mtp_shape_from_text_config};
    use crate::qwen35_config::NativeModelConfig;

    /// Mirrors `Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed/config.json`
    /// (and `mlx-community/Qwen3.6-27B-4bit`) — the dense 27B trunk. Layer
    /// count trimmed to 4; nothing in the MTP shape reads it.
    const DENSE_27B: &str = r#"{
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120, "head_dim": 256,
            "num_attention_heads": 24, "num_key_value_heads": 4,
            "num_hidden_layers": 4, "vocab_size": 248320,
            "rms_norm_eps": 1e-6, "full_attention_interval": 4,
            "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
            "partial_rotary_factor": 0.25,
            "intermediate_size": 17408
        },
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
    }"#;

    /// Mirrors `mlx-community/Qwen3.6-35B-A3B-mxfp4/config.json` — the MoE trunk.
    const MOE_35B: &str = r#"{
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048, "head_dim": 256,
            "num_attention_heads": 16, "num_key_value_heads": 2,
            "num_hidden_layers": 4, "vocab_size": 248320,
            "rms_norm_eps": 1e-6, "full_attention_interval": 4,
            "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
            "partial_rotary_factor": 0.25,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512
        },
        "quantization_config": {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    }"#;

    /// Copied from the shipped `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed/
    /// config.json` (layer list trimmed to 4). Kept as its own fixture rather
    /// than aliased to `DENSE_27B` so it keeps testing the real file's shape if
    /// a future 3.8 respin drifts.
    ///
    /// Two things about it are deliberate. It carries rope inside
    /// `rope_parameters` with the key spelled `"type"` — the MTPLX builds write
    /// that where the official repo writes `"rope_type"` — and it carries no
    /// flat `rope_theta`. Both are inert: `NativeRopeParameters` reads only the
    /// mrope fields, and `rope_theta` falls back to the 10e6 default that the
    /// nested block also specifies. The assertion below pins that they stay
    /// inert.
    const DENSE_27B_V38: &str = r#"{
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120, "head_dim": 256,
            "num_attention_heads": 24, "num_key_value_heads": 4,
            "num_hidden_layers": 4, "vocab_size": 248320,
            "rms_norm_eps": 1e-6, "full_attention_interval": 4,
            "layer_types": ["linear_attention","linear_attention","linear_attention","full_attention"],
            "partial_rotary_factor": 0.25,
            "intermediate_size": 17408,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "type": "default"
            }
        },
        "quantization_config": {"group_size": 32, "bits": 4, "mode": "affine"}
    }"#;

    fn shape(raw: &str) -> (super::Qwen35MtpDims, MtpMlpConfig) {
        let cfg: NativeModelConfig = serde_json::from_str(raw).expect("fixture parses");
        mtp_shape_from_text_config(&cfg.text_config).expect("shape derives")
    }

    #[test]
    fn dense_27b_derives_the_previously_hardcoded_shape() {
        let (d, mlp) = shape(DENSE_27B);
        // Exactly the struct the `is_27b_dense` branch built.
        assert_eq!(d.hidden_size, 5120);
        assert_eq!(d.num_attention_heads, 24);
        assert_eq!(d.num_key_value_heads, 4);
        assert_eq!(d.head_dim, 256);
        assert_eq!(d.rope_theta, 10_000_000.0);
        assert_eq!(d.rope_dim, 64);
        assert_eq!(d.rms_norm_eps, 1e-6);
        assert!(d.attn_output_gate);
        match mlp {
            MtpMlpConfig::Dense { intermediate_size } => assert_eq!(intermediate_size, 17_408),
            MtpMlpConfig::Moe(_) => panic!("dense trunk must not derive a MoE head"),
        }
    }

    #[test]
    fn moe_35b_derives_the_previously_hardcoded_shape() {
        let (d, mlp) = shape(MOE_35B);
        // Exactly the struct the `else` (35B-A3B) branch built.
        assert_eq!(d.hidden_size, 2048);
        assert_eq!(d.num_attention_heads, 16);
        assert_eq!(d.num_key_value_heads, 2);
        assert_eq!(d.head_dim, 256);
        assert_eq!(d.rope_theta, 10_000_000.0);
        assert_eq!(d.rope_dim, 64);
        assert_eq!(d.rms_norm_eps, 1e-6);
        assert!(d.attn_output_gate);
        match mlp {
            MtpMlpConfig::Moe(m) => {
                assert_eq!(m.num_experts, 256);
                assert_eq!(m.num_experts_per_tok, 8);
                assert_eq!(m.moe_intermediate_size, 512);
                assert_eq!(m.shared_expert_intermediate_size, 512);
                assert!(m.norm_topk_prob);
            }
            MtpMlpConfig::Dense { .. } => panic!("MoE trunk must not derive a dense head"),
        }
    }

    // ── The defect the derivation fixes ──────────────────────────────────
    // RED: `try_enable_qwen35_mtp_from_env` picked the head shape by testing
    // the model id for `"qwen3.6" | "qwen3_5"`. `Qwen3.8-27B-MTPLX-…` matches
    // neither, so it fell through to the 35B-A3B branch and asked for
    // hidden=2048 + a 256-expert MoE MLP against a 5120-wide dense head.
    #[test]
    fn a_trunk_whose_id_carries_no_known_version_string_still_derives_its_own_shape() {
        let (v38, mlp) = shape(DENSE_27B_V38);
        assert_eq!(
            v38.hidden_size, 5120,
            "shape must follow the config, not the model id"
        );
        assert!(
            matches!(mlp, MtpMlpConfig::Dense { .. }),
            "a dense trunk must not fall through to the MoE default"
        );

        // The claim this port rests on: 3.8's trunk is the same architecture as
        // 3.6's, so the derived head shape is identical field for field. If a
        // respin ever changes that, this fails here rather than as a shape
        // mismatch deep inside `load_block_from_hf`.
        let (v36, _) = shape(DENSE_27B);
        assert_eq!(v38.hidden_size, v36.hidden_size);
        assert_eq!(v38.num_attention_heads, v36.num_attention_heads);
        assert_eq!(v38.num_key_value_heads, v36.num_key_value_heads);
        assert_eq!(v38.head_dim, v36.head_dim);
        assert_eq!(v38.rms_norm_eps, v36.rms_norm_eps);
        assert_eq!(v38.attn_output_gate, v36.attn_output_gate);
        // Pins that MTPLX's `"type"`-spelled rope block and its missing flat
        // `rope_theta` stay inert — both resolve to the same rope as 3.6's.
        assert_eq!(
            v38.rope_theta, v36.rope_theta,
            "rope_theta must still be 10e6"
        );
        assert_eq!(v38.rope_dim, v36.rope_dim, "rope_dim must still be 64");
    }

    #[test]
    fn a_dense_trunk_missing_intermediate_size_is_an_error_not_a_zero_wide_mlp() {
        let raw = DENSE_27B.replace(r#""intermediate_size": 17408"#, r#""intermediate_size": 0"#);
        let cfg: NativeModelConfig = serde_json::from_str(&raw).expect("fixture parses");
        let err = mtp_shape_from_text_config(&cfg.text_config)
            .expect_err("a zero-wide dense MLP must not be silently accepted");
        assert!(
            err.to_string().contains("intermediate_size"),
            "error should name the missing field, got: {err}"
        );
    }
}

#[cfg(test)]
mod prequantized_expert_tests {
    use super::{expert_key, stack_prequantized_experts};
    use crate::native_quant::{MODE_AFFINE, quantize_with_mode};
    use mlx_rs::{Array, Dtype, random};
    use std::collections::HashMap;

    const EXPERTS: i32 = 3;
    const INTER: i32 = 64;
    const HIDDEN: i32 = 128;

    /// Evaluated here: MLX's global random key is left as a lazy split of this thread's stream
    /// until a draw is evaluated, and the next test, on another thread, would inherit it.
    fn bf16_experts(out: i32, inputs: i32, seed: u64) -> Array {
        crate::test_support::seed(seed);
        let w = random::normal::<f32>(
            &[EXPERTS, out, inputs],
            None,
            None,
            &crate::test_support::key(),
        )
        .expect("w");
        let w = w.as_dtype(Dtype::Bfloat16).expect("bf16");
        w.eval().expect("eval");
        w
    }

    /// Each expert of `stack` quantized alone at `group` under the checkpoint's per-expert keys.
    fn ship(tensors: &mut HashMap<String, Array>, proj: &str, stack: &Array, group: i32) {
        for i in 0..EXPERTS {
            let one = stack.take_axis(Array::from_int(i), 0).expect("expert");
            let (w, s, b) = quantize_with_mode(&one, group, 4, MODE_AFFINE).expect("quantize");
            tensors.insert(expert_key(i, proj, "weight"), w);
            tensors.insert(expert_key(i, proj, "scales"), s);
            tensors.insert(expert_key(i, proj, "biases"), b.expect("affine biases"));
        }
    }

    fn same(a: &Array, b: &Array) -> bool {
        a.shape() == b.shape() && a.eq_values(b).expect("eq")
    }

    /// Experts shipped quantized one at a time stack into exactly what quantizing the stacked
    /// experts gives: affine groups run along the input axis, so the expert axis cannot move a
    /// bit. Bits and group size come off the shapes, and the experts' keys are consumed.
    #[test]
    fn experts_quantized_one_at_a_time_stack_as_the_stack_quantizes() {
        let projections = [
            ("gate_proj", bf16_experts(INTER, HIDDEN, 1)),
            ("up_proj", bf16_experts(INTER, HIDDEN, 2)),
            ("down_proj", bf16_experts(HIDDEN, INTER, 3)),
        ];
        let mut tensors = HashMap::new();
        for (proj, stack) in &projections {
            ship(&mut tensors, proj, stack, 32);
        }
        let got = stack_prequantized_experts(&mut tensors, EXPERTS, INTER, HIDDEN).expect("stack");
        assert!(tensors.is_empty(), "left over: {:?}", tensors.keys());
        assert_eq!((got.bits, got.group_size), (4, 32));
        for ((proj, stack), q) in projections.iter().zip([&got.gate, &got.up, &got.down]) {
            let (w, s, b) = quantize_with_mode(stack, 32, 4, MODE_AFFINE).expect("quantize");
            let b = b.expect("affine biases");
            let qb = q.biases.as_ref().expect("stacked biases");
            assert!(
                same(&q.weight, &w) && same(&q.scales, &s) && same(qb, &b),
                "{proj}: the stacked experts differ from the quantized stack"
            );
        }
    }

    /// One `gather_qmm` call takes one group size for the whole stack: an expert shipped at
    /// another is an error naming it, not a stack read at the wrong group.
    #[test]
    fn an_expert_at_another_group_size_is_an_error() {
        let mut tensors = HashMap::new();
        ship(
            &mut tensors,
            "gate_proj",
            &bf16_experts(INTER, HIDDEN, 4),
            32,
        );
        ship(&mut tensors, "up_proj", &bf16_experts(INTER, HIDDEN, 5), 32);
        let down = bf16_experts(HIDDEN, INTER, 6);
        ship(&mut tensors, "down_proj", &down, 32);
        let last = down
            .take_axis(Array::from_int(EXPERTS - 1), 0)
            .expect("expert");
        let (w, s, b) = quantize_with_mode(&last, 64, 4, MODE_AFFINE).expect("quantize");
        tensors.insert(expert_key(EXPERTS - 1, "down_proj", "weight"), w);
        tensors.insert(expert_key(EXPERTS - 1, "down_proj", "scales"), s);
        tensors.insert(
            expert_key(EXPERTS - 1, "down_proj", "biases"),
            b.expect("biases"),
        );
        let err = stack_prequantized_experts(&mut tensors, EXPERTS, INTER, HIDDEN)
            .err()
            .expect("a mixed group size must not stack");
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("experts.{}.down_proj", EXPERTS - 1)) && msg.contains("group 64"),
            "the error should name the expert and its group: {msg}"
        );
    }
}

#[cfg(test)]
mod trunk_hidden_tests {
    use super::TrunkHidden;

    fn read(json: &str) -> anyhow::Result<TrunkHidden> {
        TrunkHidden::from_runtime(Some(&serde_json::from_str(json).expect("json")))
    }

    /// The contract is read wherever MTPLX puts it, and a head without one reads the hidden after
    /// the final norm, as vLLM feeds Qwen3-Next-style heads.
    #[test]
    fn the_contract_decides_and_its_absence_means_after_the_norm() {
        let top = r#"{"mtp_contract": {"base_hidden_variant": "pre_norm"}}"#;
        let nested =
            r#"{"forge_provenance": {"mtp_contract": {"base_hidden_variant": "pre_norm"}}}"#;
        let post = r#"{"mtp_contract": {"base_hidden_variant": "post_norm"}}"#;
        assert_eq!(read(top).expect("top"), TrunkHidden::BeforeFinalNorm);
        assert_eq!(read(nested).expect("nested"), TrunkHidden::BeforeFinalNorm);
        assert_eq!(read(post).expect("post"), TrunkHidden::AfterFinalNorm);
        assert_eq!(
            read(r#"{"mtp_file": "mtp.safetensors"}"#).expect("none"),
            TrunkHidden::AfterFinalNorm
        );
        assert_eq!(
            TrunkHidden::from_runtime(None).expect("no file"),
            TrunkHidden::AfterFinalNorm
        );
    }

    /// A value it does not know is an error, not a silent default: the wrong hidden costs only
    /// acceptance, which no output check would catch.
    #[test]
    fn an_unknown_variant_is_an_error() {
        let err = read(r#"{"mtp_contract": {"base_hidden_variant": "mid_norm"}}"#)
            .expect_err("unknown variant");
        assert!(err.to_string().contains("mid_norm"), "{err}");
    }
}

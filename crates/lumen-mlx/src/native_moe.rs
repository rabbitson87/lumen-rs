//! Native MLX Qwen3.5-MoE sparse MoE block.
//!
//! Mirrors `qwen3_next.Qwen3NextSparseMoeBlock.__call__` 1-for-1 against the
//! production MXFP4 checkpoint:
//!
//! ```text
//! gates  = softmax(gate(x), axis=-1, precise=true)        # 8-bit affine gate
//! inds   = argpartition(gates, kth=-K, axis=-1)[..., -K:] # [B, S, K]
//! scores = take_along_axis(gates, inds, axis=-1)
//! scores = scores / scores.sum(axis=-1, keepdims=true)
//! y      = switch_glu(x, inds)                            # [B, S, K, hidden]
//! y      = (y * scores[..., None]).sum(axis=-2)           # [B, S, hidden]
//! shared = sigmoid(shared_expert_gate(x)) * shared_expert(x)
//! y      = y + shared                                     # [B, S, hidden]
//! ```
//!
//! Per-tensor MXFP4 overrides:
//!   * `mlp.gate`              — 8-bit affine, group_size=64, **with biases**.
//!   * `mlp.shared_expert_gate` — 8-bit affine, group_size=64, **with biases**.
//!
//! Everything else (`switch_mlp.{gate_proj,up_proj,down_proj}` and
//! `shared_expert.{gate_proj,up_proj,down_proj}`) defaults to the top-level
//! mxfp4 4-bit / 32-group quantization (no biases).
//!
//! `switch_glu` mirrors `switch_layers.SwitchGLU.__call__`, including the
//! `do_sort = indices.size >= 64` branch: when there are enough tokens, the
//! routing indices are sorted before the gather_qmm so that consecutive
//! tokens land on consecutive expert weights (lifts arithmetic intensity);
//! the result is unsorted with the inverse permutation. We mirror this
//! exactly so a future Phase 3d.5 PyO3 parity gate sees bit-identical
//! `gather_qmm` dispatches.
//!
//! See `.ai/memory/active/mlx-rs-native-port/CONTEXT.md` Session 28.

#[cfg(feature = "mlx-native")]
#[allow(dead_code)] // `dense_mlp_forward` is a re-exported helper reserved for future shared-MLP-only callsites
mod imp {
    use anyhow::{Context, Result, anyhow};
    use mlx_rs::Array;
    use mlx_rs::error::Exception;
    use mlx_rs::ops::indexing::{Ellipsis, IndexOp};
    use std::ffi::CStr;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    use crate::native_compile_cache::{
        CompiledMulti, CompiledMultiRefs, invoke_compiled_multi, invoke_compiled_multi_refs,
    };
    use crate::native_quant::{MODE_AFFINE, gather_qmm_with_mode, quantized_matmul_with_mode};
    use crate::native_runtime::{
        bump_moe_routing_ms, bump_moe_shared_expert_ms, bump_moe_switch_glu_ms, fine_timing_active,
    };

    // pipeline persistent compile cache.
    //
    // The routing chain `softmax → argpartition → take_along → renorm` is
    // dispatched 30+ times per decode step (one per MoE layer). With
    // `LUMEN_NATIVE_COMPILE_ROUTING=1`, fold the chain into a single
    // compiled graph cached for process lifetime via `compile_boxed_slice`.
    //
    // Hardcoded constants — Qwen3.5-MoE checkpoint family:
    //   * top_k = 8
    //   * norm_topk_prob = true
    //   * num_experts read from gate_logits shape at trace time (constant per
    //     loaded model; cache hits as long as num_experts stays fixed)
    //
    // The matmul (`gate(x)` quantized linear) stays outside the closure —
    // quantized op compile compatibility is a separate question.
    fn routing_compiled_inner(args: &[Array]) -> std::result::Result<Vec<Array>, Exception> {
        let gate_logits = &args[0];
        let last_axis_idx = gate_logits.ndim() - 1;
        let last_axis = last_axis_idx as i32;
        let num_experts = gate_logits.shape()[last_axis_idx];
        let top_k: i32 = 8;
        let start = num_experts - top_k;

        let gates = mlx_rs::ops::softmax_axis(gate_logits, last_axis, Some(true))?;
        let part = mlx_rs::ops::argpartition_axis(&gates, -top_k, last_axis)?;
        let inds = part.index((Ellipsis, start..));
        let scores = gates.take_along_axis(&inds, last_axis)?;
        let denom = scores.sum_axis(last_axis, /* keep_dims */ true)?;
        let scores = scores.divide(&denom)?;
        Ok(vec![inds, scores])
    }

    static ROUTING_SLOT: OnceLock<Mutex<CompiledMulti>> = OnceLock::new();

    lumen_flags::flag! {
        /// Compile-wrap the MoE routing graph. Default OFF (A/B WASH). (Parse
        /// note: previously only `=1` enabled this; the uniform rule now
        /// accepts any non-`"0"`.)
        pub(crate) routing_compile {
            env: "LUMEN_NATIVE_COMPILE_ROUTING",
            default: false,
            kind: Optimization,
        }
    }

    fn routing_compile_enabled() -> bool {
        routing_compile::get()
    }

    // SwiGLU fusion compile cache. Replaces the explicit
    //   silu_gate = silu(gate)        // 1 compile dispatch (compiled_silu)
    //   activated = silu_gate * up    // 1 explicit multiply (separate kernel)
    // pattern with a single compile-wrapped graph:
    //   silu(gate) * up               // 1 compile dispatch, sigmoid+multiply+multiply fused
    // Saves 1 try_from_op + 1 Metal kernel launch per MoE switch_glu / shared_mlp
    // invocation (~32-64 per step depending on layer count and expert routing).
    //
    // Gated by LUMEN_NATIVE_FUSE_SWIGLU=1 (default OFF for A/B).
    // Mirrors Python's `_precise_swiglu` pattern from mlx_lm.
    fn swiglu_compiled_inner(args: &[Array]) -> std::result::Result<Vec<Array>, Exception> {
        let gate = &args[0];
        let up = &args[1];
        let sig = mlx_rs::ops::sigmoid(gate)?;
        let silu_gate = gate.multiply(&sig)?;
        let out = silu_gate.multiply(up)?;
        Ok(vec![out])
    }

    static SWIGLU_SLOT: OnceLock<Mutex<CompiledMultiRefs>> = OnceLock::new();

    lumen_flags::flag! {
        /// Fuse `silu(gate) * up` into one compile dispatch. Default ON
        /// 2026-05-11 — net WIN −0.671 ms (Welch t=−29σ) at n=10 STEPS=300 on
        /// Qwen3.6-35B-A3B-mxfp4; closes ~62% of the Native-vs-PyO3 decode gap.
        pub(crate) swiglu_fuse {
            env: "LUMEN_NATIVE_FUSE_SWIGLU",
            default: true,
            kind: Optimization,
        }
    }

    lumen_flags::flag! {
        /// Task 023 Phase 0 probe: read the routed expert ids back to the CPU at
        /// every MoE layer while every expert stays resident. An exact SSD
        /// expert cache needs exactly this readback, so the decode-time delta
        /// against the default is the sync tax on its own. Output unchanged.
        pub(crate) moe_layer_sync_probe {
            env: "LUMEN_MOE_PROBE_LAYER_SYNC",
            default: false,
            kind: Diagnostic,
        }
    }

    pub fn swiglu_fuse_enabled() -> bool {
        swiglu_fuse::get()
    }

    /// Fused `silu(gate) * up` (SwiGLU). Public so the Qwen3.5/3.6 DENSE MLP
    /// path (`qwen3_5_moe::layer_dense_mlp_forward`) can reuse the same compiled
    /// slot the mxfp4 `shared_mlp` already uses — the dense 9B/27B MLP is 44% of
    /// forward and was running raw `silu`+`multiply` (2 dispatches) before.
    pub fn swiglu_fused(gate: &Array, up: &Array) -> Result<Array> {
        let args = [gate, up];
        let mut out = invoke_compiled_multi_refs(
            &SWIGLU_SLOT,
            swiglu_compiled_inner,
            /* shapeless */ true,
            &args,
        )
        .context("swiglu_fused: mlx compile dispatch failed")?;
        out.pop().context("swiglu_fused: empty output vec")
    }

    // ──────────── GeGLU fusion (Gemma 4) ────────────────────────────
    //
    // Gemma 4 26B-A4B uses `hidden_activation = "gelu_pytorch_tanh"`, which is
    // mathematically `gelu_approximate`:
    //
    //   gelu_approx(x) = 0.5 · x · (1 + tanh(sqrt(2/π) · (x + 0.044715 · x³)))
    //
    // The unfused Gemma 4 hot path is:
    //   gate_act = mlx_rs::nn::gelu_approximate(gate)?     // compile dispatch #1
    //   out      = gate_act.multiply(up)?                  // separate kernel #2
    //
    // → 2 compile dispatches + 2 Metal kernel launches per dense-MLP or per
    // expert tile call. With 30 layers × (1 dense MLP call + N gather_qmm
    // expert tiles) per decode step, the per-step overhead is significant.
    //
    // This fused variant traces the full `gelu_approx(gate) * up` graph into a
    // single compile slot, mirroring the Qwen 3.5/3.6 SwiGLU landing pattern
    // (`swiglu_fused` above). Constants (0.5, 1.0, 0.044715, sqrt(2/π)) are
    // baked into the traced graph on first call and shared for the process
    // lifetime via the `GELU_MUL_SLOT` OnceLock.
    //
    // Empirical expectation from Qwen 3.6 35B-A3B SwiGLU lever (mxfp4 path):
    //   -0.671 ms/step (Welch t=-29σ at n=10 STEPS=300). Closes ~62% of the
    //   1.07 ms Native vs PyO3 decode gap. Gemma 4 GeGLU should land in the
    //   same ballpark because the fuse pattern (binary op + activation) is
    //   structurally identical.
    //
    // Gate: `LUMEN_NATIVE_FUSE_SWIGLU` env var (default ON, shared with
    // SwiGLU so a single off-switch covers all activation fuses for A/B
    // rollback). Set `=0` to disable.
    fn gelu_mul_compiled_inner(args: &[Array]) -> std::result::Result<Vec<Array>, Exception> {
        use mlx_rs::ops::tanh;
        let gate = &args[0];
        let up = &args[1];
        // Constants captured into the traced graph on first call.
        // match `gate.dtype()` so the bf16 model
        // doesn't trigger implicit AsType primitives on every multiply.
        // Histogram showed 955 AsType/step on Gemma 4 bf16 path — these
        // f32 scalars × bf16 tensors were the dominant source.
        let dt = gate.dtype();
        let half = Array::from_f32(0.5).as_dtype(dt)?;
        let one = Array::from_f32(1.0).as_dtype(dt)?;
        let c3 = Array::from_f32(0.044715).as_dtype(dt)?;
        let coeff = Array::from_f32(0.797_884_6_f32).as_dtype(dt)?; // sqrt(2/PI)

        let x_squared = gate.multiply(gate)?;
        let x_cubed = x_squared.multiply(gate)?;
        let inner_add = gate.add(&x_cubed.multiply(&c3)?)?;
        let scaled = coeff.multiply(&inner_add)?;
        let t = tanh(&scaled)?;
        let one_plus_tanh = one.add(&t)?;
        let gelu = half.multiply(gate)?.multiply(&one_plus_tanh)?;
        let out = gelu.multiply(up)?;
        Ok(vec![out])
    }

    static GELU_MUL_SLOT: OnceLock<Mutex<CompiledMultiRefs>> = OnceLock::new();

    /// Fused `gelu_approximate(gate) * up` (a.k.a. GeGLU). Used by Gemma 4's
    /// dense MLP and expert tile activation. Public so `gemma4_moe.rs` can
    /// import it directly without going through the `imp` module barrier.
    pub fn gelu_mul_fused(gate: &Array, up: &Array) -> Result<Array> {
        let args = [gate, up];
        let mut out = invoke_compiled_multi_refs(
            &GELU_MUL_SLOT,
            gelu_mul_compiled_inner,
            /* shapeless */ true,
            &args,
        )
        .context("gelu_mul_fused: mlx compile dispatch failed")?;
        out.pop().context("gelu_mul_fused: empty output vec")
    }

    /// Shares `LUMEN_NATIVE_FUSE_SWIGLU` with [`swiglu_fuse_enabled`] — one
    /// off-switch for both fusions, so it delegates to the same flag module
    /// rather than registering the env a second time.
    pub fn gelu_mul_fuse_enabled() -> bool {
        swiglu_fuse::get()
    }

    // Sigmoid-gated multiply fusion is shared with full-attn via
    // `crate::native_kernels::sigmoid_mul_fused` — one compile slot per process.
    use crate::native_kernels::{sigmoid_mul_fuse_enabled, sigmoid_mul_fused};

    /// One-shot `mxfp4 / affine` linear lookup. The caller hands over the
    /// resolved `(weight, scales, biases?)` plus quant params; we dispatch
    /// `quantized_matmul_with_mode(transpose=true)`.
    fn linear_with_mode(
        x: &Array,
        weight: &Array,
        scales: &Array,
        biases: Option<&Array>,
        group_size: i32,
        bits: i32,
        mode: &CStr,
    ) -> Result<Array> {
        quantized_matmul_with_mode(x, weight, scales, biases, true, group_size, bits, mode)
    }

    /// Resolved tensors for one `SwitchLinear` (per-expert MXFP4 weights).
    pub struct SwitchExpertWeights<'a> {
        pub weight: &'a Array,
        pub scales: &'a Array,
        pub biases: Option<&'a Array>,
    }

    /// The routed experts' gate and up projections: two stacked tensors sets, or one set with
    /// both stacked along every expert's output axis.
    pub enum GateUpWeights<'a> {
        Split {
            gate: SwitchExpertWeights<'a>,
            up: SwitchExpertWeights<'a>,
        },
        /// `[E, 2 * intermediate, ..]`: the gate rows, then the up rows, of each expert. One
        /// gather yields both outputs side by side, and every output row is the same
        /// reduction the separate gather runs, so the halves are bit-identical to it.
        Fused(SwitchExpertWeights<'a>),
    }

    impl GateUpWeights<'_> {
        fn scales_dtype(&self) -> mlx_rs::Dtype {
            match self {
                Self::Split { up, .. } => up.scales.dtype(),
                Self::Fused(gate_up) => gate_up.scales.dtype(),
            }
        }
    }

    /// Resolved tensors for the three SwitchLinear layers + meta.
    pub struct SwitchGluWeights<'a> {
        pub gate_up: GateUpWeights<'a>,
        pub down_proj: SwitchExpertWeights<'a>,
        pub group_size: i32,
        pub bits: i32,
        /// Mode to use for the three gather_qmm calls — almost always
        /// MXFP4 in the production checkpoint, but parameterised so a
        /// future affine MoE checkpoint can reuse the helper.
        pub mode: &'a CStr,
        /// One-expert views of the stacked tensors for the decode kernels to bind instead of the
        /// stacks ([`crate::native_moe_decode::ExpertViews`]); `None` binds the stacks.
        pub decode_views: Option<&'a crate::native_moe_decode::ExpertViews>,
    }

    /// `SwitchGLU.__call__(x, indices)` — quantized expert dispatch with the
    /// optional sort-by-index optimization.
    ///
    /// `x`: `[B, S, hidden]` (f32). `indices`: `[B, S, K]` (i32 / u32 — both
    /// accepted by mlx_gather_qmm).
    ///
    /// Returns `[B, S, K, hidden]` (per-expert outputs, ready for the
    /// `(y * scores[..., None]).sum(axis=-2)` reduction in the MoE block).
    pub fn switch_glu(x: &Array, indices: &Array, weights: &SwitchGluWeights<'_>) -> Result<Array> {
        if x.ndim() != 3 {
            return Err(anyhow!(
                "switch_glu: expected x of rank 3 [B, S, hidden], got ndim={}",
                x.ndim()
            ));
        }
        if indices.ndim() != 3 {
            return Err(anyhow!(
                "switch_glu: expected indices of rank 3 [B, S, K], got ndim={}",
                indices.ndim()
            ));
        }
        let ind_shape = indices.shape().to_vec();
        let b = ind_shape[0];
        let s = ind_shape[1];
        let k = ind_shape[2];

        // (a) x = expand_dims(x, (-2, -3)) → [B, S, 1, 1, hidden].
        //     Use sequential single-axis expand_dims to mirror Python's
        //     `expand_dims(x, (-2, -3))` insertion order: the tuple `(-2, -3)`
        //     is processed against the already-shifted shape, yielding
        //     `[B, S, 1, 1, hidden]`.
        let x_5d = mlx_rs::ops::expand_dims_axes(x, &[-2, -3])
            .context("switch_glu: expand_dims(x, (-2,-3)) failed")?;

        // Decide do_sort exactly like Python: total element count of
        // `indices` ≥ 64. For decode (B=1, S=1, K=8) that's 8 < 64 so
        // single-token decode skips the sort; prefill always takes it.
        let do_sort = (b as usize) * (s as usize) * (k as usize) >= 64;

        let (x_for_qmm, idx_for_qmm, inv_order_opt) = if do_sort {
            // _gather_sort: flatten indices, argsort, reorder x/idx.
            let inds_flat = mlx_rs::ops::flatten(indices, /* start */ 0, /* end */ -1)
                .context("switch_glu: flatten(indices) failed")?;
            let order = mlx_rs::ops::argsort(&inds_flat)
                .context("switch_glu: argsort(indices_flat) failed")?;
            let inv_order = mlx_rs::ops::argsort(&order)
                .context("switch_glu: argsort(order) for inv_order failed")?;

            // x.flatten(0, -3): for 5D x = [B, S, 1, 1, H], -3 == axis 2,
            // so flatten axes 0..=2 → [B*S, 1, H].
            let x_flat = mlx_rs::ops::flatten(&x_5d, 0, -3)
                .context("switch_glu: flatten(x, 0, -3) failed")?;

            // x_flat[order // K]: divide order indices by K to map B*S*K
            // index space → B*S row index space.
            // Python `order // K` is floor division. `mlx_rs::ops::divide`
            // returns a true (float) division, which then trips
            // `take_axis`'s integer-indices contract; use `floor_divide` so
            // the result keeps the integer dtype of `order`.
            let k_arr = Array::from_int(k);
            let row_idx = mlx_rs::ops::floor_divide(&order, &k_arr)
                .context("switch_glu: order // K floor_divide failed")?;
            let x_sorted = mlx_rs::ops::indexing::take_axis(&x_flat, &row_idx, 0)
                .context("switch_glu: take_axis(x_flat, order // K) failed")?;
            // indices_flat[order]: idx-sorted permutation.
            let idx_sorted = mlx_rs::ops::indexing::take_axis(&inds_flat, &order, 0)
                .context("switch_glu: take_axis(inds_flat, order) failed")?;
            (x_sorted, idx_sorted, Some(inv_order))
        } else {
            (x_5d, indices.clone(), None)
        };

        // gather_qmm per stacked projection — MXFP4 with the sorted-flag wired through.
        let gather = |input: &Array, p: &SwitchExpertWeights<'_>| {
            gather_qmm_with_mode(
                input,
                p.weight,
                p.scales,
                p.biases,
                None,
                Some(&idx_for_qmm),
                true,
                weights.group_size,
                weights.bits,
                weights.mode,
                do_sort,
            )
        };

        let activated = match &weights.gate_up {
            GateUpWeights::Split { gate, up } => {
                let x_up =
                    gather(&x_for_qmm, up).context("switch_glu: gather_qmm(up_proj) failed")?;
                let x_gate =
                    gather(&x_for_qmm, gate).context("switch_glu: gather_qmm(gate_proj) failed")?;
                switch_activation(&x_gate, &x_up)?
            }
            GateUpWeights::Fused(gate_up) => {
                let both = gather(&x_for_qmm, gate_up)
                    .context("switch_glu: gather_qmm(gate_up_proj) failed")?;
                // `[.., 2 * intermediate]` -> the gate half, then the up half.
                let mut halves = mlx_rs::ops::split_equal(&both, 2, -1)
                    .context("switch_glu: split(gate_up) failed")?
                    .into_iter();
                let (x_gate, x_up) = halves
                    .next()
                    .zip(halves.next())
                    .ok_or_else(|| anyhow!("switch_glu: split(gate_up, 2) returned < 2 arrays"))?;
                switch_activation(&x_gate, &x_up)?
            }
        };

        let down = gather(&activated, &weights.down_proj)
            .context("switch_glu: gather_qmm(down_proj) failed")?;

        // _scatter_unsort + unflatten + squeeze(-2).
        let recombined = if let Some(inv_order) = inv_order_opt {
            let reordered = mlx_rs::ops::indexing::take_axis(&down, &inv_order, 0)
                .context("switch_glu: take_axis(down, inv_order) failed")?;
            // x.shape was [B*S*K, 1, hidden] after gather_qmm. Unflatten
            // axis 0 into [B, S, K]: result shape [B, S, K, 1, hidden].
            mlx_rs::ops::unflatten(&reordered, 0, &[b, s, k])
                .context("switch_glu: unflatten(0, [B,S,K]) failed")?
        } else {
            // No-sort path: down shape is [B, S, K, 1, hidden] already
            // (gather_qmm broadcasts x batch dims [B, S, 1] against
            // rhs_indices shape [B, S, K]).
            down
        };

        // squeeze axis -2 (the leftover M=1 from x's expand_dims).
        mlx_rs::ops::squeeze_axes(&recombined, &[-2]).context("switch_glu: squeeze(-2) failed")
    }

    /// `swiglu(gate, up) = silu(gate) * up` of the routed experts. LUMEN_NATIVE_FUSE_SWIGLU=1
    /// routes through compile-wrapped graph (1 dispatch, 1 fused kernel) instead of explicit
    /// silu + multiply (2 dispatches, 2 kernels).
    fn switch_activation(x_gate: &Array, x_up: &Array) -> Result<Array> {
        if swiglu_fuse_enabled() {
            swiglu_fused(x_gate, x_up).context("switch_glu: fused swiglu failed")
        } else {
            let silu_gate =
                mlx_rs::nn::silu(x_gate).context("switch_glu: silu(gate_proj) failed")?;
            mlx_rs::ops::multiply(&silu_gate, x_up).context("switch_glu: silu(gate) * x_up failed")
        }
    }

    /// The routed experts' outputs for a list of entries instead of a routing: entry `i` is the
    /// expert in slot `slots[i]` applied to row `rows[i]` of `x` (`[B, S, hidden]` flattened
    /// over batch and sequence). Returns `[n, hidden]` in `x`'s dtype.
    ///
    /// This is [`run_experts`] on the routing's unsorted path, entry by entry: the same three
    /// `gather_qmm` calls with one row per index (`M = 1`) and no sort, which MLX runs with its
    /// per-row `gather_qmv` kernel whatever the number of entries, so each entry's output is the
    /// bits the whole routing gives it (`offload::exactness_tests`). Only for calls the routing
    /// would not sort (fewer than 64 entries); an overlapped layer call splits its entries into
    /// the resident and missing ones and runs this on each.
    pub(crate) fn expert_entries(
        x: &Array,
        rows: &Array,
        slots: &Array,
        glu: &SwitchGluWeights<'_>,
        in_scale_dtype: bool,
    ) -> Result<Array> {
        use mlx_rs::Dtype::{Bfloat16, Float16, Float32};
        // The bank serves gate and up as separate roles; a fused pair never reaches it.
        let GateUpWeights::Split { gate, up } = &glu.gate_up else {
            return Err(anyhow!(
                "expert_entries: the expert bank's gate and up pools are separate roles, \
                 but the experts were handed over fused"
            ));
        };
        // The dtype policy of `switch_glu_in_scale_dtype`.
        let scale_dtype = glu.gate_up.scales_dtype();
        let cast = in_scale_dtype
            && matches!(scale_dtype, Bfloat16 | Float16 | Float32)
            && scale_dtype != x.dtype();
        let xc = if cast {
            x.as_dtype(scale_dtype)
                .context("expert_entries: cast activations to the scale dtype")?
        } else {
            x.clone()
        };
        let hidden = *xc
            .shape()
            .last()
            .ok_or_else(|| anyhow!("expert_entries: x has no axes"))?;
        let x_rows = mlx_rs::ops::reshape(&xc, &[-1, 1, hidden])
            .context("expert_entries: flatten x to rows")?;
        let gather = |input: &Array, p: &SwitchExpertWeights<'_>, lhs: Option<&Array>| {
            gather_qmm_with_mode(
                input,
                p.weight,
                p.scales,
                p.biases,
                lhs,
                Some(slots),
                true,
                glu.group_size,
                glu.bits,
                glu.mode,
                false,
            )
        };
        let x_up = gather(&x_rows, up, Some(rows))
            .context("expert_entries: gather_qmm(up_proj) failed")?;
        let x_gate = gather(&x_rows, gate, Some(rows))
            .context("expert_entries: gather_qmm(gate_proj) failed")?;
        let activated = switch_activation(&x_gate, &x_up)?;
        let down = gather(&activated, &glu.down_proj, None)
            .context("expert_entries: gather_qmm(down_proj) failed")?;
        let y = mlx_rs::ops::squeeze_axes(&down, &[-2]).context("expert_entries: squeeze(-2)")?;
        if cast {
            y.as_dtype(x.dtype())
                .context("expert_entries: cast experts' output back")
        } else {
            Ok(y)
        }
    }

    /// The routed experts' `[B, S, K, hidden]` outputs for the routing `indices`, through
    /// [`switch_glu_in_scale_dtype`] when `in_scale_dtype` asks for it.
    pub(crate) fn run_experts(
        x: &Array,
        indices: &Array,
        glu: &SwitchGluWeights<'_>,
        in_scale_dtype: bool,
    ) -> Result<Array> {
        if in_scale_dtype {
            switch_glu_in_scale_dtype(x, indices, glu)
        } else {
            switch_glu(x, indices, glu)
        }
    }

    /// [`switch_glu`] with the activations in the dtype of the experts' float
    /// scales, results back in `x`'s dtype.
    ///
    /// MLX gives `gather_qmm` the common dtype of `x` and the scales, casting
    /// whichever differs. An f32 `x` against bf16 scales therefore widens the
    /// scales and biases of **every stacked expert** on every call (for the
    /// 512-expert checkpoint, ~1 GB written and read per layer: measured at
    /// 11 ms of a 14 ms MoE block). Casting the one-row activation instead is
    /// what the bf16 reference does anyway. MXFP4 scales are integers and
    /// float-scale checkpoints in f32 need no cast, so those paths are untouched.
    fn switch_glu_in_scale_dtype(
        x: &Array,
        indices: &Array,
        weights: &SwitchGluWeights<'_>,
    ) -> Result<Array> {
        use mlx_rs::Dtype::{Bfloat16, Float16, Float32};
        let scale_dtype = weights.gate_up.scales_dtype();
        let is_float = matches!(scale_dtype, Bfloat16 | Float16 | Float32);
        if !is_float || scale_dtype == x.dtype() {
            return switch_glu(x, indices, weights);
        }
        let x_cast = x
            .as_dtype(scale_dtype)
            .context("switch_glu: cast activations to the scale dtype")?;
        let y = switch_glu(&x_cast, indices, weights)?;
        y.as_dtype(x.dtype())
            .context("switch_glu: cast experts' output back")
    }

    /// Resolved tensors for the dense `Qwen3NextMLP` shared expert.
    pub struct SharedMlpWeights<'a> {
        pub gate_proj_w: &'a Array,
        pub gate_proj_s: &'a Array,
        /// Affine checkpoints carry biases next to the scales; MXFP4 has none.
        pub gate_proj_b: Option<&'a Array>,
        pub up_proj_w: &'a Array,
        pub up_proj_s: &'a Array,
        pub up_proj_b: Option<&'a Array>,
        pub down_proj_w: &'a Array,
        pub down_proj_s: &'a Array,
        pub down_proj_b: Option<&'a Array>,
        pub group_size: i32,
        pub bits: i32,
        pub mode: &'a CStr,
    }

    impl<'a> SharedMlpWeights<'a> {
        /// The gate, up and down projections as the row kernels read them.
        fn projections(&self) -> [crate::native_qmv::Weights<'a>; 3] {
            let one = |weight, scales, biases| crate::native_qmv::Weights {
                weight,
                scales,
                biases,
                group_size: self.group_size,
                bits: self.bits,
                mode: self.mode,
            };
            [
                one(self.gate_proj_w, self.gate_proj_s, self.gate_proj_b),
                one(self.up_proj_w, self.up_proj_s, self.up_proj_b),
                one(self.down_proj_w, self.down_proj_s, self.down_proj_b),
            ]
        }
    }

    /// `Qwen3NextMLP.__call__` — `down_proj(silu(gate_proj(x)) * up_proj(x))`.
    pub fn shared_mlp(x: &Array, w: &SharedMlpWeights<'_>) -> Result<Array> {
        shared_mlp_block(x, w, None)
    }

    /// [`shared_mlp`] over the `rows` rows of a verify block ([`gate_block_rows`]; `None` for every
    /// other pass), each row projected as a decode step of that row alone projects it
    /// ([`linear_block`]). The gate and up projections read one activation, so the row kernels
    /// take both in one launch when they read them.
    fn shared_mlp_block(x: &Array, w: &SharedMlpWeights<'_>, rows: Option<i32>) -> Result<Array> {
        let [gate_proj, up_proj, down_proj] = w.projections();
        let together = match rows {
            Some(_) => crate::native_qmv::matvec_shared(x, &[gate_proj, up_proj])
                .context("shared_mlp: gate_proj and up_proj failed")?,
            None => None,
        };
        let (gate, up) = match together {
            Some(outputs) => {
                let [gate, up]: [Array; 2] = outputs
                    .try_into()
                    .map_err(|_| anyhow!("shared_mlp: two projections gave another count"))?;
                (gate, up)
            }
            None => (
                linear_block(x, &gate_proj, rows).context("shared_mlp: gate_proj failed")?,
                linear_block(x, &up_proj, rows).context("shared_mlp: up_proj failed")?,
            ),
        };
        let activated = if swiglu_fuse_enabled() {
            swiglu_fused(&gate, &up).context("shared_mlp: fused swiglu failed")?
        } else {
            let silu_gate = mlx_rs::nn::silu(&gate).context("shared_mlp: silu(gate) failed")?;
            mlx_rs::ops::multiply(&silu_gate, &up).context("shared_mlp: silu(gate) * up failed")?
        };
        linear_block(&activated, &down_proj, rows).context("shared_mlp: down_proj failed")
    }

    /// [`linear_with_mode`] of one projection over the `rows` rows of a verify block
    /// ([`gate_block_rows`]; `None` for every other pass, which is `linear_with_mode` itself):
    /// each row comes out as a decode step of that row alone computes it. MLX runs two to four
    /// rows of one matvec as `qmv_wide` on some GPUs, another lane partition than the one-row
    /// `qmv_fast`, so the low bits would differ. The row kernels of `native_qmv` run the block
    /// with the one-row arithmetic where they read the projection; where they do not, MLX's
    /// matvec runs on each row alone.
    fn linear_block(
        x: &Array,
        w: &crate::native_qmv::Weights<'_>,
        rows: Option<i32>,
    ) -> Result<Array> {
        use crate::native_qmv::{matvec, plan, row_by_row, rows_on_mlx};

        let one = |x: &Array| {
            linear_with_mode(
                x,
                w.weight,
                w.scales,
                w.biases,
                w.group_size,
                w.bits,
                w.mode,
            )
        };
        let Some(rows) = rows else {
            return one(x);
        };
        if let Some(plan) = plan(x, w) {
            return matvec(&plan, x, w);
        }
        if rows_on_mlx(x, w).is_some() {
            return row_by_row(x, rows, one);
        }
        one(x)
    }

    /// Resolved tensors for the gate / shared_expert_gate (8-bit affine,
    /// group=64, with biases).
    pub struct AffineGateWeights<'a> {
        pub weight: &'a Array,
        pub scales: &'a Array,
        pub biases: &'a Array,
        pub group_size: i32,
        pub bits: i32,
    }

    /// A gate projection to one or a few logits: quantized (the Qwen3.5 and
    /// mlx-community Flash-Next builds) or left in float (the router and shared-expert
    /// gate of the gs64 build).
    pub enum GateProj<'a> {
        Affine(AffineGateWeights<'a>),
        /// `[in, out]` float32: the checkpoint's `[out, in]` weight, transposed
        /// and widened once at load so the matmul runs in f32 like the rest.
        Dense(&'a Array),
    }

    fn project_gate(x: &Array, gate: &GateProj<'_>) -> Result<Array> {
        match gate {
            GateProj::Affine(g) => linear_with_mode(
                x,
                g.weight,
                g.scales,
                Some(g.biases),
                g.group_size,
                g.bits,
                MODE_AFFINE,
            ),
            GateProj::Dense(w_t) => mlx_rs::ops::matmul(x, w_t).map_err(Into::into),
        }
    }

    /// [`project_gate`] over the `rows` rows of a verify block ([`gate_block_rows`]; `None` for
    /// every other pass): each row comes out as the gate's projection of that row alone
    /// ([`linear_block`]).
    fn project_gate_block(x: &Array, gate: &GateProj<'_>, rows: Option<i32>) -> Result<Array> {
        match (gate, rows) {
            (GateProj::Affine(g), _) => linear_block(
                x,
                &crate::native_qmv::Weights {
                    weight: g.weight,
                    scales: g.scales,
                    biases: Some(g.biases),
                    group_size: g.group_size,
                    bits: g.bits,
                    mode: MODE_AFFINE,
                },
                rows,
            ),
            (GateProj::Dense(_), Some(rows)) if x.dtype() == mlx_rs::Dtype::Float32 => {
                crate::native_qmv::row_by_row(x, rows, |row| project_gate(row, gate))
            }
            _ => project_gate(x, gate),
        }
    }

    /// How many rows `x` holds, when that is a verify block whose gate and shared expert are
    /// projected as each row alone ([`MoeBlockWeights::gate_rows_exact`]): two to
    /// `MAX_ROW_VECTORS` while `decode_qmv_rows` is on, `None` otherwise.
    pub(crate) fn gate_block_rows(w: &MoeBlockWeights<'_>, x: &Array) -> Option<i32> {
        use crate::native_qmv::{MAX_ROW_VECTORS, decode_qmv_rows};

        let hidden = *x.shape().last()?;
        let rows = i32::try_from(x.size() / hidden.max(1) as usize).ok()?;
        (w.gate_rows_exact && decode_qmv_rows::get() && (2..=MAX_ROW_VECTORS).contains(&rows))
            .then_some(rows)
    }

    /// The router gate's logits for `x`: [`project_gate`], except that a verify block of f32 rows
    /// ([`gate_block_rows`]) goes through it one row at a time.
    fn route_gate_logits(x: &Array, w: &MoeBlockWeights<'_>) -> Result<Array> {
        if let GateProj::Affine(_) = &w.gate
            && x.dtype() == mlx_rs::Dtype::Float32
            && let Some(rows) = gate_block_rows(w, x)
        {
            return crate::native_qmv::row_by_row(x, rows, |row| project_gate(row, &w.gate));
        }
        project_gate(x, &w.gate)
    }

    /// `MoeBlockWeights` bundles the inputs `moe_block_forward` needs. The
    /// caller resolves all tensor handles + per-tensor quant params from the
    /// safetensors map up front so the hot path is purely compute.
    pub struct MoeBlockWeights<'a> {
        pub gate: GateProj<'a>,
        pub switch_glu: SwitchGluWeights<'a>,
        pub shared_expert: SharedMlpWeights<'a>,
        pub shared_gate: GateProj<'a>,
        pub top_k: i32,
        pub norm_topk_prob: bool,
        /// Run the routed experts on activations in the dtype of their float
        /// scales (see [`switch_glu_in_scale_dtype`]). Off for the families
        /// whose outputs are pinned to the f32 path.
        pub experts_in_scale_dtype: bool,
        /// Run a single-token step's routed and shared experts through the two decode kernels of
        /// [`crate::native_moe_decode`] when the layer's tensors allow it (stacked gate/up, affine
        /// 4-bit). Prefill and every other layout take the composed ops.
        pub fused_decode: bool,
        /// Let a single-token step of f32 activations route through the two router kernels of
        /// [`crate::native_moe_decode::route`] (the gate's logits, then softmax, top-8 and the
        /// renormalisation) when the gate allows it, instead of the composed routing graph. The
        /// kernels equal that graph bit for bit, so this changes no output.
        pub route_kernels: bool,
        /// Give each row of a verify block (two to `MAX_ROW_VECTORS` f32 rows, while
        /// `decode_qmv_rows` is on) what a decode step of that row alone computes: the router
        /// logits, by projecting the block through the gate one row at a time in the composed
        /// graph and by the router kernels' per-row arithmetic, and the shared expert's gate and
        /// three projections ([`shared_graph`]). MLX's matmul over that many rows is another
        /// kernel with other low bits. Off keeps the matmul, and the router kernels then serve one
        /// row only.
        pub gate_rows_exact: bool,
        /// `Some` when this layer's routed experts are served from the expert
        /// bank (task 023) instead of `switch_glu`, whose stacked tensors are
        /// then never touched and so never loaded into memory.
        pub offload: Option<OffloadLayer<'a>>,
    }

    /// A layer whose routed experts come from the slot pool.
    pub struct OffloadLayer<'a> {
        pub offload: &'a crate::offload::MoeOffload,
        /// The layer's index in the checkpoint (the `layers.<n>` of its tensors).
        pub layer: u16,
    }

    /// The gather weights over the pool arrays of `routed`: same quantization
    /// parameters as the resident weights `like`, but the stacked tensors are
    /// the bank's slots.
    fn offloaded_glu<'b>(
        routed: &'b crate::offload::Routed,
        like: &SwitchGluWeights<'b>,
    ) -> Result<SwitchGluWeights<'b>> {
        let need = |role: &str| {
            routed
                .array(role)
                .ok_or_else(|| anyhow!("expert bank has no `{role}` pool"))
        };
        let proj = |p: &str| -> Result<SwitchExpertWeights<'b>> {
            Ok(SwitchExpertWeights {
                weight: need(&format!("{p}.weight"))?,
                scales: need(&format!("{p}.scales"))?,
                biases: routed.array(&format!("{p}.biases")),
            })
        };
        Ok(SwitchGluWeights {
            gate_up: GateUpWeights::Split {
                gate: proj("gate_proj")?,
                up: proj("up_proj")?,
            },
            down_proj: proj("down_proj")?,
            group_size: like.group_size,
            bits: like.bits,
            mode: like.mode,
            decode_views: None,
        })
    }

    /// The routing graph: gate matmul, softmax, top-k, the selected scores renormalized.
    /// Returns `(inds, scores)`.
    fn routing_graph(x: &Array, w: &MoeBlockWeights<'_>) -> Result<(Array, Array)> {
        if w.route_kernels
            && let Some(routing) = crate::native_moe_decode::route(x, w)?
        {
            return Ok(routing);
        }
        let gate_logits = route_gate_logits(x, w).context("moe_block_forward: gate(x) failed")?;
        let last_logits_axis = (gate_logits.ndim() as i32) - 1;
        let num_experts = gate_logits.shape()[last_logits_axis as usize];

        let (inds, scores) = if routing_compile_enabled() && w.top_k == 8 && w.norm_topk_prob {
            // Cached compile path — Qwen3.5-MoE family (top_k=8, norm=true).
            // Matmul stays outside; only the post-matmul softmax→argpartition→
            // take_along→renorm chain is folded into the compiled graph.
            let mut out = invoke_compiled_multi(
                &ROUTING_SLOT,
                routing_compiled_inner,
                /* shapeless */ false,
                std::slice::from_ref(&gate_logits),
            )
            .context("moe_block_forward: routing cached compile failed")?;
            let scores = out
                .pop()
                .context("moe_block_forward: routing cache returned no scores")?;
            let inds = out
                .pop()
                .context("moe_block_forward: routing cache returned no inds")?;
            (inds, scores)
        } else {
            // Legacy direct-dispatch path (also catches non-Qwen3.5 configs).
            let gates = mlx_rs::ops::softmax_axis(&gate_logits, last_logits_axis, Some(true))
                .context("moe_block_forward: softmax(gate) failed")?;
            let part = mlx_rs::ops::argpartition_axis(&gates, -w.top_k, last_logits_axis)
                .context("moe_block_forward: argpartition(gates) failed")?;
            let start = num_experts - w.top_k;
            let inds = part.index((Ellipsis, start..));
            let scores = gates
                .take_along_axis(&inds, last_logits_axis)
                .context("moe_block_forward: take_along_axis(scores) failed")?;
            let scores = if w.norm_topk_prob {
                let denom = scores
                    .sum_axis(last_logits_axis, /* keep_dims */ true)
                    .context("moe_block_forward: scores.sum_axis failed")?;
                scores
                    .divide(&denom)
                    .context("moe_block_forward: scores renormalize failed")?
            } else {
                scores
            };
            (inds, scores)
        };
        Ok((inds, scores))
    }

    /// The routed experts' graph over `indices` (expert ids, or slot numbers of a pool):
    /// gather gate/up/down, the weighted sum over the selected experts.
    fn routed_graph(
        x: &Array,
        w: &MoeBlockWeights<'_>,
        glu: &SwitchGluWeights<'_>,
        indices: &Array,
        scores: &Array,
    ) -> Result<Array> {
        let y = run_experts(x, indices, glu, w.experts_in_scale_dtype)
            .context("moe_block_forward: switch_glu failed")?;
        weighted_sum(&y, scores)
    }

    /// `(y * scores[..., None]).sum(axis=-2)`: the selected experts' outputs `y` (`[B, S, K,
    /// hidden]`) weighted by their routing scores and summed over `K`.
    pub(crate) fn weighted_sum(y: &Array, scores: &Array) -> Result<Array> {
        let scores_exp = mlx_rs::ops::expand_dims(scores, -1)
            .context("moe_block_forward: expand_dims(scores) failed")?;
        let weighted = mlx_rs::ops::multiply(y, &scores_exp)
            .context("moe_block_forward: y * scores failed")?;
        weighted
            .sum_axis(-2, /* keep_dims */ false)
            .context("moe_block_forward: sum_axis(-2) failed")
    }

    /// An offloaded layer's routed and shared experts with `LUMEN_MOE_OVERLAP`: while the experts
    /// the pool lacks are read, the GPU computes the routed entries whose experts are resident and
    /// the shared expert; the missing entries are gathered once their reads land. The per-entry
    /// outputs go back into the routing's order and through the same weighted sum as
    /// [`routed_graph`], so the result is the plain path's bit for bit. A call that does not
    /// qualify (see `offload::overlaps`) takes the plain path.
    fn offloaded_overlapped(
        x: &Array,
        w: &MoeBlockWeights<'_>,
        o: &OffloadLayer<'_>,
        inds: &Array,
        scores: &Array,
    ) -> Result<Array> {
        use crate::offload::Routing;
        let mut resident = |part: &crate::offload::Routed, rows: &Array| -> Result<Vec<Array>> {
            let glu = offloaded_glu(part, &w.switch_glu)?;
            let y = expert_entries(x, rows, &part.slot_inds, &glu, w.experts_in_scale_dtype)?;
            Ok(vec![y, shared_graph(x, w)?])
        };
        let routing = o
            .offload
            .route_overlapping(o.layer, inds, &mut resident)
            .context("moe_block_forward: expert offload routing failed")?;
        let split = match routing {
            Routing::Whole(r) => return moe_after_routing(x, w, &r, scores),
            Routing::Split(s) => s,
        };
        let [y_resident, shared_y]: [Array; 2] = split
            .resident_out
            .try_into()
            .map_err(|_| anyhow!("moe_block_forward: resident work came back incomplete"))?;
        let glu = offloaded_glu(&split.missing, &w.switch_glu)?;
        let y_missing = expert_entries(
            x,
            &split.missing_rows,
            &split.missing.slot_inds,
            &glu,
            w.experts_in_scale_dtype,
        )?;
        let y = rejoin_entries(&y_resident, &y_missing, &split.order, inds.shape())?;
        let combined = weighted_sum(&y, scores)?;
        mlx_rs::ops::add(&combined, &shared_y)
            .context("moe_block_forward: combined + shared_y failed")
    }

    /// The `[B, S, K, hidden]` expert outputs of a routing (`routing_shape` = `[B, S, K]`) from its
    /// entries split in two parts (`[n_a, hidden]`, `[n_b, hidden]`): entry `i` of the routing is
    /// row `order[i]` of the parts stacked. Pure data movement, so every value keeps its bits.
    pub(crate) fn rejoin_entries(
        part_a: &Array,
        part_b: &Array,
        order: &Array,
        routing_shape: &[i32],
    ) -> Result<Array> {
        let both = mlx_rs::ops::concatenate(&[part_a, part_b], 0)
            .context("moe_block_forward: join the resident and missing experts")?;
        let y = mlx_rs::ops::indexing::take_axis(&both, order, 0)
            .context("moe_block_forward: restore the routing's order")?;
        let mut shape = routing_shape.to_vec();
        shape.push(*both.shape().last().expect("parts are [n, hidden]"));
        mlx_rs::ops::reshape(&y, &shape).context("moe_block_forward: [B, S, K, hidden]")
    }

    /// The shared expert's graph: `sigmoid(shared_gate(x)) * shared_expert(x)`. It reads only `x`,
    /// never the routing, so a caller can submit it before the routing is read back and let the
    /// GPU run it while the host plans the experts; [`moe_after_routing_with_shared`] adds it in.
    pub(crate) fn shared_graph(x: &Array, w: &MoeBlockWeights<'_>) -> Result<Array> {
        // A verify block's rows go through the shared expert as each row alone (see
        // [`linear_block`]); every other pass is unchanged.
        let rows = gate_block_rows(w, x);
        let shared_gate_logits = project_gate_block(x, &w.shared_gate, rows)
            .context("moe_block_forward: shared_expert_gate(x) failed")?;
        let shared_y_raw = shared_mlp_block(x, &w.shared_expert, rows)
            .context("moe_block_forward: shared_expert(x) failed")?;
        let shared_y = if sigmoid_mul_fuse_enabled() {
            sigmoid_mul_fused(&shared_gate_logits, &shared_y_raw)
                .context("moe_block_forward: fused sigmoid_mul(shared_gate, y) failed")?
        } else {
            let shared_gate_sig = mlx_rs::ops::sigmoid(&shared_gate_logits)
                .context("moe_block_forward: sigmoid(shared_gate) failed")?;
            mlx_rs::ops::multiply(&shared_gate_sig, &shared_y_raw)
                .context("moe_block_forward: gate * shared_y failed")?
        };
        Ok(shared_y)
    }

    /// The first half of an offloaded layer's MoE block: its routing graph, `(inds, scores)`.
    /// With [`moe_after_routing`] this is [`moe_block_forward`] split at the readback, so a
    /// caller can build the second half (and more) before the routing is known.
    pub fn moe_router(x: &Array, w: &MoeBlockWeights<'_>) -> Result<(Array, Array)> {
        routing_graph(x, w)
    }

    /// The `n` experts `w`'s gate ranks highest for `x`, best last: `[.., n]`. Any tensor of the
    /// hidden size will do for `x`, so this can ask a layer's gate about another layer's input.
    pub fn moe_ranked(x: &Array, w: &MoeBlockWeights<'_>, n: i32) -> Result<Array> {
        let logits = project_gate(x, &w.gate).context("moe_ranked: gate(x) failed")?;
        let experts = logits.shape().last().copied().unwrap_or(0);
        let order = mlx_rs::ops::argsort_axis(&logits, -1).context("moe_ranked: argsort failed")?;
        Ok(order.index((Ellipsis, (experts - n.min(experts))..)))
    }

    /// The second half of an offloaded layer's MoE block, over the routing handles of
    /// [`crate::offload::MoeOffload::routed_ahead`]: routed experts, shared expert, their sum.
    pub(crate) fn moe_after_routing(
        x: &Array,
        w: &MoeBlockWeights<'_>,
        routed: &crate::offload::Routed,
        scores: &Array,
    ) -> Result<Array> {
        let shared_y = shared_graph(x, w)?;
        moe_after_routing_with_shared(x, w, routed, scores, &shared_y)
    }

    /// [`moe_after_routing`] with the shared expert's term (from [`shared_graph`] on the same `x`
    /// and `w`) already built: the same graph, the same sum.
    pub(crate) fn moe_after_routing_with_shared(
        x: &Array,
        w: &MoeBlockWeights<'_>,
        routed: &crate::offload::Routed,
        scores: &Array,
        shared_y: &Array,
    ) -> Result<Array> {
        let glu = offloaded_glu(routed, &w.switch_glu)?;
        let combined = routed_graph(x, w, &glu, &routed.slot_inds, scores)?;
        mlx_rs::ops::add(&combined, shared_y)
            .context("moe_block_forward: combined + shared_y failed")
    }

    /// Run a full sparse-MoE block on `x` (shape `[B, S, hidden]`).
    pub fn moe_block_forward(x: &Array, w: &MoeBlockWeights<'_>) -> Result<Array> {
        if x.ndim() != 3 {
            return Err(anyhow!(
                "moe_block_forward: expected x of rank 3 [B, S, hidden], got ndim={}",
                x.ndim()
            ));
        }
        let last_axis = (x.ndim() as i32) - 1;
        let timing_on = fine_timing_active();

        // A single token's routing and experts in kernels: three dispatches instead of ~40.
        if w.fused_decode
            && w.offload.is_none()
            && !timing_on
            && !crate::decode_probe::sync_on()
            && let Some(dims) = crate::native_moe_decode::plan(
                x,
                &w.switch_glu,
                &w.shared_expert,
                w.top_k,
                w.experts_in_scale_dtype,
            )
        {
            if crate::native_moe_decode::router_supported(w, dims) {
                return crate::native_moe_decode::run_routed(x, w, dims);
            }
            let (inds, scores) = routing_graph(x, w)?;
            let shared_logits = project_gate(x, &w.shared_gate)
                .context("moe_block_forward: shared_expert_gate(x) failed")?;
            let shared_score = mlx_rs::ops::sigmoid(&shared_logits)
                .context("moe_block_forward: sigmoid(shared_gate) failed")?;
            return crate::native_moe_decode::run(
                x,
                &inds,
                &scores,
                &shared_score,
                &w.switch_glu,
                &w.shared_expert,
                dims,
            );
        }

        // (R: routing) gate matmul + softmax + argpartition + take_along + scores norm.
        // Lever B: dropped explicit `as_dtype(f32)` after gate matmul — the
        // affine quantized linear returns f32 when x is f32, so the cast was
        // a no-op graph node breaking softmax fusion.
        let t_routing = timing_on.then(Instant::now);
        let (inds, scores) = routing_graph(x, w)?;
        if let Some(t0) = t_routing {
            mlx_rs::transforms::eval([&inds, &scores])
                .context("moe_block_forward: batched eval(routing) failed")?;
            bump_moe_routing_ms(t0.elapsed().as_secs_f64() * 1000.0);
        }
        crate::decode_probe::stage(crate::decode_probe::Stage::Router, &[&inds, &scores])?;
        if moe_layer_sync_probe::get() {
            mlx_rs::transforms::eval([&inds])
                .context("moe_block_forward: layer-sync probe eval(inds) failed")?;
            let ids = inds
                .try_as_slice::<u32>()
                .context("moe_block_forward: layer-sync probe read(inds) failed")?;
            std::hint::black_box(ids.first().copied());
        }

        // An offloaded layer that overlaps its SSD reads with the resident experts' work. Not
        // under the stage timers, which sync between the stages this interleaves.
        if let Some(o) = &w.offload
            && crate::offload::overlap::get()
            && !timing_on
            && !crate::decode_probe::sync_on()
        {
            return offloaded_overlapped(x, w, o, &inds, &scores);
        }

        // (S: switch_glu) per-expert gate_up + silu_mul + down_proj +
        //                 (y * scores).sum(axis=-2) reduction.
        // Lever B: dropped switch_glu output `as_dtype(f32)` — gather_qmm
        // returns f32 when x is f32; the cast was breaking
        // multiply/sum fusion across the wsum reduction.
        let t_glu = timing_on.then(Instant::now);
        // Offloaded layer: read the routing back (this completes all earlier GPU
        // work), make those experts resident, and gather over the bank's pool
        // with slot numbers where the expert ids were. Scores are unchanged.
        let route_started = crate::decode_probe::sync_on().then(Instant::now);
        let routed = match &w.offload {
            Some(o) => Some(
                o.offload
                    .route(o.layer, &inds)
                    .context("moe_block_forward: expert offload routing failed")?,
            ),
            None => None,
        };
        if let Some(started) = route_started {
            crate::decode_probe::timed(crate::decode_probe::Stage::Route, started);
        }
        let combined = match &routed {
            Some(r) => {
                let glu = offloaded_glu(r, &w.switch_glu)?;
                routed_graph(x, w, &glu, &r.slot_inds, &scores)?
            }
            None => routed_graph(x, w, &w.switch_glu, &inds, &scores)?,
        };
        if let Some(t0) = t_glu {
            combined
                .eval()
                .context("moe_block_forward: timing eval(switch_glu.combined) failed")?;
            bump_moe_switch_glu_ms(t0.elapsed().as_secs_f64() * 1000.0);
        }
        crate::decode_probe::stage(crate::decode_probe::Stage::Experts, &[&combined])?;

        // (X: shared_expert) sigmoid(shared_gate(x)) * shared_expert(x).
        // Lever B: dropped 2× redundant `as_dtype(f32)` casts (shared_gate +
        // shared_mlp output) — both quantized matmuls return f32 already.
        let t_shared = timing_on.then(Instant::now);
        let shared_y = shared_graph(x, w)?;
        if let Some(t0) = t_shared {
            shared_y
                .eval()
                .context("moe_block_forward: timing eval(shared.shared_y) failed")?;
            bump_moe_shared_expert_ms(t0.elapsed().as_secs_f64() * 1000.0);
        }
        crate::decode_probe::stage(crate::decode_probe::Stage::Shared, &[&shared_y])?;

        // Final residual sum.
        let _ = last_axis; // last_axis was only documentation for axis algebra.
        mlx_rs::ops::add(&combined, &shared_y)
            .context("moe_block_forward: combined + shared_y failed")
    }

    /// Run a dense `Qwen3NextMLP` block as the post-attention MLP — used for
    /// any decoder layer flagged as non-MoE (`mlp_only_layers` membership).
    /// The Qwen3.5-MoE 35B production checkpoint flags every layer as MoE,
    /// but the helper keeps the dispatcher one-line clean.
    pub fn dense_mlp_forward(x: &Array, w: &SharedMlpWeights<'_>) -> Result<Array> {
        let raw = shared_mlp(x, w).context("dense_mlp_forward: shared_mlp failed")?;
        raw.as_dtype(mlx_rs::Dtype::Float32)
            .context("dense_mlp_forward: cast → f32 failed")
    }
}

#[cfg(feature = "mlx-native")]
#[allow(unused_imports)] // Consumed by Phase 3d.4 wiring in native_model.rs.
pub(crate) use imp::{
    AffineGateWeights, GateProj, GateUpWeights, MoeBlockWeights, OffloadLayer, SharedMlpWeights,
    SwitchExpertWeights, SwitchGluWeights, dense_mlp_forward, gate_block_rows,
    gelu_mul_fuse_enabled, gelu_mul_fused, moe_after_routing, moe_after_routing_with_shared,
    moe_block_forward, moe_ranked, moe_router, shared_graph, swiglu_fuse_enabled, swiglu_fused,
    switch_glu,
};
#[cfg(all(feature = "mlx-native", test))]
pub(crate) use imp::{expert_entries, rejoin_entries, run_experts, weighted_sum};

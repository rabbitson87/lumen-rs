//! The Inkling 2 text model: weights, the layer visit and the forward pass over the loop.
//!
//! Derived from `omlx/patches/inkling2/model.py` of oMLX 0.8.2 (Apache-2.0); the structure
//! follows its `Inkling2TextModel`, `Inkling2Layer`, `Inkling2Attention` and `Inkling2MoE`. The
//! contract is `SPEC-step2-text.md` in the task folder and the parity tests in `tests.rs`.
//!
//! Batch size is 1. Every layer visit owns a cache entry (a KV cache and four convolution
//! states), so the looped core keeps one per pass.

use std::ffi::CStr;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use mlx_rs::ops::indexing::{TryIndexOp, take_axis};
use mlx_rs::{Array, Dtype};

use super::conv_kernel;
use super::early_eval;
use super::expert_kernel;
use super::fused::{self, Fuse};
use super::loop_kernel;
use super::mix_kernel;
use super::ops::{
    attn_res_mix, banded_sink_attention, dynamic_conv_scale, mix_messages, next_conv_state, owned,
    route_topk, scalar, scaled, softcap, softcapped_swiglu, static_conv_scale, unit_rms,
};
use super::profile;
use super::project_kernel;
use super::quant::{QuantMode, QuantTable};
use super::quant_attention::quantized_sink_attention;
use super::regions::{self, ProjCfg};
use super::route_kernel;
use super::text_config::{AttnDims, TextArgs};
use super::visit_kv::{QuantSpec, VisitKv};
use crate::native_cache::KvWindow;
use crate::native_embedding::quantized_embedding_lookup_with_mode;
use crate::native_quant::{
    MODE_AFFINE, MODE_NVFP4, gather_qmm_with_mode, quantized_matmul_with_mode,
};
use crate::qwen3_5_moe::NativeWeights;

/// MLX's NVFP4 tensor scale is the expert's amax; the source scale is `global_scale / (6 * 448)`,
/// applied after the matmul so the packed codes and E4M3 block scales stay as stored.
pub(super) const NVFP4_DENOMINATOR: f32 = 448.0 * 6.0;

#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    /// Round the loop controllers' projection through bf16 as the reference does. Always on in
    /// serving. A float32 parity replica turns it off: there the rounding is a staircase that two
    /// implementations cross at different places and the 48 layer visits amplify (see
    /// `scripts/golden/inkling2_tiny_fixture.py`).
    pub round_loop_mix: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            round_loop_mix: true,
        }
    }
}

// ---- weights ---------------------------------------------------------------------------------

/// The tensors of a checkpoint directory, read by name. Every array handed out is remembered so
/// the loader can evaluate them all on the loading thread (the lazy file-backed arrays are bound
/// to that thread's stream, and the server runs the model on another).
struct Bag {
    weights: NativeWeights,
    used: Vec<Array>,
}

impl Bag {
    fn get(&mut self, name: &str) -> Result<Array> {
        let a = self.weights.require(name)?.clone();
        self.used.push(a.clone());
        Ok(a)
    }

    fn get_shaped(&mut self, name: &str, shape: &[i32]) -> Result<Array> {
        let a = self.get(name)?;
        ensure!(
            a.shape() == shape,
            "{name}: shape {:?}, expected {shape:?}",
            a.shape()
        );
        Ok(a)
    }

    /// `name` widened to float32 (the loop controllers and the attention-residual queries are
    /// float32 in the source checkpoint and stay so). Evaluated here, on the loading thread.
    fn get_f32(&mut self, name: &str, shape: &[i32]) -> Result<Array> {
        let a = self.weights.require(name)?;
        ensure!(
            a.shape() == shape,
            "{name}: shape {:?}, expected {shape:?}",
            a.shape()
        );
        let wide = a.as_dtype(Dtype::Float32)?;
        self.used.push(wide.clone());
        Ok(wide)
    }

    /// `name` widened to float32 and multiplied by `factor` (once, here: the product is the same
    /// float32 value whether it is taken now or after a gather). Evaluated on the loading thread.
    fn get_f32_scaled(&mut self, name: &str, shape: &[i32], factor: f32) -> Result<Array> {
        let a = self.weights.require(name)?;
        ensure!(
            a.shape() == shape,
            "{name}: shape {:?}, expected {shape:?}",
            a.shape()
        );
        let scaled = mlx_rs::ops::multiply(a.as_dtype(Dtype::Float32)?, scalar(factor))?;
        self.used.push(scaled.clone());
        Ok(scaled)
    }

    fn materialize(&self) -> Result<()> {
        for batch in self.used.chunks(256) {
            mlx_rs::transforms::eval(batch.iter())?;
        }
        Ok(())
    }
}

fn mode_of(mode: QuantMode) -> &'static CStr {
    match mode {
        QuantMode::Affine => MODE_AFFINE,
        QuantMode::Nvfp4 => MODE_NVFP4,
    }
}

/// An affine-quantized projection `y = x @ W^T`.
struct QLinear {
    weight: Array,
    scales: Array,
    biases: Array,
    group_size: i32,
    bits: i32,
}

impl QLinear {
    fn load(bag: &mut Bag, quant: &QuantTable, module: &str, out: i32, inp: i32) -> Result<Self> {
        let spec = quant.resolve(module);
        ensure!(
            spec.mode == QuantMode::Affine,
            "{module}: projections are affine-quantized, the config says {}",
            spec.mode.name()
        );
        let (bits, group_size) = (spec.bits as i32, spec.group_size as i32);
        ensure!(
            inp % group_size == 0 && (inp * bits) % 32 == 0,
            "{module}: {inp} inputs do not pack at {bits} bits, group {group_size}"
        );
        let groups = inp / group_size;
        Ok(Self {
            weight: bag.get_shaped(&format!("{module}.weight"), &[out, inp * bits / 32])?,
            scales: bag.get_shaped(&format!("{module}.scales"), &[out, groups])?,
            biases: bag.get_shaped(&format!("{module}.biases"), &[out, groups])?,
            group_size,
            bits,
        })
    }

    fn apply(&self, x: &Array) -> Result<Array> {
        quantized_matmul_with_mode(
            x,
            &self.weight,
            &self.scales,
            Some(&self.biases),
            true,
            self.group_size,
            self.bits,
            MODE_AFFINE,
        )
    }

    /// Outputs `lo..hi` of this projection as views of its weights (nothing is copied): a row of a
    /// quantized weight is one output with its own groups, so rows slice cleanly.
    fn outputs(&self, lo: i32, hi: i32) -> Result<Self> {
        let view = |a: &Array| -> Result<Array> { Ok(a.try_index((lo..hi, ..))?) };
        Ok(Self {
            weight: view(&self.weight)?,
            scales: view(&self.scales)?,
            biases: view(&self.biases)?,
            group_size: self.group_size,
            bits: self.bits,
        })
    }

    /// Whether MLX runs this projection of `rows` rows as a split-K matmul (the K loop cut into
    /// partitions that are summed afterwards, which changes the order the sums are taken in). A copy
    /// of `qmm_splitk` in `mlx/backend/metal/quantized.cpp`, which targets 512 threadgroups of
    /// 32 x 32 outputs and cuts K only into whole groups of 32 or more inputs.
    fn splits_k(&self, rows: i32) -> bool {
        let (outputs, packed) = (self.weight.shape()[0], self.weight.shape()[1]);
        let inputs = packed * 32 / self.bits;
        let tiles = ((rows + 31) / 32) * ((outputs + 31) / 32);
        let align = self.group_size.max(32);
        let mut split = (512 / tiles).max(1).min(inputs / align);
        while split > 1 && inputs % (split * align) != 0 {
            split -= 1;
        }
        split > 1
    }
}

/// The 8-bit affine token embedding: rows are looked up, then dequantized.
struct QEmbedding {
    weight: Array,
    scales: Array,
    biases: Array,
    group_size: i32,
    bits: i32,
}

impl QEmbedding {
    fn lookup(&self, ids: &Array) -> Result<Array> {
        quantized_embedding_lookup_with_mode(
            &self.weight,
            &self.scales,
            Some(&self.biases),
            ids,
            self.group_size,
            self.bits,
            MODE_AFFINE,
        )
    }
}

/// A stacked expert projection on an MLX quantized carrier.
struct ExpertProj {
    weight: Array,
    scales: Array,
    /// Affine only.
    biases: Option<Array>,
    /// NVFP4 only: `[experts]` float32.
    global_scale: Option<Array>,
    mode: &'static CStr,
    group_size: i32,
    bits: i32,
}

impl ExpertProj {
    fn load(
        bag: &mut Bag,
        quant: &QuantTable,
        module: &str,
        experts: i32,
        out: i32,
        inp: i32,
    ) -> Result<Self> {
        let spec = quant.resolve(module);
        let (bits, group_size) = (spec.bits as i32, spec.group_size as i32);
        ensure!(
            inp % group_size == 0 && (inp * bits) % 32 == 0,
            "{module}: {inp} inputs do not pack at {bits} bits, group {group_size}"
        );
        let groups = inp / group_size;
        let weight = bag.get_shaped(
            &format!("{module}.weight"),
            &[experts, out, inp * bits / 32],
        )?;
        ensure!(
            weight.dtype() == Dtype::Uint32,
            "{module}.weight is not uint32"
        );
        let scales = bag.get_shaped(&format!("{module}.scales"), &[experts, out, groups])?;
        let (biases, global_scale) = match spec.mode {
            QuantMode::Affine => (
                Some(bag.get_shaped(&format!("{module}.biases"), &[experts, out, groups])?),
                None,
            ),
            QuantMode::Nvfp4 => {
                ensure!(
                    scales.dtype() == Dtype::Uint8,
                    "{module}.scales is not uint8"
                );
                (
                    None,
                    Some(bag.get_f32_scaled(
                        &format!("{module}.global_scale"),
                        &[experts],
                        (1.0f64 / f64::from(NVFP4_DENOMINATOR)) as f32,
                    )?),
                )
            }
        };
        Ok(Self {
            weight,
            scales,
            biases,
            global_scale,
            mode: mode_of(spec.mode),
            group_size,
            bits,
        })
    }

    /// `global_scale[idx] / (6 * 448)`, shaped like `idx`; `None` off NVFP4. The table holds
    /// `global_scale / (6 * 448)` already (`Bag::get_f32_scaled`).
    fn post_scale(&self, idx: &Array) -> Result<Option<Array>> {
        let Some(table) = &self.global_scale else {
            return Ok(None);
        };
        Ok(Some(take_axis(table, idx, 0)?))
    }

    /// The inputs a row of this projection takes.
    fn inputs(&self) -> i32 {
        self.weight.shape()[2] * 8
    }

    /// Whether the grouped kernel runs this projection for rows of `x_shape` and `x_dtype` routed
    /// by `idx` `[N, K]`: a verify block's rows share experts, and it reads each distinct expert
    /// once, to the bit.
    fn groups(&self, x_shape: &[i32], x_dtype: Dtype, idx: &Array) -> bool {
        self.mode == MODE_NVFP4
            && expert_kernel::serves_for(
                x_shape,
                x_dtype,
                &self.weight,
                &self.scales,
                idx,
                self.group_size,
                self.bits,
            )
    }

    fn apply(&self, x: &Array, idx: &Array, sorted: bool) -> Result<Array> {
        if !sorted && self.groups(x.shape(), x.dtype(), idx) {
            return expert_kernel::group_gather(x, &self.weight, &self.scales, idx);
        }
        gather_qmm_with_mode(
            x,
            &self.weight,
            &self.scales,
            self.biases.as_ref(),
            None,
            Some(idx),
            true,
            self.group_size,
            self.bits,
            self.mode,
            sorted,
        )
    }
}

/// Whether the experts of a block of rows sort the (token, expert) pairs by expert first. The
/// reference sorts once there are 64 or more of them, so that each expert's rows are contiguous for
/// the sorted gather kernel; but MLX's sorted gather still runs a matrix-vector product for each
/// pair, and a block the grouped kernel takes (up to eight rows: the draft block's most) reads each
/// distinct expert once without the sort and the unsort. `xe` is `[N, 1, 1, H]`, `inds` `[N, K]`.
fn sorts_the_pairs(w13: &ExpertProj, w2: &ExpertProj, xe: &Array, inds: &Array) -> bool {
    if inds.size() < 64 {
        return false;
    }
    let &[rows, top_k] = inds.shape() else {
        return true;
    };
    // The second projection's rows are the activations, one for each pair.
    let act = [rows, top_k, 1, w2.inputs()];
    !(w13.groups(xe.shape(), xe.dtype(), inds) && w2.groups(&act, xe.dtype(), inds))
}

/// A float32 `[Q, hidden]` query table that mixes the depth sources (the attention residual).
struct AttnResQuery {
    query: Array,
    scale: f32,
}

impl AttnResQuery {
    fn load(bag: &mut Bag, name: &str, queries: i32, hidden: i32) -> Result<Self> {
        Ok(Self {
            query: bag.get_f32(name, &[queries, hidden])?,
            scale: (f64::from(hidden).powf(-0.5)) as f32,
        })
    }

    /// The mix of the depth sources: one Metal kernel when `fuse.kernels` (decode-sized) and the kernel
    /// is on (`mix_kernel.rs`), compiled when only `fuse.compiled` (`fused.rs`), the composed ops otherwise.
    fn mix(&self, blocks: &[Array], partial_n: &Array, fuse: Fuse) -> Result<Array> {
        let run = match (fuse.compiled, fuse.kernels && mix_kernel::enabled()) {
            (true, true) => mix_kernel::attn_res_mix,
            (true, false) => fused::attn_res_mix,
            (false, _) => attn_res_mix,
        };
        run(blocks, partial_n, &self.query, self.scale)
    }

    /// The mix for a partial sum `h` as the layer left it (any float dtype, not yet at unit RMS):
    /// the mix kernel scales it itself and reads the blocks from their stack when it folds
    /// (`mix_kernel::folds`), otherwise `h` is cast and normalised here and [`Self::mix`] does the
    /// rest. Returns the mix and, when `want_partial_n`, `h` at unit RMS in float32 (the block a
    /// boundary layer adds).
    fn mix_partial(
        &self,
        blocks: &mut Blocks,
        h: &Array,
        want_partial_n: bool,
        fuse: Fuse,
    ) -> Result<(Array, Option<Array>)> {
        if fuse.kernels && mix_kernel::folds() {
            return mix_kernel::attn_res_mix_raw(
                blocks.stacked()?,
                h,
                &self.query,
                self.scale,
                want_partial_n,
            );
        }
        let partial_n = unit_rms(&h.as_dtype(Dtype::Float32)?)?;
        let mixed = self.mix(&blocks.list, &partial_n, fuse)?;
        Ok((mixed, want_partial_n.then_some(partial_n)))
    }
}

/// The completed depth blocks of one pass.
#[derive(Clone, Default)]
pub(super) struct Blocks {
    list: Vec<Array>,
    /// `list` stacked for the mix kernel, built at the first mix after a block is added: a stack is
    /// a copy launch a block, and a pass mixes dozens of times between blocks.
    stacked: Option<Array>,
}

impl Blocks {
    pub(super) fn push(&mut self, block: Array) {
        self.list.push(block);
        self.stacked = None;
    }

    /// The stack of the blocks (`None` while there are none).
    pub(super) fn stacked(&mut self) -> Result<Option<&Array>> {
        if self.stacked.is_none() {
            self.stacked = mix_kernel::stack_blocks(&self.list)?;
        }
        Ok(self.stacked.as_ref())
    }
}

/// The loop controllers of a core layer: message queries and the gain/forget projections for the
/// q, k, v and MLP inputs, in that order.
struct LoopCtl {
    message: AttnResQuery,
    down: Array,
    gain_forget: Array,
}

// ---- attention -------------------------------------------------------------------------------

lumen_flags::flag! {
    /// Project the three inputs of a loop revisit on a local layer with the columns each one reads
    /// (views of the fused projection's weights) in place of one stacked matmul that computes every
    /// column for every input and keeps a third of them. Only for a pass of enough rows that MLX
    /// runs the stacked matmul and each of the four as the same plain matmul kernel, so the same
    /// bits come out of a third of the work; a decode step and a short tail keep the stack.
    /// `=0` keeps the stacked projection.
    pub(crate) slice_loop_projection {
        env: "LUMEN_INKLING2_SLICE_LOOP_PROJECTION",
        default: true,
        kind: Optimization,
    }
}

/// The fewest rows a sliced projection serves. Below a vector limit that depends on the GPU
/// generation (at most 33) MLX multiplies with a matrix-vector kernel, whose sums run in another
/// order than the matrix kernel's the stacked matmul (three times the rows) already takes.
pub(super) const MIN_SLICED_ROWS: i32 = 33;

#[cfg(test)]
thread_local! {
    static SLICED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many loop-revisit projections have taken the sliced form on this thread (a test's check that
/// it served; the flag override is per thread too).
#[cfg(test)]
pub(super) fn sliced_projections() -> usize {
    SLICED.with(std::cell::Cell::get)
}

/// What each input of a loop revisit reads of a local layer's fused projection, as views of the
/// same weights: the q input its `q` columns and the tail after `v` (the relative query, the gate and
/// the sink), the k input its `k` columns, the v input its `v` columns. Every output keeps its own K
/// loop, so a column's sum is the one the stacked matmul takes.
struct LoopColumns {
    q: QLinear,
    k: QLinear,
    v: QLinear,
    tail: QLinear,
}

impl LoopColumns {
    /// `cuts` are the fused projection's split points (q | k | v | r | gate | sink), `rows` its width.
    fn of(in_proj: &QLinear, cuts: &[i32], rows: i32, bag: &mut Bag) -> Result<Self> {
        let cols = Self {
            q: in_proj.outputs(0, cuts[0])?,
            k: in_proj.outputs(cuts[0], cuts[1])?,
            v: in_proj.outputs(cuts[1], cuts[2])?,
            tail: in_proj.outputs(cuts[2], rows)?,
        };
        // Evaluated with the other weights, on the loading thread.
        for part in [&cols.q, &cols.k, &cols.v, &cols.tail] {
            bag.used.extend([
                part.weight.clone(),
                part.scales.clone(),
                part.biases.clone(),
            ]);
        }
        Ok(cols)
    }

    /// Whether a loop revisit of `rows` rows takes the columns: it is on, a short pass keeps the
    /// stack, and none of the four slices is split along K, which would sum the K loop in another
    /// order than the stack's. The stack (three times the rows, every column) has a larger grid than
    /// any slice, so it is not split when no slice is.
    fn serves(&self, rows: i32) -> bool {
        slice_loop_projection::get()
            && rows >= MIN_SLICED_ROWS
            && [&self.q, &self.k, &self.v, &self.tail]
                .into_iter()
                .all(|part| !part.splits_k(rows))
    }
}

/// The rows of an activation: the product of every dimension but the last.
fn rows_of(x: &Array) -> i32 {
    x.shape()[..x.ndim().saturating_sub(1)].iter().product()
}

enum AttnProj {
    /// One fused projection: q | k | v | r | gate | sink, with static short convolutions on k, v.
    Local {
        in_proj: QLinear,
        /// The columns each input of a loop revisit reads.
        cols: LoopColumns,
        k_conv: Array,
        v_conv: Array,
    },
    /// q | r | gate | sink from the q input; k and v (and their dynamic conv taps) from their own
    /// attention-residual inputs, plus static taps.
    Global {
        q_proj: QLinear,
        k_proj: QLinear,
        v_proj: QLinear,
        k_static: Array,
        v_static: Array,
    },
}

struct Attention {
    dims: AttnDims,
    proj: AttnProj,
    o_proj: QLinear,
    q_scale: Array,
    r_scale: Array,
    rel_proj: Array,
    /// `kv_heads * head_dim` and the relative query's width.
    dkv: i32,
    d_rel: i32,
    /// Where the fused projection splits.
    cuts: Vec<i32>,
    scale: f32,
    qk_clip: f32,
    rel_clip: f32,
    /// Global layers scale q and the relative state for long positions.
    log_floor: Option<f32>,
    log_alpha: f32,
    sconv_scale: f32,
    dconv_scale: f32,
}

/// What one attention call needs after the projections.
struct Projected {
    q: Array,
    k: Array,
    v: Array,
    rel: Array,
    gate: Array,
    sink: Array,
    /// The padded convolution inputs; their last `taps - 1` rows are the next states.
    k_window: Array,
    v_window: Array,
}

impl Attention {
    fn load(
        bag: &mut Bag,
        quant: &QuantTable,
        args: &TextArgs,
        layer: usize,
        sliding: bool,
    ) -> Result<Self> {
        let dims = args.dims(sliding);
        let (h, nh, nkv, hd) = (
            args.hidden_size as i32,
            dims.heads as i32,
            dims.kv_heads as i32,
            dims.head_dim as i32,
        );
        let (d_rel, taps, rel_extent) = (
            args.d_rel as i32,
            args.sconv_kernel_size as i32,
            dims.rel_extent as i32,
        );
        let (dq, dkv, dr) = (nh * hd, nkv * hd, nh * d_rel);
        let pre = format!("model.layers.{layer}.attn");
        let (proj, cuts) = if sliding {
            let rows = dq + 2 * dkv + dr + dq + nh;
            let cuts = vec![
                dq,
                dq + dkv,
                dq + 2 * dkv,
                dq + 2 * dkv + dr,
                dq + 2 * dkv + dr + dq,
            ];
            let in_proj = QLinear::load(bag, quant, &format!("{pre}.in_proj"), rows, h)?;
            let cols = LoopColumns::of(&in_proj, &cuts, rows, bag)?;
            (
                AttnProj::Local {
                    in_proj,
                    cols,
                    k_conv: bag.get_shaped(&format!("{pre}.k_conv"), &[dkv, taps])?,
                    v_conv: bag.get_shaped(&format!("{pre}.v_conv"), &[dkv, taps])?,
                },
                cuts,
            )
        } else {
            let rows = dq + dr + dq + nh;
            let kv_rows = dkv + nkv * taps;
            (
                AttnProj::Global {
                    q_proj: QLinear::load(bag, quant, &format!("{pre}.q_proj"), rows, h)?,
                    k_proj: QLinear::load(bag, quant, &format!("{pre}.k_proj"), kv_rows, h)?,
                    v_proj: QLinear::load(bag, quant, &format!("{pre}.v_proj"), kv_rows, h)?,
                    k_static: bag.get_shaped(&format!("{pre}.k_static"), &[taps, dkv])?,
                    v_static: bag.get_shaped(&format!("{pre}.v_static"), &[taps, dkv])?,
                },
                vec![dq, dq + dr, dq + dr + dq],
            )
        };
        Ok(Self {
            dims,
            proj,
            o_proj: QLinear::load(bag, quant, &format!("{pre}.o_proj"), h, dq)?,
            q_scale: bag.get_shaped(&format!("{pre}.q_scale"), &[nh, hd])?,
            r_scale: bag.get_shaped(&format!("{pre}.r_scale"), &[nh, d_rel])?,
            rel_proj: bag.get_shaped(&format!("{pre}.rel_proj"), &[d_rel, rel_extent])?,
            dkv,
            d_rel,
            cuts,
            scale: (f64::from(hd).powf(-0.5)) as f32,
            qk_clip: args.qk_l2_clip_threshold,
            rel_clip: args.rel_l2_clip_threshold,
            log_floor: (!sliding).then_some(args.log_scaling_n_floor as f32),
            log_alpha: args.log_scaling_alpha,
            sconv_scale: static_conv_scale(args.sconv_kernel_size),
            dconv_scale: dynamic_conv_scale(args.sconv_kernel_size),
        })
    }

    /// `log_tau`: `1 + alpha * ln(max((pos + 1) / floor, 1))` for the positions of this chunk;
    /// `None` on a local layer.
    fn log_tau(&self, offset: usize, length: usize) -> Result<Option<Array>> {
        let Some(floor) = self.log_floor else {
            return Ok(None);
        };
        let tau: Vec<f32> = (0..length)
            .map(|i| 1.0 + self.log_alpha * (((offset + i + 1) as f32) / floor).max(1.0).ln())
            .collect();
        Ok(Some(Array::from_slice(&tau, &[1, length as i32, 1, 1])))
    }

    /// Projections, short convolutions and clips. `xk` and `xv` are the separate k and v inputs
    /// of a global layer or of a local layer in a later loop pass; `None` on a local layer that
    /// feeds one input to the fused projection. `fuse` runs the region after the matmuls compiled.
    fn project(
        &self,
        xq: &Array,
        xk: Option<&Array>,
        xv: Option<&Array>,
        k_state: &Array,
        v_state: &Array,
        tau: Option<&Array>,
        fuse: Fuse,
    ) -> Result<Projected> {
        let (out, gate, sink) = match &self.proj {
            AttnProj::Local {
                in_proj,
                cols,
                k_conv,
                v_conv,
            } => {
                // `srcs`: the projection outputs q and the relative query, k, and v are cut from
                // (the decode kernel reads them; a sliced projection has none and never runs it).
                let (q, k, v, r, gate, sink, srcs) = match (xk, xv) {
                    (None, None) => {
                        let full = in_proj.apply(xq)?;
                        let mut p =
                            mlx_rs::ops::split_at_indices(&full, &self.cuts, -1)?.into_iter();
                        let mut next = || {
                            p.next()
                                .ok_or_else(|| anyhow!("split yielded too few parts"))
                        };
                        let (q, k, v, r, gate, sink) =
                            (next()?, next()?, next()?, next()?, next()?, next()?);
                        (
                            q,
                            k,
                            v,
                            r,
                            gate,
                            sink,
                            Some([full.clone(), full.clone(), full]),
                        )
                    }
                    (Some(xk), Some(xv)) if cols.serves(rows_of(xq)) => {
                        // Each input takes only the columns it reads: a third of the stack's work.
                        #[cfg(test)]
                        SLICED.with(|n| n.set(n.get() + 1));
                        let (q, k, v) = (cols.q.apply(xq)?, cols.k.apply(xk)?, cols.v.apply(xv)?);
                        let tail = cols.tail.apply(xq)?;
                        let at = self.cuts[2];
                        let sections = [self.cuts[3] - at, self.cuts[4] - at];
                        let mut p =
                            mlx_rs::ops::split_at_indices(&tail, &sections, -1)?.into_iter();
                        let mut next = || {
                            p.next()
                                .ok_or_else(|| anyhow!("split yielded too few parts"))
                        };
                        let (r, gate, sink) = (next()?, next()?, next()?);
                        (q, k, v, r, gate, sink, None)
                    }
                    (Some(xk), Some(xv)) => {
                        // Looped passes give q, k and v their own inputs; one stacked projection
                        // serves all three.
                        let stacked = mlx_rs::ops::concatenate(&[xq, xk, xv], 0)?;
                        let mut thirds =
                            mlx_rs::ops::split_equal(&in_proj.apply(&stacked)?, 3, 0)?.into_iter();
                        let (pq, pk, pv) = (
                            thirds
                                .next()
                                .ok_or_else(|| anyhow!("split yielded too few parts"))?,
                            thirds
                                .next()
                                .ok_or_else(|| anyhow!("split yielded too few parts"))?,
                            thirds
                                .next()
                                .ok_or_else(|| anyhow!("split yielded too few parts"))?,
                        );
                        let mut p = mlx_rs::ops::split_at_indices(&pq, &self.cuts, -1)?.into_iter();
                        let mut next = || {
                            p.next()
                                .ok_or_else(|| anyhow!("split yielded too few parts"))
                        };
                        let (q, _, _, r, gate, sink) =
                            (next()?, next()?, next()?, next()?, next()?, next()?);
                        let k = pk.try_index((.., .., self.cuts[0]..self.cuts[1]))?;
                        let v = pv.try_index((.., .., self.cuts[1]..self.cuts[2]))?;
                        (q, k, v, r, gate, sink, Some([pq, pk, pv]))
                    }
                    _ => bail!("a local layer takes either one input or all three"),
                };
                profile::mark("qkv matmul", &[&q, &k, &v, &r])?;
                let cfg = self.proj_cfg();
                let fixed = [
                    k_state,
                    v_state,
                    k_conv,
                    v_conv,
                    &self.q_scale,
                    &self.r_scale,
                    &self.rel_proj,
                ];
                let from = srcs.as_ref().map(|s| [&s[0], &s[1], &s[2]]);
                // One launch (and the relative-bias matmul) for a decode-sized pass, bit for bit the
                // compiled region (`project_kernel.rs`).
                let out = match from {
                    Some(from)
                        if fuse.kernels
                            && tau.is_none()
                            && project_kernel::enabled()
                            && project_kernel::serves(&cfg, from, &fixed) =>
                    {
                        project_kernel::project_local(&cfg, &self.cuts, from, &fixed)?
                    }
                    _ => {
                        let lead = [&q, &k, &v, &r, k_state, v_state, k_conv, v_conv];
                        self.region(&lead, tau, fuse)?
                    }
                };
                (out, gate, sink)
            }
            AttnProj::Global {
                q_proj,
                k_proj,
                v_proj,
                k_static,
                v_static,
            } => {
                let (xk, xv) = xk
                    .zip(xv)
                    .ok_or_else(|| anyhow!("a global layer needs separate k and v inputs"))?;
                let mut p =
                    mlx_rs::ops::split_at_indices(&q_proj.apply(xq)?, &self.cuts, -1)?.into_iter();
                let mut next = || {
                    p.next()
                        .ok_or_else(|| anyhow!("split yielded too few parts"))
                };
                let (q, r, gate, sink) = (next()?, next()?, next()?, next()?);
                let kp = k_proj.apply(xk)?;
                let vp = v_proj.apply(xv)?;
                profile::mark("qkv matmul", &[&q, &r, &kp, &vp])?;
                let lead = [&q, &r, &kp, &vp, k_state, v_state, k_static, v_static];
                (self.region(&lead, tau, fuse)?, gate, sink)
            }
        };
        if profile::active() {
            let outs: Vec<&Array> = out.iter().collect();
            let local = matches!(self.proj, AttnProj::Local { .. });
            profile::mark(
                if local {
                    "qkv region (local)"
                } else {
                    "qkv region (global)"
                },
                &outs,
            )?;
        }
        let [q, k, v, rel, k_window, v_window] = out;
        Ok(Projected {
            q,
            k,
            v,
            rel,
            gate,
            sink,
            k_window,
            v_window,
        })
    }

    /// What the projection regions build their graph from: this layer's head geometry, clips and
    /// convolution scale.
    fn proj_cfg(&self) -> ProjCfg {
        let local = matches!(self.proj, AttnProj::Local { .. });
        ProjCfg {
            heads: self.dims.heads as i32,
            kv_heads: self.dims.kv_heads as i32,
            head_dim: self.dims.head_dim as i32,
            d_rel: self.d_rel,
            qk_clip: self.qk_clip,
            rel_clip: self.rel_clip,
            conv_scale: if local {
                self.sconv_scale
            } else {
                self.dconv_scale
            },
        }
    }

    /// The projection region of this layer kind (`regions.rs`), compiled when `fuse` (`fused.rs`):
    /// `lead` are the pieces it starts from (q, k, v, r with their states and taps, or the global
    /// layer's), after which come the layer's scales and relative projection and the position scaling.
    fn region(&self, lead: &[&Array], tau: Option<&Array>, fuse: Fuse) -> Result<[Array; 6]> {
        let local = matches!(self.proj, AttnProj::Local { .. });
        let cfg = self.proj_cfg();
        let mut args: Vec<&Array> = lead.to_vec();
        args.extend([&self.q_scale, &self.r_scale, &self.rel_proj]);
        args.extend(tau);
        let run: fn(&ProjCfg, &[&Array]) -> Result<[Array; 6]> = match (local, fuse.compiled) {
            (true, true) => fused::project_local,
            (true, false) => regions::project_local,
            (false, true) => fused::project_global,
            (false, false) => regions::project_global,
        };
        run(&cfg, &args)
    }

    fn attend(&self, p: &Projected, kv: &mut VisitKv) -> Result<Array> {
        match kv {
            VisitKv::Dense(kv) => {
                let (k, v) = kv.update_and_fetch(&p.k, &p.v)?;
                banded_sink_attention(&p.q, &k, &v, &p.rel, &p.sink, self.scale, self.dims.window)
            }
            VisitKv::Quant(kv) => {
                ensure!(
                    self.dims.window == 0,
                    "a quantized cache on a sliding-window layer"
                );
                let spec = QuantSpec {
                    bits: kv.bits(),
                    group_size: kv.group_size(),
                };
                let (k, v) = kv.update_and_fetch(&p.k, &p.v)?;
                quantized_sink_attention(&p.q, &k, &v, spec, &p.rel, &p.sink, self.scale)
            }
        }
    }

    /// The output projection of the attention output `out`, gated by `gate`: the gate is one
    /// compiled region when `fuse` (`fused.rs`).
    fn output(&self, out: &Array, gate: &Array, fuse: Fuse) -> Result<Array> {
        let run = if fuse.compiled {
            fused::attn_gate
        } else {
            regions::attn_gate
        };
        let [gated] = run(&[out, gate])?;
        self.o_proj.apply(&gated)
    }
}

// ---- mixture of experts ----------------------------------------------------------------------

struct Moe {
    router_weight: Array,
    router_bias: Array,
    w13: ExpertProj,
    w2: ExpertProj,
    top_k: i32,
    route_scale: f32,
    gate_cap: f32,
    up_cap: f32,
}

impl Moe {
    fn load(bag: &mut Bag, quant: &QuantTable, args: &TextArgs, layer: usize) -> Result<Self> {
        let (h, e, i) = (
            args.hidden_size as i32,
            args.n_routed_experts as i32,
            args.intermediate_size as i32,
        );
        let pre = format!("model.layers.{layer}.mlp");
        Ok(Self {
            router_weight: bag.get_f32(&format!("{pre}.router_weight"), &[e, h])?,
            router_bias: bag.get_f32(&format!("{pre}.router_bias"), &[e])?,
            // The rows of `w13` interleave gate and up: [gate0, up0, gate1, up1, ...].
            w13: ExpertProj::load(bag, quant, &format!("{pre}.experts.w13"), e, 2 * i, h)?,
            w2: ExpertProj::load(bag, quant, &format!("{pre}.experts.w2"), e, h, i)?,
            top_k: args.num_experts_per_tok as i32,
            route_scale: args.route_scale,
            gate_cap: args.mlp_gate_softcap,
            up_cap: args.mlp_up_softcap,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape().to_vec();
        let hidden = *shape.last().expect("rank >= 1");
        let flat = mlx_rs::ops::reshape(x, &[-1, hidden])?;
        let logits = mlx_rs::ops::matmul(
            flat.as_dtype(Dtype::Float32)?,
            mlx_rs::ops::transpose_axes(&self.router_weight, &[1, 0])?,
        )?;
        // Decode-sized passes only (a verify block too), as the mix kernel: prefill keeps the composed ops.
        let rows = flat.shape()[0] as usize;
        let route = if fused::serves(rows) && route_kernel::enabled() {
            route_kernel::route_topk
        } else {
            route_topk
        };
        let (inds, weights) = route(&logits, &self.router_bias, self.top_k, self.route_scale)?;
        profile::mark("moe norm + router + top-k", &[&inds, &weights])?;
        let out = self.experts(&flat, &inds, &weights)?;
        profile::mark("moe combine", &[&out])?;
        Ok(mlx_rs::ops::reshape(&out, &shape)?)
    }

    /// `Inkling2Experts.__call__`: `x` `[N, H]`, `inds` `[N, K]`, `weights` `[N, K]`; `[N, H]`.
    fn experts(&self, x: &Array, inds: &Array, weights: &Array) -> Result<Array> {
        let k = inds.shape()[1];
        let xe = mlx_rs::ops::expand_dims_axes(x, &[-2, -3])?; // [N, 1, 1, H]
        let do_sort = sorts_the_pairs(&self.w13, &self.w2, &xe, inds);
        let (xe, idx, inverse) = if do_sort {
            let flat_inds = mlx_rs::ops::flatten(inds, 0, -1)?;
            let order = mlx_rs::ops::argsort(&flat_inds)?;
            let inverse = mlx_rs::ops::argsort(&order)?;
            let rows = mlx_rs::ops::flatten(&xe, 0, -3)?;
            let source = mlx_rs::ops::floor_divide(&order, Array::from_int(k))?;
            (
                take_axis(&rows, &source, 0)?,
                take_axis(&flat_inds, &order, 0)?,
                Some(inverse),
            )
        } else {
            (xe, inds.clone(), None)
        };
        let mut y = self.w13.apply(&xe, &idx, do_sort)?;
        if let Some(scale) = self.w13.post_scale(&idx)? {
            let mut shape = scale.shape().to_vec();
            shape.extend([1, 1]);
            let scale = mlx_rs::ops::reshape(&scale, &shape)?;
            let apply = if fused::enabled() {
                fused::scaled
            } else {
                scaled
            };
            y = apply(&y, &scale)?;
        }
        profile::mark("moe w13 (gate+up experts)", &[&y])?;
        // y[..., 0::2] is the gate, y[..., 1::2] the up projection.
        let mut pair_shape = y.shape().to_vec();
        let last = pair_shape.pop().expect("rank >= 1");
        pair_shape.extend([last / 2, 2]);
        let pairs = mlx_rs::ops::reshape(&y, &pair_shape)?;
        let mut halves = mlx_rs::ops::split_equal(&pairs, 2, -1)?.into_iter();
        let (gate, up) = (
            mlx_rs::ops::squeeze_axes(
                &halves
                    .next()
                    .ok_or_else(|| anyhow!("split yielded too few parts"))?,
                &[-1],
            )?,
            mlx_rs::ops::squeeze_axes(
                &halves
                    .next()
                    .ok_or_else(|| anyhow!("split yielded too few parts"))?,
                &[-1],
            )?,
        );
        // Elementwise and compiled shapeless: every row count takes the compiled form.
        let swiglu = if fused::enabled() {
            fused::softcapped_swiglu
        } else {
            softcapped_swiglu
        };
        let act = swiglu(&gate, &up, self.gate_cap, self.up_cap)?;
        profile::mark("moe softcapped swiglu", &[&act])?;
        let mut z = self.w2.apply(&act, &idx, do_sort)?;
        if let Some(inverse) = inverse {
            let n = inds.shape()[0];
            z = mlx_rs::ops::unflatten(&take_axis(&z, &inverse, 0)?, 0, &[n, k])?;
        }
        profile::mark("moe w2 (down experts)", &[&z])?;
        let z = mlx_rs::ops::squeeze_axes(&z, &[-2])?; // [N, K, H]
        let s2 = self.w2.post_scale(inds)?;
        let mut args: Vec<&Array> = vec![&z, weights];
        args.extend(s2.as_ref());
        // A decode-sized pass takes the compiled region (it compiles per shape), as the others do.
        let combine = if Fuse::of(inds.shape()[0] as usize).compiled {
            fused::moe_combine
        } else {
            regions::moe_combine
        };
        let [combined] = combine(x.dtype(), &args)?;
        Ok(combined)
    }
}

// ---- layers ----------------------------------------------------------------------------------

/// An RMS norm weight in its checkpoint dtype and in float32. `rms_norm` casts the weight to the dtype
/// of its result (the wider of the input's and the weight's) with a launch of its own on every call,
/// so a bfloat16 weight against a float32 input costs one more launch than a float32 weight: the
/// float32 copy is used for a float32 input, where the cast is exact and what MLX would make anyway.
/// A bfloat16 input keeps the stored weight (a float32 one would change the dtype of the result).
pub(super) struct NormWeight {
    stored: Array,
    wide: Array,
}

impl NormWeight {
    fn load(bag: &mut Bag, name: &str, shape: &[i32]) -> Result<Self> {
        Ok(Self {
            stored: bag.get_shaped(name, shape)?,
            wide: bag.get_f32(name, shape)?,
        })
    }

    /// A weight from one array (a test's).
    #[cfg(test)]
    pub(super) fn of(stored: Array) -> Result<Self> {
        let wide = stored.as_dtype(Dtype::Float32)?;
        Ok(Self { stored, wide })
    }

    /// The weight `rms_norm` is to be given for the input `x`.
    pub(super) fn for_input(&self, x: &Array) -> &Array {
        if x.dtype() == Dtype::Float32 {
            &self.wide
        } else {
            &self.stored
        }
    }
}

enum Norms {
    Local {
        attn_norm: NormWeight,
    },
    Global {
        q: NormWeight,
        k: NormWeight,
        v: NormWeight,
    },
}

struct Layer {
    idx: usize,
    sliding: bool,
    /// Every `n_layers_per_attn_res_block` layers the partial sum is completed into a block.
    is_boundary: bool,
    /// Absent on layer 0.
    attn_input: Option<AttnResQuery>,
    mlp_input: AttnResQuery,
    loop_ctl: Option<LoopCtl>,
    attn: Attention,
    mlp: Moe,
    norms: Norms,
    mlp_norm: NormWeight,
    attn_conv: Array,
    mlp_conv: Array,
}

/// The previous pass's message bank: its blocks and its final partial sum, unit-RMS float32.
struct Bank {
    blocks: Vec<Array>,
    partial_n: Array,
}

struct Ctx<'a> {
    args: &'a TextArgs,
    round_loop_mix: bool,
    /// Keep each visit's convolution windows, so a pass can later be rolled back to any of its
    /// positions ([`Inkling2Cache::rollback`]).
    keep_windows: bool,
}

impl Layer {
    fn load(bag: &mut Bag, quant: &QuantTable, args: &TextArgs, idx: usize) -> Result<Self> {
        let sliding = args.is_sliding(idx);
        let (h, taps) = (args.hidden_size as i32, args.sconv_kernel_size as i32);
        let pre = format!("model.layers.{idx}");
        let loop_ctl = if args.in_core(idx) {
            let rank = args.loop_config.gate_rank as i32;
            Some(LoopCtl {
                message: AttnResQuery::load(bag, &format!("{pre}.loop_message.query"), 4, h)?,
                down: bag.get_f32(&format!("{pre}.loop_down"), &[4, 2, h, rank])?,
                gain_forget: bag.get_f32(&format!("{pre}.loop_gain_forget"), &[4, rank, 2 * h])?,
            })
        } else {
            None
        };
        let norms = if sliding {
            Norms::Local {
                attn_norm: NormWeight::load(bag, &format!("{pre}.attn_norm.weight"), &[h])?,
            }
        } else {
            Norms::Global {
                q: NormWeight::load(bag, &format!("{pre}.q_input_norm.weight"), &[h])?,
                k: NormWeight::load(bag, &format!("{pre}.k_input_norm.weight"), &[h])?,
                v: NormWeight::load(bag, &format!("{pre}.v_input_norm.weight"), &[h])?,
            }
        };
        Ok(Self {
            idx,
            sliding,
            is_boundary: idx.is_multiple_of(args.n_layers_per_attn_res_block),
            attn_input: if idx > 0 {
                let queries = if sliding { 1 } else { 3 };
                Some(AttnResQuery::load(
                    bag,
                    &format!("{pre}.attn_input.query"),
                    queries,
                    h,
                )?)
            } else {
                None
            },
            mlp_input: AttnResQuery::load(bag, &format!("{pre}.mlp_input.query"), 1, h)?,
            loop_ctl,
            attn: Attention::load(bag, quant, args, idx, sliding)?,
            mlp: Moe::load(bag, quant, args, idx)?,
            norms,
            mlp_norm: NormWeight::load(bag, &format!("{pre}.mlp_norm.weight"), &[h])?,
            attn_conv: bag.get_shaped(&format!("{pre}.attn_conv"), &[h, taps])?,
            mlp_conv: bag.get_shaped(&format!("{pre}.mlp_conv"), &[h, taps])?,
        })
    }

    /// The convolution of an attention output and the residual it joins, in float32: `h` plus the
    /// output, or the output alone at a block boundary (`h` is `None`). Returns the residual and the
    /// convolution's padded input window.
    fn conv_residual(
        &self,
        fuse: Fuse,
        x: &Array,
        w: &Array,
        state: &Array,
        h: Option<&Array>,
    ) -> Result<(Array, Array)> {
        let mut args: Vec<&Array> = vec![x, w, state];
        args.extend(h);
        // The kernel (`conv_kernel.rs`) serves a single sequence of decode-sized rows, as the compiled
        // regions do (`fused.rs`); the composed ops serve everything else.
        let run: fn(f32, &[&Array]) -> Result<[Array; 2]> = match (
            fuse.compiled,
            fuse.kernels && conv_kernel::enabled() && x.shape()[0] == 1,
        ) {
            (true, true) => conv_kernel::conv_residual,
            (true, false) => fused::conv_residual,
            (false, _) => regions::conv_residual,
        };
        let [residual, window] = run(self.attn.sconv_scale, &args)?;
        Ok((residual, window))
    }

    /// The MLP output's convolution added to `residual`, in the layer's `dtype`: the visit's
    /// output and the convolution's padded input window.
    fn conv_next(
        &self,
        fuse: Fuse,
        m: &Array,
        w: &Array,
        state: &Array,
        residual: &Array,
        dtype: Dtype,
    ) -> Result<(Array, Array)> {
        let run: fn(f32, Dtype, &[&Array]) -> Result<[Array; 2]> = match (
            fuse.compiled,
            fuse.kernels && conv_kernel::enabled() && m.shape()[0] == 1,
        ) {
            (true, true) => conv_kernel::conv_next,
            (true, false) => fused::conv_next,
            (false, _) => regions::conv_next,
        };
        let [next, window] = run(self.attn.sconv_scale, dtype, &[m, w, state, residual])?;
        Ok((next, window))
    }

    /// One visit: `h` is the partial block sum `[B, L, H]`; `blocks` the completed blocks, extended
    /// at a block boundary; `bank` the previous loop pass's messages.
    fn forward(
        &self,
        cx: &Ctx<'_>,
        h: &Array,
        blocks: &mut Blocks,
        cache: &mut VisitCache,
        bank: Option<&Bank>,
    ) -> Result<Array> {
        let args = cx.args;
        let dtype = h.dtype();
        let (b, length, hidden) = (h.shape()[0], h.shape()[1], h.shape()[2]);
        let taps = args.sconv_kernel_size;
        // The compiled regions (`fused.rs`) serve decode-sized inputs and a full prefill chunk; the
        // kernels, decode-sized ones only.
        let fuse = Fuse::of(length as usize);
        let mix_msgs = |x: &Array, message: &Array, down: &Array, gain_forget: &Array| {
            let run = if fuse.compiled {
                fused::mix_messages
            } else {
                mix_messages
            };
            run(x, message, down, gain_forget, cx.round_loop_mix)
        };
        let widths = [self.attn.dkv, self.attn.dkv, hidden, hidden];
        let mut states = Vec::with_capacity(4);
        for (slot, width) in widths.into_iter().enumerate() {
            states.push(match &cache.conv[slot] {
                Some(s) => s.clone(),
                None => mlx_rs::ops::zeros::<f32>(&[b, taps as i32 - 1, width])?,
            });
        }
        let tau = self.attn.log_tau(cache.kv.offset(), length as usize)?;
        let messages = match (bank, &self.loop_ctl) {
            (Some(bk), Some(ctl)) => Some(ctl.message.mix(&bk.blocks, &bk.partial_n, fuse)?),
            (Some(_), None) => bail!(
                "layer {} got a message bank but is not in the loop core",
                self.idx
            ),
            (None, _) => None,
        };
        if let Some(m) = &messages {
            profile::mark("loop message bank mix", &[m])?;
        }
        let norm = |x: &Array, w: &NormWeight| -> Result<Array> {
            Ok(
                mlx_rs::fast::rms_norm(x, Some(w.for_input(x)), args.rms_norm_eps)?
                    .as_dtype(dtype)?,
            )
        };

        // -- the inputs of attention --
        // The partial sum at unit RMS, which a block boundary adds to the blocks.
        let h_n: Option<Array>;
        let (mut xq, mut xk, mut xv);
        // The attention-input mix as it came out (`[B, L, Qx, H]`), which the loop kernel reads.
        let mut attn_mixed: Option<Array> = None;
        if self.idx == 0 {
            h_n = if self.is_boundary {
                Some(unit_rms(&h.as_dtype(Dtype::Float32)?)?)
            } else {
                None
            };
            (xq, xk, xv) = (h.clone(), h.clone(), h.clone());
        } else {
            let (mixed, normed) = self
                .attn_input
                .as_ref()
                .ok_or_else(|| anyhow!("layer {} has no attn_input", self.idx))?
                .mix_partial(blocks, h, self.is_boundary, fuse)?;
            h_n = normed;
            xq = mixed.try_index((.., .., 0))?;
            if self.sliding {
                (xk, xv) = (xq.clone(), xq.clone());
            } else {
                xk = mixed.try_index((.., .., 1))?;
                xv = mixed.try_index((.., .., 2))?;
            }
            attn_mixed = Some(mixed);
        }
        profile::mark("attn_input mix", &[&xq, &xk, &xv])?;
        if let (Some(m), Some(ctl)) = (&messages, &self.loop_ctl) {
            let (down, gain_forget) = (ctl.down.try_index(..3)?, ctl.gain_forget.try_index(..3)?);
            let by_kernel = match &attn_mixed {
                Some(mx)
                    if fuse.kernels
                        && loop_kernel::enabled()
                        && loop_kernel::serves(mx, m, 3, 0, &down, &gain_forget) =>
                {
                    Some(loop_kernel::mix_messages(
                        mx,
                        m,
                        3,
                        0,
                        &down,
                        &gain_forget,
                        cx.round_loop_mix,
                    )?)
                }
                _ => None,
            };
            let mixed = match by_kernel {
                Some(mixed) => mixed,
                None => {
                    let x = mlx_rs::ops::stack(&[&xq, &xk, &xv], 0)?;
                    let message = mlx_rs::ops::transpose_axes(
                        &m.try_index((.., .., ..3, ..))?,
                        &[2, 0, 1, 3],
                    )?;
                    mix_msgs(&x, &message, &down, &gain_forget)?
                }
            };
            (xq, xk, xv) = (
                mixed.try_index(0)?,
                mixed.try_index(1)?,
                mixed.try_index(2)?,
            );
            profile::mark("loop message mix (attn)", &[&xq, &xk, &xv])?;
        }
        let (nq, nk, nv) = match &self.norms {
            Norms::Local { attn_norm } if messages.is_none() => (norm(&xq, attn_norm)?, None, None),
            Norms::Local { attn_norm } => (
                norm(&xq, attn_norm)?,
                Some(norm(&xk, attn_norm)?),
                Some(norm(&xv, attn_norm)?),
            ),
            Norms::Global { q, k, v } => (norm(&xq, q)?, Some(norm(&xk, k)?), Some(norm(&xv, v)?)),
        };
        if profile::active() {
            let outs: Vec<&Array> = [Some(&nq), nk.as_ref(), nv.as_ref()]
                .into_iter()
                .flatten()
                .collect();
            profile::mark("attn input norms", &outs)?;
        }

        // -- attention --
        let p = self.attn.project(
            &nq,
            nk.as_ref(),
            nv.as_ref(),
            &states[0],
            &states[1],
            tau.as_ref(),
            fuse,
        )?;
        let out = self.attn.attend(&p, &mut cache.kv)?;
        profile::mark("attention (kv + sdpa)", &[&out])?;
        if self.is_boundary {
            blocks.push(h_n.ok_or_else(|| anyhow!("layer {} kept no partial sum", self.idx))?);
        }

        // -- the residual and the MLP --
        let a = self.attn.output(&out, &p.gate, fuse)?;
        profile::mark("attn gate + o_proj", &[&a])?;
        let (residual, attn_window) = self.conv_residual(
            fuse,
            &a,
            &self.attn_conv,
            &states[2],
            (!self.is_boundary).then_some(h),
        )?;
        profile::mark("attn conv + residual", &[&residual, &attn_window])?;
        let mlp_mixed = self
            .mlp_input
            .mix_partial(blocks, &residual, false, fuse)?
            .0;
        let mut y = mlp_mixed.try_index((.., .., 0))?;
        profile::mark("mlp_input mix", &[&y])?;
        if let (Some(m), Some(ctl)) = (&messages, &self.loop_ctl) {
            let (down, gain_forget) = (ctl.down.try_index(3..)?, ctl.gain_forget.try_index(3..)?);
            let mixed = if fuse.kernels
                && loop_kernel::enabled()
                && loop_kernel::serves(&mlp_mixed, m, 1, 3, &down, &gain_forget)
            {
                loop_kernel::mix_messages(
                    &mlp_mixed,
                    m,
                    1,
                    3,
                    &down,
                    &gain_forget,
                    cx.round_loop_mix,
                )?
            } else {
                let message = mlx_rs::ops::expand_dims(&m.try_index((.., .., 3))?, 0)?;
                mix_msgs(
                    &mlx_rs::ops::expand_dims(&y, 0)?,
                    &message,
                    &down,
                    &gain_forget,
                )?
            };
            y = mixed.try_index(0)?;
            profile::mark("loop message mix (mlp)", &[&y])?;
        }
        let m = self.mlp.forward(&norm(&y, &self.mlp_norm)?)?;
        let (next, mlp_window) =
            self.conv_next(fuse, &m, &self.mlp_conv, &states[3], &residual, dtype)?;
        profile::mark("mlp conv + residual", &[&next, &mlp_window])?;

        cache.conv = [
            Some(next_conv_state(&p.k_window, taps)?),
            Some(next_conv_state(&p.v_window, taps)?),
            Some(next_conv_state(&attn_window, taps)?),
            Some(next_conv_state(&mlp_window, taps)?),
        ];
        if profile::active() {
            let outs: Vec<&Array> = cache.conv.iter().flatten().collect();
            profile::mark("conv state cuts", &outs)?;
        }
        cache.windows = cx.keep_windows.then(|| ConvWindows {
            arrays: [p.k_window, p.v_window, attn_window, mlp_window],
            rows: length as usize,
            keep: taps - 1,
        });
        Ok(next)
    }
}

// ---- cache -----------------------------------------------------------------------------------

lumen_flags::flag! {
    /// Keep on a sliding-window layer visit only the keys and values a later query can still
    /// read (the window less one, and room to grow), where the cache would otherwise keep every
    /// token of the sequence. Forty of the 48 visits of a token are sliding-window ones: they hold
    /// 160 of the 192 KiB a token costs and read the last 1,024 keys of them. The global layers'
    /// caches, the logits and the retained conversation are the same either way, to the bit; a
    /// rewind point carries the window rows it needs. `=0` keeps every token of every visit.
    pub(crate) window_kv {
        env: "LUMEN_INKLING2_WINDOW_KV",
        default: true,
        kind: Optimization,
    }
}

/// What one layer visit keeps between calls.
struct VisitCache {
    kv: VisitKv,
    /// The `taps - 1` rows before the next chunk: k, v, the attention output and the MLP output.
    /// `None` is zeros.
    conv: [Option<Array>; 4],
    /// The last pass's whole convolution inputs, when it was asked to keep them.
    windows: Option<ConvWindows>,
}

/// The padded inputs of a visit's four short convolutions for one pass of `rows` tokens: the
/// `keep` rows of state before the pass, then the pass's own rows. The state after the first `n`
/// of the pass's tokens is `keep` rows from row `n`.
struct ConvWindows {
    arrays: [Array; 4],
    rows: usize,
    keep: usize,
}

/// What a sequence's caches cannot be cut back to ([`Inkling2Cache::rewind_point`]) at one point of
/// it: the convolution states of every layer visit, which are overwritten as the sequence goes
/// on, and the rows of the sliding-window visits' KV caches that a later query can still read,
/// which a window cache lets go of as it goes on. A global layer's KV cache only appends and is
/// cut back to any length, so a point to go back to has to be recorded when the sequence is
/// there.
pub struct RewindPoint {
    len: usize,
    conv: Vec<[Option<Array>; 4]>,
    /// Per visit; `None` for a visit that keeps every token (or holds none).
    windows: Vec<Option<KvWindow>>,
}

/// Image features to put in place of some of a prompt's token embeddings (`embed_inputs` of the
/// reference: `embeds[mask] = features[cumsum(mask) - 1]`, the features cast to the embedding's
/// dtype and not normalized).
///
/// `slots` is indexed by a token's position in the prompt the cache is being filled with, so a
/// prompt fed in chunks passes the same value with each of them: a slot of `-1` is a plain token,
/// any other is the row of `features` (`[rows, hidden]`) that stands in for that position.
pub struct ImageRows {
    slots: Vec<i32>,
    features: Array,
}

impl ImageRows {
    pub fn new(slots: Vec<i32>, features: Array) -> Result<Self> {
        ensure!(
            features.ndim() == 2,
            "image features are {:?}, expected [rows, hidden]",
            features.shape()
        );
        let rows = features.shape()[0];
        if let Some(bad) = slots.iter().find(|&&s| s < -1 || s >= rows) {
            bail!("an image slot of {bad} with {rows} feature rows");
        }
        Ok(Self { slots, features })
    }

    /// `h` (`[1, L, hidden]`, the embeddings of the tokens at `start..start + L`) with the image
    /// positions replaced.
    fn splice(&self, h: &Array, start: usize) -> Result<Array> {
        let len = h.shape()[1] as usize;
        ensure!(
            start + len <= self.slots.len(),
            "the image slots cover {} tokens, the pass feeds positions {start}..{}",
            self.slots.len(),
            start + len
        );
        ensure!(
            self.features.shape()[1] == h.shape()[2],
            "image features are {} wide, the embeddings {}",
            self.features.shape()[1],
            h.shape()[2]
        );
        let window = &self.slots[start..start + len];
        if window.iter().all(|&s| s < 0) {
            return Ok(h.clone());
        }
        let rows: Vec<i32> = window.iter().map(|&s| s.max(0)).collect();
        let mask: Vec<bool> = window.iter().map(|&s| s >= 0).collect();
        let picked = mlx_rs::ops::expand_dims(
            take_axis(&self.features, Array::from_slice(&rows, &[len as i32]), 0)?
                .as_dtype(h.dtype())?,
            0,
        )?;
        let mask = Array::from_slice(&mask, &[1, len as i32, 1]);
        Ok(mlx_rs::ops::select(&mask, &picked, h)?)
    }
}

/// One entry per layer visit (`TextArgs::layer_schedule`): a layer in the loop core has one for
/// each pass.
pub struct Inkling2Cache {
    visits: Vec<VisitCache>,
}

impl Inkling2Cache {
    /// Tokens held.
    pub fn len(&self) -> usize {
        self.visits.first().map_or(0, |v| v.kv.offset())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The tokens each layer visit's KV cache holds right now: the sequence's length on a visit
    /// that keeps all of it, fewer on a sliding-window one.
    #[cfg(test)]
    pub(super) fn rows_held(&self) -> Result<Vec<usize>> {
        self.visits.iter().map(|v| v.kv.rows()).collect()
    }

    /// Bytes the KV caches of all layer visits hold for the tokens seen so far (keys and values,
    /// not the padding the cache keeps for growth; the convolution states are a constant few KB
    /// per visit and not counted).
    pub fn kv_bytes(&self) -> Result<usize> {
        let mut total = 0;
        for visit in &self.visits {
            total += visit.kv.bytes()?;
        }
        Ok(total)
    }

    /// The state to go back to this length with [`Self::rewind`]: the convolution states of
    /// every layer visit and the window rows of the sliding-window ones, which are views of the
    /// buffers the cache holds now (nothing is copied; the buffers stay alive as long as the
    /// point does). Evaluated here, so what is kept is the small state and not the graph that
    /// made it.
    pub fn rewind_point(&self) -> Result<RewindPoint> {
        let conv: Vec<[Option<Array>; 4]> = self.visits.iter().map(|v| v.conv.clone()).collect();
        let windows = self
            .visits
            .iter()
            .map(|v| v.kv.window())
            .collect::<Result<Vec<Option<KvWindow>>>>()?;
        mlx_rs::transforms::eval(
            conv.iter()
                .flatten()
                .flatten()
                .chain(windows.iter().flatten().flat_map(KvWindow::arrays)),
        )?;
        Ok(RewindPoint {
            len: self.len(),
            conv,
            windows,
        })
    }

    /// Goes back to the length `point` was taken at, `len`: a visit that keeps every token drops
    /// what is past it (it only ever appends), a sliding-window one takes the rows `point` kept
    /// (the cache has let go of the older ones by now), and the convolution states are the
    /// ones `point` was taken with. The cache cannot be longer than `len` already: it goes back,
    /// not forward.
    pub fn rewind(&mut self, len: usize, point: &RewindPoint) -> Result<()> {
        ensure!(
            point.conv.len() == self.visits.len() && point.windows.len() == self.visits.len(),
            "the rewind point has {} entries, the cache {}",
            point.conv.len(),
            self.visits.len()
        );
        ensure!(
            point.len == len,
            "the rewind point was taken at {} tokens, not {len}",
            point.len
        );
        ensure!(
            len <= self.len(),
            "the cache holds {} tokens, fewer than the {len} to go back to",
            self.len()
        );
        for ((visit, states), window) in self.visits.iter_mut().zip(&point.conv).zip(&point.windows)
        {
            visit.kv.rewind_to(len, window.as_ref())?;
            visit.conv = states.clone();
            visit.windows = None;
        }
        Ok(())
    }

    /// Takes back the last `rejected` tokens of the last pass, which must have kept its windows
    /// (`keep_windows`, as [`Inkling2Model::verify`] does): the KV caches drop them and each
    /// convolution state becomes the one after the pass's first `rows - rejected` tokens, cut
    /// from the windows. Leaves the caches as if only the kept tokens had been fed (the same
    /// states, to rounding: the windows are the very values the pass computed).
    pub fn rollback(&mut self, rejected: usize) -> Result<()> {
        // Every visit is checked before any is changed: a refused rollback leaves the caches as
        // they were, windows included.
        for visit in &self.visits {
            let windows = visit
                .windows
                .as_ref()
                .context("the last pass did not keep its convolution windows")?;
            ensure!(
                rejected < windows.rows,
                "rolling back {rejected} of a pass of {} tokens leaves nothing",
                windows.rows
            );
            ensure!(
                visit.kv.offset() >= rejected + visit.kv.base_offset(),
                "the cache holds {} tokens from {}, fewer than the {rejected} to take back",
                visit.kv.offset() - visit.kv.base_offset(),
                visit.kv.base_offset()
            );
        }
        for visit in &mut self.visits {
            let windows = visit
                .windows
                .take()
                .context("the last pass did not keep its convolution windows")?;
            let kept = windows.rows - rejected;
            let (from, to) = (kept as i32, (kept + windows.keep) as i32);
            let mut states: [Option<Array>; 4] = [None, None, None, None];
            for (slot, window) in windows.arrays.iter().enumerate() {
                // A small copy, so the state does not pin the pass's windows.
                states[slot] = Some(owned(&window.try_index((.., from..to, ..))?)?);
            }
            let len = visit.kv.offset();
            visit.kv.truncate_abs(len - rejected)?;
            visit.conv = states;
        }
        Ok(())
    }

    /// Evaluates the caches' arrays: the KV buffers and the convolution states. A prefill chunk
    /// ends with this, so the lazy graph of one chunk is not carried into the next.
    pub fn eval_state(&self) -> Result<()> {
        let mut pending: Vec<&Array> = Vec::new();
        for visit in &self.visits {
            pending.extend(visit.kv.arrays());
            pending.extend(visit.conv.iter().flatten());
        }
        mlx_rs::transforms::eval(pending)?;
        Ok(())
    }
}

// ---- model -----------------------------------------------------------------------------------

/// What one forward pass records besides the logits, and what it is given besides the ids.
#[derive(Default)]
struct Pass<'a> {
    /// The stream entering every visit and the final-norm output (the parity tests).
    capture: Option<&'a mut Vec<Array>>,
    /// `(ids, slots)`: for each position `k` of `ids`, the stream entering visit `ids[k]` (the
    /// final-norm output for `ids[k] == num_visits()`) goes to `slots[k]`.
    taps: Option<(&'a [usize], &'a mut Vec<Option<Array>>)>,
    images: Option<&'a ImageRows>,
    keep_windows: bool,
}

pub struct Inkling2Model {
    args: TextArgs,
    options: LoadOptions,
    embed: QEmbedding,
    embed_norm: Array,
    layers: Vec<Layer>,
    final_input: AttnResQuery,
    norm: NormWeight,
    lm_head: QLinear,
    /// `-inf` for the ids past `unpadded_vocab_size`.
    vocab_bias: Option<Array>,
    schedule: Vec<(usize, usize)>,
}

impl Inkling2Model {
    /// Loads the text model of the checkpoint in `dir`: every weight it uses is read into memory,
    /// on this thread.
    pub fn load(dir: &Path, options: LoadOptions) -> Result<Self> {
        let args = TextArgs::load(dir)?;
        // The tensors under the names below, and the quantization block that describes them: read
        // as they are in the layout this loader was written for, translated in the other.
        let checkpoint = super::layout::open_text(dir, &args)?;
        let quant = QuantTable::from_block(&checkpoint.quant_block)?;
        let schedule = args.layer_schedule()?;

        let mut bag = Bag {
            weights: checkpoint.weights,
            used: Vec::new(),
        };
        let (h, vocab) = (args.hidden_size as i32, args.vocab_size as i32);
        let embed_spec = quant.resolve("model.embed");
        ensure!(
            embed_spec.mode == QuantMode::Affine,
            "model.embed must be affine-quantized"
        );
        let (bits, group_size) = (embed_spec.bits as i32, embed_spec.group_size as i32);
        let groups = h / group_size;
        let embed = QEmbedding {
            weight: bag.get_shaped("model.embed.weight", &[vocab, h * bits / 32])?,
            scales: bag.get_shaped("model.embed.scales", &[vocab, groups])?,
            biases: bag.get_shaped("model.embed.biases", &[vocab, groups])?,
            group_size,
            bits,
        };
        let embed_norm = bag.get_shaped("model.embed_norm.weight", &[h])?;
        let layers = (0..args.num_hidden_layers)
            .map(|i| Layer::load(&mut bag, &quant, &args, i).with_context(|| format!("layer {i}")))
            .collect::<Result<Vec<_>>>()?;
        let final_input = AttnResQuery::load(&mut bag, "model.final_input.query", 1, h)?;
        let norm = NormWeight::load(&mut bag, "model.norm.weight", &[h])?;
        let lm_head = QLinear::load(&mut bag, &quant, "lm_head", vocab, h)?;
        // 0 is "not set", as in the reference.
        let vocab_bias =
            if args.unpadded_vocab_size > 0 && args.unpadded_vocab_size < args.vocab_size {
                let mut bias = vec![0.0f32; args.unpadded_vocab_size];
                bias.resize(args.vocab_size, f32::NEG_INFINITY);
                let a = Array::from_slice(&bias, &[vocab]);
                bag.used.push(a.clone());
                Some(a)
            } else {
                None
            };
        bag.materialize().context("read the weights into memory")?;
        Ok(Self {
            args,
            options,
            embed,
            embed_norm,
            layers,
            final_input,
            norm,
            lm_head,
            vocab_bias,
            schedule,
        })
    }

    pub fn args(&self) -> &TextArgs {
        &self.args
    }

    /// Layer visits per token: the length of the schedule.
    pub fn num_visits(&self) -> usize {
        self.schedule.len()
    }

    /// The cache of one sequence. The global layers' keys and values are quantized when the
    /// shared KV-quantization settings say so (`LUMEN_KV_QUANT_MODE=on`, family Inkling 2);
    /// bfloat16 otherwise.
    pub fn make_cache(&self) -> Inkling2Cache {
        self.make_cache_with(self.kv_quant())
    }

    /// What the global layers' caches are quantized with under the process environment, or
    /// `None` for bfloat16.
    pub(super) fn kv_quant(&self) -> Option<QuantSpec> {
        QuantSpec::from_env(self.args.dims(false).head_dim)
    }

    /// [`Self::make_cache`] with the global layers' quantization given.
    pub(super) fn make_cache_with(&self, quant: Option<QuantSpec>) -> Inkling2Cache {
        let windowed = window_kv::get();
        Inkling2Cache {
            visits: self
                .schedule
                .iter()
                .map(|&(idx, _)| {
                    // A query of a sliding-window layer reads the window less one rows before
                    // it, then its own pass's.
                    let window = self.layers[idx].attn.dims.window;
                    VisitCache {
                        kv: VisitKv::new(window, windowed, quant),
                        conv: [None, None, None, None],
                        windows: None,
                    }
                })
                .collect(),
        }
    }

    /// Feeds `ids` to the caches without computing logits, and evaluates the result.
    pub fn advance(&self, ids: &[u32], cache: &mut Inkling2Cache) -> Result<()> {
        self.advance_with(ids, cache, None)
    }

    /// [`Self::advance`] with image features standing in for some positions.
    pub fn advance_with(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
        images: Option<&ImageRows>,
    ) -> Result<()> {
        self.hidden(
            ids,
            cache,
            Pass {
                images,
                ..Pass::default()
            },
        )?
        .eval()?;
        cache.eval_state()
    }

    /// [`Self::advance_with`] that also returns the stream at the `tap_ids` for each fed token,
    /// `[1, L, tap_ids.len() * H]` (see [`Pass`] for what an id names), evaluated. The caches
    /// are evaluated too.
    pub fn advance_taps(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
        tap_ids: &[usize],
        images: Option<&ImageRows>,
    ) -> Result<Array> {
        let (hidden, taps) = self.run_tapped(ids, cache, tap_ids, images, false)?;
        mlx_rs::transforms::eval([&hidden, &taps])?;
        cache.eval_state()?;
        Ok(taps)
    }

    /// [`Self::forward_with`] that also returns the stream at the `tap_ids` for each fed token,
    /// `[1, L, tap_ids.len() * H]` (the taps are not cut to the last position with `last_only`).
    /// With `keep_windows` the pass keeps its convolution windows, so
    /// [`Inkling2Cache::rollback`] can take back positions of it. The graph is lazy.
    pub fn forward_taps(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
        last_only: bool,
        tap_ids: &[usize],
        images: Option<&ImageRows>,
        keep_windows: bool,
    ) -> Result<(Array, Array)> {
        let (mut hidden, taps) = self.run_tapped(ids, cache, tap_ids, images, keep_windows)?;
        if last_only {
            let len = hidden.shape()[1];
            hidden = hidden.try_index((.., (len - 1).., ..))?;
        }
        Ok((self.logits_from_hidden(&hidden)?, taps))
    }

    /// The pass that checks a block of drafted tokens: logits `[1, L, vocab]` for every position
    /// and the taps `[1, L, tap_ids.len() * H]`, with the convolution windows kept.
    pub fn verify(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
        tap_ids: &[usize],
    ) -> Result<(Array, Array)> {
        self.forward_taps(ids, cache, false, tap_ids, None, true)
    }

    fn run_tapped(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
        tap_ids: &[usize],
        images: Option<&ImageRows>,
        keep_windows: bool,
    ) -> Result<(Array, Array)> {
        ensure!(!tap_ids.is_empty(), "no tap ids");
        // Before the pass: one that fails after it has run leaves every cache advanced.
        if let Some(id) = tap_ids.iter().find(|&&id| id > self.schedule.len()) {
            bail!(
                "tap id {id} names no layer visit (0..{}) or the final norm ({})",
                self.schedule.len(),
                self.schedule.len()
            );
        }
        let mut slots: Vec<Option<Array>> = vec![None; tap_ids.len()];
        let hidden = self.hidden(
            ids,
            cache,
            Pass {
                taps: Some((tap_ids, &mut slots)),
                images,
                keep_windows,
                ..Pass::default()
            },
        )?;
        let mut rows = Vec::with_capacity(slots.len());
        for (slot, id) in slots.into_iter().zip(tap_ids) {
            rows.push(slot.with_context(|| {
                format!(
                    "tap id {id} names no layer visit (0..{}) or the final norm ({})",
                    self.schedule.len(),
                    self.schedule.len()
                )
            })?);
        }
        let taps = if rows.len() == 1 {
            rows.remove(0)
        } else {
            let refs: Vec<&Array> = rows.iter().collect();
            mlx_rs::ops::concatenate(&refs, -1)?
        };
        Ok((hidden, taps))
    }

    /// The head's output for `hidden` before the softcap and the vocabulary mask: what the draft
    /// head's logits are made of.
    pub(super) fn head_logits_raw(&self, hidden: &Array) -> Result<Array> {
        self.lm_head.apply(hidden)
    }

    /// Rows `start..end` of the LM head's weight, dequantized to float32, `[end - start, H]`.
    pub(super) fn head_rows_f32(&self, start: i32, end: i32) -> Result<Array> {
        let h = &self.lm_head;
        let rows = |a: &Array| -> Result<Array> { Ok(a.try_index(start..end)?) };
        Ok(mlx_rs::ops::dequantize(
            &rows(&h.weight)?,
            &rows(&h.scales)?,
            &rows(&h.biases)?,
            mlx_rs::ops::DequantizeOptions {
                group_size: Some(h.group_size),
                bits: Some(h.bits),
                ..Default::default()
            },
        )?
        .as_dtype(Dtype::Float32)?)
    }

    /// The embedding of each of `ids` as the stack sees it, `[1, L, H]`: looked up and
    /// normalized.
    pub(super) fn embed_tokens(&self, ids: &[u32]) -> Result<Array> {
        // The lookup does not check bounds on the GPU: an id past the table reads other memory.
        let vocab = self.args.vocab_size;
        ensure!(
            ids.iter().all(|&t| (t as usize) < vocab),
            "a token id is past the vocabulary of {vocab}"
        );
        let ids_i32: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
        let ids = Array::from_slice(&ids_i32, &[1, ids_i32.len() as i32]);
        let embedded = self.embed.lookup(&ids)?;
        Ok(mlx_rs::fast::rms_norm(
            &embedded,
            Some(&self.embed_norm),
            self.args.rms_norm_eps,
        )?)
    }

    /// Feeds `ids` in chunks of at most `chunk` tokens and returns the logits of the last one,
    /// `[1, 1, vocab]`, evaluated. Only the last chunk pays for the output layer: a chunk's
    /// activations are bounded by its length, the whole prompt's would not be.
    pub fn prefill(&self, ids: &[u32], cache: &mut Inkling2Cache, chunk: usize) -> Result<Array> {
        ensure!(!ids.is_empty(), "no token ids");
        let chunk = chunk.max(1);
        let last_start = (ids.len() - 1) / chunk * chunk;
        for piece in ids[..last_start].chunks(chunk) {
            self.advance(piece, cache)?;
        }
        let logits = self.forward(&ids[last_start..], cache, true)?;
        logits.eval()?;
        cache.eval_state()?;
        Ok(logits)
    }

    /// Logits `[1, L, vocab]` float32 for `ids`, the next tokens after `cache.len()` (or `[1, 1,
    /// vocab]` with `last_only`). The ids past `unpadded_vocab_size` are `-inf`. The graph is lazy.
    pub fn forward(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
        last_only: bool,
    ) -> Result<Array> {
        self.forward_with(ids, cache, last_only, None)
    }

    /// [`Self::forward`] with image features standing in for some positions.
    pub fn forward_with(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
        last_only: bool,
        images: Option<&ImageRows>,
    ) -> Result<Array> {
        let mut hidden = self.hidden(
            ids,
            cache,
            Pass {
                images,
                ..Pass::default()
            },
        )?;
        if last_only {
            let len = hidden.shape()[1];
            hidden = hidden.try_index((.., (len - 1).., ..))?;
        }
        self.logits_from_hidden(&hidden)
    }

    /// [`Self::forward`] with the partial block sum entering every layer visit, in order, and the
    /// final-norm output last (`num_visits() + 1` arrays of `[1, L, H]`): for the parity tests.
    pub fn forward_captured(
        &self,
        ids: &[u32],
        cache: &mut Inkling2Cache,
    ) -> Result<(Array, Vec<Array>)> {
        let mut captured = Vec::with_capacity(self.schedule.len() + 1);
        let hidden = self.hidden(
            ids,
            cache,
            Pass {
                capture: Some(&mut captured),
                ..Pass::default()
            },
        )?;
        Ok((self.logits_from_hidden(&hidden)?, captured))
    }

    fn logits_from_hidden(&self, hidden: &Array) -> Result<Array> {
        let logits = self.lm_head.apply(hidden)?.as_dtype(Dtype::Float32)?;
        // A cap of 0 is "no cap", as for the draft head; dividing by it would give NaN.
        let logits = if self.args.final_logit_softcapping > 0.0 {
            softcap(&logits, self.args.final_logit_softcapping)?
        } else {
            logits
        };
        let logits = match &self.vocab_bias {
            Some(bias) => mlx_rs::ops::add(&logits, bias)?,
            None => logits,
        };
        profile::mark("lm_head + softcap", &[&logits])?;
        Ok(logits)
    }

    fn hidden(&self, ids: &[u32], cache: &mut Inkling2Cache, mut rec: Pass<'_>) -> Result<Array> {
        ensure!(!ids.is_empty(), "no token ids");
        ensure!(
            cache.visits.len() == self.schedule.len(),
            "the cache has {} entries, the model needs one per layer visit ({})",
            cache.visits.len(),
            self.schedule.len()
        );
        profile::begin(ids.len());
        let mut h = self.embed_tokens(ids)?;
        if let Some(images) = rec.images {
            h = images.splice(&h, cache.len())?;
        }
        profile::mark("embed", &[&h])?;
        let cx = Ctx {
            args: &self.args,
            round_loop_mix: self.options.round_loop_mix,
            keep_windows: rec.keep_windows,
        };
        let core_start = self.args.loop_config.core_start;
        let mut blocks = Blocks::default();
        let mut prelude: Option<(Array, Blocks)> = None;
        let mut bank: Option<Bank> = None;
        for (visit, &(idx, pass)) in self.schedule.iter().enumerate() {
            if idx == core_start {
                match &prelude {
                    None => prelude = Some((h.clone(), blocks.clone())),
                    Some((prelude_h, prelude_blocks)) => {
                        // The next pass restarts from the prelude's output; the blocks the last
                        // pass wrote (all but the core's first, which every pass rebuilds the
                        // same) become its message bank.
                        bank = Some(Bank {
                            blocks: blocks.list[prelude_blocks.list.len() + 1..].to_vec(),
                            partial_n: unit_rms(&h.as_dtype(Dtype::Float32)?)?,
                        });
                        if let Some(bank) = &bank {
                            profile::mark("loop bank", &[&bank.partial_n])?;
                        }
                        h = prelude_h.clone();
                        blocks = prelude_blocks.clone();
                    }
                }
            }
            if let Some(captured) = rec.capture.as_deref_mut() {
                captured.push(h.clone());
            }
            if let Some((tap_ids, slots)) = rec.taps.as_mut() {
                for (k, id) in tap_ids.iter().enumerate() {
                    if *id == visit {
                        slots[k] = Some(h.clone());
                    }
                }
            }
            let active = if pass > 0 { bank.as_ref() } else { None };
            h = self.layers[idx]
                .forward(&cx, &h, &mut blocks, &mut cache.visits[visit], active)
                .with_context(|| format!("layer visit {visit} (layer {idx}, pass {pass})"))?;
            // The GPU starts on what is built while the rest of the pass is built (`early_eval.rs`);
            // the stage profile evaluates every stage itself.
            if early_eval::due(visit + 1, ids.len()) && !profile::active() {
                early_eval::start(visit + 1, &h)?;
            }
        }
        let x = self
            .final_input
            .mix(
                &blocks.list,
                &unit_rms(&h.as_dtype(Dtype::Float32)?)?,
                Fuse::PLAIN,
            )?
            .try_index((.., .., 0))?;
        let out =
            mlx_rs::fast::rms_norm(&x, Some(self.norm.for_input(&x)), self.args.rms_norm_eps)?
                .as_dtype(h.dtype())?;
        profile::mark("final mix + norm", &[&out])?;
        if let Some(captured) = rec.capture {
            captured.push(out.clone());
        }
        if let Some((tap_ids, slots)) = rec.taps.as_mut() {
            for (k, id) in tap_ids.iter().enumerate() {
                if *id == self.schedule.len() {
                    slots[k] = Some(out.clone());
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod expert_dispatch_tests {
    use super::super::expert_kernel::{
        self,
        support::{bits, indices, rows_bf16, weights},
    };
    use super::*;

    fn projection(experts: i32, outputs: i32, inputs: i32) -> ExpertProj {
        let (weight, scales) = weights(21, experts, outputs, inputs);
        ExpertProj {
            weight,
            scales,
            biases: None,
            global_scale: None,
            mode: MODE_NVFP4,
            group_size: 16,
            bits: 4,
        }
    }

    /// The experts of a verify block (two to eight rows) go to the grouped kernel when it is on and
    /// give the bits MLX's gather gives; one row, a pass MLX sorts, and the flag off stay MLX's.
    #[test]
    fn a_verify_blocks_experts_run_as_the_group_kernel_and_give_the_gathers_bits() {
        let proj = projection(64, 64, 2304);
        for rows in [2, 5, 7, 8] {
            let idx = indices(5 + rows as u64, rows, 8, 64, 0);
            let x = rows_bf16(6, &[rows, 1, 1, 2304]);
            let before = expert_kernel::launches();
            let off = expert_kernel::group::with(false, || proj.apply(&x, &idx, false)).unwrap();
            assert_eq!(
                expert_kernel::launches(),
                before,
                "{rows} rows: ran while off"
            );
            let on = proj.apply(&x, &idx, false).unwrap();
            assert_eq!(
                expert_kernel::launches(),
                before + 1,
                "{rows} rows: the experts never ran as the group kernel"
            );
            assert_eq!(bits(&off), bits(&on), "{rows} rows: a bit moved");
        }

        let before = expert_kernel::launches();
        let one = indices(9, 1, 8, 64, 0);
        proj.apply(&rows_bf16(6, &[1, 1, 1, 2304]), &one, false)
            .unwrap();
        assert_eq!(
            expert_kernel::launches(),
            before,
            "one row has nothing to share"
        );

        // A call that says its indices are sorted runs MLX's sorted kernels, whose sums differ.
        let idx = indices(7, 3, 8, 64, 0);
        proj.apply(&rows_bf16(6, &[3, 1, 1, 2304]), &idx, true)
            .unwrap();
        assert_eq!(
            expert_kernel::launches(),
            before,
            "indices called sorted are MLX's"
        );

        // A pass the model sorts (64 pairs or more, asked sorted): the pairs in order of expert, one row
        // each, MLX's sorted gather.
        let idx = indices(11, 8, 8, 64, 0);
        let mut order: Vec<u32> = idx.as_slice::<u32>().to_vec();
        order.sort_unstable();
        let sorted = Array::from_slice(&order, &[64]);
        proj.apply(&rows_bf16(6, &[64, 1, 1, 2304]), &sorted, true)
            .unwrap();
        assert_eq!(expert_kernel::launches(), before, "a sorted pass is MLX's");
    }

    /// A block the grouped kernel takes is not sorted by expert (the sort and the unsort cost kernels
    /// and MLX's sorted gather reads an expert once for every pair of it); blocks it leaves to MLX
    /// are sorted from 64 pairs on, as the reference does.
    #[test]
    fn a_block_the_group_kernel_takes_is_not_sorted() {
        let w13 = projection(64, 64, 2304);
        let w2 = projection(64, 64, 1152);
        let sorts = |rows: i32, w2: &ExpertProj| {
            let xe = rows_bf16(6, &[rows, 1, 1, 2304]);
            let inds = indices(5 + rows as u64, rows, 8, 64, 0);
            sorts_the_pairs(&w13, w2, &xe, &inds)
        };
        for rows in [2, 7] {
            assert!(
                !sorts(rows, &w2),
                "{rows} rows are under 64 pairs: never sorted"
            );
        }
        assert!(
            !sorts(8, &w2),
            "a draft block of eight rows is grouped, not sorted"
        );
        assert!(
            sorts(9, &w2),
            "nine rows are a prefill chunk: sorted as the reference does"
        );
        expert_kernel::group::with(false, || {
            assert!(
                sorts(8, &w2),
                "the flag is off: eight rows are sorted as before"
            );
            assert!(
                !sorts(7, &w2),
                "56 pairs are under 64: never sorted, flag or not"
            );
        });
        // A second projection the kernel cannot take (inputs in 512s: MLX's fast gather) keeps
        // the whole block sorted: the first projection must not skip a sort the second needs.
        let fast = projection(64, 64, 1024);
        assert!(sorts(8, &fast), "the second projection is MLX's");
    }
}

#[cfg(test)]
mod loop_columns_tests {
    use super::super::expert_kernel::support::{bits, rows_bf16};
    use super::*;

    /// A quantized projection of `outputs` x `inputs` (the weights are never evaluated by the shape
    /// tests: only their shapes matter there).
    fn shaped(outputs: i32, inputs: i32, group_size: i32, bits: i32) -> QLinear {
        let zeros = |cols: i32| Array::zeros::<u32>(&[outputs, cols]).unwrap();
        QLinear {
            weight: zeros(inputs * bits / 32),
            scales: zeros(inputs / group_size),
            biases: zeros(inputs / group_size),
            group_size,
            bits,
        }
    }

    /// The real model's projection shape: 8-bit affine, group 64, 2,304 inputs.
    fn projection(outputs: i32) -> QLinear {
        shaped(outputs, 2304, 64, 8)
    }

    /// The real model's slices of the fused projection (q 3,072 | k 1,024 | v 1,024 | tail 3,480
    /// columns of 8,600).
    fn columns(all: &QLinear) -> LoopColumns {
        LoopColumns {
            q: all.outputs(0, 3072).unwrap(),
            k: all.outputs(3072, 4096).unwrap(),
            v: all.outputs(4096, 5120).unwrap(),
            tail: all.outputs(5120, 8600).unwrap(),
        }
    }

    /// MLX cuts K of a quantized matmul whose grid of 32 x 32 tiles is at most 256 (`qmm_splitk`);
    /// the real model's slices are such grids up to 256 rows for k and v and 64 rows for q and the
    /// tail. The expected answers are worked by hand from MLX's rule, not computed by the copy.
    #[test]
    fn the_split_k_rule_is_mlxs_on_the_real_models_slices() {
        let (kv, q, tail, all) = (
            projection(1024),
            projection(3072),
            projection(3480),
            projection(8600),
        );
        assert!(kv.splits_k(256), "8 x 32 tiles: cut in two");
        assert!(!kv.splits_k(257), "9 x 32 tiles: not cut");
        assert!(q.splits_k(64) && !q.splits_k(65));
        assert!(tail.splits_k(64) && !tail.splits_k(65));
        for rows in [1, 33, 64, 256, 513, 1536] {
            assert!(!all.splits_k(rows), "the whole projection at {rows} rows");
        }
    }

    /// The rest of the rule: a cut must divide K into whole groups of at least 32 inputs, and the
    /// count is lowered until it does (33 groups of 64 inputs: two parts do not divide it, three do),
    /// and 4-bit weights of group 32 pack differently.
    #[test]
    fn the_split_k_rule_lowers_the_cut_until_it_divides_k() {
        let odd = shaped(1024, 2112, 64, 8);
        assert!(
            !odd.splits_k(256),
            "2 parts of 1,056 inputs: not whole groups of 64"
        );
        assert!(odd.splits_k(64), "8 parts asked for, 3 divide 33 groups");
        let four_bit = shaped(1024, 2304, 32, 4);
        assert!(four_bit.splits_k(256) && !four_bit.splits_k(257));
        let one_group = shaped(1024, 64, 64, 8);
        assert!(!one_group.splits_k(1), "K is one group: nothing to cut");
    }

    /// The columns serve a pass only from the row count where every slice runs the plain matmul:
    /// not a decode step, not a short tail chunk, not with the flag off.
    #[test]
    fn the_columns_serve_only_passes_of_enough_rows() {
        let cols = columns(&projection(8600));
        for rows in [1, 16, 32, 33, 64, 200, 256] {
            assert!(!cols.serves(rows), "{rows} rows keep the stack");
        }
        for rows in [257, 300, 512, 513, 4394] {
            assert!(cols.serves(rows), "{rows} rows take the columns");
        }
        slice_loop_projection::with(false, || {
            assert!(!cols.serves(512), "the flag is off");
        });
    }

    /// The real model's fused projection with random 8-bit weights, in `dtype`.
    fn real_projection(dtype: Dtype) -> QLinear {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let words: Vec<u32> = (0..8600 * 576).map(|_| next() as u32).collect();
        let mut small = |spread: f32, shift: f32| -> Array {
            let v: Vec<f32> = (0..8600 * 36)
                .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * spread + shift)
                .collect();
            Array::from_slice(&v, &[8600, 36]).as_dtype(dtype).unwrap()
        };
        QLinear {
            weight: Array::from_slice(&words, &[8600, 576]),
            scales: small(0.02, 0.02),
            biases: small(0.4, 0.0),
            group_size: 64,
            bits: 8,
        }
    }

    /// How many values of each of the four slices differ in a bit from the same columns of the
    /// stacked projection of `rows` rows (activations over a wide range of magnitudes, so that a
    /// K loop summed in another order moves bits).
    fn moved_bits(all: &QLinear, cols: &LoopColumns, rows: i32, dtype: Dtype) -> [usize; 4] {
        let x = |seed| rows_bf16(seed, &[1, rows, 2304]).as_dtype(dtype).unwrap();
        let (xq, xk, xv) = (x(1), x(2), x(3));
        let stacked = mlx_rs::ops::concatenate(&[&xq, &xk, &xv], 0).unwrap();
        let parts = mlx_rs::ops::split_equal(all.apply(&stacked).unwrap(), 3, 0).unwrap();
        let moved = |stack: &Array, from: i32, to: i32, slice: &QLinear, input: &Array| {
            let want = bits(&stack.try_index((.., .., from..to)).unwrap());
            let got = bits(&slice.apply(input).unwrap());
            assert_eq!(want.len(), got.len());
            want.iter().zip(&got).filter(|(a, b)| a != b).count()
        };
        [
            moved(&parts[0], 0, 3072, &cols.q, &xq),
            moved(&parts[1], 3072, 4096, &cols.k, &xk),
            moved(&parts[2], 4096, 5120, &cols.v, &xv),
            moved(&parts[0], 5120, 8600, &cols.tail, &xq),
        ]
    }

    /// On the real model's shapes and a real GPU (no checkpoint): wherever the columns serve a pass,
    /// every slice is the stacked projection's bits, in the activation dtype of the model (bfloat16)
    /// and in float32, where a K loop summed in another order shows in most values. And the test
    /// can see the hazard it guards: at 256 rows MLX cuts K of the 1,024-column k slice into two
    /// parts, and the float32 slice is not the stack's bits. If that last check ever fails, MLX no
    /// longer cuts K there and `QLinear::splits_k` is stale (only costing speed).
    #[test]
    fn the_columns_give_the_stacks_bits_on_the_real_models_shapes() {
        for dtype in [Dtype::Bfloat16, Dtype::Float32] {
            let all = real_projection(dtype);
            let cols = columns(&all);
            for rows in [257, 258, 300, 513] {
                assert!(cols.serves(rows), "{rows} rows must take the columns");
                assert_eq!(
                    moved_bits(&all, &cols, rows, dtype),
                    [0; 4],
                    "{dtype:?}, {rows} rows: a slice differs from the stack"
                );
            }
        }
        let all = real_projection(Dtype::Float32);
        let cols = columns(&all);
        assert!(!cols.serves(256));
        assert!(
            moved_bits(&all, &cols, 256, Dtype::Float32)[1] > 0,
            "256 rows: the k slice, cut along K by MLX, should not be the stack's bits"
        );
    }
}

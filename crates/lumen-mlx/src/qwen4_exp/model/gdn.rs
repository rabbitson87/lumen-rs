//! The gated-delta mixer of a one-row decode step as four Metal kernels and the out-projection.
//!
//! Composed from MLX ops a linear-attention layer is 29 dispatches in a dependent chain: four
//! quantized in-projections, a concat and a copy for the convolution window, the convolution and
//! its SiLU, the q/k `l2norm` (five ops each), a scale, the two gates, the recurrence, the gated
//! RMS norm (three ops) and the out-projection. Each is a few microseconds of GPU time on a few
//! megabytes: launch latency, not bandwidth.
//!
//! 1. `inproj`: the four in-projections (`qkv`, `z`, `b`, `a`) as one launch of `qmv_fast` rows
//!    (16 values a lane, blocks of 512; a row's bits depend on its own lanes, so rows of different
//!    projections can share a launch). They all read the same activation.
//! 2. `prework`: the convolution over `[state; qkv]` (taps added in order), its SiLU, the q/k
//!    `l2norm` as MLX's `sum` reduces it (`row_reduce_looped`: a lane adds four squares in order,
//!    `simd_sum` adds the lanes), the q scale, the new convolution state and the two gates. A
//!    threadgroup is one head.
//! 3. the recurrence, [`gated_delta_step_kernel`], unchanged.
//! 4. `gate`: `rms_norm(y) * sigmoid(z)`, one threadgroup a head, reduced as `rms_single_row` is.
//!
//! The out-projection stays a composed matvec. Every step is MLX's own arithmetic, transcribed from
//! the pinned `quantized.h`, `reduce_row.h`, `unary_ops.h` and `rms_norm.metal`, so the outputs
//! equal the composed ops in every bit; the tests compare them. That is why the flag is an
//! `Optimization`. One decode row only (MLX runs more rows as `qmv_wide` on this GPU generation,
//! and the verify path's two-row bookkeeping is the ops'), of the shapes [`plan`] states.

use std::cell::OnceCell;

use anyhow::{Result, anyhow};
use mlx_rs::{Array, Dtype};

use super::kernel::{Launch, SIGMOID, biases, constant, floats, launch, output, reads};
use super::{Gdn, GdnDims, GdnState};
use crate::gemma4_norm_kernels::ROW_INV_RMS;
use crate::metal_kernel::MetalKernel;
use crate::native_qmv::QMV_F32;
use crate::native_ssm::gated_delta_step_kernel;
use crate::qwen3_5_moe::ResolvedLinear;

lumen_flags::flag! {
    /// Run the gated-delta mixer of a one-row decode step (the four in-projections, the
    /// convolution, its SiLU, the q/k norms, the gates and the output norm and gate) as four Metal
    /// kernels around the recurrence instead of 29 MLX dispatches. Bit for bit what the composed
    /// ops give: the kernels are MLX's own `qmv_fast`, `sum`, `rms_norm` and unary arithmetic,
    /// transcribed. Decode steps of one row only; a prefill chunk or a verify block keeps the
    /// composed ops. `0` restores them.
    pub(crate) gdn_kernels {
        env: "LUMEN_QWEN4_GDN_KERNELS",
        default: true,
        kind: Optimization,
    }
}

/// The head width the `prework` and `gate` kernels are written for: four channels a lane over one
/// simdgroup, as MLX's `sum` and `rms_single_row` take a row of 128.
const HEAD: i32 = 128;
/// Threads of an `inproj` threadgroup: two simdgroups of four rows each, as `qmv_fast` lays them out.
const INPROJ_THREADS: i32 = 64;
const INPROJ_ROWS: i32 = 8;
/// Threads of a `gate` threadgroup: one simdgroup, as `rms_single_row` launches a row of 128.
const GATE_THREADS: i32 = 32;

/// The four in-projections of one activation, `qmv_fast` for each: threadgroup `t` takes rows
/// `8t .. 8t + 8` of the concatenated outputs (`qkv`, then `z`, `b`, `a`). A simdgroup's four rows
/// never straddle two projections (each height is a multiple of 8).
const INPROJ_BODY: &str = r#"
    const int lane = thread_index_in_simdgroup;
    const int sgi = simdgroup_index_in_threadgroup;
    const int row0 = threadgroup_position_in_grid.x * 8 + sgi * 4;
    constexpr int G = K / 64;
    constexpr int WPR = K / 8;
    constexpr int BLOCKS = K / 512;
    const device uint32_t* wp;
    const device float* sc;
    const device float* bi;
    int base;
    if (row0 < NQ) {
        wp = qw; sc = qsc; bi = qbi; base = row0;
    } else if (row0 < NQ + NZ) {
        wp = zw; sc = zsc; bi = zbi; base = row0 - NQ;
    } else if (row0 < NQ + NZ + NB) {
        wp = bw; sc = bsc; bi = bbi; base = row0 - NQ - NZ;
    } else {
        wp = aw; sc = asc; bi = abi; base = row0 - NQ - NZ - NB;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = 0; blk < BLOCKS; ++blk) {
        float xt[16];
        const float sum = load_vector_f32(x + blk * 512 + lane * 16, xt);
        const int scale_at = blk * 8 + lane / 4;
        for (int r = 0; r < 4; ++r) {
            const size_t row = (size_t)(base + r);
            const device uint16_t* pw = (const device uint16_t*)(wp + row * WPR + blk * 64 + lane * 2);
            acc[r] += qdot4(pw, xt, sc[row * G + scale_at], bi[row * G + scale_at], sum);
        }
    }
    for (int r = 0; r < 4; ++r) {
        const float y = simd_sum(acc[r]);
        if (lane == 0) {
            proj[row0 + r] = y;
        }
    }
"#;

/// A threadgroup is one head of the convolution output: rows `0..NK` are q, `NK..2NK` k and the
/// rest v, a thread a channel. The window sum adds the taps in order (the state's rows, then the
/// new row), SiLU is `x * sigmoid(x)` with MLX's sigmoid, and q and k are `l2norm`ed: the
/// squares are rounded before they are added (MLX squares in one kernel and sums in another), a
/// lane adds four of them in order, `simd_sum` adds the lanes, `rsqrt(sum + 1e-6)` scales the
/// channel, and q is then scaled by `qscale`. The gates are the compiled `compute_g`'s.
const PREWORK_BODY: &str = r#"
    const uint d = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.x;
    constexpr uint nk = NK;
    constexpr uint nv = NV;
    constexpr uint dn = HEAD;
    constexpr uint key_dim = nk * dn;
    constexpr uint conv_dim = 2u * key_dim + nv * dn;
    threadgroup float sh[HEAD];
    threadgroup float inv_norm[1];
    uint region;
    uint head;
    uint ch_base;
    if (row < nk) {
        region = 0u; head = row; ch_base = head * dn;
    } else if (row < 2u * nk) {
        region = 1u; head = row - nk; ch_base = key_dim + head * dn;
    } else {
        region = 2u; head = row - 2u * nk; ch_base = 2u * key_dim + head * dn;
    }
    const uint c = ch_base + d;

    float acc = 0.0f;
    for (uint k = 0u; k + 1u < (uint)TAPS; ++k) {
        acc += conv_state[k * conv_dim + c] * float(conv_w[c * (uint)TAPS + k]);
    }
    acc += proj[c] * float(conv_w[c * (uint)TAPS + (uint)TAPS - 1u]);
    for (uint j = 0u; j + 1u < (uint)TAPS; ++j) {
        new_state[j * conv_dim + c] = (j + 2u < (uint)TAPS) ? conv_state[(j + 1u) * conv_dim + c] : proj[c];
    }

    if (region == 2u && d == 0u) {
        const float bv = proj[OFF_B + head];
        const float ey = 1.0f / (1.0f + metal::precise::exp(metal::abs(bv)));
        beta[head] = (bv < 0.0f) ? ey : 1.0f - ey;
        const float xg = proj[OFF_A + head] + float(dt_bias[head]);
        const float hi = metal::max(xg, 0.0f);
        const float lo = metal::min(xg, 0.0f);
        const float softplus = (lo == -INFINITY || hi == INFINITY) ? hi : (hi + log1p(metal::exp(lo - hi)));
        const float decay = metal::precise::exp(float(a_log[head])) * softplus;
        g[head] = metal::precise::exp(-decay);
    }

    const float s = acc * mlx_sigmoid(acc);
    if (region == 2u) {
        out_v[head * dn + d] = s;
        return;
    }
    sh[d] = s;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (d < 32u) {
        float part = 0.0f;
        {
#pragma METAL fp contract(off)
            for (uint i = 0u; i < 4u; ++i) {
                const float v = sh[d * 4u + i];
                part += v * v;
            }
        }
        const float total = simd_sum(part);
        if (d == 0u) {
            inv_norm[0] = metal::precise::rsqrt(total + 1e-6f);
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float y = s * inv_norm[0];
    if (region == 0u) {
        out_q[head * dn + d] = y * qscale[0];
    } else {
        out_k[head * dn + d] = y;
    }
"#;

/// `rms_norm(y) * sigmoid(z)` of one head per threadgroup: the norm reduced as `rms_single_row`
/// does a row of `DV` (a lane takes four channels, `row_inv_rms` adds the lanes), scaled by the
/// weight as `w * (x * inv)`, rounded, then multiplied by the sigmoid of the gate.
const GATE_BODY: &str = r#"
    constexpr int N = 4;
    const uint row = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint axis_size = DV;
    const bool live = lid * N < axis_size;
    const size_t at = size_t(row) * axis_size + lid * N;
    threadgroup float sums[32];
    threadgroup float inv[1];
    float t[N];
    float acc = 0;
    for (int i = 0; i < N; i++) {
        t[i] = live ? y[at + i] : 0.0f;
        acc += t[i] * t[i];
    }
    const float r = row_inv_rms(acc, lane, sg, axis_size, eps[0], sums, inv);
    if (live) {
        for (int i = 0; i < N; i++) {
            const float normed = float(w[lid * N + i]) * (t[i] * r);
            gated[at + i] = normed * mlx_sigmoid(proj[OFF_Z + at + i]);
        }
    }
"#;

thread_local! {
    /// MLX keeps one stream per thread and the engine decodes on one thread, so each kernel is
    /// built once per thread rather than per call.
    static INPROJ: OnceCell<MetalKernel> = const { OnceCell::new() };
    static PREWORK: OnceCell<MetalKernel> = const { OnceCell::new() };
    static GATE: OnceCell<MetalKernel> = const { OnceCell::new() };
}

#[cfg(test)]
thread_local! {
    static LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many steps the kernels have served on this thread: a test's check that they ran.
#[cfg(test)]
pub(super) fn launches() -> usize {
    LAUNCHES.with(std::cell::Cell::get)
}

/// The four in-projections and the width they read.
struct Plan<'a> {
    qkv: &'a ResolvedLinear,
    z: &'a ResolvedLinear,
    b: &'a ResolvedLinear,
    a: &'a ResolvedLinear,
    hidden: i32,
}

/// The kernels' plan for a gated-delta layer applied to `x` (`[1, 1, hidden]` f32) with state
/// `st`, or `None` where the composed ops must run: more than one row, projections that are not
/// the shape and type the transcribed matvecs read, heads that are not 128 wide, or a state that is
/// not the one a decode step carries.
///
/// * every in-projection is `qmv_fast` when `hidden` is a multiple of 512 and each height of 8
///   (a height that is not takes `qmv`, which the kernel does not transcribe).
/// * the norm kernels take a head of 128: a lane sums four channels.
/// * the q/k norm is MLX's `row_reduce_looped`, which MLX picks for fewer than 32 rows (the key
///   heads); from 32 rows it runs `row_reduce_simple` (`reduce.cpp`), another order of sums.
/// * the convolution window is four taps, the width the tests compare against MLX's.
fn plan<'a>(w: &'a Gdn, x: &Array, st: &GdnState, d: &GdnDims) -> Option<Plan<'a>> {
    let hidden = *x.shape().last()?;
    if x.dtype() != Dtype::Float32 || x.shape() != [1, 1, hidden] {
        return None;
    }
    let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
    let shape_ok = d.dk == HEAD
        && d.dv == HEAD
        && (1..32).contains(&d.nk)
        && d.nv % d.nk == 0
        && d.taps == 4
        && hidden % 512 == 0
        && conv_dim % 8 == 0
        && value_dim % 8 == 0
        && d.nv % 8 == 0
        && floats(&w.conv1d_weight, &[conv_dim, d.taps, 1])
        && floats(&w.a_log, &[d.nv])
        && floats(&w.dt_bias, &[d.nv])
        && floats(&w.norm_weight, &[d.dv])
        && st
            .conv
            .as_ref()
            .is_none_or(|c| c.dtype() == Dtype::Float32 && c.shape() == [1, d.taps - 1, conv_dim])
        && st
            .state
            .as_ref()
            .is_none_or(|s| s.dtype() == Dtype::Float32 && s.shape() == [1, d.nv, d.dv, d.dk]);
    if !shape_ok {
        return None;
    }
    Some(Plan {
        qkv: reads(&w.in_proj_qkv, conv_dim, hidden)?,
        z: reads(&w.in_proj_z, value_dim, hidden)?,
        b: reads(&w.in_proj_b, d.nv, hidden)?,
        a: reads(&w.in_proj_a, d.nv, hidden)?,
        hidden,
    })
}

fn header() -> String {
    format!("{QMV_F32}{ROW_INV_RMS}{SIGMOID}")
}

/// The mixer of one decode row `x` (`[1, 1, hidden]`) through layer `w`, advancing the state `st`:
/// its output `[1, 1, hidden]`, equal in every bit to [`super::gdn_ops`]; `None` where the ops must
/// run (see [`plan`]), with `st` untouched.
pub(super) fn decode(w: &Gdn, x: &Array, st: &mut GdnState, d: &GdnDims) -> Result<Option<Array>> {
    if !gdn_kernels::get() {
        return Ok(None);
    }
    let Some(p) = plan(w, x, st, d) else {
        return Ok(None);
    };
    #[cfg(test)]
    LAUNCHES.with(|n| n.set(n.get() + 1));
    let (nk, nv, dk, dv, taps) = (d.nk, d.nv, d.dk, d.dv, d.taps);
    let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
    let rows = conv_dim + value_dim + 2 * nv;
    let f32s = |shape: &[i32]| output(shape, Dtype::Float32);

    let [proj]: [Array; 1] = launch(
        &INPROJ,
        || {
            MetalKernel::new_with_header(
                "qwen4_gdn_inproj",
                &[
                    "x", "qw", "qsc", "qbi", "zw", "zsc", "zbi", "bw", "bsc", "bbi", "aw", "asc",
                    "abi",
                ],
                &["proj"],
                &header(),
                INPROJ_BODY,
                /* ensure_row_contiguous */ true,
                /* atomic_outputs */ false,
            )
        },
        &[
            x,
            &p.qkv.weight,
            &p.qkv.scales,
            biases(p.qkv)?,
            &p.z.weight,
            &p.z.scales,
            biases(p.z)?,
            &p.b.weight,
            &p.b.scales,
            biases(p.b)?,
            &p.a.weight,
            &p.a.scales,
            biases(p.a)?,
        ],
        Launch {
            outputs: &[f32s(&[rows])],
            ints: &[
                ("K", p.hidden),
                ("NQ", conv_dim),
                ("NZ", value_dim),
                ("NB", nv),
            ],
            threads: INPROJ_THREADS,
            groups: rows / INPROJ_ROWS,
        },
    )?
    .try_into()
    .map_err(|_| {
        anyhow!("the gated-delta in-projection kernel returned the wrong number of outputs")
    })?;

    let conv_state = match &st.conv {
        Some(c) => c.clone(),
        None => mlx_rs::ops::zeros_dtype(&[1, taps - 1, conv_dim], Dtype::Float32)?,
    };
    let state_in = match &st.state {
        Some(s) => s.clone(),
        None => mlx_rs::ops::zeros_dtype(&[1, nv, dv, dk], Dtype::Float32)?,
    };
    let qscale = constant((dk as f32).powf(-0.5));
    let [q, k, v, new_conv, beta, g]: [Array; 6] = launch(
        &PREWORK,
        || {
            MetalKernel::new_with_header(
                "qwen4_gdn_prework",
                &["proj", "conv_state", "conv_w", "a_log", "dt_bias", "qscale"],
                &["out_q", "out_k", "out_v", "new_state", "beta", "g"],
                &header(),
                PREWORK_BODY,
                true,
                false,
            )
        },
        &[
            &proj,
            &conv_state,
            &w.conv1d_weight,
            &w.a_log,
            &w.dt_bias,
            &qscale,
        ],
        Launch {
            outputs: &[
                f32s(&[1, 1, nk, dk]),
                f32s(&[1, 1, nk, dk]),
                f32s(&[1, 1, nv, dv]),
                f32s(&[1, taps - 1, conv_dim]),
                f32s(&[1, 1, nv]),
                f32s(&[1, 1, nv]),
            ],
            ints: &[
                ("NK", nk),
                ("NV", nv),
                ("HEAD", HEAD),
                ("TAPS", taps),
                ("OFF_B", conv_dim + value_dim),
                ("OFF_A", conv_dim + value_dim + nv),
            ],
            threads: HEAD,
            groups: 2 * nk + nv,
        },
    )?
    .try_into()
    .map_err(|_| anyhow!("the gated-delta prework kernel returned the wrong number of outputs"))?;

    let (y, new_state) = gated_delta_step_kernel(&q, &k, &v, &g, &beta, &state_in)?;

    let eps = constant(d.eps);
    let [gated]: [Array; 1] = launch(
        &GATE,
        || {
            MetalKernel::new_with_header(
                "qwen4_gdn_gate",
                &["y", "proj", "w", "eps"],
                &["gated"],
                &header(),
                GATE_BODY,
                true,
                false,
            )
        },
        &[&y, &proj, &w.norm_weight, &eps],
        Launch {
            outputs: &[f32s(&[1, 1, value_dim])],
            ints: &[("DV", dv), ("OFF_Z", conv_dim)],
            threads: GATE_THREADS,
            groups: nv,
        },
    )?
    .try_into()
    .map_err(|_| anyhow!("the gated-delta gate kernel returned the wrong number of outputs"))?;

    let out = w.out_proj.apply(&gated)?;
    st.conv = Some(new_conv);
    st.state = Some(new_state);
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::super::gdn_ops;
    use super::super::kernel::testing::{bf16, differing, heavy, normal, projection, scaled};
    use super::*;

    const HIDDEN: i32 = 2048;

    fn dims() -> GdnDims {
        GdnDims {
            nk: 16,
            nv: 32,
            dk: 128,
            dv: 128,
            taps: 4,
            eps: 1e-6,
        }
    }

    /// A layer of the real shapes with weights of the given spread. The small tensors are bf16, as
    /// the checkpoint stores them (the composed ops widen them with a cast, the kernels read
    /// them through an exact widening).
    fn layer(seed: u64, spread: f32) -> Gdn {
        layer_for(&dims(), seed, spread)
    }

    fn layer_for(d: &GdnDims, seed: u64, spread: f32) -> Gdn {
        let norm = mlx_rs::ops::add(bf16(&[d.dv], seed + 6, 0.2), Array::from_f32(1.0))
            .and_then(|n| n.as_dtype(Dtype::Bfloat16))
            .expect("centered norm");
        Gdn {
            in_proj_qkv: projection(d.conv_dim(), HIDDEN, seed + 1, spread),
            in_proj_z: projection(d.value_dim(), HIDDEN, seed + 2, spread),
            in_proj_b: projection(d.nv, HIDDEN, seed + 3, spread),
            in_proj_a: projection(d.nv, HIDDEN, seed + 4, spread),
            conv1d_weight: bf16(&[d.conv_dim(), d.taps, 1], seed + 5, 0.5),
            a_log: mlx_rs::ops::add(bf16(&[d.nv], seed + 7, 0.5), Array::from_f32(1.0))
                .and_then(|a| a.as_dtype(Dtype::Bfloat16))
                .expect("a_log"),
            dt_bias: bf16(&[d.nv], seed + 8, 0.7),
            norm_weight: norm,
            out_proj: projection(HIDDEN, d.value_dim(), seed + 9, spread),
        }
    }

    fn state(seed: u64, spread: f32) -> GdnState {
        state_for(&dims(), seed, spread)
    }

    fn state_for(d: &GdnDims, seed: u64, spread: f32) -> GdnState {
        GdnState {
            conv: Some(heavy(&[1, d.taps - 1, d.conv_dim()], seed, spread)),
            state: Some(scaled(heavy(&[1, d.nv, d.dv, d.dk], seed + 3, spread), 0.1)),
        }
    }

    fn input(seed: u64, spread: f32) -> Array {
        heavy(&[1, 1, HIDDEN], seed, spread)
    }

    /// `(out, conv, state)` values that differ in a bit between the composed ops and the kernels.
    fn compare(w: &Gdn, x: &Array, st: &GdnState) -> (usize, usize, usize) {
        let d = dims();
        let mut want_st = st.clone();
        let want = gdn_ops(&d, w, x, &mut want_st, None).expect("composed ops");
        let mut got_st = st.clone();
        let got = gdn_kernels::with(true, || decode(w, x, &mut got_st, &d))
            .expect("kernels run")
            .expect("the kernels serve this shape");
        (
            differing(&want, &got),
            differing(
                want_st.conv.as_ref().expect("conv"),
                got_st.conv.as_ref().expect("conv"),
            ),
            differing(
                want_st.state.as_ref().expect("state"),
                got_st.state.as_ref().expect("state"),
            ),
        )
    }

    /// The kernels equal the composed ops in every bit of the output (2,048 values), the new
    /// convolution state (24,576) and the new recurrent state (524,288), across weight spreads that
    /// drive the gates through their range and activations from near-uniform to heavy-tailed.
    #[test]
    fn the_mixer_kernels_equal_the_composed_ops_bit_for_bit() {
        let before = launches();
        let mut checked = 0;
        for (round, spread) in [0.02_f32, 0.2, 1.0].into_iter().enumerate() {
            let w = layer(100 + 20 * round as u64, spread);
            for (trial, tails) in [0.0_f32, 0.5, 1.5].into_iter().cycle().take(6).enumerate() {
                let seed = 1000 + 31 * trial as u64 + round as u64;
                let (out, conv, recurrent) =
                    compare(&w, &input(seed, tails), &state(seed + 11, tails));
                assert_eq!(
                    (out, conv, recurrent),
                    (0, 0, 0),
                    "output / conv state / recurrent state differ in a bit (weight spread \
                     {spread}, tails {tails}, trial {trial})"
                );
                checked += 1;
            }
        }
        assert_eq!(launches() - before, checked, "every step ran the kernels");
    }

    /// The first decode of a sequence has no state yet: the ops start from zeros and so do the
    /// kernels. A zero activation and a zero state are the norms' edges.
    #[test]
    fn a_fresh_and_a_zero_state_match() {
        let w = layer(300, 0.2);
        let fresh = GdnState {
            conv: None,
            state: None,
        };
        assert_eq!(compare(&w, &input(5, 0.5), &fresh), (0, 0, 0), "no state");
        let d = dims();
        let zeros = GdnState {
            conv: Some(mlx_rs::ops::zeros::<f32>(&[1, d.taps - 1, d.conv_dim()]).expect("zeros")),
            state: Some(mlx_rs::ops::zeros::<f32>(&[1, d.nv, d.dv, d.dk]).expect("zeros")),
        };
        let nothing = mlx_rs::ops::zeros::<f32>(&[1, 1, HIDDEN]).expect("zeros");
        assert_eq!(compare(&w, &nothing, &zeros), (0, 0, 0), "all zeros");
    }

    /// What the kernels do not read goes to the composed ops: two rows (a prefill chunk or a verify
    /// block), a bf16 activation, bf16 scales, a float projection, a head that is not 128 wide, a
    /// state of the wrong shape or type, key heads from 32 up (MLX reduces their norms another
    /// way), a convolution of other than four taps, and the flag off. A declined step leaves the
    /// state it was handed as it was, in every bit.
    #[test]
    fn what_the_kernels_do_not_read_is_declined() {
        let d = dims();
        let w = layer(500, 0.2);
        let st = state(9, 0.5);
        let one = input(7, 0.5);
        let serves = |w: &Gdn, x: &Array, st: &GdnState, d: &GdnDims| {
            let mut after = st.clone();
            let out = gdn_kernels::with(true, || decode(w, x, &mut after, d)).expect("no failure");
            if out.is_none() {
                for (was, now) in [(&st.conv, &after.conv), (&st.state, &after.state)] {
                    match (was, now) {
                        (Some(was), Some(now)) => {
                            assert_eq!(was.dtype(), now.dtype());
                            assert_eq!(differing(was, now), 0, "a declined step moved the state");
                        }
                        (None, None) => {}
                        _ => panic!("a declined step created or dropped a state"),
                    }
                }
            }
            out.is_some()
        };
        assert!(serves(&w, &one, &st, &d));
        assert!(
            !serves(&w, &normal(&[1, 2, HIDDEN], 3), &st, &d),
            "two rows"
        );
        assert!(
            !serves(
                &w,
                &mlx_rs::ops::reshape(&one, &[1, HIDDEN]).expect("2-d"),
                &st,
                &d
            ),
            "an activation that is not [1, 1, hidden]"
        );
        assert!(
            !serves(&w, &one.as_dtype(Dtype::Bfloat16).expect("bf16"), &st, &d),
            "a bf16 activation"
        );
        let mut narrow = layer(500, 0.2);
        if let super::super::Proj::Quant(l) = &mut narrow.in_proj_z {
            l.scales = l.scales.as_dtype(Dtype::Bfloat16).expect("bf16");
        }
        assert!(!serves(&narrow, &one, &st, &d), "bf16 scales");
        let mut dense = layer(500, 0.2);
        dense.in_proj_a = super::super::Proj::Dense(normal(&[HIDDEN, d.nv], 3));
        assert!(!serves(&dense, &one, &st, &d), "a float projection");
        let wide = GdnDims { dk: 64, ..d };
        assert!(!serves(&w, &one, &st, &wide), "a head that is not 128");
        let bad_states = [
            (
                "a recurrent state of another shape",
                GdnState {
                    conv: st.conv.clone(),
                    state: Some(normal(&[1, d.nv, d.dv, d.dk + 1], 2)),
                },
            ),
            (
                "a bf16 recurrent state",
                GdnState {
                    conv: st.conv.clone(),
                    state: st
                        .state
                        .as_ref()
                        .map(|s| s.as_dtype(Dtype::Bfloat16).expect("bf16")),
                },
            ),
            (
                "a convolution state of another width",
                GdnState {
                    conv: Some(normal(&[1, d.taps, d.conv_dim()], 2)),
                    state: st.state.clone(),
                },
            ),
            (
                "a bf16 convolution state",
                GdnState {
                    conv: st
                        .conv
                        .as_ref()
                        .map(|c| c.as_dtype(Dtype::Bfloat16).expect("bf16")),
                    state: st.state.clone(),
                },
            ),
        ];
        for (what, bad) in &bad_states {
            assert!(!serves(&w, &one, bad, &d), "{what}");
        }
        // 32 key heads and 64 value heads, and a convolution of three taps: shapes that are
        // consistent in themselves but that MLX's ops reduce in orders the kernels do not copy.
        for (what, other) in [
            (
                "32 key heads",
                GdnDims {
                    nk: 32,
                    nv: 64,
                    ..d
                },
            ),
            ("three convolution taps", GdnDims { taps: 3, ..d }),
        ] {
            let other_layer = layer_for(&other, 600, 0.2);
            let other_state = state_for(&other, 13, 0.5);
            assert!(!serves(&other_layer, &one, &other_state, &other), "{what}");
        }
        let mut unchanged = st.clone();
        let off =
            gdn_kernels::with(false, || decode(&w, &one, &mut unchanged, &d)).expect("no failure");
        assert!(off.is_none(), "the flag off");
        assert_eq!(
            differing(
                st.state.as_ref().expect("state"),
                unchanged.state.as_ref().expect("state")
            ),
            0,
            "a declined step leaves the state alone"
        );
    }
}

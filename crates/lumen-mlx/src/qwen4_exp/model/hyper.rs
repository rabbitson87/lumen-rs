//! The hyper-connection mix of a one-row decode step as three Metal kernels.
//!
//! A decoder layer mixes its `hc` residual streams into one block input twice (before the mixer and
//! before the MoE block): a group-wise RMS norm, three small quantized matvecs (the low-rank
//! `down`, the `up` back to `hc` times the width, and the `inject` gate) and the elementwise chain
//! between them. Composed from MLX ops that is 14 dispatches, 28 a layer, about a third of a decode
//! step and ~165 us each on the M3 Max against ~2 MB of weights: launch latency, not bandwidth.
//!
//! The kernels run the same arithmetic in three launches:
//!
//! 1. `norm`: the group norm and the norm weight, `(x * inv_rms) * w`, one threadgroup a stream,
//!    reduced as MLX's `rms_single_row` reduces (`gemma4_norm_kernels::ROW_INV_RMS`).
//! 2. `down`: the low-rank matvec and the inject matvec, both as `qmv_fast` (16 values a lane,
//!    blocks of 512; `hc` rows is fewer than the 8 a `qmv_fast` threadgroup takes, and MLX since
//!    v0.32.5 runs those rows as `qmv_fast` with partial rows when the width is a multiple of 512,
//!    where it ran `qmv` before), then `silu(y / hc)` and `2 * sigmoid(y / hc)` on the results.
//! 3. `up`: the matvec back up as `qmv` (the low rank is not a multiple of 512, so MLX does not take
//!    `qmv_fast`: 8 values a lane, one block of 256 per 256 of rank). A simdgroup takes the four
//!    rows that are the same column of the four streams (a row's bits depend on its own lanes, not
//!    on which simdgroup holds it), so it can finish the column: `sigmoid`, the product with the
//!    normed stream, the sum over the streams in order and the mean's multiply.
//!
//! Every step is MLX's own, transcribed from the pinned `quantized.h`, `unary_ops.h` and
//! `rms_norm.metal`, so the outputs equal the composed ops in every bit; the tests compare them.
//! That is why the flag is an `Optimization`. They serve a decode row, or a verify block of up to
//! [`MAX_ROWS`] rows while `decode_qmv_rows` is on (the composed ops then run every projection one
//! row at a time, each row the single-row matvec, and every other op of the mix is per row: the
//! kernels give each row its own threadgroups, the single row's arithmetic), of the shapes
//! [`plan`] states; a prefill chunk, a block with `decode_qmv_rows` off (MLX runs those rows as
//! `qmv_wide`, whose lane partition differs) and anything else keep the composed ops.

use std::cell::OnceCell;

use anyhow::{Result, anyhow};
use mlx_rs::{Array, Dtype};

use super::kernel::{Launch, SIGMOID, SIMD, biases, constant, launch, output, reads};
use super::{HyperConnection, Proj};
use crate::gemma4_norm_kernels::ROW_INV_RMS;
use crate::metal_kernel::MetalKernel;
use crate::native_qmv::{MAX_ROW_VECTORS, QMV_F32, decode_qmv_rows};
use crate::qwen3_5_moe::ResolvedLinear;

lumen_flags::flag! {
    /// Run the hyper-connection mix of a one-row decode step (the group norm, the three small
    /// quantized matvecs and the elementwise chain between them) as three Metal kernels instead of
    /// fourteen MLX dispatches. Bit for bit what the composed ops give: the kernels are MLX's own
    /// `rms_norm`, `qmv_fast` and `qmv` arithmetic and its sigmoid, silu and mean, transcribed.
    /// A decode step of one row and a verify block of two to four rows (while
    /// `LUMEN_NATIVE_DECODE_QMV_ROWS` is on, which makes the composed ops row-exact too); a prefill
    /// chunk keeps the composed ops. `0` restores them.
    pub(crate) hc_kernels {
        env: "LUMEN_QWEN4_HC_KERNELS",
        default: true,
        kind: Optimization,
    }
}

/// Threads of a `down` or `up` threadgroup: two simdgroups, as `qmv` lays them out.
const TG_THREADS: i32 = 64;
/// Rows of streams one mix serves: a decode step's one, or a verify block's two to four (the rows
/// `native_qmv` runs together or one at a time under `decode_qmv_rows`).
pub(super) const MAX_ROWS: i32 = MAX_ROW_VECTORS;

/// The helpers every kernel's source carries beside MLX's sigmoid: `load_vector` and `qdot` for the
/// 8-value lane of `qmv` (the 16-value lane of `qmv_fast` is `QMV_F32`).
const HELPERS: &str = r#"
inline float load_vector8(const device float* x, thread float* x_thread) {
    float sum = 0;
    for (int i = 0; i < 8; i += 4) {
        sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
        x_thread[i] = x[i];
        x_thread[i + 1] = x[i + 1] / 16.0f;
        x_thread[i + 2] = x[i + 2] / 256.0f;
        x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
    return sum;
}
inline float qdot8(const device uint16_t* ws, const thread float* x_thread, float scale, float bias, float sum) {
    float accum = 0;
    for (int i = 0; i < 2; i++) {
        accum +=
            (x_thread[4 * i] * (ws[i] & 0x000f) +
             x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
             x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
             x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
    return scale * accum + sum * bias;
}
"#;

/// `h` is `[rows * hc, D]` and `w` `[hc * D]` (row `r` of `h` is stream `r % hc`); writes
/// `normed = (h * inv_rms(row)) * w`. One threadgroup a stream of a row, a thread for each four values rounded up to a simdgroup, as `rms_single_row` launches.
/// MLX multiplies by a ones weight inside the norm first (exact), then by `w`.
const NORM_BODY: &str = r#"
    constexpr int N = 4;
    const uint row = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint axis_size = uint(h_shape[1]);
    const bool live = lid * N < axis_size;
    const size_t at = size_t(row) * axis_size + lid * N;
    const size_t wat = size_t(row % uint(HC)) * axis_size + lid * N;
    threadgroup float sums[32];
    threadgroup float inv[1];
    float t[N];
    float acc = 0;
    for (int i = 0; i < N; i++) {
        t[i] = live ? h[at + i] : 0.0f;
        acc += t[i] * t[i];
    }
    const float r = row_inv_rms(acc, lane, sg, axis_size, eps[0], sums, inv);
    if (live) {
        for (int i = 0; i < N; i++) {
            normed[at + i] = w[wat + i] * (t[i] * r);
        }
    }
"#;

/// Per row of streams, threadgroups `0 .. LOW / 8` run `qmv_fast` for the low-rank rows (two
/// simdgroups of four rows), the next one `qmv_fast` for the `HC` inject rows (a partial group of rows: a row's bits depend on
/// its own lanes only). `act` is `silu(y / HC)` for each low-rank row, `inj` is
/// `2 * sigmoid(y / HC)` for each inject row.
const DOWN_BODY: &str = r#"
    const int lane = thread_index_in_simdgroup;
    const int sgi = simdgroup_index_in_threadgroup;
    constexpr int PER_ROW = LOW / 8 + 1;
    const int rowi = threadgroup_position_in_grid.x / PER_ROW;
    const int tg = threadgroup_position_in_grid.x % PER_ROW;
    const device float* xr = x + (size_t)rowi * K;
    constexpr int G = K / 64;
    constexpr int WPR = K / 8;
    if (tg < LOW / 8) {
        const int rg = tg * 2 + sgi;
        constexpr int BLOCKS = K / 512;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int blk = 0; blk < BLOCKS; ++blk) {
            float xt[16];
            const float sum = load_vector_f32(xr + blk * 512 + lane * 16, xt);
            const int scale_at = blk * 8 + lane / 4;
            for (int r = 0; r < 4; ++r) {
                const size_t row = (size_t)rg * 4 + r;
                const device uint16_t* pw = (const device uint16_t*)(dw + row * WPR + blk * 64 + lane * 2);
                acc[r] += qdot4(pw, xt, dscale[row * G + scale_at], dbias[row * G + scale_at], sum);
            }
        }
        for (int r = 0; r < 4; ++r) {
            const float y = simd_sum(acc[r]);
            if (lane == 0) {
                const float t = y / float(HC);
                act[rowi * LOW + rg * 4 + r] = t * mlx_sigmoid(t);
            }
        }
    } else if (sgi == 0) {
        constexpr int BLOCKS = K / 512;
        float acc[HC];
        for (int r = 0; r < HC; ++r) {
            acc[r] = 0.0f;
        }
        for (int blk = 0; blk < BLOCKS; ++blk) {
            float xt[16];
            const float sum = load_vector_f32(xr + blk * 512 + lane * 16, xt);
            const int scale_at = blk * 8 + lane / 4;
            for (int r = 0; r < HC; ++r) {
                const device uint16_t* pw = (const device uint16_t*)(iw + (size_t)r * WPR + blk * 64 + lane * 2);
                acc[r] += qdot4(pw, xt, iscale[(size_t)r * G + scale_at], ibias[(size_t)r * G + scale_at], sum);
            }
        }
        for (int r = 0; r < HC; ++r) {
            const float y = simd_sum(acc[r]);
            if (lane == 0) {
                inj[rowi * HC + r] = 2.0f * mlx_sigmoid(y / float(HC));
            }
        }
    }
"#;

/// A simdgroup finishes column `j` of the mix: the `up` rows `h * D + j` of the `HC` streams as
/// `qmv` (one block of 256 per 256 of rank), then `sum_h sigmoid(y_h) * normed[h * D + j]` added in
/// stream order from zero, times `1 / HC` (MLX's mean multiplies by the reciprocal, exact for a
/// power of two). The product is rounded before it is added: MLX multiplies in one kernel and sums
/// in another.
const UP_BODY: &str = r#"
    const int lane = thread_index_in_simdgroup;
    constexpr int PER_ROW = D / 2;
    const int rowi = threadgroup_position_in_grid.x / PER_ROW;
    const int j = (threadgroup_position_in_grid.x % PER_ROW) * 2 + simdgroup_index_in_threadgroup;
    const device float* actr = act + (size_t)rowi * LOW;
    const device float* normedr = normed + (size_t)rowi * HC * D;
    constexpr int G = LOW / 64;
    constexpr int WPR = LOW / 8;
    constexpr int BLOCKS = LOW / 256;
    float acc[HC];
    for (int h = 0; h < HC; ++h) {
        acc[h] = 0.0f;
    }
    for (int blk = 0; blk < BLOCKS; ++blk) {
        float xt[8];
        const float sum = load_vector8(actr + blk * 256 + lane * 8, xt);
        const int scale_at = blk * 4 + lane / 8;
        for (int h = 0; h < HC; ++h) {
            const size_t row = (size_t)h * D + j;
            const device uint16_t* pw = (const device uint16_t*)(uw + row * WPR + blk * 32 + lane);
            acc[h] += qdot8(pw, xt, uscale[row * G + scale_at], ubias[row * G + scale_at], sum);
        }
    }
    float total = 0.0f;
    {
#pragma METAL fp contract(off)
        for (int h = 0; h < HC; ++h) {
            const float y = simd_sum(acc[h]);
            const float p = mlx_sigmoid(y) * normedr[(size_t)h * D + j];
            total = total + p;
        }
    }
    if (lane == 0) {
        mixed[(size_t)rowi * D + j] = total * (1.0f / float(HC));
    }
"#;

thread_local! {
    /// MLX keeps one stream per thread and the engine decodes on one thread, so each kernel is
    /// built once per thread rather than per call.
    static NORM: OnceCell<MetalKernel> = const { OnceCell::new() };
    static DOWN: OnceCell<MetalKernel> = const { OnceCell::new() };
    static UP: OnceCell<MetalKernel> = const { OnceCell::new() };
}

#[cfg(test)]
thread_local! {
    static LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many mixes the kernels have served on this thread: a test's check that they ran.
#[cfg(test)]
pub(super) fn launches() -> usize {
    LAUNCHES.with(std::cell::Cell::get)
}

/// The three projections of a hyper-connection and the sizes the kernels are built for.
struct Plan<'a> {
    down: &'a ResolvedLinear,
    up: &'a ResolvedLinear,
    inject: &'a ResolvedLinear,
    /// Rows of streams, streams, width and low rank.
    rows: i32,
    hc: i32,
    d: i32,
    low: i32,
}

/// The kernels' plan for a hyper-connection mixing `h` (`[1, rows, hc * d]` f32), or `None` where
/// the composed ops must run: a prefill chunk (more than [`MAX_ROWS`] rows), a block of several
/// rows while `decode_qmv_rows` is off, a block without an inject projection (the final mixer), a
/// projection that is not the shape and type the transcribed matvecs read, or a size MLX would run
/// another matvec for.
///
/// * several rows are the composed ops' own only under `decode_qmv_rows`: it runs each projection
///   one row at a time (the single-row matvec) and everything else of the mix is per row, so each
///   row of the block equals the mix of that row alone, which is what the kernels compute.
/// * `down` (`low` by `hc * d`) is `qmv_fast` when `hc * d` is a multiple of 512 and `low` of 8.
/// * `up` (`hc * d` by `low`) is `qmv` when `low` is a multiple of 256 and not of 512.
/// * `inject` (`hc` by `hc * d`) is `qmv_fast` with partial rows when `hc` is below 8 and `hc * d`
///   a multiple of 512 (MLX v0.32.5; before it, `qmv`'s first branch).
/// * `y / hc` and the mean's `1 / hc` are exact only for a power of two.
/// * four streams and a low rank of 256 are the sizes the tests compare against MLX's ops; the
///   mean over the streams and the `qmv` of `up` are other reductions at other sizes.
fn plan<'a>(hc: &'a HyperConnection, h: &Array, hcn: i32, d: i32) -> Option<Plan<'a>> {
    let inject = hc.inject.as_ref()?;
    let k = hcn * d;
    let rows = match h.shape() {
        [1, rows, width] if *width == k => *rows,
        _ => return None,
    };
    let rows_ok = rows == 1 || ((2..=MAX_ROWS).contains(&rows) && decode_qmv_rows::get());
    if h.dtype() != Dtype::Float32 || !rows_ok {
        return None;
    }
    let Proj::Quant(down) = &hc.down else {
        return None;
    };
    let low = down.weight.shape().first().copied()?;
    let shape_ok = hcn == 4
        && d % 4 == 0
        && d % 2 == 0
        && (4..=4096).contains(&d)
        && k % 512 == 0
        && low == 256
        && hc.norm_weight.dtype() == Dtype::Float32
        && hc.norm_weight.shape() == [k];
    if !shape_ok {
        return None;
    }
    Some(Plan {
        down: reads(&hc.down, low, k)?,
        up: reads(&hc.up, k, low)?,
        inject: reads(inject, hcn, k)?,
        rows,
        hc: hcn,
        d,
        low,
    })
}

fn header() -> String {
    format!("{QMV_F32}{ROW_INV_RMS}{SIGMOID}{HELPERS}")
}

/// The mix of the streams `h` (`[1, rows, hc * d]`) for hyper-connection `hc`: `(mixed, inject)` as
/// `[1, rows, d]` and `[1, rows, hc]`, equal in every bit to the composed ops; `None` where they
/// must run (see [`plan`]).
pub(super) fn mix(
    hc: &HyperConnection,
    h: &Array,
    hcn: i32,
    d: i32,
    eps: f32,
) -> Result<Option<(Array, Array)>> {
    if !hc_kernels::get() {
        return Ok(None);
    }
    let Some(p) = plan(hc, h, hcn, d) else {
        return Ok(None);
    };
    #[cfg(test)]
    LAUNCHES.with(|n| n.set(n.get() + 1));
    let k = p.hc * p.d;
    let streams = mlx_rs::ops::reshape(h, &[p.rows * p.hc, p.d])?;
    let eps = constant(eps);

    let norm_threads = (p.d / 4 + SIMD - 1) / SIMD * SIMD;
    let [normed]: [Array; 1] = launch(
        &NORM,
        || {
            MetalKernel::new_with_header(
                "qwen4_hc_norm",
                &["h", "w", "eps"],
                &["normed"],
                &header(),
                NORM_BODY,
                /* ensure_row_contiguous */ true,
                /* atomic_outputs */ false,
            )
        },
        &[&streams, &hc.norm_weight, &eps],
        Launch {
            outputs: &[output(&[p.rows * p.hc, p.d], Dtype::Float32)],
            ints: &[("HC", p.hc)],
            threads: norm_threads,
            groups: p.rows * p.hc,
        },
    )?
    .try_into()
    .map_err(|_| {
        anyhow!("the hyper-connection norm kernel returned the wrong number of outputs")
    })?;

    let [act, inject]: [Array; 2] = launch(
        &DOWN,
        || {
            MetalKernel::new_with_header(
                "qwen4_hc_down",
                &["x", "dw", "dscale", "dbias", "iw", "iscale", "ibias"],
                &["act", "inj"],
                &header(),
                DOWN_BODY,
                true,
                false,
            )
        },
        &[
            &normed,
            &p.down.weight,
            &p.down.scales,
            biases(p.down)?,
            &p.inject.weight,
            &p.inject.scales,
            biases(p.inject)?,
        ],
        Launch {
            outputs: &[
                output(&[p.rows * p.low], Dtype::Float32),
                output(&[p.rows * p.hc], Dtype::Float32),
            ],
            ints: &[("K", k), ("LOW", p.low), ("HC", p.hc)],
            threads: TG_THREADS,
            groups: p.rows * (p.low / 8 + 1),
        },
    )?
    .try_into()
    .map_err(|_| {
        anyhow!("the hyper-connection down kernel returned the wrong number of outputs")
    })?;

    let [mixed]: [Array; 1] = launch(
        &UP,
        || {
            MetalKernel::new_with_header(
                "qwen4_hc_up",
                &["act", "uw", "uscale", "ubias", "normed"],
                &["mixed"],
                &header(),
                UP_BODY,
                true,
                false,
            )
        },
        &[&act, &p.up.weight, &p.up.scales, biases(p.up)?, &normed],
        Launch {
            outputs: &[output(&[p.rows * p.d], Dtype::Float32)],
            ints: &[("LOW", p.low), ("D", p.d), ("HC", p.hc)],
            threads: TG_THREADS,
            groups: p.rows * (p.d / 2),
        },
    )?
    .try_into()
    .map_err(|_| anyhow!("the hyper-connection up kernel returned the wrong number of outputs"))?;

    Ok(Some((
        mlx_rs::ops::reshape(&mixed, &[1, p.rows, p.d])?,
        mlx_rs::ops::reshape(&inject, &[1, p.rows, p.hc])?,
    )))
}

#[cfg(test)]
mod tests {
    use super::super::hyper_mix_ops;
    use super::super::kernel::testing::{differing, heavy, normal, projection};
    use super::*;
    use crate::metal_kernel::MetalKernelConfig;
    use mlx_rs::ops::indexing::TryIndexOp;

    const HC: i32 = 4;
    const D: i32 = 2048;
    const LOW: i32 = 256;
    const EPS: f32 = 1e-6;

    fn connection(seed: u64, spread: f32) -> HyperConnection {
        let k = HC * D;
        let norm_weight = mlx_rs::ops::add(
            mlx_rs::ops::multiply(normal(&[k], seed), Array::from_f32(0.2)).expect("scaled"),
            Array::from_f32(1.0),
        )
        .expect("centered");
        HyperConnection {
            norm_weight,
            down: projection(LOW, k, seed + 1, spread),
            up: projection(k, LOW, seed + 2, spread),
            inject: Some(projection(HC, k, seed + 3, spread)),
        }
    }

    /// Streams with heavy tails: a normal times `e^(spread * normal)`.
    fn streams(seed: u64, spread: f32) -> Array {
        heavy(&[1, 1, HC * D], seed, spread)
    }

    fn compare(hc: &HyperConnection, h: &Array) -> (usize, usize) {
        let ones = mlx_rs::ops::ones::<f32>(&[D]).expect("ones");
        let (want_mixed, want_inject) =
            hyper_mix_ops(hc, h, &ones, HC, D, EPS).expect("composed ops");
        let want_inject = want_inject.expect("the composed ops' inject");
        let (got_mixed, got_inject) = hc_kernels::with(true, || mix(hc, h, HC, D, EPS))
            .expect("kernels run")
            .expect("the kernels serve this shape");
        (
            differing(&want_mixed, &got_mixed),
            differing(&want_inject, &got_inject),
        )
    }

    /// The three kernels equal the composed ops in every bit of `mixed` (2,048 values) and
    /// `inject` (4) of a decode row, across weight spreads that drive the sigmoids through their range and streams
    /// from near-uniform to heavy-tailed.
    #[test]
    fn the_mix_kernels_equal_the_composed_ops_bit_for_bit() {
        let before = launches();
        let mut checked = 0;
        for (round, spread) in [0.02_f32, 0.2, 1.0].into_iter().enumerate() {
            let hc = connection(100 + 10 * round as u64, spread);
            for (trial, tails) in [0.0_f32, 0.5, 1.5].into_iter().cycle().take(12).enumerate() {
                let h = streams(1000 + 31 * trial as u64 + round as u64, tails);
                let (mixed, inject) = compare(&hc, &h);
                assert_eq!(
                    mixed, 0,
                    "mixed differs in {mixed} of {D} values (weight spread {spread}, trial {trial})"
                );
                assert_eq!(
                    inject, 0,
                    "inject differs in {inject} of {HC} values (weight spread {spread}, trial {trial})"
                );
                checked += 1;
            }
        }
        assert_eq!(launches() - before, checked, "every mix ran the kernels");
    }

    /// `rows` rows of streams with heavy tails.
    fn block(rows: i32, seed: u64, spread: f32) -> Array {
        heavy(&[1, rows, HC * D], seed, spread)
    }

    /// A verify block (two to four rows) through the kernels equals the composed ops in every bit
    /// (`decode_qmv_rows` runs those row by row), and each row equals the mix of that row alone.
    #[test]
    fn a_verify_block_equals_the_composed_ops_and_each_row_its_own_mix() {
        let before = launches();
        let mut checked = 0;
        for (round, spread) in [0.02_f32, 0.2, 1.0].into_iter().enumerate() {
            let hc = connection(300 + 10 * round as u64, spread);
            for rows in 2..=MAX_ROWS {
                for (trial, tails) in [0.0_f32, 0.5, 1.5].into_iter().enumerate() {
                    let h = block(rows, 2000 + 53 * trial as u64 + round as u64, tails);
                    let (mixed, inject) = compare(&hc, &h);
                    assert_eq!(
                        (mixed, inject),
                        (0, 0),
                        "{rows} rows differ from the composed ops (weight spread {spread}, \
                         trial {trial})"
                    );
                    let (all_mixed, all_inject) =
                        hc_kernels::with(true, || mix(&hc, &h, HC, D, EPS))
                            .expect("kernels run")
                            .expect("the kernels serve this block");
                    for r in 0..rows {
                        let row = h.try_index((.., r..r + 1, ..)).expect("row");
                        let (one_mixed, one_inject) =
                            hc_kernels::with(true, || mix(&hc, &row, HC, D, EPS))
                                .expect("kernels run")
                                .expect("the kernels serve a row");
                        let mixed_row = all_mixed.try_index((.., r..r + 1, ..)).expect("mixed");
                        let inject_row = all_inject.try_index((.., r..r + 1, ..)).expect("inject");
                        assert_eq!(differing(&one_mixed, &mixed_row), 0, "row {r} of {rows}");
                        assert_eq!(differing(&one_inject, &inject_row), 0, "row {r} of {rows}");
                    }
                    // `compare`'s run, the block's own and one a row.
                    checked += 2 + rows as usize;
                }
            }
        }
        assert_eq!(launches() - before, checked, "every mix ran the kernels");
    }

    /// A stream of zeros norms to zeros (`rsqrt(eps)` times 0), and one of exactly equal values
    /// norms to the same value: the norm's edges.
    #[test]
    fn the_norm_edges_match() {
        let hc = connection(500, 0.2);
        let k = HC * D;
        let mut data = vec![0.0_f32; k as usize];
        for v in &mut data[D as usize..(2 * D) as usize] {
            *v = 3.0;
        }
        for (i, v) in data[(2 * D) as usize..(3 * D) as usize]
            .iter_mut()
            .enumerate()
        {
            *v = if i % 2 == 0 { 1e-20 } else { -1e-20 };
        }
        let h = Array::from_slice(&data, &[1, 1, k]);
        let (mixed, inject) = compare(&hc, &h);
        assert_eq!((mixed, inject), (0, 0));
    }

    /// The kernels' sigmoid and silu equal MLX's for every sign and size of input, including the
    /// ranges where `exp` over- and underflows.
    #[test]
    fn the_transcribed_sigmoid_and_silu_equal_mlxs() {
        let n = 1 << 22;
        let tails = mlx_rs::ops::exp(
            mlx_rs::ops::multiply(normal(&[n], 41), Array::from_f32(2.5)).expect("tails"),
        )
        .expect("exp");
        let x = mlx_rs::ops::multiply(normal(&[n], 42), &tails).expect("inputs");
        let probe = MetalKernel::new_with_header(
            "qwen4_hc_unary_probe",
            &["x"],
            &["sig", "act"],
            &header(),
            "const uint i = thread_position_in_grid.x; sig[i] = mlx_sigmoid(x[i]); act[i] = x[i] * mlx_sigmoid(x[i]);",
            true,
            false,
        )
        .expect("probe kernel");
        let config = MetalKernelConfig::new();
        config.set_grid(n, 1, 1).expect("grid");
        config.set_thread_group(256, 1, 1).expect("group");
        for _ in 0..2 {
            config.add_output_arg(&[n], Dtype::Float32).expect("output");
        }
        let got = probe.apply(&[&x], &config, 2).expect("probe runs");
        let sigmoid = mlx_rs::ops::sigmoid(&x).expect("sigmoid");
        let silu = mlx_rs::nn::silu(&x).expect("silu");
        assert_eq!(differing(&sigmoid, &got[0]), 0, "sigmoid");
        assert_eq!(differing(&silu, &got[1]), 0, "silu");
    }

    /// What the kernels do not read goes to the composed ops: a prefill chunk, a block of rows the
    /// composed ops do not run row by row, a connection without an inject projection (the final mixer), bf16 scales, a float projection.
    #[test]
    fn what_the_kernels_do_not_read_is_declined() {
        let hc = connection(900, 0.2);
        let k = HC * D;
        let serves = |hc: &HyperConnection, h: &Array| {
            hc_kernels::with(true, || mix(hc, h, HC, D, EPS))
                .expect("no failure")
                .is_some()
        };
        let one = streams(5, 0.5);
        assert!(serves(&hc, &one));
        assert!(serves(&hc, &streams_rows(2)), "two rows");
        assert!(serves(&hc, &streams_rows(MAX_ROWS)), "a full verify block");
        assert!(
            !serves(&hc, &streams_rows(MAX_ROWS + 1)),
            "more rows than a verify block (a prefill chunk)"
        );
        assert!(
            !decode_qmv_rows::with(false, || serves(&hc, &streams_rows(2))),
            "two rows while the composed ops run them as one matrix"
        );
        assert!(
            decode_qmv_rows::with(false, || serves(&hc, &one)),
            "one row never depends on it"
        );
        assert!(
            !serves(&hc, &mlx_rs::ops::reshape(&one, &[1, k]).expect("2-d")),
            "a state that is not [1, L, hc * d]"
        );
        let mut no_inject = connection(900, 0.2);
        no_inject.inject = None;
        assert!(!serves(&no_inject, &one), "the final mixer has no inject");
        let mut narrow = connection(900, 0.2);
        if let Proj::Quant(l) = &mut narrow.down {
            l.scales = l.scales.as_dtype(Dtype::Bfloat16).expect("bf16");
        }
        assert!(!serves(&narrow, &one), "bf16 scales");
        let mut dense = connection(900, 0.2);
        dense.up = Proj::Dense(normal(&[LOW, k], 3));
        assert!(!serves(&dense, &one), "a float projection");
        let off = hc_kernels::with(false, || mix(&hc, &one, HC, D, EPS)).expect("no failure");
        assert!(off.is_none(), "the flag off");
    }

    /// Two streams, and a low rank of 768, are consistent shapes MLX reduces and multiplies in
    /// other orders than the tests compared the kernels against: they keep the composed ops.
    #[test]
    fn other_stream_counts_and_low_ranks_are_declined() {
        let serves = |hc: &HyperConnection, hcn: i32, h: &Array| {
            hc_kernels::with(true, || mix(hc, h, hcn, D, EPS))
                .expect("no failure")
                .is_some()
        };
        let two = HyperConnection {
            norm_weight: normal(&[2 * D], 41),
            down: projection(LOW, 2 * D, 42, 0.2),
            up: projection(2 * D, LOW, 43, 0.2),
            inject: Some(projection(2, 2 * D, 44, 0.2)),
        };
        assert!(
            !serves(&two, 2, &heavy(&[1, 1, 2 * D], 45, 0.5)),
            "two streams"
        );
        let wide = HyperConnection {
            up: projection(HC * D, 768, 46, 0.2),
            down: projection(768, HC * D, 47, 0.2),
            ..connection(48, 0.2)
        };
        assert!(!serves(&wide, HC, &streams(49, 0.5)), "a low rank of 768");
        assert!(serves(&connection(50, 0.2), HC, &streams(51, 0.5)));
    }

    fn streams_rows(rows: i32) -> Array {
        normal(&[1, rows, HC * D], 77)
    }
}

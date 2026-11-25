//! The loop controllers' message mix as three Metal kernels around the two MLX matmuls.
//!
//! [`ops::mix_messages`](super::ops::mix_messages) mixes a loop pass's message into the inputs of a
//! layer: `(1 - tanh(forget)) * x + tanh(gain) * message`, where gain and forget come from a low-rank
//! projection of the unit-RMS `x` and `message`. Composed that is 16 launches a call for the
//! attention's three controllers and 11 for the MLP's (the stack of the inputs, the copies a strided
//! message needs, two norms, the rounding, the matmuls, the sum of the halves, the tail), 48 calls a
//! decode token. The two matmuls stay MLX's (a GEMM's summation order cannot be copied); everything
//! between them is a kernel, and the inputs are read where they already are:
//!
//! 1. `norm`: one threadgroup for each row of `x` and of `message`, scaled to unit RMS (the sum of
//!    squares in the order `rms_norm` adds them, as [`mix_kernel`](super::mix_kernel) does for the
//!    partial sum) and rounded through bfloat16, written as the `[2N, rows, H]` the first matmul takes.
//!    `x` is read from the attention-input mix's output (`[rows, Qx, H]`, one row of it for each
//!    controlled input, or the one row of a sliding layer's single query for all of them) and the
//!    message from the bank mix's (`[rows, Qm, H]`): no stack, no copy of a slice.
//! 2. matmul one, [`ops::project_rows`](super::ops::project_rows).
//! 3. `sum`: the two halves of the low-rank product added (from zero, as MLX's reduction adds them)
//!    and rounded through bfloat16.
//! 4. matmul two.
//! 5. `tail`: `tanh` of the gain and forget halves of the product, then the mix, one operation to a
//!    statement so that the compiler does not contract the multiply and the add: the elementwise ops
//!    MLX runs, one rounding each.
//!
//! Every step is MLX's arithmetic in MLX's order, so the flag is an `Optimization` and the tests
//! compare bits.

use std::cell::OnceCell;

use anyhow::{Context, Result, anyhow};
use mlx_rs::{Array, Dtype};

use super::ops::project_rows;
use crate::metal_kernel::{MetalKernel, MetalKernelConfig};

lumen_flags::flag! {
    /// Run the loop controllers' message mix (the unit-RMS norms, the bfloat16 roundings, the sum of
    /// the low-rank halves and the tanh tail around the two matmuls) as three Metal kernels in place
    /// of the compiled composed ops: 16 launches (11 for the MLP's controller) become 5, and the
    /// stack and the copies of the inputs are gone. Bit for bit what the composed ops give (every
    /// sum is added in MLX's order and the tests compare bits). Decode-sized passes only.
    pub(crate) kernel {
        env: "LUMEN_INKLING2_LOOP_KERNEL",
        default: true,
        kind: Optimization,
    }
}

/// Whether the message mix runs as kernels.
pub(super) fn enabled() -> bool {
    kernel::get()
}

#[cfg(test)]
thread_local! {
    static LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many mixes have run as kernels on this thread (a test's check that they ran).
#[cfg(test)]
pub(super) fn launches() -> usize {
    LAUNCHES.with(std::cell::Cell::get)
}

/// The simdgroup width: the norm's launch is a whole number of simdgroups.
const SIMD: i32 = 32;

/// Fewest and most threads of the norm's launch (the device's threadgroup limit): one for each
/// `float4` of the hidden axis, rounded up to a simdgroup.
const MIN_THREADS: i32 = 64;
const MAX_THREADS: i32 = 1024;

/// The widest row `rms_norm` reduces as one threadgroup (`rms_single_row`); a wider one it loops.
const MAX_HIDDEN: i32 = 4096;

/// Threads of an elementwise launch's threadgroup.
const GROUP: i32 = 256;

/// Threads of the norm launch for a hidden width.
fn threads_for(hidden: i32) -> i32 {
    ((hidden / 4 + SIMD - 1) / SIMD * SIMD).clamp(MIN_THREADS, MAX_THREADS)
}

/// The rounding of a float through bfloat16, as MLX's `astype` pair does it.
const ROUND: &str = r#"
inline float through_bf16(float v) {
    return float(static_cast<bfloat16_t>(v));
}
"#;

/// `mixed` is `[rows, QX, H]`, `m` is `[rows, QM, H]`, both float32; the output is `[2 * N * rows,
/// H]`: row `(n * 2 + half) * ROWS + row` is the unit-RMS row of controlled input `n` (half 0: row
/// `row` of `mixed`, query `n`, or query 0 when `QX` is 1) or of its message (half 1: row `row` of
/// `m`, query `FIRST + n`), rounded through bfloat16 with `ROUND_BF16`. One threadgroup a row.
const NORM_SOURCE: &str = r#"
    constexpr int SIMDS = THREADS / 32;
    constexpr int H4 = H / 4;
    const int s = threadgroup_position_in_grid.x;
    const int tid = thread_position_in_threadgroup.x;
    const int sg = simdgroup_index_in_threadgroup;
    const int lane = thread_index_in_simdgroup;
    const int row = s % ROWS;
    const int pair = s / ROWS;
    const int n = pair / 2;
    const bool is_message = (pair % 2) == 1;
    const device float4* src = is_message
        ? (const device float4*)(m + ((size_t)row * QM + FIRST + n) * H)
        : (const device float4*)(mixed + ((size_t)row * QX + (QX == 1 ? 0 : n)) * H);
    device float4* dst = (device float4*)out;

    threadgroup float squares[SIMDS];

    // The sum of squares in the order MLX's `rms_norm` adds them: a thread's four values one after
    // the other (`acc += x * x`, one statement as that kernel writes it), `simd_sum`, then
    // `simd_sum` over the simdgroups' totals, which every simdgroup does alike.
    float sum_squares = 0.0f;
    for (int h = tid; h < H4; h += THREADS) {
        const float4 v = src[h];
        sum_squares += v.x * v.x;
        sum_squares += v.y * v.y;
        sum_squares += v.z * v.z;
        sum_squares += v.w * v.w;
    }
    sum_squares = simd_sum(sum_squares);
    if (lane == 0) {
        squares[sg] = sum_squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(lane < SIMDS ? squares[lane] : 0.0f);
    // The width is read from the shape, as `rms_norm` is handed it: a compile-time constant would
    // let the compiler divide by multiplying with a reciprocal.
    const float scale = metal::precise::rsqrt(total / float(m_shape[2]) + 1e-6f);
    for (int h = tid; h < H4; h += THREADS) {
        float4 y = src[h] * scale;
        if (ROUND_BF16) {
            y = float4(through_bf16(y.x), through_bf16(y.y), through_bf16(y.z), through_bf16(y.w));
        }
        dst[(size_t)s * H4 + h] = y;
    }
"#;

/// `low` is `[2 * N, ROWS, R]` float32 (the first matmul's product); the output is `[N, ROWS, R]`:
/// the two halves added, from zero, as MLX's reduction over the halves adds them, and rounded through
/// bfloat16 with `ROUND_BF16`.
const SUM_SOURCE: &str = r#"
    const int i = thread_position_in_grid.x;
    if (i >= TOTAL) {
        return;
    }
    const int c = i % R;
    const int row = (i / R) % ROWS;
    const int n = i / (R * ROWS);
    const size_t at = ((size_t)n * 2 * ROWS + row) * R + c;
    float acc = 0.0f;
    acc += low[at];
    acc += low[at + (size_t)ROWS * R];
    out[i] = ROUND_BF16 ? through_bf16(acc) : acc;
"#;

/// `gates` is `[N * ROWS, 2H]` float32 (the second matmul's product: gain, then forget), `mixed` and
/// `m` as for the norm. The output is `[N * ROWS, H]`: `(1 - tanh(forget)) * x + tanh(gain) * message`
/// at each element, as MLX's elementwise ops compute it (`precise::tanh`, each operation rounded to
/// float32 before the next).
const TAIL_SOURCE: &str = r#"
    const int i = thread_position_in_grid.x;
    if (i >= TOTAL) {
        return;
    }
    const int h = i % H;
    const int nr = i / H;
    const int row = nr % ROWS;
    const int n = nr / ROWS;
    const float gain_raw = gates[(size_t)nr * 2 * H + h];
    const float forget_raw = gates[(size_t)nr * 2 * H + H + h];
    const float x = mixed[((size_t)row * QX + (QX == 1 ? 0 : n)) * H + h];
    const float message = m[((size_t)row * QM + FIRST + n) * H + h];
    const float gain = metal::precise::tanh(gain_raw);
    const float forget = metal::precise::tanh(forget_raw);
    const float keep = 1.0f - forget;
    const float kept = keep * x;
    const float pulled = gain * message;
    out[i] = kept + pulled;
"#;

struct Kernels {
    norm: MetalKernel,
    sum: MetalKernel,
    tail: MetalKernel,
}

thread_local! {
    /// MLX keeps one stream per thread and the engine decodes on one thread, so the kernels are
    /// built once per thread rather than per call.
    static KERNELS: OnceCell<Kernels> = const { OnceCell::new() };
}

fn with_kernels<R>(f: impl FnOnce(&Kernels) -> Result<R>) -> Result<R> {
    KERNELS.with(|cell| {
        if cell.get().is_none() {
            // The names are literals: `cargo xtask test` reads them off `MetalKernel::new`.
            let norm = MetalKernel::new_with_header(
                "inkling2_loop_mix_norm",
                &["mixed", "m"],
                &["out"],
                ROUND,
                NORM_SOURCE,
                /* ensure_row_contiguous */ true,
                /* atomic_outputs */ false,
            )?;
            let sum = MetalKernel::new_with_header(
                "inkling2_loop_mix_sum",
                &["low"],
                &["out"],
                ROUND,
                SUM_SOURCE,
                true,
                false,
            )?;
            let tail = MetalKernel::new(
                "inkling2_loop_mix_tail",
                &["gates", "mixed", "m"],
                &["out"],
                TAIL_SOURCE,
                true,
                false,
            )?;
            let _ = cell.set(Kernels { norm, sum, tail });
        }
        f(cell
            .get()
            .ok_or_else(|| anyhow!("the loop message mix kernels are missing"))?)
    })
}

/// The shape facts a mix is checked by: `(rows, QX, QM, hidden, rank)`.
fn geometry(
    mixed: &Array,
    m: &Array,
    controlled: i32,
    first: i32,
    down: &Array,
    gain_forget: &Array,
) -> std::result::Result<(i32, i32, i32, i32, i32), String> {
    for (name, a) in [
        ("mixed", mixed),
        ("m", m),
        ("down", down),
        ("gain_forget", gain_forget),
    ] {
        if a.dtype() != Dtype::Float32 {
            return Err(format!("{name} is float32, got {:?}", a.dtype()));
        }
    }
    let &[b, length, qx, hidden] = mixed.shape() else {
        return Err(format!("mixed is [B, L, Qx, H], got {:?}", mixed.shape()));
    };
    let &[mb, mlen, qm, mhidden] = m.shape() else {
        return Err(format!("m is [B, L, Qm, H], got {:?}", m.shape()));
    };
    if (mb, mlen, mhidden) != (b, length, hidden) {
        return Err(format!("m is {:?}, mixed {:?}", m.shape(), mixed.shape()));
    }
    let &[dn, two, dh, rank] = down.shape() else {
        return Err(format!("down is [N, 2, H, r], got {:?}", down.shape()));
    };
    if (dn, two, dh) != (controlled, 2, hidden) {
        return Err(format!(
            "down is {:?}, wanted [{controlled}, 2, {hidden}, r]",
            down.shape()
        ));
    }
    if gain_forget.shape() != [controlled, rank, 2 * hidden] {
        return Err(format!(
            "gain_forget is {:?}, wanted [{controlled}, {rank}, {}]",
            gain_forget.shape(),
            2 * hidden
        ));
    }
    if qx != 1 && qx != controlled {
        return Err(format!(
            "mixed has {qx} queries for {controlled} controlled inputs"
        ));
    }
    if first < 0 || first + controlled > qm {
        return Err(format!(
            "messages {first}..{} of {qm} are not there",
            first + controlled
        ));
    }
    if hidden % 4 != 0 || !(8..=MAX_HIDDEN).contains(&hidden) {
        return Err(format!(
            "the norm reads four values at a time and reduces one row as rms_norm's single \
             threadgroup does: a hidden width of 8 to {MAX_HIDDEN} in fours, got {hidden}"
        ));
    }
    if rank < 1 || controlled < 1 {
        return Err(format!("rank {rank}, controlled inputs {controlled}"));
    }
    Ok((b * length, qx, qm, hidden, rank))
}

/// Whether [`mix_messages`] takes these arrays.
pub(super) fn serves(
    mixed: &Array,
    m: &Array,
    controlled: i32,
    first: i32,
    down: &Array,
    gain_forget: &Array,
) -> bool {
    geometry(mixed, m, controlled, first, down, gain_forget).is_ok()
}

/// [`ops::mix_messages`](super::ops::mix_messages) for the `controlled` inputs that sit in `mixed`
/// (`[B, L, Qx, H]`, float32: input `n` is query `n`, or query 0 when `Qx` is 1) with their
/// messages `first..first + controlled` of `m` (`[B, L, Qm, H]`, float32). `down` is `[N, 2, H, r]`
/// and `gain_forget` `[N, r, 2H]`. Returns the mixed inputs `[N, B, L, H]`.
pub(super) fn mix_messages(
    mixed: &Array,
    m: &Array,
    controlled: i32,
    first: i32,
    down: &Array,
    gain_forget: &Array,
    round_bf16: bool,
) -> Result<Array> {
    let (rows, qx, qm, hidden, rank) =
        geometry(mixed, m, controlled, first, down, gain_forget).map_err(|e| anyhow!(e))?;
    let (b, length) = (mixed.shape()[0], mixed.shape()[1]);
    let n = controlled;

    #[cfg(test)]
    LAUNCHES.with(|c| c.set(c.get() + 1));

    let mixed_rows = mlx_rs::ops::reshape(mixed, &[rows, qx, hidden])?;
    let m_rows = mlx_rs::ops::reshape(m, &[rows, qm, hidden])?;
    let round = i32::from(round_bf16);

    // 1. both halves of every controlled input at unit RMS, rounded.
    let threads = threads_for(hidden);
    let mut z = with_kernels(|k| {
        let config = MetalKernelConfig::new();
        for (name, value) in [
            ("H", hidden),
            ("QX", qx),
            ("QM", qm),
            ("FIRST", first),
            ("ROWS", rows),
            ("THREADS", threads),
            ("ROUND_BF16", round),
        ] {
            config.add_template_arg_int(name, value)?;
        }
        config.set_grid(2 * n * rows * threads, 1, 1)?;
        config.set_thread_group(threads, 1, 1)?;
        config.add_output_arg(&[2 * n * rows, hidden], Dtype::Float32)?;
        k.norm
            .apply(&[&mixed_rows, &m_rows], &config, 1)
            .context("the loop message norm kernel failed")
    })?;
    let z = mlx_rs::ops::reshape(z.swap_remove(0), &[2 * n, rows, hidden])?;

    // 2. the first matmul, over the halves (one batched product: a single `[rows, 2H] x [2H, r]`
    // would get a row-count dependent kernel, so prefill chunking would change the result).
    let down = mlx_rs::ops::reshape(down, &[2 * n, hidden, rank])?;
    let low = project_rows(&z, &down)?;

    // 3. the halves added and rounded.
    let total = n * rows * rank;
    let mut summed = with_kernels(|k| {
        let config = MetalKernelConfig::new();
        for (name, value) in [
            ("R", rank),
            ("ROWS", rows),
            ("TOTAL", total),
            ("ROUND_BF16", round),
        ] {
            config.add_template_arg_int(name, value)?;
        }
        config.set_grid(total, 1, 1)?;
        config.set_thread_group(GROUP.min(total), 1, 1)?;
        config.add_output_arg(&[n, rows, rank], Dtype::Float32)?;
        k.sum
            .apply(&[&low], &config, 1)
            .context("the loop message sum kernel failed")
    })?;
    let low = summed.swap_remove(0);

    // 4. the second matmul: the gain and forget gates.
    let gates = mlx_rs::ops::reshape(project_rows(&low, gain_forget)?, &[n * rows, 2 * hidden])?;

    // 5. the tanh tail.
    let total = n * rows * hidden;
    let mut out = with_kernels(|k| {
        let config = MetalKernelConfig::new();
        for (name, value) in [
            ("H", hidden),
            ("QX", qx),
            ("QM", qm),
            ("FIRST", first),
            ("ROWS", rows),
            ("TOTAL", total),
        ] {
            config.add_template_arg_int(name, value)?;
        }
        config.set_grid(total, 1, 1)?;
        config.set_thread_group(GROUP.min(total), 1, 1)?;
        config.add_output_arg(&[n * rows, hidden], Dtype::Float32)?;
        k.tail
            .apply(&[&gates, &mixed_rows, &m_rows], &config, 1)
            .context("the loop message tail kernel failed")
    })?;
    Ok(mlx_rs::ops::reshape(
        out.swap_remove(0),
        &[n, b, length, hidden],
    )?)
}

#[cfg(test)]
mod tests {
    use mlx_rs::ops::indexing::TryIndexOp;

    use super::super::{fused, ops};
    use super::*;

    /// `[-gain, gain)` with a zero every thirteenth element, reproducible from `seed`.
    fn spread(seed: u64, shape: &[i32], gain: f32) -> Array {
        let n: i32 = shape.iter().product();
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v: Vec<f32> = (0..n)
            .map(|i| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
                if i % 13 == 0 { 0.0 } else { x * gain }
            })
            .collect();
        Array::from_slice(&v, shape)
    }

    fn bits(a: &Array) -> Vec<u32> {
        let a = mlx_rs::ops::reshape(a.as_dtype(Dtype::Float32).unwrap(), &[-1]).unwrap();
        a.eval().unwrap();
        a.as_slice::<f32>().iter().map(|x| x.to_bits()).collect()
    }

    /// One mix's arrays: the attention-input mix's output (`[1, rows, qx, H]`), the bank mix's
    /// (`[1, rows, qm, H]`), the controllers' `down` and `gain_forget`.
    struct Case {
        mixed: Array,
        m: Array,
        down: Array,
        gain_forget: Array,
        controlled: i32,
        first: i32,
    }

    fn case(
        seed: u64,
        (hidden, rank): (i32, i32),
        rows: i32,
        (controlled, qx, qm, first): (i32, i32, i32, i32),
    ) -> Case {
        let mut mixed = spread(seed, &[1, rows, qx, hidden], 3.0);
        // A row of zeros and one of large values: the norm of a zero row, and the clips of the tanh.
        if rows > 1 {
            let zeros = mlx_rs::ops::zeros::<f32>(&[1, 1, qx, hidden]).unwrap();
            let big =
                mlx_rs::ops::multiply(mixed.try_index((.., 1..2)).unwrap(), Array::from_f32(300.0))
                    .unwrap();
            let rest = if rows > 2 {
                Some(mixed.try_index((.., 2..)).unwrap())
            } else {
                None
            };
            let first_row = mixed.try_index((.., ..1)).unwrap();
            let mut parts = vec![first_row, big];
            if rows > 2 {
                parts[1] = zeros;
                parts.push(rest.unwrap());
            }
            let refs: Vec<&Array> = parts.iter().collect();
            mixed = mlx_rs::ops::concatenate_axis(&refs, 1).unwrap();
        }
        Case {
            mixed,
            m: spread(seed + 1, &[1, rows, qm, hidden], 2.0),
            down: spread(seed + 2, &[controlled, 2, hidden, rank], 0.08),
            gain_forget: spread(seed + 3, &[controlled, rank, 2 * hidden], 0.4),
            controlled,
            first,
        }
    }

    /// The composed form's inputs, built as the model builds them before it calls the plain ops.
    fn composed(c: &Case, round: bool, compiled: bool) -> Array {
        let n = c.controlled;
        let qx = c.mixed.shape()[2];
        let xs: Vec<Array> = (0..n)
            .map(|i| {
                c.mixed
                    .try_index((.., .., if qx == 1 { 0 } else { i }))
                    .unwrap()
            })
            .collect();
        let refs: Vec<&Array> = xs.iter().collect();
        let x = mlx_rs::ops::stack_axis(&refs, 0).unwrap();
        let message = mlx_rs::ops::transpose_axes(
            c.m.try_index((.., .., c.first..c.first + n, ..)).unwrap(),
            &[2, 0, 1, 3],
        )
        .unwrap();
        let run = if compiled {
            fused::mix_messages
        } else {
            ops::mix_messages
        };
        run(&x, &message, &c.down, &c.gain_forget, round).unwrap()
    }

    fn kernel_mix(c: &Case, round: bool) -> Array {
        mix_messages(
            &c.mixed,
            &c.m,
            c.controlled,
            c.first,
            &c.down,
            &c.gain_forget,
            round,
        )
        .unwrap()
    }

    /// The three kernels around the two matmuls are the plain composed ops and the compiled region,
    /// to the bit: the model's real width and rank, the replica's, widths that leave a threadgroup
    /// under and over its usual size (96 and 100: fewer `float4`s than the least launch; 4096: the
    /// widest `rms_norm` reduces as one row), one row and blocks of rows (the matmuls run row by
    /// row), the attention's three controllers (a global layer's three queries and a sliding layer's
    /// one), the MLP's one (the fourth message), another count, with the bfloat16 rounding on and off.
    #[test]
    fn the_kernels_are_the_composed_mix_to_the_bit() {
        let shapes = [(3, 3, 4, 0), (3, 1, 4, 0), (1, 1, 4, 3), (2, 2, 5, 1)];
        for (at, geometry) in [(2304, 64), (64, 8), (96, 6), (100, 4), (4096, 8)]
            .into_iter()
            .enumerate()
        {
            for rows in [1, 2, 5, 16] {
                if geometry.0 == 4096 && rows > 2 {
                    continue;
                }
                for shape in shapes {
                    let c = case(7 + at as u64 * 31 + rows as u64, geometry, rows, shape);
                    for round in [true, false] {
                        let want = bits(&composed(&c, round, false));
                        let compiled = bits(&composed(&c, round, true));
                        let got = bits(&kernel_mix(&c, round));
                        assert_eq!(
                            want, compiled,
                            "H/r {geometry:?} rows {rows} {shape:?}: the references part"
                        );
                        assert_eq!(
                            want, got,
                            "H/r {geometry:?} rows {rows} {shape:?} round {round}: the kernels \
                             changed a bit"
                        );
                    }
                }
            }
        }
    }

    /// Thirty chained mixes, each fed the last one's outputs (as the layers of a pass feed one
    /// another): no drift from the composed form.
    #[test]
    fn a_chain_of_mixes_stays_the_composed_mix_to_the_bit() {
        for rows in [1, 3] {
            let mut c = case(11, (2304, 64), rows, (3, 3, 4, 0));
            for step in 0..30 {
                let want = composed(&c, true, false);
                let got = kernel_mix(&c, true);
                assert_eq!(bits(&want), bits(&got), "rows {rows} step {step}");
                // `[3, 1, rows, H]` -> `[1, rows, 3, H]`: the next layer's attention-input mix.
                c.mixed = mlx_rs::ops::transpose_axes(
                    mlx_rs::ops::reshape(&got, &[3, rows, 2304]).unwrap(),
                    &[1, 0, 2],
                )
                .unwrap();
                c.mixed = mlx_rs::ops::reshape(&c.mixed, &[1, rows, 3, 2304]).unwrap();
            }
        }
    }

    /// What the kernels cannot take is an error, and `serves` says so first.
    #[test]
    fn what_the_kernels_cannot_take_is_an_error() {
        let ok = case(3, (64, 8), 1, (3, 3, 4, 0));
        assert!(serves(&ok.mixed, &ok.m, 3, 0, &ok.down, &ok.gain_forget));

        let bf16 = ok.mixed.as_dtype(Dtype::Bfloat16).unwrap();
        assert!(!serves(&bf16, &ok.m, 3, 0, &ok.down, &ok.gain_forget));
        assert!(mix_messages(&bf16, &ok.m, 3, 0, &ok.down, &ok.gain_forget, true).is_err());

        // Messages 2..5 of 4.
        assert!(!serves(&ok.mixed, &ok.m, 3, 2, &ok.down, &ok.gain_forget));
        // Two queries for three controlled inputs.
        let two = case(3, (64, 8), 1, (3, 2, 4, 0));
        assert!(!serves(
            &two.mixed,
            &two.m,
            3,
            0,
            &two.down,
            &two.gain_forget
        ));
        // A width that is not a multiple of four, one that is too narrow, one past `rms_norm`'s limit.
        for hidden in [66, 4, 4100] {
            let odd = case(3, (hidden, 4), 1, (1, 1, 4, 3));
            assert!(
                !serves(&odd.mixed, &odd.m, 1, 3, &odd.down, &odd.gain_forget),
                "H {hidden}"
            );
            assert!(
                mix_messages(&odd.mixed, &odd.m, 1, 3, &odd.down, &odd.gain_forget, true).is_err(),
                "H {hidden}"
            );
        }
        // A `down` of the wrong controller count.
        let other = case(3, (64, 8), 1, (1, 1, 4, 3));
        assert!(!serves(
            &ok.mixed,
            &ok.m,
            3,
            0,
            &other.down,
            &other.gain_forget
        ));
    }
}

//! The loop controllers' message mix as Metal kernels.
//!
//! [`ops::mix_messages`](super::ops::mix_messages) mixes a loop pass's message into the inputs of a
//! layer: `(1 - tanh(forget)) * x + tanh(gain) * message`, where gain and forget come from a low-rank
//! projection of the unit-RMS `x` and `message`. Composed that is 16 launches a call for the
//! attention's three controllers and 11 for the MLP's (the stack of the inputs, the copies a strided
//! message needs, two norms, the rounding, the matmuls, the sum of the halves, the tail), 48 calls a
//! decode token, and in a verify pass both matmuls run once a row. Now three launches a call, the
//! inputs read where they already are:
//!
//! 1. `norm`: one threadgroup for each row of `x` and of `message`, scaled to unit RMS (the sum of
//!    squares in the order `rms_norm` adds them, as [`mix_kernel`](super::mix_kernel) does for the
//!    partial sum) and rounded through bfloat16, written as the `[2N, rows, H]` the first matmul takes.
//!    `x` is read from the attention-input mix's output (`[rows, Qx, H]`, one row of it for each
//!    controlled input, or the one row of a sliding layer's single query for all of them) and the
//!    message from the bank mix's (`[rows, Qm, H]`): no stack, no copy of a slice.
//! 2. `down` (`LUMEN_INKLING2_LOOP_GEMV`): the first matmul. MLX runs it as `gemv_t` one row at a
//!    time, a vector times a `[H, r]` matrix, and on the GPU timeline that call took 42 us for 1 to
//!    3.5 MB: eight to twenty-four simdgroups, each thread adding 72 blocks one after another and
//!    waiting for memory between blocks. The kernel adds in the same order (each output column is its
//!    own chain, so the tile is free) with four blocks of loads in flight: 19 us.
//! 3. `gate` (`LUMEN_INKLING2_LOOP_GATE`): the two halves of the low-rank product added (from zero,
//!    as MLX's reduction adds them) and rounded through bfloat16, the second matmul in `gemv_t`
//!    order (the gain column `h` and the forget column `H + h` are two chains of one thread), and
//!    the tail: `tanh` of the two, then the mix, one operation to a statement so that the compiler
//!    does not contract the multiply and the add. All the rows of a pass in one launch.
//!
//! What either kernel does not serve (a rank that is not a multiple of four, a width the lanes do
//! not read as `float4`, a pass of more rows than a decode) runs the earlier launches: the `sum` and
//! `tail` kernels around [`ops::project_rows`](super::ops::project_rows), MLX's matmul.
//!
//! Every step is MLX's arithmetic in MLX's order, so the flags are `Optimization`s and the tests
//! compare bits.

use std::cell::OnceCell;

use anyhow::{Context, Result, anyhow};
use mlx_rs::{Array, Dtype};

use super::ops::{BY_ROW_MAX, project_rows};
use crate::metal_kernel::{MetalKernel, MetalKernelConfig};

lumen_flags::flag! {
    /// Run the loop controllers' message mix (the unit-RMS norms, the bfloat16 roundings, the sum of
    /// the low-rank halves, the matmuls and the tanh tail) as Metal kernels in place of the compiled
    /// composed ops: 16 launches (11 for the MLP's controller) become 5 around MLX's two matmuls, and
    /// 3 with `LUMEN_INKLING2_LOOP_GEMV` and `LUMEN_INKLING2_LOOP_GATE` (the default); the stack and
    /// the copies of the inputs are gone. Bit for bit what the composed ops give (every sum is added
    /// in MLX's order and the tests compare bits). Decode-sized passes only.
    pub(crate) kernel {
        env: "LUMEN_INKLING2_LOOP_KERNEL",
        default: true,
        kind: Optimization,
    }
}

lumen_flags::flag! {
    /// Run the loop controllers' first low-rank matmul (the unit-RMS rows against `down`, one
    /// `[1, H] x [H, r]` product a row and controller input) as a Metal kernel that adds in the order
    /// of MLX's `gemv_t` but keeps many loads in flight: MLX's kernel waits for one round trip to
    /// memory for each of its 72 steps, 42 us for 1 MB. Bit for bit what the matmul gives (tests
    /// compare bits). Decode-sized passes only.
    pub(crate) gemv {
        env: "LUMEN_INKLING2_LOOP_GEMV",
        default: true,
        kind: Optimization,
    }
}

lumen_flags::flag! {
    /// Run the loop controllers' sum of the low-rank halves, second matmul (the gain and forget
    /// gates, one `[1, r] x [r, 2H]` product a row and controller input) and tanh tail as one Metal
    /// kernel in place of three launches (a decode pass of several rows ran the matmul once a row).
    /// Bit for bit what they give: the matmul is added in the order of MLX's `gemv_t`. Decode-sized
    /// passes only.
    pub(crate) gate {
        env: "LUMEN_INKLING2_LOOP_GATE",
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

#[cfg(test)]
thread_local! {
    static DOWN_LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    static GATE_LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many gate products have run as the gate kernel on this thread (a test's check that they ran).
#[cfg(test)]
pub(super) fn gate_launches() -> usize {
    GATE_LAUNCHES.with(std::cell::Cell::get)
}

/// How many first matmuls have run as the down kernel on this thread (a test's check that they ran).
#[cfg(test)]
pub(super) fn down_launches() -> usize {
    DOWN_LAUNCHES.with(std::cell::Cell::get)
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

/// One `acc += coefficient * weights` step on four columns: one operation to a statement, as the
/// MLX kernel's `result[tn] += vc * inter[tn]`. The header of the down and gate kernels.
const STEP_HEADER: &str = r#"
inline void down_step(thread float4& acc, float vc, float4 w) {
    acc.x += vc * w.x;
    acc.y += vc * w.y;
    acc.z += vc * w.z;
    acc.w += vc * w.w;
}
"#;

/// The gate kernel's coefficient of the second matmul (after [`STEP_HEADER`] in its header): the two
/// halves of the first product added from zero, as MLX's reduction over the halves adds them (one
/// statement each), and rounded through bfloat16 when `round` is set.
const COEFFICIENT_HEADER: &str = r#"
inline float through_bf16(float v) {
    return float(static_cast<bfloat16_t>(v));
}
inline float coefficient(float a, float b, bool round) {
    float acc = 0.0f;
    acc += a;
    acc += b;
    return round ? through_bf16(acc) : acc;
}
inline float4 coefficients(const device float* a, const device float* b, bool round) {
    const float4 x = *(const device float4*)a;
    const float4 y = *(const device float4*)b;
    return float4(
        coefficient(x.x, y.x, round),
        coefficient(x.y, y.y, round),
        coefficient(x.z, y.z, round),
        coefficient(x.w, y.w, round));
}
"#;

/// `z` is `[B, ROWS, K]` and `down` `[B, K, R]` float32; the output is `[B, ROWS, R]`: for every
/// (matrix `b`, row) the product `z[b, row, :] @ down[b]` as MLX's `gemv_t` (8 x 4 lanes, 4 x 4 values
/// a thread, `BM` simdgroups along the rows) adds it: lane `m` of the eight of simdgroup `g` sums
/// rows `4 (8g + m) + 32 BM i + t` one after the other (`i` the block, `t` 0 to 3, starting from
/// zero), the eight sums are added as `simd_shuffle_down` by 16, 8 and 4 lanes adds them
/// (`((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7))`), the rows past the last whole block of
/// `32 BM` are added after the blocks, and with `BM` of 4 the simdgroups' totals are added in order,
/// `((S0 + S1) + S2) + S3` (MLX splits the rows four ways when the product is too small to fill the
/// GPU, see [`gemv_t_row_split`]). Each output column is its own chain, so the tile a simdgroup
/// takes (16 columns) is free to differ from MLX's; what differs is the loads: MLX reads four rows,
/// adds them, and only then reads the next four, so a thread waits `K / (32 BM)` times for memory.
/// Here a thread reads `U` blocks (`4U` float4 of weights) before it adds any of them.
/// A threadgroup of `BM` simdgroups a tile of 16 columns, `R % 4 == 0`, `K % 4 == 0`.
const DOWN_SOURCE: &str = r#"
    constexpr int TILES = (R + 15) / 16;
    constexpr int STRIDE = 32 * BM;
    constexpr int BLOCKS = K / STRIDE;
    constexpr int BATCHED = (BLOCKS / U) * U;
    threadgroup float4 parts[BM][4];
    const int group = threadgroup_position_in_grid.x;
    const int tile = group % TILES;
    const int vec = group / TILES;
    const int lane = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int thr_m = lane / 4;
    const int first = (sg * 8 + thr_m) * 4;
    const int col = tile * 16 + (lane % 4) * 4;

    const device float* v = z + (size_t)vec * K;
    const device float* mat = down + (size_t)(vec / ROWS) * K * R;
    float4 acc = float4(0.0f);

    if (col < R) {
        for (int i = 0; i < BATCHED; i += U) {
            float4 w[U][4];
            float4 c[U];
            for (int u = 0; u < U; u++) {
                const int row0 = first + (i + u) * STRIDE;
                c[u] = *(const device float4*)(v + row0);
                for (int t = 0; t < 4; t++) {
                    w[u][t] = *(const device float4*)(mat + (size_t)(row0 + t) * R + col);
                }
            }
            for (int u = 0; u < U; u++) {
                for (int t = 0; t < 4; t++) {
                    down_step(acc, c[u][t], w[u][t]);
                }
            }
        }
        for (int i = BATCHED; i < BLOCKS; i++) {
            const int row0 = first + i * STRIDE;
            const float4 c = *(const device float4*)(v + row0);
            float4 w[4];
            for (int t = 0; t < 4; t++) {
                w[t] = *(const device float4*)(mat + (size_t)(row0 + t) * R + col);
            }
            for (int t = 0; t < 4; t++) {
                down_step(acc, c[t], w[t]);
            }
        }
        const int row0 = first + BLOCKS * STRIDE;
        for (int t = 0; t < 4; t++) {
            if (row0 + t < K) {
                down_step(acc, v[row0 + t], *(const device float4*)(mat + (size_t)(row0 + t) * R + col));
            }
        }
    }

    acc.x += simd_shuffle_down(acc.x, 16);
    acc.y += simd_shuffle_down(acc.y, 16);
    acc.z += simd_shuffle_down(acc.z, 16);
    acc.w += simd_shuffle_down(acc.w, 16);
    acc.x += simd_shuffle_down(acc.x, 8);
    acc.y += simd_shuffle_down(acc.y, 8);
    acc.z += simd_shuffle_down(acc.z, 8);
    acc.w += simd_shuffle_down(acc.w, 8);
    acc.x += simd_shuffle_down(acc.x, 4);
    acc.y += simd_shuffle_down(acc.y, 4);
    acc.z += simd_shuffle_down(acc.z, 4);
    acc.w += simd_shuffle_down(acc.w, 4);

    if (BM > 1) {
        if (thr_m == 0) {
            parts[sg][lane] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && thr_m == 0) {
            for (int s = 1; s < BM; s++) {
                acc.x += parts[s][lane].x;
                acc.y += parts[s][lane].y;
                acc.z += parts[s][lane].z;
                acc.w += parts[s][lane].w;
            }
        }
    }

    if (sg == 0 && thr_m == 0 && col < R) {
        *(device float4*)(out + (size_t)vec * R + col) = acc;
    }
"#;

/// `low` is `[2N, ROWS, R]` float32 (the first matmul's product); `gf` is `[N, R, 2H]`, `mixed` and `m`
/// as for the norm. The output is `[N * ROWS, H]`, what the sum kernel, the second matmul and the
/// tail kernel give one after the other: the two halves of `low` added from zero and rounded with
/// `ROUND_BF16` (the coefficients), the product of that row with `gf` in the order of MLX's `gemv_t`
/// (see [`DOWN_SOURCE`]; the gain column `h` and the forget column `H + h` are two chains of one
/// thread), then `(1 - tanh(forget)) * x + tanh(gain) * message` one operation to a statement. One
/// simdgroup a tile of 16 columns of `h` for each (controlled input, row); the four lanes that hold a
/// column's reduced sums finish the tail.
const GATE_SOURCE: &str = r#"
    constexpr int TILES = (H + 15) / 16;
    constexpr int BLOCKS = R / 32;
    constexpr int BATCHED = (BLOCKS / U) * U;
    const int group = threadgroup_position_in_grid.x;
    const int tile = group % TILES;
    const int nr = group / TILES;
    const int row = nr % ROWS;
    const int n = nr / ROWS;
    const int lane = thread_index_in_simdgroup;
    const int thr_m = lane / 4;
    const int col = tile * 16 + (lane % 4) * 4;

    const device float* half0 = low + ((size_t)(n * 2) * ROWS + row) * R;
    const device float* half1 = low + ((size_t)(n * 2 + 1) * ROWS + row) * R;
    const device float* mat = gf + (size_t)n * R * 2 * H;
    float4 gain_acc = float4(0.0f);
    float4 forget_acc = float4(0.0f);

    if (col < H) {
        for (int i = 0; i < BATCHED; i += U) {
            float4 wg[U][4];
            float4 wf[U][4];
            float4 c[U];
            for (int u = 0; u < U; u++) {
                const int row0 = thr_m * 4 + (i + u) * 32;
                c[u] = coefficients(half0 + row0, half1 + row0, ROUND_BF16 != 0);
                for (int t = 0; t < 4; t++) {
                    const device float* at = mat + (size_t)(row0 + t) * 2 * H + col;
                    wg[u][t] = *(const device float4*)at;
                    wf[u][t] = *(const device float4*)(at + H);
                }
            }
            for (int u = 0; u < U; u++) {
                for (int t = 0; t < 4; t++) {
                    down_step(gain_acc, c[u][t], wg[u][t]);
                    down_step(forget_acc, c[u][t], wf[u][t]);
                }
            }
        }
        for (int i = BATCHED; i < BLOCKS; i++) {
            const int row0 = thr_m * 4 + i * 32;
            const float4 c = coefficients(half0 + row0, half1 + row0, ROUND_BF16 != 0);
            for (int t = 0; t < 4; t++) {
                const device float* at = mat + (size_t)(row0 + t) * 2 * H + col;
                down_step(gain_acc, c[t], *(const device float4*)at);
                down_step(forget_acc, c[t], *(const device float4*)(at + H));
            }
        }
        const int row0 = thr_m * 4 + BLOCKS * 32;
        for (int t = 0; t < 4; t++) {
            if (row0 + t < R) {
                const float v = coefficient(half0[row0 + t], half1[row0 + t], ROUND_BF16 != 0);
                const device float* at = mat + (size_t)(row0 + t) * 2 * H + col;
                down_step(gain_acc, v, *(const device float4*)at);
                down_step(forget_acc, v, *(const device float4*)(at + H));
            }
        }
    }

    gain_acc.x += simd_shuffle_down(gain_acc.x, 16);
    gain_acc.y += simd_shuffle_down(gain_acc.y, 16);
    gain_acc.z += simd_shuffle_down(gain_acc.z, 16);
    gain_acc.w += simd_shuffle_down(gain_acc.w, 16);
    forget_acc.x += simd_shuffle_down(forget_acc.x, 16);
    forget_acc.y += simd_shuffle_down(forget_acc.y, 16);
    forget_acc.z += simd_shuffle_down(forget_acc.z, 16);
    forget_acc.w += simd_shuffle_down(forget_acc.w, 16);
    gain_acc.x += simd_shuffle_down(gain_acc.x, 8);
    gain_acc.y += simd_shuffle_down(gain_acc.y, 8);
    gain_acc.z += simd_shuffle_down(gain_acc.z, 8);
    gain_acc.w += simd_shuffle_down(gain_acc.w, 8);
    forget_acc.x += simd_shuffle_down(forget_acc.x, 8);
    forget_acc.y += simd_shuffle_down(forget_acc.y, 8);
    forget_acc.z += simd_shuffle_down(forget_acc.z, 8);
    forget_acc.w += simd_shuffle_down(forget_acc.w, 8);
    gain_acc.x += simd_shuffle_down(gain_acc.x, 4);
    gain_acc.y += simd_shuffle_down(gain_acc.y, 4);
    gain_acc.z += simd_shuffle_down(gain_acc.z, 4);
    gain_acc.w += simd_shuffle_down(gain_acc.w, 4);
    forget_acc.x += simd_shuffle_down(forget_acc.x, 4);
    forget_acc.y += simd_shuffle_down(forget_acc.y, 4);
    forget_acc.z += simd_shuffle_down(forget_acc.z, 4);
    forget_acc.w += simd_shuffle_down(forget_acc.w, 4);

    if (thr_m == 0 && col < H) {
        for (int j = 0; j < 4; j++) {
            const int h = col + j;
            const float x = mixed[((size_t)row * QX + (QX == 1 ? 0 : n)) * H + h];
            const float message = m[((size_t)row * QM + FIRST + n) * H + h];
            const float gain = metal::precise::tanh(gain_acc[j]);
            const float forget = metal::precise::tanh(forget_acc[j]);
            const float keep = 1.0f - forget;
            const float kept = keep * x;
            const float pulled = gain * message;
            out[(size_t)nr * H + h] = kept + pulled;
        }
    }
"#;

struct Kernels {
    norm: MetalKernel,
    down: MetalKernel,
    gate: MetalKernel,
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
            let down = MetalKernel::new_with_header(
                "inkling2_loop_mix_down",
                &["z", "down"],
                &["out"],
                STEP_HEADER,
                DOWN_SOURCE,
                true,
                false,
            )?;
            let gate = MetalKernel::new_with_header(
                "inkling2_loop_mix_gate",
                &["low", "gf", "mixed", "m"],
                &["out"],
                &format!("{STEP_HEADER}{COEFFICIENT_HEADER}"),
                GATE_SOURCE,
                true,
                false,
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
            let _ = cell.set(Kernels {
                norm,
                down,
                gate,
                sum,
                tail,
            });
        }
        f(cell
            .get()
            .ok_or_else(|| anyhow!("the loop message mix kernels are missing"))?)
    })
}

/// Blocks of 32 rows a thread loads before it adds any (see [`DOWN_SOURCE`]). Measured on the GPU
/// timeline (mean time of the real call, 2304 x 64, three or one matrices): 1 block 39.5 us (the
/// matmul's 42), 2 25, 3 21, 4 19, and from 5 on 46 to 48: the loads and the coefficients outgrow the
/// registers (20 floats a block) and spill.
const DOWN_BATCH: i32 = 4;

/// Blocks of 32 rows a thread of the gate kernel loads before it adds any: the second matmul's
/// whole product at the model's rank of 64 (two blocks).
const GATE_BATCH: i32 = 2;

/// Whether the gate kernel adds the second matmul in the order MLX's does for these sizes: one
/// `gemv_t` a row up to a decode pass's rows, whose input is the rank (under 8192, so the lanes are
/// 8 x 4), four columns a thread, `[R, 2H]` read as `float4`.
fn gate_serves(hidden: i32, rank: i32, rows: i32) -> bool {
    // MLX splits a product's rows four ways (`gemv_t_row_split`) only from 256 inputs, and the
    // second matmul has `2 * hidden` outputs: below 1024 of them, a rank of 256 or more is not
    // this kernel's order.
    if rank >= 256 && hidden < 512 {
        return false;
    }
    rank >= 4 && rank % 4 == 0 && rank < 512 && hidden % 4 == 0 && rows <= BY_ROW_MAX as i32
}

/// How many simdgroups MLX's `gemv_t` splits the rows of one `[1, inputs] x [inputs, outputs]`
/// product across for a batch of `batches` matrices (its `bm`, `gemv_axbpy` in `matmul.cpp`): four
/// when the product has at least 256 inputs and fewer than 1024 outputs but would launch fewer than
/// 128 simdgroups of 16 columns (`few_simdgroups`, added in v0.32.5), one otherwise. Only for the
/// products [`down_serves`] takes (under 8192 inputs, so not MLX's `large_mat`).
fn gemv_t_row_split(batches: i32, inputs: i32, outputs: i32) -> i32 {
    let simdgroups = i64::from(batches) * i64::from((outputs + 15) / 16);
    if inputs >= 256 && outputs < 1024 && simdgroups < 128 {
        4
    } else {
        1
    }
}

/// Whether [`down_gemv`] adds in the order MLX's matmul does for these sizes: `project_rows` runs
/// `gemv_t` (a product of one row) up to a decode pass's rows, whose lanes are 8 x 4 (4 x 8 only for
/// a product of 8192 or more inputs and 2048 or more outputs), and a rank under 4 gets a one-column
/// variant.
fn down_serves(hidden: i32, rank: i32, rows: i32) -> bool {
    rank >= 4
        && rank % 4 == 0
        && rank < 512
        && hidden % 4 == 0
        && hidden < 8192
        && rows <= BY_ROW_MAX as i32
}

/// `z` `[B, rows, H]` times `down` `[B, H, r]` (float32): the matmul [`project_rows`] runs, in MLX's
/// order, with `DOWN_BATCH` blocks of loads in flight.
fn down_gemv(
    z: &Array,
    down: &Array,
    hidden: i32,
    rank: i32,
    rows: i32,
    batch: i32,
) -> Result<Array> {
    #[cfg(test)]
    DOWN_LAUNCHES.with(|c| c.set(c.get() + 1));

    let batches = z.shape()[0];
    let tiles = (rank + 15) / 16;
    let groups = batches * rows * tiles;
    let split = gemv_t_row_split(batches, hidden, rank);
    let mut out = with_kernels(|k| {
        let config = MetalKernelConfig::new();
        for (name, value) in [
            ("K", hidden),
            ("R", rank),
            ("ROWS", rows),
            ("U", batch),
            ("BM", split),
        ] {
            config.add_template_arg_int(name, value)?;
        }
        config.set_grid(groups * SIMD * split, 1, 1)?;
        config.set_thread_group(SIMD * split, 1, 1)?;
        config.add_output_arg(&[batches, rows, rank], Dtype::Float32)?;
        k.down
            .apply(&[z, down], &config, 1)
            .context("the loop message down kernel failed")
    })?;
    Ok(out.swap_remove(0))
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
    let low = if gemv::get() && down_serves(hidden, rank, rows) {
        down_gemv(&z, &down, hidden, rank, rows, DOWN_BATCH)?
    } else {
        project_rows(&z, &down)?
    };

    // 3-5, as one launch: the halves added and rounded, the second matmul, the tanh tail.
    if gate::get() && gate_serves(hidden, rank, rows) {
        #[cfg(test)]
        GATE_LAUNCHES.with(|c| c.set(c.get() + 1));

        let tiles = (hidden + 15) / 16;
        let mut out = with_kernels(|k| {
            let config = MetalKernelConfig::new();
            for (name, value) in [
                ("H", hidden),
                ("R", rank),
                ("QX", qx),
                ("QM", qm),
                ("FIRST", first),
                ("ROWS", rows),
                ("ROUND_BF16", round),
                ("U", GATE_BATCH),
            ] {
                config.add_template_arg_int(name, value)?;
            }
            config.set_grid(n * rows * tiles * SIMD, 1, 1)?;
            config.set_thread_group(SIMD, 1, 1)?;
            config.add_output_arg(&[n * rows, hidden], Dtype::Float32)?;
            k.gate
                .apply(&[&low, gain_forget, &mixed_rows, &m_rows], &config, 1)
                .context("the loop message gate kernel failed")
        })?;
        return Ok(mlx_rs::ops::reshape(
            out.swap_remove(0),
            &[n, b, length, hidden],
        )?);
    }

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
            mixed = mlx_rs::ops::concatenate(&refs, 1).unwrap();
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
        let x = mlx_rs::ops::stack(&refs, 0).unwrap();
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

    /// The first matmul's kernel adds in the order of MLX's matmul, to the bit: the real width and
    /// rank, ranks of one tile and of several, a width whose last block is partial (100) and one
    /// that is a single block (32), the two controller counts' batches (6 and 2 matrices) and
    /// the rows of a verify block (a product a row).
    #[test]
    fn the_down_kernel_is_the_matmul_to_the_bit() {
        for (at, (hidden, rank)) in [
            (2304, 64),
            (2304, 192),
            (64, 8),
            (100, 4),
            (96, 12),
            (32, 16),
            (4096, 8),
        ]
        .into_iter()
        .enumerate()
        {
            for (batches, rows) in [(6, 1), (2, 1), (6, 5), (2, 16), (1, 3)] {
                if hidden == 4096 && rows > 5 {
                    continue;
                }
                assert!(down_serves(hidden, rank, rows), "H {hidden} r {rank}");
                let seed = 5 + at as u64 * 17 + rows as u64;
                let z = spread(seed, &[batches, rows, hidden], 3.0);
                let down = spread(seed + 1, &[batches, hidden, rank], 0.08);
                let want = bits(&project_rows(&z, &down).unwrap());
                for batch in [1, 3, DOWN_BATCH, 5, 12] {
                    let got = bits(&down_gemv(&z, &down, hidden, rank, rows, batch).unwrap());
                    assert_eq!(
                        want, got,
                        "H {hidden} r {rank} B {batches} rows {rows} U {batch}: the kernel \
                         changed a bit"
                    );
                }
            }
        }
    }

    /// What `down_serves` leaves to MLX's matmul: a rank that is not a whole number of float4
    /// columns, one under four or over the one-tile-per-block range, a pass wider than a decode.
    #[test]
    fn the_down_kernel_leaves_the_other_shapes_to_the_matmul() {
        assert!(down_serves(2304, 64, 1));
        assert!(!down_serves(2304, 6, 1));
        assert!(!down_serves(2304, 2, 1));
        assert!(!down_serves(2304, 512, 1));
        assert!(!down_serves(2304, 64, 17));
        assert!(!down_serves(8192, 64, 1));
        assert!(!down_serves(2302, 64, 1));
    }

    /// The gate kernel (the sum of the halves, the second matmul and the tail in one launch) is the
    /// three launches it replaces, to the bit: the real width and rank, ranks of a partial block (8,
    /// 12, 16: the rows past the last whole block of 32), one of three blocks (96: the batch of two
    /// leaves one) and one of three with a partial one (100 is no multiple of 32 but of 4), widths that
    /// do not fill a tile of 16 columns (100) or the norm's launch (96), one row and blocks of
    /// rows, the attention's three controllers and the MLP's one, the bfloat16 rounding on and off.
    #[test]
    fn the_gate_kernel_is_the_three_launches_to_the_bit() {
        let shapes = [(3, 3, 4, 0), (3, 1, 4, 0), (1, 1, 4, 3), (2, 2, 5, 1)];
        for (at, geometry) in [
            (2304, 64),
            (64, 8),
            (100, 4),
            (96, 12),
            (100, 96),
            (32, 16),
            (4096, 8),
            (2304, 192),
        ]
        .into_iter()
        .enumerate()
        {
            for rows in [1, 2, 5, 16] {
                if geometry.0 == 4096 && rows > 2 {
                    continue;
                }
                for shape in shapes {
                    let c = case(41 + at as u64 * 29 + rows as u64, geometry, rows, shape);
                    for round in [true, false] {
                        let separate = bits(&gate::with(false, || kernel_mix(&c, round)));
                        let before = gate_launches();
                        let fused = bits(&gate::with(true, || kernel_mix(&c, round)));
                        assert_eq!(
                            gate_launches(),
                            before + 1,
                            "H/r {geometry:?} rows {rows} {shape:?}: the gate kernel did not run"
                        );
                        assert_eq!(
                            separate, fused,
                            "H/r {geometry:?} rows {rows} {shape:?} round {round}: the gate kernel \
                             changed a bit"
                        );
                    }
                }
            }
        }
        // With the flag off it never runs.
        let c = case(3, (64, 8), 1, (3, 3, 4, 0));
        let before = gate_launches();
        gate::with(false, || kernel_mix(&c, true));
        assert_eq!(gate_launches(), before, "the gate kernel ran while off");
    }

    /// What `gate_serves` leaves to the three launches: a rank that is not whole columns, one under
    /// four or of 512 and more, a width that is no multiple of four, a pass wider than a decode.
    #[test]
    fn the_gate_kernel_leaves_the_other_shapes_to_the_three_launches() {
        assert!(gate_serves(2304, 64, 1));
        assert!(gate_serves(2304, 64, 16));
        assert!(!gate_serves(2304, 6, 1));
        assert!(!gate_serves(2304, 2, 1));
        assert!(!gate_serves(2304, 512, 1));
        assert!(!gate_serves(2302, 64, 1));
        assert!(!gate_serves(2304, 64, 17));
        // MLX's `gemv_t` splits a product's rows four ways from 256 inputs while the product is
        // narrow (under 1024 outputs, which is `2 * hidden`): that is not the kernel's order.
        assert!(!gate_serves(96, 256, 1));
        assert!(!gate_serves(508, 256, 1));
        assert!(gate_serves(512, 256, 1));
        assert!(gate_serves(96, 128, 1));
        // A shape it leaves is still the right answer through the three launches.
        let c = case(5, (96, 6), 2, (3, 3, 4, 0));
        let before = gate_launches();
        let got = bits(&gate::with(true, || kernel_mix(&c, true)));
        assert_eq!(gate_launches(), before, "the gate kernel took a rank of 6");
        assert_eq!(got, bits(&composed(&c, true, false)));
        let c = case(11, (96, 256), 1, (3, 3, 4, 0));
        let before = gate_launches();
        let got = bits(&gate::with(true, || kernel_mix(&c, true)));
        assert_eq!(
            gate_launches(),
            before,
            "the gate kernel took a rank of 256 under a narrow width"
        );
        assert_eq!(got, bits(&composed(&c, true, false)));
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

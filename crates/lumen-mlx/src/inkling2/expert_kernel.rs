//! The routed experts' matmuls of a verify block, each expert's weights read once.
//!
//! A verify pass feeds a block of `N` rows through the MoE layers and every row routes to `K`
//! experts. MLX's `gather_qmv` runs one threadgroup row for each (row, expert) pair and reads that
//! expert's weights for it: an expert two rows share is read twice, and the five rows of a typical
//! block touch 21.8 distinct experts a layer where they hold 40 pairs (routing recorded from the
//! real checkpoint: 12.4 of 16 for two rows, 28.5 of 64 for eight; random routing would give 35.3
//! of 40 for five). The expert gather is half of a block's GPU time and costs about 6.3 ms for each
//! row whatever the rows share: 11.3 ms for two rows and 31.0 ms for five on the GPU timeline,
//! against 6.3 ms for one.
//!
//! This kernel gives each *distinct* expert one threadgroup row. The pair that holds an expert
//! first (no earlier pair has the same index) is its leader: the lanes read the pairs' indices, one
//! each, and vote to find the pairs of the expert; the leader decodes the expert's weights once
//! per block of the input and adds them into one set of accumulators for each of its pairs (two
//! pairs a simdgroup, and more simdgroups for an expert more rows share). The other pairs'
//! threadgroups see an earlier holder and leave at once. No sort and no read on the host: the grid
//! is still `N * K` pairs, so nothing waits for the routing.
//!
//! The arithmetic of each pair is that of MLX's `fp_qmv_impl` (the NVFP4 matrix-vector kernel
//! `gather_qmv` runs): the same lanes, eight inputs a lane and block, the same `qdot` sum, the
//! same `simd_sum`, so the output is bit for bit what the gather gives (the tests compare bits).
//! What MLX runs differently stays MLX's: one row (nothing to share), more than eight rows (a prefill
//! chunk: `Moe::experts` sorts the pairs by expert and MLX's sorted gather still runs `gather_qmv`
//! for each pair), and the shapes its `gather_qmv_fast` takes (inputs in 512s), whose lanes add in
//! another order. A block of up to eight rows (the most a draft block makes) is not sorted at all
//! when this kernel serves it: sorting and unsorting cost kernels and the sorted gather read each
//! expert once for every pair of it. The router's top-K are distinct experts, so an expert has at most one pair a row and at
//! most `N` pairs: the kernel holds no more (a row that named an expert twice would leave its
//! second pair unwritten).
//!
//! Bit identity rests on the offline-compiled MLX library and this run-time-compiled source fusing
//! multiplies and adds alike. The shape of `qdot8` (the scale multiplies in a return, the caller
//! adds: two statements) is what makes them agree, and only a test over many values sees a
//! difference (one bfloat16 output in a million): `the_group_kernel_is_the_gather_to_the_bit_at_the_real_sizes`
//! (ignored, 60 million values; `cargo xtask test`'s kernel pass runs it) and the real-checkpoint pin.
//! Each of the 12 template variants (2 to 7 rows, w13 and w2) compiles when it is first used.
//!
//! Timed on the real shapes for 44 layers (w13 and w2) with routing recorded from decode, MLX's
//! gather against this kernel: 2 rows 11.1 ms and 8.8, 3 rows 16.2 and 11.5, 4 rows 21.2 and 14.3,
//! 5 rows 26.1 and 17.4, 6 rows 31.2 and 20.0, 7 rows 35.7 and 23.2. With nothing shared the two
//! are equal (5 rows 30.2 and 29.0); the first version, which scanned the indices one after the
//! other in each threadgroup, spent more on that scan than it saved.

use std::cell::OnceCell;

use anyhow::{Context, Result, anyhow};
use mlx_rs::{Array, Dtype};

use crate::metal_kernel::{MetalKernel, MetalKernelConfig};

lumen_flags::flag! {
    /// Run the routed experts of a verify block (two to eight rows) as one Metal kernel that reads
    /// each distinct expert's weights once for every row that routes to it, in place of MLX's
    /// `gather_qmv`, which reads them once for every (row, expert) pair, and skip the sort and
    /// unsort of the pairs a block of eight rows needs. Bit for bit what the gather gives (the
    /// tests compare bits). NVFP4 experts only; a pass of one row or of nine and more (a prefill
    /// chunk, which the model sorts) keeps MLX's kernels.
    pub(crate) group {
        env: "LUMEN_INKLING2_EXPERT_GROUP",
        default: true,
        kind: Optimization,
    }
}

/// NVFP4's quantization group: inputs that share one E4M3 scale.
const GROUP_SIZE: i32 = 16;

/// Threads of a threadgroup: two simdgroups of four output rows each, as MLX's.
const GROUP_THREADS: i32 = 64;

/// MLX runs `gather_qmv_fast`, another lane layout and so another order of the sums, when the inputs
/// are a multiple of this (`pack_factor * 2 * 32`) and the outputs of eight; those shapes stay MLX's.
const FAST_INPUTS: i32 = 512;

/// Pairs one simdgroup adds for an expert. Registers grow with it (the accumulators of every pair),
/// so a simdgroup that held a whole block's pairs ran fewer threads at once, and one pair a
/// simdgroup decoded the expert's weights again for each; on the GPU, 2 was the fastest of 1, 2, 3
/// and 7 at every row count (5 rows: 20.1, 17.4, 18.3 and 19.5 ms).
const MEMBERS: i32 = 2;

/// The rows a block may have for the kernel to serve it: the draft head proposes `block_size - 1`
/// = 7 tokens, so a verify block has 8 rows, 64 pairs, which is what the vote's 64-bit mask holds.
/// Past that (a prefill chunk) the model sorts the pairs by expert and MLX's sorted gather runs
/// `gather_qmv` for each pair, reading an expert's weights once for every pair of it.
const MAX_ROWS: i32 = 8;

/// MLX's `fp4_e2m1` and `fp8_e4m3` conversions, copied (a lookup would give the same floats, but a
/// copy cannot differ).
const HEADER: &str = r#"
inline float decode_fp4(uint bits) {
    half converted = as_type<half>(ushort((bits & 7) << 9));
    converted *= 16384.0;
    return float((bits & 8) ? -converted : converted);
}
// MLX's `qdot` for eight values: the scale multiplies in the return and the caller adds, two
// statements, so the compiler does not fuse the multiply into the add as it would in one.
inline float qdot8(const thread float* x_thread, const thread float* w, float scale) {
    float accum = 0;
    for (int i = 0; i < 2; i++) {
        accum += (x_thread[4 * i] * w[4 * i] +
                  x_thread[4 * i + 1] * w[4 * i + 1] +
                  x_thread[4 * i + 2] * w[4 * i + 2] +
                  x_thread[4 * i + 3] * w[4 * i + 3]);
    }
    return scale * accum;
}
inline float decode_scale(uint bits) {
    ushort v = bits & 127;
    ushort sign_bit = ushort((bits >> 7) & 1) << 15;
    ushort u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return float(converted * 256.0);
}
"#;

/// `w` is `[E, OUT, K_IN / 8]` uint32 and `scales` `[E, OUT, K_IN / 16]` uint8 (the expert's `OUT`
/// output rows of packed NVFP4), `x` is bfloat16 rows of `K_IN` (pair `p` reads row `p / XDIV`) and
/// `idx` the `NPAIRS` expert indices; the output is `[NPAIRS, OUT]` bfloat16.
///
/// A threadgroup is two simdgroups of four output rows (`tile` of eight), as MLX's. Its lanes take
/// eight inputs of each block of 256 and add them in the order of `qdot`; the lanes' sums are added
/// by `simd_sum`. Only the pairs of one expert share a threadgroup, so the weights of a block are
/// decoded once and used for each pair.
const SOURCE: &str = r#"
    constexpr int IN_W = K_IN / 2;
    constexpr int IN_G = K_IN / 16;
    const int pair = threadgroup_position_in_grid.x;
    const int tile = threadgroup_position_in_grid.y;
    const int simd = simdgroup_index_in_threadgroup;
    const int sg = simd % 2;
    const int grp = simd / 2;
    const int lane = thread_index_in_simdgroup;

    // The pairs that route to this expert, as a mask of pair numbers: lane `l` reads pair `l` and
    // pair `l + 32` (at most 64 pairs), one load each, and the simdgroup votes.
    const uint expert = idx[pair];
    const bool has_lo = lane < NPAIRS;
    const bool has_hi = lane + 32 < NPAIRS;
    const bool same_lo = has_lo && idx[lane] == expert;
    const bool same_hi = has_hi && idx[lane + 32] == expert;
    ulong mask = (ulong)simd_ballot(same_lo) | ((ulong)simd_ballot(same_hi) << 32);
    // An earlier pair holds the expert: that pair's threadgroup does the work.
    if ((mask & ((1UL << pair) - 1UL)) != 0UL) {
        return;
    }
    for (int skip = 0; skip < grp * MT; skip++) {
        mask &= mask - 1UL;
    }
    int member[MT];
    int count = 0;
    for (int m = 0; m < MT; m++) {
        member[m] = 0;
        if (mask != 0UL) {
            member[m] = (int)ctz(mask);
            mask &= mask - 1UL;
            count++;
        }
    }
    // This simdgroup's share of the expert's pairs is empty: the simdgroups of one group share
    // the weights through the cache, so a group with nothing to add does nothing.
    if (count == 0) {
        return;
    }
    int xoff[MT];
    for (int m = 0; m < MT; m++) {
        xoff[m] = (member[m] / XDIV) * K_IN;
    }

    const int out_row = tile * 8 + sg * 4;
    const device uint8_t* wb =
        (const device uint8_t*)w + ((size_t)expert * OUT + out_row) * IN_W + lane * 4;
    const device uint8_t* sb =
        (const device uint8_t*)scales + ((size_t)expert * OUT + out_row) * IN_G + lane / 2;

    float result[MT][4];
    for (int m = 0; m < MT; m++) {
        for (int r = 0; r < 4; r++) {
            result[m][r] = 0.0f;
        }
    }

    for (int k = 0; k < K_IN; k += 256) {
        const int remaining = clamp(K_IN - k - lane * 8, 0, 8);
        if (remaining > 0) {
            float d[4][8];
            float s[4];
            for (int r = 0; r < 4; r++) {
                const uint pack = *(const device uint*)(wb + r * IN_W);
                s[r] = decode_scale(sb[r * IN_G]);
                for (int j = 0; j < 8; j++) {
                    d[r][j] = decode_fp4(pack >> (4 * j));
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; m++) {
                if (m < count) {
                    // One value at a time, as MLX's `load_vector`: a vector load measured the same and
                    // would assume the row starts on an 8-byte boundary.
                    const device bfloat16_t* xp = x + xoff[m] + k + lane * 8;
                    float xt[8];
                    for (int j = 0; j < 8; j++) {
                        xt[j] = float(xp[j]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; r++) {
                        result[m][r] += qdot8(xt, d[r], s[r]);
                    }
                }
            }
        }
        wb += 128;
        sb += 16;
    }

    #pragma unroll
    for (int m = 0; m < MT; m++) {
        if (m < count) {
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const float total = simd_sum(result[m][r]);
                if (lane == 0) {
                    y[(size_t)member[m] * OUT + out_row + r] = static_cast<bfloat16_t>(total);
                }
            }
        }
    }
"#;

thread_local! {
    /// MLX keeps one stream per thread and the engine decodes on one thread, so the kernel is
    /// built once per thread rather than per call.
    static KERNEL: OnceCell<MetalKernel> = const { OnceCell::new() };
}

fn with_kernel<R>(f: impl FnOnce(&MetalKernel) -> Result<R>) -> Result<R> {
    KERNEL.with(|cell| {
        if cell.get().is_none() {
            // The name is a literal: `cargo xtask test` reads the names off `MetalKernel::new`.
            let built = MetalKernel::new_with_header(
                "inkling2_expert_group",
                &["w", "scales", "x", "idx"],
                &["y"],
                HEADER,
                SOURCE,
                /* ensure_row_contiguous */ true,
                /* atomic_outputs */ false,
            )?;
            let _ = cell.set(built);
        }
        f(cell
            .get()
            .ok_or_else(|| anyhow!("the expert group kernel is missing"))?)
    })
}

#[cfg(test)]
thread_local! {
    static LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many gathers have run as this kernel on this thread (a test's check that they ran).
#[cfg(test)]
pub(super) fn launches() -> usize {
    LAUNCHES.with(std::cell::Cell::get)
}

/// Whether [`group_gather`] can run this gather and give MLX's bits: NVFP4 weights of group 16 and
/// 4 bits, bfloat16 rows, uint32 indices `[N, K]` of distinct experts a row with `N` in
/// `2..=MAX_ROWS` (one row has nothing to share) and at most 64 pairs, `x` `[N, 1, 1, I]` or
/// `[N, K, 1, I]`, outputs in eights and inputs in whole quantization groups (the lane's eight
/// inputs divide them), and not the shapes MLX's fast kernel takes.
pub(super) fn serves(
    x: &Array,
    w: &Array,
    scales: &Array,
    idx: &Array,
    group_size: i32,
    bits: i32,
) -> bool {
    serves_for(x.shape(), x.dtype(), w, scales, idx, group_size, bits)
}

/// [`serves`] for rows described by their shape and dtype: the model asks before it has made the
/// second projection's input (`[N, K, 1, I]`), to decide whether to sort a block's pairs at all.
pub(super) fn serves_for(
    x_shape: &[i32],
    x_dtype: Dtype,
    w: &Array,
    scales: &Array,
    idx: &Array,
    group_size: i32,
    bits: i32,
) -> bool {
    if !group::get() || group_size != GROUP_SIZE || bits != 4 {
        return false;
    }
    let (&[rows, top_k], &[experts, outputs, packed]) = (idx.shape(), w.shape()) else {
        return false;
    };
    let inputs = packed * 8;
    let rows_ok = match *x_shape {
        [n, 1, 1, i] => n == rows && i == inputs,
        [n, k, 1, i] => n == rows && k == top_k && i == inputs,
        _ => false,
    };
    rows_ok
        && x_dtype == Dtype::Bfloat16
        && idx.dtype() == Dtype::Uint32
        && w.dtype() == Dtype::Uint32
        && scales.dtype() == Dtype::Uint8
        && scales.shape() == [experts, outputs, inputs / GROUP_SIZE]
        && (2..=MAX_ROWS).contains(&rows)
        && rows * top_k <= 64
        && inputs % GROUP_SIZE == 0
        && outputs % 8 == 0
        && inputs % FAST_INPUTS != 0
}

/// MLX's `gather_qmm(x, w, scales, rhs_indices = idx, transpose)` for NVFP4 (group 16, 4 bits,
/// no global scale, unsorted): `x` is `[N, 1, 1, I]` (the row shared by its `K` experts) or
/// `[N, K, 1, I]` (a row each), `idx` `[N, K]` uint32; the output is `[N, K, 1, O]`. Only for what
/// [`serves`] accepts.
pub(super) fn group_gather(x: &Array, w: &Array, scales: &Array, idx: &Array) -> Result<Array> {
    gather_members(x, w, scales, idx, MEMBERS)
}

/// [`group_gather`] with `members` pairs a simdgroup (the tests run every layout).
fn gather_members(
    x: &Array,
    w: &Array,
    scales: &Array,
    idx: &Array,
    members: i32,
) -> Result<Array> {
    anyhow::ensure!(
        serves(x, w, scales, idx, GROUP_SIZE, 4),
        "the expert group kernel does not serve this gather (x {:?} {:?}, w {:?}, idx {:?} {:?})",
        x.shape(),
        x.dtype(),
        w.shape(),
        idx.shape(),
        idx.dtype()
    );
    #[cfg(test)]
    LAUNCHES.with(|c| c.set(c.get() + 1));

    let (rows, top_k) = (idx.shape()[0], idx.shape()[1]);
    let (outputs, inputs) = (w.shape()[1], w.shape()[2] * 8);
    // The row a pair reads: its token's, shared by the token's experts, or its own.
    let per_row = if x.shape()[1] == 1 { top_k } else { 1 };
    let pairs = rows * top_k;
    let members = members.clamp(1, rows);
    let groups = (rows + members - 1) / members;
    let threads = GROUP_THREADS * groups;
    let mut out = with_kernel(|k| {
        let config = MetalKernelConfig::new();
        for (name, value) in [
            ("K_IN", inputs),
            ("OUT", outputs),
            ("XDIV", per_row),
            ("NPAIRS", pairs),
            ("MT", members),
        ] {
            config.add_template_arg_int(name, value)?;
        }
        config.set_grid(pairs * threads, outputs / 8, 1)?;
        config.set_thread_group(threads, 1, 1)?;
        config.add_output_arg(&[rows, top_k, 1, outputs], Dtype::Bfloat16)?;
        k.apply(&[w, scales, x, idx], &config, 1)
            .context("the expert group kernel failed")
    })?;
    Ok(out.swap_remove(0))
}

/// Random NVFP4 experts, rows and routing for the tests of this kernel and of its call site.
#[cfg(test)]
pub(in crate::inkling2) mod support {
    use mlx_rs::{Array, Dtype};

    use crate::native_quant::{MODE_NVFP4, gather_qmm_with_mode};

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    /// Random packed NVFP4 weights (any nibble) and E4M3 scales of moderate size.
    pub(in crate::inkling2) fn weights(
        seed: u64,
        experts: i32,
        outputs: i32,
        inputs: i32,
    ) -> (Array, Array) {
        let mut s = seed;
        let w: Vec<u32> = (0..experts * outputs * inputs / 8)
            .map(|_| lcg(&mut s))
            .collect();
        let sc: Vec<u8> = (0..experts * outputs * inputs / 16)
            .map(|_| (0x28 + (lcg(&mut s) % 0x20) as u8) | (((lcg(&mut s) & 1) as u8) << 7))
            .collect();
        (
            Array::from_slice(&w, &[experts, outputs, inputs / 8]),
            Array::from_slice(&sc, &[experts, outputs, inputs / 16]),
        )
    }

    /// Random packed 4-bit affine weights (any nibble), bfloat16 scales of moderate size and
    /// biases, group size 64.
    pub(in crate::inkling2) fn affine_weights(
        seed: u64,
        experts: i32,
        outputs: i32,
        inputs: i32,
    ) -> (Array, Array, Array) {
        let mut s = seed;
        let w: Vec<u32> = (0..experts * outputs * inputs / 8)
            .map(|_| lcg(&mut s))
            .collect();
        let mut small = |n: i32, spread: f32, shift: f32| {
            let v: Vec<f32> = (0..n)
                .map(|_| ((lcg(&mut s) >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * spread + shift)
                .collect();
            Array::from_slice(&v, &[experts, outputs, inputs / 64])
                .as_dtype(Dtype::Bfloat16)
                .unwrap()
        };
        let groups = experts * outputs * inputs / 64;
        let sc = small(groups, 0.05, 0.06);
        let bi = small(groups, 0.4, 0.0);
        (
            Array::from_slice(&w, &[experts, outputs, inputs / 8]),
            sc,
            bi,
        )
    }

    /// Rows of bfloat16 values over a wide range of magnitudes (a factor of 2^16 between them, as a
    /// real model's activations have). Products of an FP4 weight and a bfloat16 value are exact in
    /// float, and so are sums of values of one size: with similar magnitudes the order of the
    /// additions and the fusing of a multiply into an add could not change a bit, and a test could
    /// not tell a kernel that adds in another order from one that does not.
    pub(in crate::inkling2) fn rows_bf16(seed: u64, shape: &[i32]) -> Array {
        let mut s = seed;
        let n: i32 = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|i| {
                let x = (lcg(&mut s) >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                let magnitude = 2f32.powi((lcg(&mut s) % 17) as i32 - 8);
                if i % 11 == 0 {
                    0.0
                } else {
                    x * 4.0 * magnitude
                }
            })
            .collect();
        Array::from_slice(&v, shape)
            .as_dtype(Dtype::Bfloat16)
            .unwrap()
    }

    pub(in crate::inkling2) fn bits(a: &Array) -> Vec<u32> {
        let a = mlx_rs::ops::reshape(a.as_dtype(Dtype::Float32).unwrap(), &[-1]).unwrap();
        a.eval().unwrap();
        a.as_slice::<f32>().iter().map(|x| x.to_bits()).collect()
    }

    /// Indices of `rows` tokens: `kind` 0 random (some shared), 1 all rows the same experts, 2 no
    /// two pairs the same, 3 a heavy overlap (a few experts).
    pub(in crate::inkling2) fn indices(
        seed: u64,
        rows: i32,
        top_k: i32,
        experts: i32,
        kind: u32,
    ) -> Array {
        let mut s = seed;
        let mut v = Vec::new();
        for r in 0..rows {
            let mut row: Vec<u32> = Vec::new();
            while (row.len() as i32) < top_k {
                let e = match kind {
                    1 => row.len() as u32,
                    2 => (r * top_k) as u32 + row.len() as u32,
                    3 => lcg(&mut s) % (top_k as u32 + 3),
                    _ => lcg(&mut s) % experts as u32,
                };
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            v.extend(row);
        }
        Array::from_slice(&v, &[rows, top_k])
    }

    pub(in crate::inkling2) fn reference(x: &Array, w: &Array, sc: &Array, idx: &Array) -> Array {
        gather_qmm_with_mode(
            x,
            w,
            sc,
            None,
            None,
            Some(idx),
            true,
            16,
            4,
            MODE_NVFP4,
            false,
        )
        .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::support::{bits, indices, reference, rows_bf16, weights};
    use super::*;
    use crate::native_quant::{MODE_AFFINE, MODE_NVFP4, gather_qmm_with_mode};

    /// The kernel is MLX's gather to the bit: the real expert shapes (w13: 2304 inputs, w2: 1152, a
    /// width whose last block holds half the lanes), the row counts of a verify block, routing that
    /// shares nothing, everything or something, a row each (w2) or one row for its experts (w13),
    /// and every layout of pairs over simdgroups.
    #[test]
    fn the_group_kernel_is_the_gather_to_the_bit() {
        let top_k = 8;
        let experts = 64; // at least MAX_ROWS * K, so a routing can share nothing
        for (at, (inputs, outputs)) in [(2304, 64), (1152, 64), (768, 16), (640, 8), (256, 24)]
            .into_iter()
            .enumerate()
        {
            let (w, sc) = weights(11 + at as u64, experts, outputs, inputs);
            for rows in 2..=MAX_ROWS {
                for kind in 0..4 {
                    let idx = indices(
                        100 + rows as u64 * 7 + kind as u64,
                        rows,
                        top_k,
                        experts,
                        kind,
                    );
                    for shared in [true, false] {
                        let x = if shared {
                            rows_bf16(900 + rows as u64, &[rows, 1, 1, inputs])
                        } else {
                            rows_bf16(950 + rows as u64, &[rows, top_k, 1, inputs])
                        };
                        assert!(serves(&x, &w, &sc, &idx, 16, 4), "I {inputs} O {outputs}");
                        let want = bits(&reference(&x, &w, &sc, &idx));
                        for members in [1, 2, 3, 7] {
                            let got = bits(&gather_members(&x, &w, &sc, &idx, members).unwrap());
                            let wrong = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                            assert!(
                                want.len() == got.len() && wrong == 0,
                                "I {inputs} O {outputs} rows {rows} routing {kind} shared {shared} \
                                 members {members}: {wrong} of {} values changed a bit",
                                want.len()
                            );
                        }
                    }
                }
            }
        }
    }

    /// MLX's sorted gather for the fp modes runs in this fork as a 32-row tile that skips the
    /// multiplication of its empty 8-row blocks (an expert's last tile holds a few rows);
    /// `MLX_GATHER_QMM_STOCK_TILE=1` restores the 16-row tile. Every output element still sums the same
    /// products in the same order, so the two give the same bits: here over widths that are not
    /// multiples of 32 (every branch of the tile's loop), skewed and spread routing, and blocks
    /// of 64 to 512 rows. The environment is process-wide, so this runs with the other tests one at
    /// a time (as the repository's runs do).
    #[test]
    fn the_sorted_gather_tile_gives_the_stock_tiles_bits() {
        fn stock_tile(on: bool) {
            // SAFETY: tests run one at a time (`--test-threads=1`), so nothing reads the environment
            // while it is changed.
            unsafe {
                if on {
                    std::env::set_var("MLX_GATHER_QMM_STOCK_TILE", "1");
                } else {
                    std::env::remove_var("MLX_GATHER_QMM_STOCK_TILE");
                }
            }
        }
        let (experts, top_k) = (16, 4);
        let mut compared = 0usize;
        for (at, (inputs, outputs)) in [(160, 72), (144, 40), (96, 64)].into_iter().enumerate() {
            let (w, sc) = weights(51 + at as u64, experts, outputs, inputs);
            for rows in [16, 64, 128, 512] {
                for kind in [0u32, 3] {
                    let routed = indices(
                        70 + rows as u64 + u64::from(kind),
                        rows,
                        top_k,
                        experts,
                        kind,
                    );
                    let flat = mlx_rs::ops::reshape(&routed, &[-1]).unwrap();
                    flat.eval().unwrap();
                    let mut sorted: Vec<u32> = flat.as_slice::<u32>().to_vec();
                    sorted.sort_unstable();
                    let pairs = sorted.len() as i32;
                    let idx = Array::from_slice(&sorted, &[pairs]);
                    let x = rows_bf16(80 + rows as u64, &[pairs, 1, inputs]);
                    let call = || {
                        gather_qmm_with_mode(
                            &x,
                            &w,
                            &sc,
                            None,
                            None,
                            Some(&idx),
                            true,
                            16,
                            4,
                            MODE_NVFP4,
                            true,
                        )
                        .unwrap()
                    };
                    stock_tile(true);
                    let want = bits(&call());
                    stock_tile(false);
                    let got = bits(&call());
                    let wrong = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                    compared += want.len();
                    assert!(
                        want.len() == got.len() && wrong == 0,
                        "I {inputs} O {outputs} rows {rows} routing {kind}: {wrong} of {} values changed a bit",
                        want.len()
                    );
                }
            }
        }
        // The affine experts (4 bits, group 64) take the same tile through their own kernel.
        for (at, (inputs, outputs)) in [(192, 72), (128, 40), (320, 64)].into_iter().enumerate() {
            let (w, sc, bi) =
                super::support::affine_weights(91 + at as u64, experts, outputs, inputs);
            for rows in [16, 64, 128, 512] {
                for kind in [0u32, 3] {
                    let routed = indices(
                        170 + rows as u64 + u64::from(kind),
                        rows,
                        top_k,
                        experts,
                        kind,
                    );
                    let flat = mlx_rs::ops::reshape(&routed, &[-1]).unwrap();
                    flat.eval().unwrap();
                    let mut sorted: Vec<u32> = flat.as_slice::<u32>().to_vec();
                    sorted.sort_unstable();
                    let pairs = sorted.len() as i32;
                    let idx = Array::from_slice(&sorted, &[pairs]);
                    let x = rows_bf16(180 + rows as u64, &[pairs, 1, inputs]);
                    let call = || {
                        gather_qmm_with_mode(
                            &x,
                            &w,
                            &sc,
                            Some(&bi),
                            None,
                            Some(&idx),
                            true,
                            64,
                            4,
                            MODE_AFFINE,
                            true,
                        )
                        .unwrap()
                    };
                    stock_tile(true);
                    let want = bits(&call());
                    stock_tile(false);
                    let got = bits(&call());
                    let wrong = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                    compared += want.len();
                    assert!(
                        want.len() == got.len() && wrong == 0,
                        "affine I {inputs} O {outputs} rows {rows} routing {kind}: {wrong} of {} values changed a bit",
                        want.len()
                    );
                }
            }
        }
        stock_tile(false);
        eprintln!("sorted gather tile against the stock tile: {compared} values, same bits");
    }

    /// The real expert shapes (128 experts, 2304 outputs; w13 reads 2304 inputs, w2 1152), over
    /// many routings and rows: a difference in the last bit of a sum shows in a bfloat16 output
    /// only about once in a million values, which the small shapes of the other test cannot see.
    #[test]
    #[ignore = "needs a Metal device and 1.5 GB of random experts at the real shapes (synthetic tensors)"]
    fn the_group_kernel_is_the_gather_to_the_bit_at_the_real_sizes() {
        let mut compared = 0usize;
        for (at, (inputs, outputs)) in [(2304, 2304), (1152, 2304)].into_iter().enumerate() {
            let (w, sc) = weights(31 + at as u64, 128, outputs, inputs);
            for round in 0..60u64 {
                for rows in [2, 3, 4, 5, 6, 7, 8] {
                    let idx = indices(40 + round * 13 + rows as u64, rows, 8, 128, 0);
                    let x = if at == 0 {
                        rows_bf16(60 + round, &[rows, 1, 1, inputs])
                    } else {
                        rows_bf16(61 + round, &[rows, 8, 1, inputs])
                    };
                    let want = bits(&reference(&x, &w, &sc, &idx));
                    let got = bits(&group_gather(&x, &w, &sc, &idx).unwrap());
                    let wrong = want.iter().zip(&got).filter(|(a, b)| a != b).count();
                    compared += want.len();
                    assert!(
                        wrong == 0,
                        "I {inputs} O {outputs} rows {rows} round {round}: {wrong} of {} values \
                         changed a bit ({compared} compared before)",
                        want.len()
                    );
                }
            }
        }
        eprintln!("{compared} values compared at the real sizes, none differs");
    }

    /// What `serves` leaves to MLX: one row, more than eight rows (a prefill chunk), the shapes of
    /// MLX's fast kernel, other quantizations, other dtypes, and shapes that do not match.
    #[test]
    fn the_group_kernel_leaves_the_other_gathers_to_mlx() {
        let (w, sc) = weights(3, 16, 64, 2304);
        let x = |rows| rows_bf16(1, &[rows, 1, 1, 2304]);
        let idx = |rows| indices(2, rows, 8, 16, 0);
        assert!(serves(&x(2), &w, &sc, &idx(2), 16, 4));
        assert!(serves(&x(7), &w, &sc, &idx(7), 16, 4));
        assert!(
            serves(&x(8), &w, &sc, &idx(8), 16, 4),
            "a draft block of eight rows is 64 pairs"
        );
        assert!(
            !serves(&x(1), &w, &sc, &idx(1), 16, 4),
            "one row has nothing to share"
        );
        assert!(
            !serves(&x(9), &w, &sc, &idx(9), 16, 4),
            "nine rows are a prefill chunk"
        );
        assert!(
            !serves(&x(2), &w, &sc, &idx(2), 32, 4),
            "group 32 is mxfp4 or affine"
        );
        assert!(!serves(&x(2), &w, &sc, &idx(2), 16, 8), "8 bits");
        let x_f32 = rows_bf16(1, &[2, 1, 1, 2304])
            .as_dtype(Dtype::Float32)
            .unwrap();
        assert!(!serves(&x_f32, &w, &sc, &idx(2), 16, 4), "float32 rows");
        let signed = idx(2).as_dtype(Dtype::Int32).unwrap();
        assert!(!serves(&x(2), &w, &sc, &signed, 16, 4), "int32 indices");
        assert!(
            !serves(&x(3), &w, &sc, &idx(2), 16, 4),
            "rows that are not the indices'"
        );
        assert!(
            !serves(&rows_bf16(1, &[2, 1, 1, 2296]), &w, &sc, &idx(2), 16, 4),
            "inputs"
        );
        let (wf, scf) = weights(4, 16, 64, 1024);
        let xf = rows_bf16(1, &[2, 1, 1, 1024]);
        assert!(
            !serves(&xf, &wf, &scf, &idx(2), 16, 4),
            "inputs of 512s are MLX's fast kernel"
        );
        // 2312 inputs are 289 words and 144 groups of 16 and a half: a scale short of the inputs.
        let wg = Array::from_slice(&vec![0u32; 16 * 64 * 289], &[16, 64, 289]);
        let scg = Array::from_slice(&vec![0x30u8; 16 * 64 * 144], &[16, 64, 144]);
        let xg = rows_bf16(1, &[2, 1, 1, 2312]);
        assert!(
            !serves(&xg, &wg, &scg, &idx(2), 16, 4),
            "inputs not in whole groups"
        );
        let (wo, sco) = weights(5, 16, 60, 2304);
        assert!(
            !serves(&x(2), &wo, &sco, &idx(2), 16, 4),
            "outputs not in eights"
        );
        // Fewer experts a token: nine rows are 36 pairs, which MLX does not sort, but the kernel was
        // checked for up to eight rows. More: seventy pairs do not fit the vote.
        let x9 = rows_bf16(1, &[9, 1, 1, 2304]);
        assert!(
            !serves(&x9, &w, &sc, &indices(2, 9, 4, 16, 0), 16, 4),
            "nine rows of four"
        );
        let x7 = rows_bf16(1, &[7, 1, 1, 2304]);
        assert!(
            !serves(&x7, &w, &sc, &indices(2, 7, 10, 16, 0), 16, 4),
            "seventy pairs"
        );
        group::with(false, || {
            assert!(!serves(&x(2), &w, &sc, &idx(2), 16, 4), "the flag is off");
        });
    }
}

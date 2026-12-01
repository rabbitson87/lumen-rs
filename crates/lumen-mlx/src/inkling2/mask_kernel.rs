//! The additive attention mask of a prefill block as one Metal kernel.
//!
//! [`ops::composed_band_mask`](super::ops::composed_band_mask) is the plain form: a gather of the
//! relative bias by distance, two selects (the band's far edge, the keys a query may not see), the
//! sink's logit cast to the query's dtype, a fill and a concatenation, about nine launches and four
//! mask-sized intermediates for each of a chunk's layer visits. The mask is only a selection of
//! values: this writes the same elements in one pass, one thread for each, so it is bit for bit what
//! the plain form gives and no arithmetic is involved.
//!
//! Prefill-sized blocks only (more than [`DECODE_ROWS`] queries, one sequence): a decode step keeps
//! the plain form, whose geometry it shares between layers.

use std::cell::OnceCell;

use anyhow::{Context, Result, anyhow};
use mlx_rs::{Array, Dtype};

use super::ops::{BlockSpan, DECODE_ROWS};
use crate::metal_kernel::{MetalKernel, MetalKernelConfig};

lumen_flags::flag! {
    /// Build the attention mask of a prefill block in one Metal kernel in place of the composed
    /// ops (a gather of the relative bias, two selects, a cast, a fill and a concatenation: about
    /// nine launches and four mask-sized intermediates a layer visit). The mask is a selection of
    /// values, so its bits are the composed ops' bits. Blocks of more than a decode step's rows
    /// only. `=0` restores the composed ops.
    pub(crate) kernel {
        env: "LUMEN_INKLING2_MASK_KERNEL",
        default: true,
        kind: Optimization,
    }
}

/// Whether the mask of a prefill block runs as a kernel.
pub(super) fn enabled() -> bool {
    kernel::get()
}

#[cfg(test)]
thread_local! {
    static LAUNCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many times the kernel has been launched on this thread (a test's check that it ran).
#[cfg(test)]
pub(super) fn launches() -> usize {
    LAUNCHES.with(std::cell::Cell::get)
}

/// Threads of a threadgroup along the columns of the mask.
const THREADS: i32 = 128;

/// `rel` is `[1, L, Hq, R]` (the bias by backward distance), `sink` `[1, L, Hq]`, `params` ten
/// `int`s: the block's first query `i0`, its query count `nq`, `Hq`, the keys before the band
/// `fl = f - lo`, the band's key count `near`, the mask's columns `ncols = 1 + s - lo`, the band's
/// shift `a0 - f`, `R`, the window (0 for a global layer) and whether the keys before the band are
/// masked (a sliding layer). The output is `[1, Hq, nq, ncols]` in `T`, the query's dtype. Column 0
/// is the sink's logit, then `fl` filled columns, the band, and `-inf` after it. A key `j` of the
/// band lies `dist = i + shift - j` behind query `i`: visible from `dist >= 0` (and below the
/// window), reading the bias at `dist` clipped into the band, and `0` where `dist >= R`.
const SOURCE: &str = r#"
    const int col = (int)thread_position_in_grid.x;
    const int i = (int)thread_position_in_grid.y;
    const int h = (int)thread_position_in_grid.z;
    const int i0 = params[0];
    const int nq = params[1];
    const int hq = params[2];
    const int fl = params[3];
    const int near = params[4];
    const int ncols = params[5];
    const int shift = params[6];
    const int r = params[7];
    const int window = params[8];
    const int fill_masked = params[9];
    if (col >= ncols) {
        return;
    }
    const size_t row = (size_t)(i0 + i) * hq + h;
    float v;
    if (col == 0) {
        v = static_cast<float>(sink[row]);
    } else if (col <= fl) {
        v = fill_masked != 0 ? -INFINITY : 0.0f;
    } else if (col <= fl + near) {
        const int dist = i + shift - (col - 1 - fl);
        const bool visible = dist >= 0 && (window == 0 || dist < window);
        const int clipped = min(max(dist, 0), r - 1);
        const float bias = static_cast<float>(rel[row * r + clipped]);
        v = visible ? (dist < r ? bias : 0.0f) : -INFINITY;
    } else {
        v = -INFINITY;
    }
    out[((size_t)h * nq + i) * ncols + col] = static_cast<T>(v);
"#;

thread_local! {
    /// MLX keeps one stream per thread and the engine runs on one thread, so the kernel is built
    /// once per thread rather than per call.
    static KERNEL: OnceCell<MetalKernel> = const { OnceCell::new() };
}

fn with_kernel<R>(f: impl FnOnce(&MetalKernel) -> Result<R>) -> Result<R> {
    KERNEL.with(|cell| {
        if cell.get().is_none() {
            // The name is a literal: `cargo xtask test` reads the names off `MetalKernel::new`.
            let built = MetalKernel::new(
                "inkling2_band_mask",
                &["rel", "sink", "params"],
                &["out"],
                SOURCE,
                /* ensure_row_contiguous */ true,
                /* atomic_outputs */ false,
            )?;
            let _ = cell.set(built);
        }
        f(cell
            .get()
            .ok_or_else(|| anyhow!("the band mask kernel is missing"))?)
    })
}

fn is_float(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32)
}

/// [`ops::composed_band_mask`](super::ops::composed_band_mask) as one launch, or `None` when the
/// kernel is off or the block is not one it serves (a decode step's rows, more than one sequence,
/// shapes other than the model's, a dtype other than a float).
pub(super) fn band_mask(
    span: &BlockSpan,
    rel: &Array,
    sink: &Array,
    q_dtype: Dtype,
) -> Result<Option<Array>> {
    let nq = span.i1 - span.i0;
    if !enabled()
        || span.b != 1
        || nq <= DECODE_ROWS as i32
        || !is_float(q_dtype)
        || !is_float(rel.dtype())
        || !is_float(sink.dtype())
    {
        return Ok(None);
    }
    let &[1, length, heads, r] = rel.shape() else {
        return Ok(None);
    };
    let (f, hi, lo, s) = (span.f, span.hi, span.lo, span.s);
    if heads != span.hq
        || r != span.r
        || sink.shape() != [1, length, heads]
        || span.i1 > length
        || !(0 <= lo && lo <= f && f <= hi && hi <= s)
    {
        return Ok(None);
    }
    let ncols = 1 + s - lo;
    let params = Array::from_slice(
        &[
            span.i0,
            nq,
            heads,
            f - lo,
            hi - f,
            ncols,
            span.a0 - f,
            r,
            span.window,
            i32::from(span.window > 0),
        ],
        &[10],
    );
    #[cfg(test)]
    LAUNCHES.with(|n| n.set(n.get() + 1));
    let mut outputs = with_kernel(|kernel| {
        let config = MetalKernelConfig::new();
        config.add_template_arg_dtype("T", q_dtype)?;
        config.set_grid((ncols + THREADS - 1) / THREADS * THREADS, nq, heads)?;
        config.set_thread_group(THREADS, 1, 1)?;
        config.add_output_arg(&[1, heads, nq, ncols], q_dtype)?;
        kernel
            .apply(&[rel, sink, &params], &config, 1)
            .context("the band mask kernel failed")
    })?
    .into_iter();
    Ok(Some(outputs.next().ok_or_else(|| {
        anyhow!("the band mask kernel returned no mask")
    })?))
}

#[cfg(test)]
mod tests {
    use super::super::ops::composed_band_mask;
    use super::*;

    /// A reproducible stream of floats in `[-4, 4)`.
    fn noise(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0) * 4.0
            })
            .collect()
    }

    fn array(seed: u64, shape: &[i32], dtype: Dtype) -> Array {
        let n: i32 = shape.iter().product();
        Array::from_slice(&noise(seed, n as usize), shape)
            .as_dtype(dtype)
            .unwrap()
    }

    /// The bits of `a` as float32 (every dtype under test widens exactly), in row-major order.
    fn bits(a: &Array) -> Vec<u32> {
        let flat = mlx_rs::ops::reshape(a.as_dtype(Dtype::Float32).unwrap(), &[-1]).unwrap();
        flat.eval().unwrap();
        flat.as_slice::<f32>().iter().map(|x| x.to_bits()).collect()
    }

    /// The model's blocks, as `masked_attention` cuts them: `length` queries after `prefix` earlier
    /// keys, cut at `cuts`, in a global layer (`window` 0) or a sliding one (`window == r`).
    fn span(
        prefix: i32,
        length: i32,
        (i0, i1): (i32, i32),
        window: i32,
        r: i32,
        hq: i32,
    ) -> BlockSpan {
        let s = prefix + length;
        let lo = if window > 0 {
            (s - length - window + 1).max(0)
        } else {
            0
        };
        let a0 = s - length + i0;
        BlockSpan {
            b: 1,
            hq,
            i0,
            i1,
            lo,
            f: lo.max(a0 - r + 1),
            hi: s - length + i1,
            s,
            a0,
            r,
            window,
        }
    }

    /// The kernel's mask is the composed mask to the bit: global and sliding layers, a prompt with
    /// and without earlier keys, whole passes and blocks cut inside them (a first query other than
    /// 0), a band narrower and wider than the keys, and every pairing of float dtypes of the query,
    /// the bias and the sink.
    #[test]
    fn the_mask_is_the_composed_mask_to_the_bit() {
        let floats = [Dtype::Bfloat16, Dtype::Float32, Dtype::Float16];
        let mut cases = 0;
        for (r, hq) in [(8, 3), (40, 2), (64, 1)] {
            for window in [0, r] {
                for prefix in [0, 5, 30, 90] {
                    for cut in [(0, 40), (0, 20), (20, 40), (7, 40)] {
                        let sp = span(prefix, 40, cut, window, r, hq);
                        for q in floats {
                            for (rd, sd) in [
                                (Dtype::Bfloat16, Dtype::Bfloat16),
                                (Dtype::Float32, Dtype::Float32),
                                (Dtype::Bfloat16, Dtype::Float32),
                                (Dtype::Float32, Dtype::Bfloat16),
                                (Dtype::Float16, Dtype::Float16),
                            ] {
                                let rel = array(3 + cases, &[1, 40, hq, r], rd);
                                let sink = array(9 + cases, &[1, 40, hq], sd);
                                let want = composed_band_mask(&sp, &rel, &sink, q).unwrap();
                                let got = band_mask(&sp, &rel, &sink, q)
                                    .unwrap()
                                    .expect("the kernel serves this block");
                                assert_eq!(got.dtype(), want.dtype(), "the dtype");
                                assert_eq!(got.shape(), want.shape(), "the shape");
                                assert_eq!(
                                    bits(&got),
                                    bits(&want),
                                    "r {r} window {window} prefix {prefix} cut {cut:?} q {q:?} rel {rd:?} sink {sd:?}"
                                );
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        eprintln!("band mask kernel against the composed mask: {cases} cases, same bits");
    }

    /// Only prefill-sized blocks of one sequence run it: a decode step's rows, a flag off and shapes
    /// other than the model's get `None` and launch nothing.
    #[test]
    fn only_prefill_sized_blocks_of_one_sequence_take_the_kernel() {
        let (hq, r) = (3, 8);
        let rel = array(1, &[1, 40, hq, r], Dtype::Bfloat16);
        let sink = array(2, &[1, 40, hq], Dtype::Bfloat16);
        let before = launches();
        let decode = span(0, 40, (0, DECODE_ROWS as i32), 0, r, hq);
        assert!(
            band_mask(&decode, &rel, &sink, Dtype::Bfloat16)
                .unwrap()
                .is_none(),
            "a block of {DECODE_ROWS} rows is a decode step's"
        );
        let prefill = span(0, 40, (0, DECODE_ROWS as i32 + 1), 0, r, hq);
        kernel::with(false, || {
            assert!(
                band_mask(&prefill, &rel, &sink, Dtype::Bfloat16)
                    .unwrap()
                    .is_none(),
                "the flag is off"
            );
        });
        let two = BlockSpan { b: 2, ..prefill };
        assert!(
            band_mask(&two, &rel, &sink, Dtype::Bfloat16)
                .unwrap()
                .is_none(),
            "two sequences"
        );
        let wide = BlockSpan {
            hq: hq + 1,
            ..span(0, 40, (0, 20), 0, r, hq)
        };
        assert!(
            band_mask(&wide, &rel, &sink, Dtype::Bfloat16)
                .unwrap()
                .is_none(),
            "a head count that is not the bias's"
        );
        let ints = array(3, &[1, 40, hq, r], Dtype::Int32);
        assert!(
            band_mask(
                &span(0, 40, (0, 20), 0, r, hq),
                &ints,
                &sink,
                Dtype::Bfloat16
            )
            .unwrap()
            .is_none(),
            "an integer bias"
        );
        assert_eq!(launches(), before, "none of them launched the kernel");
        assert!(
            band_mask(
                &span(0, 40, (0, 20), 0, r, hq),
                &rel,
                &sink,
                Dtype::Bfloat16
            )
            .unwrap()
            .is_some()
        );
        assert_eq!(launches(), before + 1, "a prefill block launches it once");
    }
}

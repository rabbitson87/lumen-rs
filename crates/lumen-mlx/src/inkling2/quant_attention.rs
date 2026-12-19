//! Attention over a global layer's keys and values kept affine-quantized (`visit_kv`).
//!
//! The dense attention (`ops::banded_sink_attention`) hands the keys to MLX's fused SDPA, which
//! takes bfloat16 rows, so a quantized cache needs its own two ways, chosen by the rows of the
//! pass:
//!
//! * **A few rows** (a decode step, a verify block): the scores come straight from the quantized
//!   keys with `quantized_matmul`, the layer's mask is added (its first column is the sink's
//!   logit, the sink's score is zero), the softmax runs over `[sink, scores]`, and the values are
//!   read straight from the quantized cache. Nothing is dequantized: this is the memory-bound
//!   step, and 4-bit rows are a quarter of the bytes.
//! * **Many rows** (a prefill chunk): the visit's keys and values are dequantized to bfloat16
//!   and the dense masked attention runs on them, one visit at a time. The explicit-scores form
//!   on a chunk materializes `[heads, rows, keys]` scores, which is the quadratic blow-up the
//!   fused kernel exists to avoid (measured at 75% more time and 2 GB more at 64K tokens);
//!   dequantizing one visit costs about 1 to 3% of a chunk's time.

use anyhow::{Result, ensure};
use mlx_rs::Array;
use mlx_rs::ops::indexing::TryIndexOp;

use super::ops::{BlockSpan, DECODE_ROWS, composed_band_mask, masked_attention, scalar};
use super::visit_kv::QuantSpec;

/// The query rows one `quantized_matmul` pass takes. MLX reads a few rows with its matrix-vector
/// kernel, which streams the 4-bit words once; past three rows it switches to the tiled matrix
/// kernel, and a verify block of 4 to 6 rows then costs 30 to 50% more than the dense step at 64K
/// keys, against 5 to 10% in passes of three (the probe `inkling2_kv_quant_probe --chunk`;
/// passes of two are slower than three).
const PASS_ROWS: i32 = 3;

/// A quantized tensor as `mlx::quantize` returns it: packed words, scales, biases.
pub(super) type Quantized = (Array, Array, Array);

/// Attention of `q` (`[B, Hq, L, D]`, the queries the last `L` rows of the cache) over the
/// quantized keys and values of a global layer (`[B, Hkv, S, ...]`), with the relative-bias band
/// `rel` (`[B, L, Hq, R]`) and the sink logits `sink` (`[B, L, Hq]`) of
/// [`ops::banded_sink_attention`](super::ops::banded_sink_attention). Returns `[B, Hq, L, D]`.
pub(super) fn quantized_sink_attention(
    q: &Array,
    k: &Quantized,
    v: &Quantized,
    spec: QuantSpec,
    rel: &Array,
    sink: &Array,
    scale: f32,
) -> Result<Array> {
    if q.shape()[2] as usize <= DECODE_ROWS {
        explicit_scores(q, k, v, spec, rel, sink, scale)
    } else {
        let QuantSpec { bits, group_size } = spec;
        let options = mlx_rs::ops::DequantizeOptions {
            group_size: Some(group_size),
            bits: Some(bits),
            ..Default::default()
        };
        let keys = mlx_rs::ops::dequantize(&k.0, &k.1, &k.2, options)?;
        let values = mlx_rs::ops::dequantize(&v.0, &v.1, &v.2, options)?;
        masked_attention(q, &keys, &values, rel, sink, scale, 0)
    }
}

/// The scores, the softmax and the values spelled out over the quantized rows, the query's
/// groups folded over the KV heads (query head `h` reads KV head `h / (Hq / Hkv)`, as MLX's
/// fused kernel does).
fn explicit_scores(
    q: &Array,
    k: &Quantized,
    v: &Quantized,
    spec: QuantSpec,
    rel: &Array,
    sink: &Array,
    scale: f32,
) -> Result<Array> {
    let &[b, hq, length, d] = q.shape() else {
        anyhow::bail!("queries of {} dimensions, not 4", q.ndim());
    };
    let (hkv, s) = (k.0.shape()[1], k.0.shape()[2]);
    ensure!(
        hkv > 0 && hq % hkv == 0,
        "{hq} query heads over {hkv} KV heads"
    );
    let n_rep = hq / hkv;
    // The mask of the whole pass as one block: the sink's logit in front, the band after it.
    let r = rel.shape()[3];
    let a0 = s - length;
    let mask = composed_band_mask(
        &BlockSpan {
            b,
            hq,
            i0: 0,
            i1: length,
            lo: 0,
            f: (a0 - r + 1).max(0),
            hi: s,
            s,
            a0,
            r,
            window: 0,
        },
        rel,
        sink,
        q.dtype(),
    )?;
    // Folded like the queries: `[B, Hkv, Hq / Hkv, L, 1 + S]`, the sink's column then the keys'.
    let mask = mlx_rs::ops::reshape(&mask, &[b, hkv, n_rep, length, 1 + s])?;
    let sink_logit = mask.try_index((.., .., .., .., ..1))?;
    let key_mask = mask.try_index((.., .., .., .., 1..))?;

    // The softmax scale goes into the query, once, in the query's dtype (a float32 scalar would
    // make the product float32).
    let scaled = mlx_rs::ops::multiply(q, scalar(scale).as_dtype(q.dtype())?)?;
    let queries = mlx_rs::ops::reshape(&scaled, &[b, hkv, n_rep, length, d])?;
    let spread = |a: &Array| -> Result<Array> { Ok(mlx_rs::ops::expand_dims(a, -3)?) };
    let keys = (spread(&k.0)?, spread(&k.1)?, spread(&k.2)?);
    let values = (spread(&v.0)?, spread(&v.1)?, spread(&v.2)?);

    // Up to `PASS_ROWS` rows go through one `quantized_matmul`; a longer block runs as several
    // passes over the same keys and values, the rows being independent of each other.
    let mut outs: Vec<Array> = Vec::new();
    let mut i0 = 0;
    while i0 < length {
        let i1 = length.min(i0 + PASS_ROWS);
        let rows = |a: &Array| -> Result<Array> { Ok(a.try_index((.., .., .., i0..i1, ..))?) };
        outs.push(one_pass(
            &rows(&queries)?,
            &rows(&sink_logit)?,
            &rows(&key_mask)?,
            &keys,
            &values,
            spec,
        )?);
        i0 = i1;
    }
    let out = if outs.len() == 1 {
        outs.remove(0)
    } else {
        let parts: Vec<&Array> = outs.iter().collect();
        mlx_rs::ops::concatenate(&parts, 3)?
    };
    Ok(mlx_rs::ops::reshape(&out, &[b, hq, length, d])?)
}

/// The scores, softmax and values of at most [`PASS_ROWS`] query rows; `queries`, `sink_logit`
/// and `key_mask` are the rows' share of the folded `[B, Hkv, Hq / Hkv, rows, ...]` operands,
/// `keys` and `values` the quantized triples with a broadcast axis in front of the rows.
fn one_pass(
    queries: &Array,
    sink_logit: &Array,
    key_mask: &Array,
    keys: &Quantized,
    values: &Quantized,
    spec: QuantSpec,
) -> Result<Array> {
    let QuantSpec { bits, group_size } = spec;
    let options = |transpose| mlx_rs::ops::QuantizedMatmulOptions {
        transpose,
        group_size: Some(group_size),
        bits: Some(bits),
        ..Default::default()
    };
    let s = key_mask.shape()[4];
    let scores =
        mlx_rs::ops::quantized_matmul(queries, &keys.0, &keys.1, Some(&keys.2), options(true))?;
    let scores = mlx_rs::ops::add(&scores, key_mask)?;
    let with_sink = mlx_rs::ops::concatenate(&[sink_logit, &scores], -1)?;
    let probs = mlx_rs::ops::softmax_axis(&with_sink, -1, Some(true))?;
    // The sink's column has taken its share; it has no value to read.
    let probs = probs.try_index((.., .., .., .., 1..=s))?;
    Ok(mlx_rs::ops::quantized_matmul(
        &probs,
        &values.0,
        &values.1,
        Some(&values.2),
        options(false),
    )?)
}

#[cfg(test)]
mod tests {
    use mlx_rs::{Dtype, random};

    use super::super::ops::banded_sink_attention;
    use super::super::tests::{compare, host_f32};
    use super::*;

    const HQ: i32 = 4;
    const HKV: i32 = 2;
    const D: i32 = 64;

    fn normal(shape: &[i32], seed: u64, dtype: Dtype) -> Array {
        let key = random::key(seed).unwrap();
        random::normal::<f32>(shape, None, None, &key)
            .unwrap()
            .as_dtype(dtype)
            .unwrap()
    }

    /// One layer's inputs: the queries of the last `length` rows of a cache of `keys` rows, the
    /// cache quantized and, for the oracle, the same rows dequantized.
    struct Case {
        q: Array,
        rel: Array,
        sink: Array,
        k: Quantized,
        v: Quantized,
        dense_k: Array,
        dense_v: Array,
        spec: QuantSpec,
    }

    fn case(keys: i32, length: i32, band: i32, spec: QuantSpec, dtype: Dtype) -> Case {
        let quantize = |a: &Array| {
            crate::native_quant::quantize_affine(a, spec.group_size, spec.bits).unwrap()
        };
        let (k, v) = (
            quantize(&normal(&[1, HKV, keys, D], 1, dtype)),
            quantize(&normal(&[1, HKV, keys, D], 2, dtype)),
        );
        let dequantize = |t: &Quantized| {
            let options = mlx_rs::ops::DequantizeOptions {
                group_size: Some(spec.group_size),
                bits: Some(spec.bits),
                ..Default::default()
            };
            mlx_rs::ops::dequantize(&t.0, &t.1, &t.2, options).unwrap()
        };
        Case {
            q: normal(&[1, HQ, length, D], 3, dtype),
            // A bias and a sink logit of the size the scores have, so neither is negligible.
            rel: mlx_rs::ops::multiply(
                normal(&[1, length, HQ, band], 4, dtype),
                Array::from_f32(0.5).as_dtype(dtype).unwrap(),
            )
            .unwrap(),
            sink: normal(&[1, length, HQ], 5, dtype),
            dense_k: dequantize(&k),
            dense_v: dequantize(&v),
            k,
            v,
            spec,
        }
    }

    fn rows(a: &Array) -> Vec<f32> {
        host_f32(a)
    }

    /// The oracle: the dense attention over the very rows the quantized cache holds.
    fn dense(c: &Case, scale: f32) -> Array {
        banded_sink_attention(&c.q, &c.dense_k, &c.dense_v, &c.rel, &c.sink, scale, 0).unwrap()
    }

    const SCALE: f32 = 0.125;

    /// The explicit-scores form and the dense attention over the same rows agree to what
    /// bfloat16 scores can: a decode step and verify blocks (one pass of up to three rows and
    /// several, the last one short), a cache that is not a multiple of the group or of 32 rows,
    /// a band shorter and longer than the cache.
    #[test]
    fn the_explicit_scores_match_the_dense_attention_over_the_same_rows() {
        let spec = QuantSpec {
            bits: 4,
            group_size: 32,
        };
        for (keys, length, band) in [
            (37, 1, 8),
            (37, 3, 8),
            (53, 3, 64),
            (53, 4, 64),
            (96, 8, 32),
            (200, 16, 32),
            (9, 1, 64),
        ] {
            let c = case(keys, length, band, spec, Dtype::Bfloat16);
            let got =
                quantized_sink_attention(&c.q, &c.k, &c.v, c.spec, &c.rel, &c.sink, SCALE).unwrap();
            assert_eq!(got.shape(), &[1, HQ, length, D]);
            let (max_abs, min_cos) = compare(&rows(&got), &rows(&dense(&c, SCALE)), D as usize);
            eprintln!(
                "S {keys}, L {length}, R {band}: max |diff| {max_abs:.3e}, min cos {min_cos:.6}"
            );
            assert!(min_cos > 0.998, "S {keys}, L {length}, R {band}: {min_cos}");
        }
    }

    /// The same in float32, where the only difference left is the order the products add in.
    #[test]
    fn in_float32_the_explicit_scores_are_the_dense_attention_to_rounding() {
        let spec = QuantSpec {
            bits: 8,
            group_size: 64,
        };
        // Blocks past the three rows of a pass: 3 + 1, 3 + 3, 3 + 3 + 1.
        for (keys, length, band) in [(64, 1, 16), (100, 4, 16), (60, 6, 16), (150, 7, 24)] {
            let c = case(keys, length, band, spec, Dtype::Float32);
            let got =
                quantized_sink_attention(&c.q, &c.k, &c.v, c.spec, &c.rel, &c.sink, SCALE).unwrap();
            let (max_abs, min_cos) = compare(&rows(&got), &rows(&dense(&c, SCALE)), D as usize);
            assert!(
                max_abs < 1e-4 && min_cos > 0.999_999,
                "S {keys}, L {length}: {max_abs}, {min_cos}"
            );
        }
    }

    /// A prefill chunk (more rows than a decode step) dequantizes and runs the dense masked
    /// attention: it is that attention over the rows the cache holds, and it agrees with the
    /// explicit form on the same rows (the two routes of one layer meet where a pass of one
    /// length is followed by one of another).
    #[test]
    fn a_long_pass_dequantizes_and_matches_the_explicit_form() {
        let spec = QuantSpec {
            bits: 4,
            group_size: 32,
        };
        let (keys, length, band) = (120, 40, 24);
        assert!(length as usize > DECODE_ROWS);
        let c = case(keys, length, band, spec, Dtype::Bfloat16);
        let long =
            quantized_sink_attention(&c.q, &c.k, &c.v, c.spec, &c.rel, &c.sink, SCALE).unwrap();
        let (a, _) = compare(&rows(&long), &rows(&dense(&c, SCALE)), D as usize);
        assert!(a < 1e-6, "dequantize + dense is the dense attention: {a}");
        let explicit = explicit_scores(&c.q, &c.k, &c.v, c.spec, &c.rel, &c.sink, SCALE).unwrap();
        let (_, min_cos) = compare(&rows(&long), &rows(&explicit), D as usize);
        assert!(min_cos > 0.998, "{min_cos}");
    }

    /// A planted fault the comparison must see: the sink's logit dropped (as if its column were
    /// not in front) moves the output by far more than the bound above allows.
    #[test]
    fn the_sink_takes_its_share_of_the_softmax() {
        let spec = QuantSpec {
            bits: 8,
            group_size: 32,
        };
        let mut c = case(48, 2, 16, spec, Dtype::Bfloat16);
        let with =
            quantized_sink_attention(&c.q, &c.k, &c.v, c.spec, &c.rel, &c.sink, SCALE).unwrap();
        // A sink logit far above every score takes nearly the whole softmax: the output is
        // nearly zero, which a dropped column could not produce.
        c.sink = mlx_rs::ops::add(
            &c.sink,
            Array::from_f32(30.0).as_dtype(Dtype::Bfloat16).unwrap(),
        )
        .unwrap();
        let big =
            quantized_sink_attention(&c.q, &c.k, &c.v, c.spec, &c.rel, &c.sink, SCALE).unwrap();
        let norm = |a: &Array| rows(a).iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            norm(&big) < norm(&with) * 1e-3,
            "{} {}",
            norm(&big),
            norm(&with)
        );
    }
}

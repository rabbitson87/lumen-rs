//! Would an affine-quantized KV cache pay for Inkling 2's global layers? One decode step of the
//! eight global visits' attention over `S` cached keys, as bf16 (what `decode_attention` does:
//! one fused SDPA with the sink logits and an additive mask) against the same step over a cache
//! quantized at 8 and 4 bits (what a quantized path has to do: `quantized_matmul` for the scores,
//! the mask, the sink as one more softmax column, `quantized_matmul` for the values).
//!
//! `--len` is the number of query rows: 1 for a plain decode step, 2 to 4 for the verify block
//! of a speculative step (Inkling decodes with a draft head, so most steps are the latter).
//!
//! Shapes are Inkling-2-Mini's: 24 query heads over 8 KV heads of 128, eight visits, each with
//! its own cache. Per `S` the probe prints the median step time over `--steps` evaluations, the
//! cache bytes held, MLX's peak memory over the step, and how far the quantized output lies from
//! the bf16 one (cosine, on random data, so a floor on speed and a rough read on error: real
//! keys are not noise).
//!
//! ```text
//! cargo run --release -p lumen-mlx --features mlx-native --example inkling2_kv_quant_probe \
//!     -- [--keys 16384,32768,65536] [--steps 30] [--len 1]
//! ```
//!
//! Go/no-go for building the quantized path: at 64K keys it saves at least 1 GB of cache and the
//! step costs at most 3 % of a plain decode step more than bf16 (22 ms measured, so 0.67 ms).

#![cfg(feature = "mlx-native")]

use std::time::Instant;

use anyhow::Result;
use lumen_mlx::metal_memory;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::transforms::eval;
use mlx_rs::{Array, Dtype, fast, ops, random};

const VISITS: usize = 8;
const HQ: i32 = 24;
const HKV: i32 = 8;
const D: i32 = 128;
const GROUP: i32 = 64;
/// Positions near the query that carry the learned relative bias.
const BAND: i32 = 1024;

fn bf16_normal(shape: &[i32], seed: u64) -> Result<Array> {
    let key = random::key(seed)?;
    Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(Dtype::Bfloat16)?)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

fn gb(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

/// What one visit reads: its keys and values in every form the probe times.
struct Visit {
    k: Array,
    v: Array,
    quant: Vec<(i32, (Array, Array, Array), (Array, Array, Array))>,
}

/// The bf16 step: `decode_attention`'s call, minus building the mask (the same mask is given).
fn dense(q: &Array, visit: &Visit, mask: &Array, sinks: &Array) -> Result<Array> {
    Ok(fast::scaled_dot_product_attention(
        q,
        &visit.k,
        &visit.v,
        1.0 / (D as f32).sqrt(),
        Some(fast::ScaledDotProductAttentionMask::Array(mask)),
        Some(sinks),
    )?)
}

/// The quantized step: the scores from the quantized keys with the softmax scale already in the
/// query, the additive mask, the sink logit as the first softmax column (dropped after it takes
/// its share), the values from the quantized cache. `quantized_kv_attention` folds the query
/// groups over the KV heads and does the two products; the sink needs the middle by hand, so the
/// probe spells the same three operations out.
fn quantized(
    q: &Array,
    bits: i32,
    k: &(Array, Array, Array),
    v: &(Array, Array, Array),
    mask: &Array,
    sink: &Array,
) -> Result<Array> {
    let n_rep = HQ / HKV;
    let len = q.shape()[2];
    let qf = ops::reshape(q, &[1, HKV, n_rep, len, D])?;
    let expand = |a: &Array| -> Result<Array> { Ok(ops::expand_dims(a, -3)?) };
    let (kp, ks, kb) = (expand(&k.0)?, expand(&k.1)?, expand(&k.2)?);
    let (vp, vs, vb) = (expand(&v.0)?, expand(&v.1)?, expand(&v.2)?);
    let scores = ops::quantized_matmul(&qf, &kp, &ks, Some(&kb), true, GROUP, bits)?;
    // [1, HKV, n_rep, len, S] + mask [1, HKV, n_rep, len, S]
    let scores = ops::add(&scores, mask)?;
    // The sink logit per query head as one more column, in front of the keys.
    let with_sink = ops::concatenate_axis(&[sink, &scores], -1)?;
    let probs = ops::softmax_axis(&with_sink, -1, Some(true))?;
    let s = scores.shape()[4];
    let probs = probs
        .try_index((.., .., .., .., 1..=s))?
        .as_dtype(Dtype::Bfloat16)?;
    let out = ops::quantized_matmul(&probs, &vp, &vs, Some(&vb), false, GROUP, bits)?;
    Ok(ops::reshape(&out, &[1, HQ, len, D])?)
}

fn cosine(a: &Array, b: &Array) -> Result<f64> {
    let a = a.as_dtype(Dtype::Float32)?;
    let b = b.as_dtype(Dtype::Float32)?;
    let dot = ops::sum(&ops::multiply(&a, &b)?, None)?;
    let na = ops::sum(&ops::multiply(&a, &a)?, None)?;
    let nb = ops::sum(&ops::multiply(&b, &b)?, None)?;
    let c = ops::divide(&dot, &ops::sqrt(&ops::multiply(&na, &nb)?)?)?;
    c.eval()?;
    Ok(c.item::<f32>() as f64)
}

fn probe(keys: i32, steps: usize, len: i32) -> Result<()> {
    // The caches: eight visits' keys and values, each in bf16 and quantized at 8 and 4 bits.
    let mut visits = Vec::new();
    for i in 0..VISITS {
        let k = bf16_normal(&[1, HKV, keys, D], 100 + i as u64)?;
        let v = bf16_normal(&[1, HKV, keys, D], 200 + i as u64)?;
        let mut quant = Vec::new();
        for bits in [8, 4] {
            let kq = ops::quantize(&k, GROUP, bits)?;
            let vq = ops::quantize(&v, GROUP, bits)?;
            quant.push((bits, kq, vq));
        }
        visits.push(Visit { k, v, quant });
    }
    let arrays: Vec<&Array> = visits
        .iter()
        .flat_map(|v| {
            let mut a = vec![&v.k, &v.v];
            for (_, k, v) in &v.quant {
                a.extend([&k.0, &k.1, &k.2, &v.0, &v.1, &v.2]);
            }
            a
        })
        .collect();
    eval(arrays)?;

    // The query rows and the bias: a learned band on the last BAND positions, nothing before;
    // with more than one row the newest rows see everything up to themselves (the causal edge).
    let scale = 1.0 / (D as f32).sqrt();
    let q = bf16_normal(&[1, HQ, len, D], 7)?;
    let q_scaled = ops::multiply(&q, Array::from_f32(scale).as_dtype(Dtype::Bfloat16)?)?;
    let band = bf16_normal(&[HQ, BAND], 8)?;
    let pad = ops::zeros_dtype(&[HQ, keys - BAND], Dtype::Bfloat16)?;
    let by_key = ops::concatenate_axis(&[&pad, &band], -1)?; // [HQ, S]
    let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(Dtype::Bfloat16)?;
    let j = ops::arange::<_, i32>(0, keys, None)?;
    let row = ops::arange::<_, i32>(0, len, None)?;
    let edge = ops::add(&row, Array::from_int(keys - len))?; // the last key row i may see
    let visible = ops::le(
        &ops::reshape(&j, &[1, keys])?,
        &ops::reshape(&edge, &[len, 1])?,
    )?; // [len, S]
    let mask = ops::r#where(
        &ops::reshape(&visible, &[1, 1, len, keys])?,
        &ops::reshape(&by_key, &[1, HQ, 1, keys])?,
        &neg_inf,
    )?; // [1, HQ, len, S]
    let mask5 = ops::reshape(&mask, &[1, HKV, HQ / HKV, len, keys])?;
    let sinks = bf16_normal(&[HQ], 9)?;
    let sink5 = ops::broadcast_to(
        &ops::reshape(&sinks, &[1, HKV, HQ / HKV, 1, 1])?,
        &[1, HKV, HQ / HKV, len, 1],
    )?;
    eval([&q, &q_scaled, &mask, &mask5, &sinks, &sink5])?;

    let dense_bytes = visits
        .iter()
        .map(|v| v.k.nbytes() + v.v.nbytes())
        .sum::<usize>();
    println!("\nS = {keys} keys, {VISITS} visits, {len} query row(s)");
    println!("  bf16        cache {:6.2} GB", gb(dense_bytes));

    let run = |label: &str, bits: Option<i32>| -> Result<(f64, Array)> {
        let step = |visits: &[Visit]| -> Result<Vec<Array>> {
            visits
                .iter()
                .map(|v| match bits {
                    None => dense(&q, v, &mask, &sinks),
                    Some(b) => {
                        let (_, k, vv) = v.quant.iter().find(|(bb, _, _)| *bb == b).unwrap();
                        quantized(&q_scaled, b, k, vv, &mask5, &sink5)
                    }
                })
                .collect()
        };
        // Warm up (kernel compile, allocator), then time evaluations of a whole step.
        for _ in 0..3 {
            eval(step(&visits)?.iter())?;
        }
        metal_memory::reset_peak_memory();
        let before = metal_memory::get_active_memory().unwrap_or(0);
        let mut times = Vec::new();
        for _ in 0..steps {
            let t = Instant::now();
            eval(step(&visits)?.iter())?;
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let peak = metal_memory::get_peak_memory().unwrap_or(0);
        let med = median(times);
        println!(
            "  {label:<10}  step {med:7.3} ms   peak over resident {:6.3} GB",
            gb(peak.saturating_sub(before))
        );
        let last = step(&visits)?.remove(0);
        last.eval()?;
        Ok((med, last))
    };

    let (t_dense, ref_out) = run("bf16", None)?;
    for bits in [8, 4] {
        let held: usize = visits
            .iter()
            .map(|v| {
                let (_, k, vv) = v.quant.iter().find(|(b, _, _)| *b == bits).unwrap();
                [&k.0, &k.1, &k.2, &vv.0, &vv.1, &vv.2]
                    .iter()
                    .map(|a| a.nbytes())
                    .sum::<usize>()
            })
            .sum();
        let (t, out) = run(&format!("{bits}-bit"), Some(bits))?;
        println!(
            "              cache {:6.2} GB (saves {:5.2} GB)   step {:+6.2} % vs bf16, {:+7.3} ms   cos {:.5}",
            gb(held),
            gb(dense_bytes) - gb(held),
            100.0 * (t - t_dense) / t_dense,
            t - t_dense,
            cosine(&out, &ref_out)?
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let keys: Vec<i32> = flag("--keys")
        .unwrap_or_else(|| "16384,32768,65536".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(30);
    let len: i32 = flag("--len").and_then(|s| s.parse().ok()).unwrap_or(1);
    for k in keys {
        probe(k, steps, len)?;
    }
    Ok(())
}

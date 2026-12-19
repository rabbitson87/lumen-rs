//! What would a chunk of prefill cost Inkling 2's global layers if their KV were stored
//! affine-quantized? `inkling2_kv_quant_probe` answers it for a decode step; a prefill chunk is a
//! different shape: 512 query rows against every key so far, an additive mask the size of
//! `[heads, rows, 1 + keys]` (what makes prefill's peak grow), and `masked_attention`'s zero
//! sink row in front of the keys and values (a copy of both).
//!
//! The probe times and measures the peak of one chunk's attention over the eight global visits,
//! three ways, on the same random data:
//!
//! * **dense**: what `masked_attention` does today: the keys and values with the sink row in
//!   front, the block's mask in one launch's worth of memory, one fused SDPA per block of
//!   query rows (a block is cut so its mask stays under `MASK_BUDGET` elements).
//! * **B, dequantize**: the cache is stored quantized; each visit's keys and values are
//!   dequantized to bfloat16 for the chunk, then the same code runs on them. One visit's
//!   dequantized K and V are alive at a time.
//! * **A, explicit scores**: no dequantized copy; `quantized_matmul` for the scores, the mask,
//!   the softmax over `[sink, scores]`, `quantized_matmul` for the values (the form that
//!   fails at long prompts when the scores of a block are materialized).
//!
//! Per `--keys` (the keys the chunk sees, itself included) it prints the chunk's time over the
//! eight visits, MLX's peak over what is resident, the cache bytes each form holds, and the
//! two summed (the memory the attention needs at its peak). With two or more sizes it fits the
//! chunk time to a line in the keys and adds up what a whole prompt of the largest size costs.
//!
//! ```text
//! cargo run --release -p lumen-mlx --features mlx-native --example inkling2_kv_quant_prefill_probe \
//!     -- [--keys 16384,32768,65536] [--steps 5] [--rows 512] [--k-bits 4] [--v-bits 4] [--group 32]
//! ```

#![cfg(feature = "mlx-native")]

use std::time::Instant;

use anyhow::{Result, ensure};
use lumen_mlx::metal_memory;
use mlx_rs::ops::indexing::TryIndexOp;
use mlx_rs::transforms::eval;
use mlx_rs::{Array, Dtype, fast, ops, random};

const VISITS: usize = 8;
const HQ: i32 = 24;
const HKV: i32 = 8;
const N_REP: i32 = HQ / HKV;
const D: i32 = 128;
/// Positions behind the query that carry the learned relative bias.
const BAND: i32 = 1024;
/// A block of queries is cut so that its mask stays under this many elements (`ops.rs`).
const MASK_BUDGET: i64 = 1 << 29;

type Quantized = (Array, Array, Array);

/// Affine quantization as the `(packed, scales, biases)` triple the probe passes around; affine is
/// the one mode that always returns biases.
fn quantize_affine(x: &Array, group: i32, bits: i32) -> Result<Quantized> {
    let options = ops::QuantizeOptions {
        group_size: Some(group),
        bits: Some(bits),
        ..Default::default()
    };
    let (packed, scales, biases) = ops::quantize(x, options)?;
    let biases = biases.ok_or_else(|| anyhow::anyhow!("affine quantization returned no biases"))?;
    Ok((packed, scales, biases))
}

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

fn nbytes(q: &Quantized) -> usize {
    q.0.nbytes() + q.1.nbytes() + q.2.nbytes()
}

/// One global visit's cache, dense and quantized.
struct Visit {
    k: Array,
    v: Array,
    kq: Quantized,
    vq: Quantized,
}

/// What every arm shares: the chunk's queries, the mask's ingredients, the shapes.
struct Chunk {
    keys: i32,
    rows: i32,
    q: Array,
    q_scaled: Array,
    /// `[HQ, 1 + keys]`: column 0 is the sink logit of each head, then the bias by key
    /// (zeros before the band, the learned values in the last `BAND` positions).
    by_key: Array,
    neg_inf: Array,
    scale: f32,
    /// Rows of one block (`ops.rs`'s `qb`).
    block_rows: i32,
}

impl Chunk {
    fn new(keys: i32, rows: i32) -> Result<Self> {
        let scale = 1.0 / (D as f32).sqrt();
        let q = bf16_normal(&[1, HQ, rows, D], 7)?;
        let q_scaled = ops::multiply(&q, Array::from_f32(scale).as_dtype(Dtype::Bfloat16)?)?;
        let sink = ops::reshape(&bf16_normal(&[HQ], 9)?, &[HQ, 1])?;
        let pad = ops::zeros_dtype(&[HQ, keys - BAND], Dtype::Bfloat16)?;
        let band = bf16_normal(&[HQ, BAND], 8)?;
        let by_key = ops::concatenate(&[&sink, &pad, &band], -1)?;
        let neg_inf = Array::from_f32(f32::NEG_INFINITY).as_dtype(Dtype::Bfloat16)?;
        eval([&q, &q_scaled, &by_key, &neg_inf])?;
        let budget_rows = MASK_BUDGET / i64::from(HQ * (keys + 1));
        let block_rows = (budget_rows.min(i64::from(rows)) as i32).max(16);
        Ok(Self {
            keys,
            rows,
            q,
            q_scaled,
            by_key,
            neg_inf,
            scale,
            block_rows,
        })
    }

    /// The blocks of query rows: `(first, past the last)`.
    fn blocks(&self) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        let mut i0 = 0;
        while i0 < self.rows {
            let i1 = self.rows.min(i0 + self.block_rows);
            out.push((i0, i1));
            i0 = i1;
        }
        out
    }

    /// `[1, HQ, nq, 1 + keys]` additive mask of one block, in one `where`: column 0 is the sink
    /// (always visible), column `1 + j` sees key `j` when it is not after the query's own key.
    fn mask(&self, i0: i32, i1: i32) -> Result<Array> {
        let nq = i1 - i0;
        let cols = ops::arange::<_, i32>(0, self.keys + 1, None)?;
        let own = ops::add(
            &ops::arange::<_, i32>(i0, i1, None)?,
            Array::from_int(self.keys - self.rows + 1),
        )?; // the last column row i sees
        let visible = ops::le(
            &ops::reshape(&cols, &[1, self.keys + 1])?,
            &ops::reshape(&own, &[nq, 1])?,
        )?;
        Ok(ops::select(
            &ops::reshape(&visible, &[1, 1, nq, self.keys + 1])?,
            &ops::reshape(&self.by_key, &[1, HQ, 1, self.keys + 1])?,
            &self.neg_inf,
        )?)
    }

    fn join(&self, outs: Vec<Array>) -> Result<Array> {
        if outs.len() == 1 {
            return Ok(outs.into_iter().next().unwrap());
        }
        let refs: Vec<&Array> = outs.iter().collect();
        Ok(ops::concatenate(&refs, 2)?)
    }

    /// `masked_attention`: the sink row in front of the keys and values, then one SDPA per block
    /// over that block's mask (evaluated block by block when there are several, so one mask is
    /// alive at a time).
    fn dense(&self, k: &Array, v: &Array) -> Result<Array> {
        let zero = ops::zeros_dtype(&[1, HKV, 1, D], Dtype::Bfloat16)?;
        let kz = ops::concatenate(&[&zero, k], 2)?;
        let vz = ops::concatenate(&[&zero, v], 2)?;
        let blocks = self.blocks();
        let mut outs = Vec::new();
        for &(i0, i1) in &blocks {
            let mask = self.mask(i0, i1)?;
            let out = fast::scaled_dot_product_attention(
                self.q.try_index((.., .., i0..i1, ..))?,
                &kz,
                &vz,
                self.scale,
                Some(fast::ScaledDotProductAttentionMask::Array(&mask)),
                None,
            )?;
            if blocks.len() > 1 {
                out.eval()?;
            }
            outs.push(out);
        }
        self.join(outs)
    }

    /// B: dequantize the visit's keys and values, then the dense path.
    fn dequantized(&self, visit: &Visit, bits: (i32, i32), group: i32) -> Result<Array> {
        let options = |bits| ops::DequantizeOptions {
            group_size: Some(group),
            bits: Some(bits),
            ..Default::default()
        };
        let k = ops::dequantize(&visit.kq.0, &visit.kq.1, &visit.kq.2, options(bits.0))?;
        let v = ops::dequantize(&visit.vq.0, &visit.vq.1, &visit.vq.2, options(bits.1))?;
        self.dense(&k, &v)
    }

    /// A: scores straight from the quantized keys, the mask (its first column is the sink's
    /// logit, the score there is zero), the softmax, the values straight from the quantized cache.
    fn explicit(&self, visit: &Visit, bits: (i32, i32), group: i32) -> Result<Array> {
        let expand = |a: &Array| -> Result<Array> { Ok(ops::expand_dims(a, -3)?) };
        let (kp, ks, kb) = (
            expand(&visit.kq.0)?,
            expand(&visit.kq.1)?,
            expand(&visit.kq.2)?,
        );
        let (vp, vs, vb) = (
            expand(&visit.vq.0)?,
            expand(&visit.vq.1)?,
            expand(&visit.vq.2)?,
        );
        let options = |transpose, bits| ops::QuantizedMatmulOptions {
            transpose,
            group_size: Some(group),
            bits: Some(bits),
            ..Default::default()
        };
        let blocks = self.blocks();
        let mut outs = Vec::new();
        for &(i0, i1) in &blocks {
            let nq = i1 - i0;
            let mask = ops::reshape(&self.mask(i0, i1)?, &[1, HKV, N_REP, nq, self.keys + 1])?;
            let qf = ops::reshape(
                &self.q_scaled.try_index((.., .., i0..i1, ..))?,
                &[1, HKV, N_REP, nq, D],
            )?;
            let scores = ops::quantized_matmul(&qf, &kp, &ks, Some(&kb), options(true, bits.0))?;
            let zero_col = ops::zeros_dtype(&[1, HKV, N_REP, nq, 1], Dtype::Bfloat16)?;
            let full = ops::add(&ops::concatenate(&[&zero_col, &scores], -1)?, &mask)?;
            let probs = ops::softmax_axis(&full, -1, Some(true))?
                .try_index((.., .., .., .., 1..=self.keys))?
                .as_dtype(Dtype::Bfloat16)?;
            let out = ops::quantized_matmul(&probs, &vp, &vs, Some(&vb), options(false, bits.1))?;
            let out = ops::reshape(&out, &[1, HQ, nq, D])?;
            if blocks.len() > 1 {
                out.eval()?;
            }
            outs.push(out);
        }
        self.join(outs)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    Dense,
    Dequantized,
    Explicit,
}

struct Setup {
    steps: usize,
    rows: i32,
    bits: (i32, i32),
    group: i32,
}

/// One arm over every visit, each evaluated before the next (a model evaluates a visit's
/// attention where its layer sits, with the other layers in between).
fn chunk_step(arm: Arm, chunk: &Chunk, visits: &[Visit], s: &Setup) -> Result<Vec<Array>> {
    let mut outs = Vec::new();
    for visit in visits {
        let out = match arm {
            Arm::Dense => chunk.dense(&visit.k, &visit.v)?,
            Arm::Dequantized => chunk.dequantized(visit, s.bits, s.group)?,
            Arm::Explicit => chunk.explicit(visit, s.bits, s.group)?,
        };
        out.eval()?;
        outs.push(out);
    }
    Ok(outs)
}

struct Measured {
    ms: f64,
    transient_gb: f64,
    cache_gb: f64,
    cos: f64,
}

fn cosine(a: &Array, b: &Array) -> Result<f64> {
    let a = a.as_dtype(Dtype::Float32)?;
    let b = b.as_dtype(Dtype::Float32)?;
    let dot = ops::sum(&ops::multiply(&a, &b)?, None)?;
    let na = ops::sum(&ops::multiply(&a, &a)?, None)?;
    let nb = ops::sum(&ops::multiply(&b, &b)?, None)?;
    let c = ops::divide(&dot, &ops::sqrt(&ops::multiply(&na, &nb)?)?)?;
    c.eval()?;
    Ok(c.item_cast::<f32>() as f64)
}

/// Waits for the GPU's pending work and drops MLX's cached buffers. A temporary is freed when the
/// command buffer that used it completes, so right after an evaluation `active memory` still holds
/// the last step's buffers: measured from there, a peak reads too small by exactly that much.
fn settle() -> Result<()> {
    ops::add(Array::from_int(1), Array::from_int(1))?.eval()?;
    metal_memory::clear_cache()?;
    Ok(())
}

fn probe(keys: i32, s: &Setup) -> Result<[Measured; 3]> {
    ensure!(keys > BAND + s.rows, "--keys must exceed {}", BAND + s.rows);
    let mut visits = Vec::new();
    for i in 0..VISITS {
        let k = bf16_normal(&[1, HKV, keys, D], 100 + i as u64)?;
        let v = bf16_normal(&[1, HKV, keys, D], 200 + i as u64)?;
        let kq = quantize_affine(&k, s.group, s.bits.0)?;
        let vq = quantize_affine(&v, s.group, s.bits.1)?;
        visits.push(Visit { k, v, kq, vq });
    }
    let arrays: Vec<&Array> = visits
        .iter()
        .flat_map(|v| {
            [
                &v.k, &v.v, &v.kq.0, &v.kq.1, &v.kq.2, &v.vq.0, &v.vq.1, &v.vq.2,
            ]
        })
        .collect();
    eval(arrays)?;
    let chunk = Chunk::new(keys, s.rows)?;
    let dense_bytes: usize = visits.iter().map(|v| v.k.nbytes() + v.v.nbytes()).sum();
    let quant_bytes: usize = visits.iter().map(|v| nbytes(&v.kq) + nbytes(&v.vq)).sum();
    println!(
        "\nS = {keys} keys, a chunk of {} rows in {} block(s) of {} rows, {VISITS} visits, K{}/V{} g{}",
        s.rows,
        chunk.blocks().len(),
        chunk.block_rows,
        s.bits.0,
        s.bits.1,
        s.group
    );

    let mut reference: Option<Array> = None;
    let mut out = Vec::new();
    for (arm, label) in [
        (Arm::Dense, "dense (today)"),
        (Arm::Dequantized, "B dequantize"),
        (Arm::Explicit, "A explicit scores"),
    ] {
        for _ in 0..2 {
            chunk_step(arm, &chunk, &visits, s)?;
        }
        settle()?;
        metal_memory::reset_peak_memory();
        let before = metal_memory::get_active_memory().unwrap_or(0);
        let mut times = Vec::new();
        for _ in 0..s.steps {
            let t = Instant::now();
            chunk_step(arm, &chunk, &visits, s)?;
            times.push(t.elapsed().as_secs_f64() * 1e3);
            settle()?;
        }
        let peak = metal_memory::get_peak_memory().unwrap_or(0);
        let first = chunk_step(arm, &chunk, &visits, s)?.remove(0);
        let cos = match &reference {
            None => {
                reference = Some(first);
                1.0
            }
            Some(r) => cosine(&first, r)?,
        };
        let m = Measured {
            ms: median(times),
            transient_gb: gb(peak.saturating_sub(before)),
            cache_gb: gb(if arm == Arm::Dense {
                dense_bytes
            } else {
                quant_bytes
            }),
            cos,
        };
        println!(
            "  {label:<18} chunk {:8.1} ms   transient {:6.2} GB   cache {:5.2} GB   together {:5.2} GB   cos {:.5}",
            m.ms,
            m.transient_gb,
            m.cache_gb,
            m.transient_gb + m.cache_gb,
            m.cos
        );
        out.push(m);
    }
    // Appending the chunk to a quantized cache: its keys and values of every visit quantized.
    let (new_k, new_v) = (
        bf16_normal(&[1, HKV, s.rows, D], 300)?,
        bf16_normal(&[1, HKV, s.rows, D], 301)?,
    );
    eval([&new_k, &new_v])?;
    let mut times = Vec::new();
    for _ in 0..s.steps {
        settle()?;
        let t = Instant::now();
        for _ in 0..VISITS {
            let kq = quantize_affine(&new_k, s.group, s.bits.0)?;
            let vq = quantize_affine(&new_v, s.group, s.bits.1)?;
            eval([&kq.0, &kq.1, &kq.2, &vq.0, &vq.1, &vq.2])?;
        }
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "  appending the chunk's rows to a quantized cache (quantize K and V, {VISITS} visits): {:.2} ms",
        median(times)
    );
    let [d, b, a]: [Measured; 3] = out.try_into().ok().unwrap();
    println!(
        "  B vs dense: {:+.1} % ({:+.1} ms) per chunk, memory at the peak {:+.2} GB;   A vs dense: {:+.1} % ({:+.1} ms), {:+.2} GB",
        100.0 * (b.ms - d.ms) / d.ms,
        b.ms - d.ms,
        (b.transient_gb + b.cache_gb) - (d.transient_gb + d.cache_gb),
        100.0 * (a.ms - d.ms) / d.ms,
        a.ms - d.ms,
        (a.transient_gb + a.cache_gb) - (d.transient_gb + d.cache_gb),
    );
    Ok([d, b, a])
}

/// Least-squares line `t = a + b * keys` through `(keys, ms)` points.
fn fit(points: &[(f64, f64)]) -> (f64, f64) {
    let n = points.len() as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |(x, y), p| (x + p.0, y + p.1));
    let (sxx, sxy) = points
        .iter()
        .fold((0.0, 0.0), |(xx, xy), p| (xx + p.0 * p.0, xy + p.0 * p.1));
    let b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    ((sy - b * sx) / n, b)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let num = |name: &str, default: i32| -> i32 {
        flag(name).and_then(|s| s.parse().ok()).unwrap_or(default)
    };
    let keys: Vec<i32> = flag("--keys")
        .unwrap_or_else(|| "16384,32768,65536".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let setup = Setup {
        steps: num("--steps", 5) as usize,
        rows: num("--rows", 512),
        bits: (num("--k-bits", 4), num("--v-bits", 4)),
        group: num("--group", 32),
    };
    ensure!(
        [32, 64, 128].contains(&setup.group),
        "--group {}: MLX quantizes in groups of [32, 64, 128]",
        setup.group
    );
    let mut dense = Vec::new();
    let mut deq = Vec::new();
    let mut expl = Vec::new();
    for &k in &keys {
        let [d, b, a] = probe(k, &setup)?;
        dense.push((f64::from(k), d.ms));
        deq.push((f64::from(k), b.ms));
        expl.push((f64::from(k), a.ms));
    }
    if keys.len() >= 2 {
        // The chunk time is close to linear in the keys it sees. A prompt of N tokens is N / rows
        // chunks, the n-th seeing n * rows keys: add the fitted times up.
        let n_tokens = *keys.iter().max().unwrap();
        let chunks = n_tokens / setup.rows;
        let total = |points: &[(f64, f64)]| -> f64 {
            let (a, b) = fit(points);
            (1..=chunks)
                .map(|n| a + b * f64::from(n * setup.rows))
                .sum::<f64>()
                / 1e3
        };
        let (td, tb, ta) = (total(&dense), total(&deq), total(&expl));
        println!(
            "\nAttention of the eight global visits over a whole {n_tokens}-token prompt ({chunks} chunks, line fitted to the sizes above):"
        );
        println!("  dense (today)      {td:7.1} s");
        println!(
            "  B dequantize       {tb:7.1} s   ({:+.1} s, {:+.1} %)",
            tb - td,
            100.0 * (tb - td) / td
        );
        println!(
            "  A explicit scores  {ta:7.1} s   ({:+.1} s, {:+.1} %)",
            ta - td,
            100.0 * (ta - td) / td
        );
    }
    Ok(())
}

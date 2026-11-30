//! A 4-bit copy of Gemma 4's tied LM head.
//!
//! Gemma 4 ties its LM head to the token embedding: the logits are `h @ embed_tokens.T`, through
//! `quantized_matmul` when the table is quantized. On gemma-4-26b-a4b NVFP4 the table is affine
//! 8-bit (group 64), 262,144 × 2,816, so the head reads 784 MB a decode step, the largest single
//! weight read of the step (about 3 ms of 15). A 4-bit copy reads about half of that.
//!
//! The copy changes the logits, so it is opt-in (`LUMEN_GEMMA4_LM_HEAD_4BIT=1`). The only build
//! it applies to is the one whose embedding stayed 8-bit on purpose — the catalog's quality tier
//! (`gemma-4-26b-a4b-nvfp4-qmax`) — so trading that head for speed is the user's call, not a
//! default. `examples/gemma4_lm_head_quality.rs` builds every [`LmHead4BitFormat`] and compares
//! each with the 8-bit head on the same hidden states. The embedding lookup keeps reading the
//! 8-bit table, so the copy costs its own size in memory on top of the checkpoint.

use anyhow::{Context, Result};
use mlx_rs::Array;
use mlx_rs::ops::indexing::IndexOp;
use std::ffi::CStr;

use crate::gemma4_moe::imp::EmbedTokensWeights;
use crate::native_quant::{
    MODE_AFFINE, MODE_NVFP4, dequantize_with_mode, quantize_with_mode, quantized_matmul_with_mode,
};
use crate::qwen3_5_moe::ResolvedLinear;

lumen_flags::flag! {
    /// Compute Gemma 4's logits from a 4-bit copy of the tied LM head instead of the
    /// embedding table itself. Off by default: the build it applies to keeps an 8-bit embedding
    /// for quality (the catalog's qmax tier). The 4-bit builds already read a 4-bit head — their
    /// embedding is 4-bit (`mlx-community/gemma-4-26b-a4b-it-nvfp4` and the smin tier: nvfp4;
    /// `mlx-community/gemma-4-26b-a4b-it-4bit`: affine) — so for them this flag changes nothing. The copy (`LM_HEAD_4BIT_FORMAT`, affine 4-bit group
    /// 32) is built at load from an embedding of more than 4 bits; a bf16 or already 4-bit
    /// embedding gets no copy and keeps its head, and so does a checkpoint whose critical-logit
    /// correction sidecar is applied (`LUMEN_GEMMA4_CRITICAL_LOGIT_CORRECTION`; the corrections
    /// are fitted to its own head). A copy that fails to build leaves the head as it is.
    ///
    /// On gemma-4-26b-a4b NVFP4 (embedding affine 8-bit group 64, 262,144 × 2,816) the head
    /// reads 784 MB a decode step and the copy 461 MB: −1.10 ms of a 15.7 ms step (−7.0%,
    /// in-process ABBA). Against the 8-bit head over 22,517 teacher-forced positions of 11 texts
    /// it agrees on the top token 92.6% of the time, mean KL 0.032, perplexity +1.2% (group 64:
    /// 91.5%, 0.046, +3.5%; NVFP4: 91.5%, 0.044, +0.5%). GSM8K 0-39: 37/40 against the 8-bit
    /// head's 37/40, and 45 tool calls over the fixed agent tasks with no syntax, schema or path
    /// error. Measured with `examples/gemma4_lm_head_quality.rs`.
    ///
    /// The embedding lookup keeps reading the 8-bit table, so the copy is 461 MB of memory on
    /// top. Built 16,384 rows at a time (92 MB of bf16 a chunk; joining the chunks holds the
    /// copy twice for a moment), which makes the load about 0.2 s longer.
    ///
    /// Read per step, so `examples/gemma4_profile.rs --ab LUMEN_GEMMA4_LM_HEAD_4BIT` can flip it
    /// between blocks; the copy exists only if the flag was on at load.
    pub(crate) lm_head_4bit {
        env: "LUMEN_GEMMA4_LM_HEAD_4BIT",
        default: false,
        kind: Behavior,
    }
}

/// A format the 4-bit copy can take. Every one is 4 bits a weight; they differ in group size
/// and in how a group is scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmHead4BitFormat {
    /// Affine, a bf16 scale and bias per 64 weights.
    AffineG64,
    /// Affine, a bf16 scale and bias per 32 weights.
    AffineG32,
    /// NVFP4: FP4 (E2M1) values, an FP8 (E4M3) scale per 16 weights, no bias.
    Nvfp4,
}

impl LmHead4BitFormat {
    /// Every format, in the order the quality example reports them.
    pub const ALL: [Self; 3] = [Self::AffineG64, Self::AffineG32, Self::Nvfp4];

    /// A short name for tables.
    pub fn label(self) -> &'static str {
        match self {
            Self::AffineG64 => "affine4-g64",
            Self::AffineG32 => "affine4-g32",
            Self::Nvfp4 => "nvfp4-g16",
        }
    }

    /// `(group_size, bits, mode)` as MLX's quantization ops take them.
    fn params(self) -> (i32, i32, &'static CStr) {
        match self {
            Self::AffineG64 => (64, 4, MODE_AFFINE),
            Self::AffineG32 => (32, 4, MODE_AFFINE),
            Self::Nvfp4 => (16, 4, MODE_NVFP4),
        }
    }
}

/// The one format `NativeGemma4Model::load` builds under `LUMEN_GEMMA4_LM_HEAD_4BIT`: group 32,
/// the closest of the three to the 8-bit head (KL 0.032 against 0.046 and 0.044), for 0.18 ms
/// less of the speedup than group 64 or NVFP4 (it reads 461 MB, they read 415 MB).
pub const LM_HEAD_4BIT_FORMAT: LmHead4BitFormat = LmHead4BitFormat::AffineG32;

/// Rows of the embedding dequantized at a time while building a copy: 16,384 rows of Gemma 4
/// 26B's 2,816-wide table are 92 MB of bf16, where the whole table would be 1.5 GB.
const COPY_CHUNK_ROWS: i32 = 16_384;

/// A 4-bit copy of the tied LM head: `[vocab, hidden]` quantized in one [`LmHead4BitFormat`].
pub struct LmHead4Bit {
    linear: ResolvedLinear,
    format: LmHead4BitFormat,
}

impl LmHead4Bit {
    /// The format the copy is in.
    pub fn format(&self) -> LmHead4BitFormat {
        self.format
    }

    /// The copy's size in memory: packed weights, scales and biases.
    pub fn nbytes(&self) -> usize {
        let l = &self.linear;
        l.weight.nbytes() + l.scales.nbytes() + l.biases.as_ref().map_or(0, Array::nbytes)
    }
}

/// A 4-bit copy of `embed` in `format`, or `None` where a copy would not help: a bf16 embedding
/// has no quantized layout to start from (its head is a plain matmul, and quantizing it would
/// be a new model, not a cheaper read of this one), and one of 4 bits or fewer is already read
/// at the copy's width or narrower, so a copy would cost memory and change logits for no
/// bandwidth.
pub(crate) fn build(
    embed: &EmbedTokensWeights,
    format: LmHead4BitFormat,
) -> Result<Option<LmHead4Bit>> {
    build_in_chunks(embed, format, COPY_CHUNK_ROWS)
}

/// [`build`], dequantizing and requantizing `chunk_rows` rows at a time. Quantization groups run
/// along a row, so a chunk of rows quantizes exactly as it does inside the whole table; each
/// chunk is evaluated before the next so the dense rows never pile up.
fn build_in_chunks(
    embed: &EmbedTokensWeights,
    format: LmHead4BitFormat,
    chunk_rows: i32,
) -> Result<Option<LmHead4Bit>> {
    let EmbedTokensWeights::Quantized(src) = embed else {
        return Ok(None);
    };
    if src.bits <= 4 {
        return Ok(None);
    }
    let (group_size, bits, mode) = format.params();
    let rows = src.weight.shape()[0];
    let mut weights = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut start = 0;
    while start < rows {
        let end = (start + chunk_rows).min(rows);
        let dense = dequantize_with_mode(
            &src.weight.index(start..end),
            &src.scales.index(start..end),
            src.biases.as_ref().map(|b| b.index(start..end)).as_ref(),
            src.group_size,
            src.bits,
            src.mode,
        )
        .with_context(|| format!("lm head copy: dequantize rows {start}..{end}"))?;
        let (w, s, b) = quantize_with_mode(&dense, group_size, bits, mode)
            .with_context(|| format!("lm head copy: quantize rows {start}..{end}"))?;
        mlx_rs::transforms::eval([&w, &s].into_iter().chain(b.as_ref()))
            .context("lm head copy: evaluate a chunk")?;
        weights.push(w);
        scales.push(s);
        biases.extend(b);
        start = end;
    }
    let join = |parts: &[Array], what: &str| {
        mlx_rs::ops::concatenate_axis(parts, 0)
            .with_context(|| format!("lm head copy: join {what}"))
    };
    let weight = join(&weights, "weights")?;
    let scales = join(&scales, "scales")?;
    let biases = (!biases.is_empty())
        .then(|| join(&biases, "biases"))
        .transpose()?;
    mlx_rs::transforms::eval([&weight, &scales].into_iter().chain(biases.as_ref()))
        .context("lm head copy: evaluate")?;
    Ok(Some(LmHead4Bit {
        linear: ResolvedLinear {
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode,
        },
        format,
    }))
}

/// The copy the head reads: `copy` while `LUMEN_GEMMA4_LM_HEAD_4BIT` is on, none otherwise.
pub(crate) fn in_use(copy: Option<&LmHead4Bit>) -> Option<&LmHead4Bit> {
    copy.filter(|_| lm_head_4bit::get())
}

/// The tied head's logits before the softcap: `h @ embed.T`, read from `copy` when one is given.
pub(crate) fn logits(
    h: &Array,
    embed: &EmbedTokensWeights,
    copy: Option<&LmHead4Bit>,
) -> Result<Array> {
    let linear = match (copy, embed) {
        (Some(copy), _) => &copy.linear,
        (None, EmbedTokensWeights::Quantized(embed)) => embed,
        (None, EmbedTokensWeights::Bf16(w)) => {
            let w_t = mlx_rs::ops::transpose_axes(w, &[1, 0])
                .context("tied_lm_head(bf16): transpose embed weights")?;
            return mlx_rs::ops::matmul(h, &w_t).context("tied_lm_head(bf16): matmul h @ W.T");
        }
    };
    quantized_matmul_with_mode(
        h,
        &linear.weight,
        &linear.scales,
        linear.biases.as_ref(),
        /* transpose */ true,
        linear.group_size,
        linear.bits,
        linear.mode,
    )
    .context("tied_lm_head_plus_softcap: quantized_matmul failed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Dtype;

    /// `rows` × `cols` of N(0, 0.5²) in bf16, quantized as the checkpoint's embedding is: affine
    /// 8-bit, group 64, with biases.
    fn embed_8bit(rows: i32, cols: i32) -> (Array, EmbedTokensWeights) {
        crate::test_support::seed(7);
        let dense = mlx_rs::random::normal::<f32>(
            &[rows, cols],
            None,
            Some(0.5),
            &crate::test_support::key(),
        )
        .unwrap()
        .as_dtype(Dtype::Bfloat16)
        .unwrap();
        let (weight, scales, biases) = quantize_with_mode(&dense, 64, 8, MODE_AFFINE).unwrap();
        let embed = EmbedTokensWeights::Quantized(ResolvedLinear {
            weight,
            scales,
            biases,
            group_size: 64,
            bits: 8,
            mode: MODE_AFFINE,
        });
        (dense, embed)
    }

    /// The array's bytes, whatever its dtype.
    fn bytes(a: &Array) -> Vec<u8> {
        let b = a.view_dtype(Dtype::Uint8).unwrap();
        b.eval().unwrap();
        b.as_slice::<u8>().to_vec()
    }

    fn to_f32(a: &Array) -> Vec<f32> {
        let a = a.as_dtype(Dtype::Float32).unwrap();
        a.eval().unwrap();
        a.as_slice::<f32>().to_vec()
    }

    fn dequantized(l: &ResolvedLinear) -> Vec<f32> {
        to_f32(
            &dequantize_with_mode(
                &l.weight,
                &l.scales,
                l.biases.as_ref(),
                l.group_size,
                l.bits,
                l.mode,
            )
            .unwrap(),
        )
    }

    /// A copy built 32 rows at a time over 100 rows (the last chunk short) is, bit for bit, the
    /// whole table dequantized and quantized in one go, in every format; and each copy is within
    /// its format's rounding of the dense matrix the 8-bit table was made from.
    #[test]
    fn chunked_copy_is_the_whole_table_quantized() {
        let (rows, cols) = (100, 256);
        let (dense, embed) = embed_8bit(rows, cols);
        let EmbedTokensWeights::Quantized(src) = &embed else {
            unreachable!()
        };
        let whole = dequantize_with_mode(
            &src.weight,
            &src.scales,
            src.biases.as_ref(),
            src.group_size,
            src.bits,
            src.mode,
        )
        .unwrap();
        let reference = to_f32(&dense);
        let norm: f32 = reference.iter().map(|x| x.abs()).sum();
        for format in LmHead4BitFormat::ALL {
            let copy = build_in_chunks(&embed, format, 32)
                .unwrap()
                .expect("a copy");
            assert_eq!(copy.format(), format);
            let (group_size, bits, mode) = format.params();
            let (w, s, b) = quantize_with_mode(&whole, group_size, bits, mode).unwrap();
            let l = &copy.linear;
            assert_eq!(
                (l.group_size, l.bits, l.mode),
                (group_size, bits, mode),
                "{format:?}: the copy's parameters"
            );
            assert_eq!(l.weight.shape(), w.shape(), "{format:?}: packed shape");
            assert_eq!(bytes(&l.weight), bytes(&w), "{format:?}: packed weights");
            assert_eq!(l.scales.dtype(), s.dtype(), "{format:?}: scales dtype");
            assert_eq!(bytes(&l.scales), bytes(&s), "{format:?}: scales");
            assert_eq!(
                l.biases.is_some(),
                b.is_some(),
                "{format:?}: biases present"
            );
            if let (Some(lb), Some(b)) = (&l.biases, &b) {
                assert_eq!(bytes(lb), bytes(b), "{format:?}: biases");
            }
            assert_eq!(
                copy.nbytes(),
                l.weight.nbytes() + l.scales.nbytes() + l.biases.as_ref().map_or(0, Array::nbytes)
            );

            let recon = dequantized(l);
            let err: f32 = recon
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .sum();
            let rel = err / norm;
            // 4 bits over a Gaussian row: about 0.1 relative mean error at group 32-64 (the
            // NVFP4 test in `native_quant` sees 0.1 on a sine); 8 bits sit two orders below.
            assert!(rel < 0.2, "{format:?}: relative mean error {rel}");
            assert!(rel > 0.005, "{format:?}: {rel} is too small for 4 bits");
        }
    }

    /// A bf16 embedding and one already at 4 bits get no copy.
    #[test]
    fn no_copy_of_a_bf16_or_4bit_embedding() {
        let (dense, _) = embed_8bit(16, 128);
        let bf16 = EmbedTokensWeights::Bf16(dense.clone());
        assert!(build(&bf16, LM_HEAD_4BIT_FORMAT).unwrap().is_none());
        let (weight, scales, biases) = quantize_with_mode(&dense, 64, 4, MODE_AFFINE).unwrap();
        let four = EmbedTokensWeights::Quantized(ResolvedLinear {
            weight,
            scales,
            biases,
            group_size: 64,
            bits: 4,
            mode: MODE_AFFINE,
        });
        assert!(build(&four, LM_HEAD_4BIT_FORMAT).unwrap().is_none());
    }

    /// What `tied_lm_head_plus_softcap` multiplies before its softcap, under the flag: off, the
    /// 8-bit table's logits bit for bit even with a copy built; on, the copy's; on with no copy,
    /// the 8-bit table's again.
    #[test]
    fn flag_off_reads_the_8bit_head() {
        let (_, embed) = embed_8bit(64, 256);
        let EmbedTokensWeights::Quantized(src) = &embed else {
            unreachable!()
        };
        let copy = build(&embed, LM_HEAD_4BIT_FORMAT).unwrap().expect("a copy");
        crate::test_support::seed(11);
        let h =
            mlx_rs::random::normal::<f32>(&[1, 3, 256], None, None, &crate::test_support::key())
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
        let qmm = |l: &ResolvedLinear| {
            bytes(
                &quantized_matmul_with_mode(
                    &h,
                    &l.weight,
                    &l.scales,
                    l.biases.as_ref(),
                    true,
                    l.group_size,
                    l.bits,
                    l.mode,
                )
                .unwrap(),
            )
        };
        let (eight, four) = (qmm(src), qmm(&copy.linear));
        assert_ne!(eight, four, "the copy must change the logits");
        let head = |flag: bool, copy: Option<&LmHead4Bit>| {
            lm_head_4bit::with(flag, || bytes(&logits(&h, &embed, in_use(copy)).unwrap()))
        };
        assert_eq!(head(false, Some(&copy)), eight, "flag off");
        assert_eq!(head(true, Some(&copy)), four, "flag on");
        assert_eq!(head(true, None), eight, "flag on, no copy");
    }
}

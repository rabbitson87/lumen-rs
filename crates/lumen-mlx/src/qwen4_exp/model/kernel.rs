//! What the Qwen4 decode kernels ([`super::hyper`], [`super::gdn`]) share: the
//! shape of the quantized projections they read, how a launch is configured, and the norm's epsilon
//! as the one-float array a kernel takes.

use std::cell::{OnceCell, RefCell};

use anyhow::{Context, Result, anyhow};
use mlx_rs::{Array, Dtype};

use super::Proj;
use crate::metal_kernel::{MetalKernel, MetalKernelConfig, with_thread_kernel};
use crate::native_quant::MODE_AFFINE;
use crate::qwen3_5_moe::ResolvedLinear;

/// The simdgroup width.
pub(super) const SIMD: i32 = 32;
/// The group size and width of the 4-bit projections the kernels read: affine, groups of 64.
pub(super) const GROUP: i32 = 64;
pub(super) const BITS: i32 = 4;

/// MLX's sigmoid, as every kernel that composes one needs it.
pub(super) const SIGMOID: &str = r#"
inline float mlx_sigmoid(float x) {
    float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"#;

thread_local! {
    /// The one-float arrays kernels take their constants from (a norm's epsilon, a scale), each
    /// with the bits it was made from. A handful of distinct values at most.
    static CONSTANTS: RefCell<Vec<(u32, Array)>> = const { RefCell::new(Vec::new()) };
}

/// `value` as a one-float array, made once per distinct value.
pub(super) fn constant(value: f32) -> Array {
    CONSTANTS.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some((_, array)) = slot.iter().find(|(bits, _)| *bits == value.to_bits()) {
            return array.clone();
        }
        let array = Array::from_slice(&[value], &[1]);
        slot.push((value.to_bits(), array.clone()));
        array
    })
}

/// An output of `shape` in `dtype`.
pub(super) fn output(shape: &[i32], dtype: Dtype) -> (Vec<i32>, Dtype) {
    (shape.to_vec(), dtype)
}

/// Everything a launch needs besides its arrays: the outputs, the sizes the source is built for and
/// a one-dimensional grid of `groups` threadgroups of `threads` threads.
pub(super) struct Launch<'a> {
    pub outputs: &'a [(Vec<i32>, Dtype)],
    pub ints: &'a [(&'a str, i32)],
    pub threads: i32,
    pub groups: i32,
}

pub(super) fn launch(
    slot: &'static std::thread::LocalKey<OnceCell<MetalKernel>>,
    build: impl FnOnce() -> Result<MetalKernel>,
    inputs: &[&Array],
    spec: Launch<'_>,
) -> Result<Vec<Array>> {
    with_thread_kernel(slot, build, |kernel| {
        let config = MetalKernelConfig::new();
        config.set_grid(spec.threads * spec.groups, 1, 1)?;
        config.set_thread_group(spec.threads, 1, 1)?;
        for (shape, dtype) in spec.outputs {
            config.add_output_arg(shape, *dtype)?;
        }
        for (name, value) in spec.ints {
            config.add_template_arg_int(name, *value)?;
        }
        kernel
            .apply(inputs, &config, spec.outputs.len())
            .context("a decode kernel failed")
    })
}

/// Whether `p` is an affine 4-bit group-64 projection of `outputs` by `inputs` that the kernels
/// read as MLX's matvec on f32 activations: f32 scales and biases (the loader's widened copies; MLX
/// reads bf16 ones through a cast the kernels do not model) and a plain `[outputs, inputs / 8]`
/// word layout.
pub(super) fn reads(p: &Proj, outputs: i32, inputs: i32) -> Option<&ResolvedLinear> {
    let Proj::Quant(l) = p else {
        return None;
    };
    let words = inputs / 8;
    let groups = inputs / GROUP;
    let fits = l.bits == BITS
        && l.group_size == GROUP
        && l.mode == MODE_AFFINE
        && l.weight.dtype() == Dtype::Uint32
        && l.weight.shape() == [outputs, words]
        && l.scales.dtype() == Dtype::Float32
        && l.scales.shape() == [outputs, groups]
        && l.biases
            .as_ref()
            .is_some_and(|b| b.dtype() == Dtype::Float32 && b.shape() == [outputs, groups]);
    fits.then_some(l)
}

pub(super) fn biases(l: &ResolvedLinear) -> Result<&Array> {
    l.biases
        .as_ref()
        .ok_or_else(|| anyhow!("a decode-kernel projection has no biases"))
}

/// Whether `a` is a float array of `shape` the kernels read through an exact widening: f32 or bf16
/// (the checkpoint's own type for the small tensors).
pub(super) fn floats(a: &Array, shape: &[i32]) -> bool {
    matches!(a.dtype(), Dtype::Float32 | Dtype::Bfloat16) && a.shape() == shape
}

/// What the kernels' tests build their inputs and compare their outputs with.
#[cfg(test)]
pub(super) mod testing {
    use mlx_rs::{Array, Dtype, random};

    use super::{BITS, GROUP, MODE_AFFINE, Proj, ResolvedLinear};
    use crate::native_quant::quantize_with_mode;

    pub fn normal(shape: &[i32], seed: u64) -> Array {
        crate::test_support::seed(seed);
        random::normal::<f32>(shape, None, None, &crate::test_support::key()).expect("normal")
    }

    pub fn widen(a: Array) -> Array {
        a.as_dtype(Dtype::Float32).expect("f32")
    }

    pub fn scaled(a: Array, by: f32) -> Array {
        mlx_rs::ops::multiply(a, Array::from_f32(by)).expect("scaled")
    }

    /// `normal` of the given spread in bf16, the type a checkpoint stores its small tensors in.
    pub fn bf16(shape: &[i32], seed: u64, spread: f32) -> Array {
        scaled(normal(shape, seed), spread)
            .as_dtype(Dtype::Bfloat16)
            .expect("bf16")
    }

    /// An affine 4-bit group-64 `[rows, inputs]` projection quantized from bf16 weights of the
    /// given spread, with the f32 scales and biases the loader widens a checkpoint's to.
    pub fn projection(rows: i32, inputs: i32, seed: u64, spread: f32) -> Proj {
        let w = bf16(&[rows, inputs], seed, spread);
        let (weight, scales, biases) =
            quantize_with_mode(&w, GROUP, BITS, MODE_AFFINE).expect("quantize");
        Proj::Quant(ResolvedLinear {
            weight,
            scales: widen(scales),
            biases: Some(widen(biases.expect("affine biases"))),
            group_size: GROUP,
            bits: BITS,
            mode: MODE_AFFINE,
        })
    }

    pub fn bits(a: &Array) -> Vec<u32> {
        let a = widen(a.clone());
        a.eval().expect("eval");
        a.as_slice::<f32>().iter().map(|v| v.to_bits()).collect()
    }

    /// How many values of `got` differ in a bit from `want`.
    pub fn differing(want: &Array, got: &Array) -> usize {
        assert_eq!(got.shape(), want.shape());
        assert_eq!(got.dtype(), want.dtype(), "a kernel's output type");
        bits(want)
            .iter()
            .zip(bits(got))
            .filter(|(a, b)| **a != *b)
            .count()
    }

    /// Values with heavy tails: a normal times `e^(spread * normal)`.
    pub fn heavy(shape: &[i32], seed: u64, spread: f32) -> Array {
        let tails = mlx_rs::ops::exp(scaled(normal(shape, seed + 7), spread)).expect("exp");
        mlx_rs::ops::multiply(normal(shape, seed), &tails).expect("heavy")
    }
}

//! What a KV cache costs in bytes, and which shapes the fused quantized decode kernel takes.
//!
//! Pure arithmetic, so a memory guard, a calculator and the tests share one answer instead of
//! each hard-coding "2 bytes an element".

/// How the elements of a cache row are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvRepr {
    /// Plain elements of `elem_bytes` each (2 for bfloat16).
    Dense { elem_bytes: u64 },
    /// Affine group quantization as `mlx::quantize` stores it: `bits` per element packed into
    /// words, and one bfloat16 scale and one bfloat16 bias for every `group_size` elements.
    Affine { bits: u32, group_size: u32 },
}

/// Bytes a row of `elems` elements takes in `repr`.
///
/// For [`KvRepr::Affine`], `elems` is a whole number of groups in every cache that is built
/// (the head dimension against the group size, see `KvQuantConfig::validate`); a part group is
/// counted as a whole one so the answer is never under.
pub fn row_bytes(repr: KvRepr, elems: u64) -> u64 {
    match repr {
        KvRepr::Dense { elem_bytes } => elems.saturating_mul(elem_bytes),
        KvRepr::Affine { bits, group_size } => {
            let packed = elems.saturating_mul(u64::from(bits)).div_ceil(8);
            let groups = elems.div_ceil(u64::from(group_size.max(1)));
            // Scales and biases: two arrays of bfloat16, one value per group.
            packed.saturating_add(groups.saturating_mul(2 * 2))
        }
    }
}

/// Whether the fused quantized decode kernel (`native_quant_attention::quantized_sdpa_decode`)
/// takes a head of `head_dim` elements quantized at `bits` with `group_size`.
///
/// Each of the kernel's 32 lanes owns `head_dim / 32` elements. Those must come in fours, fill
/// whole 32-bit words at this width (so 4-bit fits only from 256 and up, not at 128) and sit
/// inside one quantization group.
pub fn fused_decode_fits(head_dim: i32, bits: i32, group_size: i32) -> bool {
    if head_dim <= 0 || head_dim % 32 != 0 {
        return false;
    }
    let per_lane = head_dim / 32;
    per_lane % 4 == 0
        && (bits == 4 || bits == 8)
        && (per_lane * bits) % 32 == 0
        && group_size > 0
        && group_size % per_lane == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    const BF16: KvRepr = KvRepr::Dense { elem_bytes: 2 };

    fn affine(bits: u32, group_size: u32) -> KvRepr {
        KvRepr::Affine { bits, group_size }
    }

    #[test]
    fn a_dense_row_is_its_elements_times_their_width() {
        assert_eq!(row_bytes(BF16, 128), 256);
        assert_eq!(row_bytes(KvRepr::Dense { elem_bytes: 4 }, 128), 512);
        assert_eq!(row_bytes(BF16, 0), 0);
    }

    /// A 128-wide row at 4 bits in groups of 32 is 64 bytes of packed values and four groups of
    /// a scale and a bias, 2 bytes each: 80 bytes against 256 dense.
    #[test]
    fn an_affine_row_is_its_packed_values_and_the_scales_and_biases_of_its_groups() {
        assert_eq!(row_bytes(affine(4, 32), 128), 64 + 16);
        assert_eq!(row_bytes(affine(8, 64), 128), 128 + 8);
        assert_eq!(row_bytes(affine(3, 64), 128), 48 + 8);
        assert_eq!(row_bytes(affine(6, 64), 512), 384 + 32);
        // Smaller groups cost more scales; more bits cost more packed bytes.
        assert!(row_bytes(affine(4, 32), 128) > row_bytes(affine(4, 64), 128));
        assert!(row_bytes(affine(8, 64), 128) > row_bytes(affine(4, 64), 128));
        // A part group counts as a whole one: never under.
        assert_eq!(row_bytes(affine(4, 64), 96), 48 + 2 * 2 * 2);
    }

    #[test]
    fn a_quantized_row_is_smaller_than_a_dense_one() {
        for bits in [3, 4, 6, 8] {
            assert!(
                row_bytes(affine(bits, 64), 128) < row_bytes(BF16, 128),
                "{bits}"
            );
        }
    }

    /// The shapes the served models use: Gemma's 256 and 512 heads at 4 and 8 bits, the 128
    /// heads of Qwen and Inkling at 8 bits only (at 4 the packed words do not fill).
    #[test]
    fn the_fused_kernel_takes_the_shapes_it_was_written_for() {
        assert!(fused_decode_fits(128, 8, 64));
        assert!(!fused_decode_fits(128, 4, 64));
        assert!(fused_decode_fits(256, 4, 64));
        assert!(fused_decode_fits(256, 8, 64));
        assert!(fused_decode_fits(512, 4, 64));
        assert!(fused_decode_fits(512, 8, 128));
    }

    #[test]
    fn the_fused_kernel_refuses_the_rest() {
        assert!(
            !fused_decode_fits(96, 8, 64),
            "per lane 3 is not a multiple of 4"
        );
        assert!(!fused_decode_fits(100, 8, 64), "not a multiple of 32");
        assert!(!fused_decode_fits(128, 6, 64), "only 4 and 8 bits");
        assert!(!fused_decode_fits(128, 3, 64));
        assert!(
            !fused_decode_fits(128, 8, 2),
            "a group inside one lane's elements"
        );
        assert!(
            !fused_decode_fits(256, 4, 12),
            "a group that does not hold whole lanes"
        );
        // Total over the odd inputs: no division by zero.
        assert!(!fused_decode_fits(0, 8, 64));
        assert!(!fused_decode_fits(-32, 8, 64));
        assert!(!fused_decode_fits(128, 8, 0));
    }
}

/// The estimate against what MLX really stores: the row cost must be the bytes of the three
/// arrays `quantize` returns for a row.
#[cfg(all(test, feature = "mlx-native"))]
mod measured {
    use super::*;
    use mlx_rs::{Dtype, ops};

    #[test]
    fn the_estimate_is_what_quantize_stores() {
        for (d, bits, gs) in [
            (128, 4, 32),
            (128, 8, 64),
            (256, 4, 64),
            (512, 6, 64),
            (128, 3, 32),
        ] {
            let row = ops::zeros_dtype(&[1, 1, 1, d], Dtype::Bfloat16).unwrap();
            let (packed, scales, biases) =
                crate::native_quant::quantize_affine(&row, gs, bits).unwrap();
            let stored = (packed.nbytes() + scales.nbytes() + biases.nbytes()) as u64;
            let estimate = row_bytes(
                KvRepr::Affine {
                    bits: bits as u32,
                    group_size: gs as u32,
                },
                d as u64,
            );
            assert_eq!(estimate, stored, "d={d} bits={bits} gs={gs}");
        }
    }
}

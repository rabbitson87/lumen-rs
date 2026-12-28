//! Bounded image decoding and the refusal of an image, shared by every family that reads images.
//!
//! `image::load_from_memory` applies no resource limits: a few hundred KB of
//! crafted PNG can expand into a multi-GB RGB buffer, which on a box already
//! holding tens of GB of weights takes the process down. Everything here exists
//! to turn that into a rejected request instead.
//!
//! Limits are sized off the **decoded** allocation rather than the file,
//! because a file size tells you nothing about its expansion factor.

#[cfg(feature = "mlx-native")]
use crate::chat_io::UnsupportedRequest;

/// Largest encoded payload we will even attempt to decode.
/// Override with `LUMEN_VISION_MAX_IMAGE_BYTES`.
const DEFAULT_MAX_ENCODED_BYTES: usize = 32 * 1024 * 1024;

/// Largest decoded pixel count. Override with `LUMEN_VISION_MAX_IMAGE_PIXELS`.
const DEFAULT_MAX_PIXELS: u64 = 50_000_000;

/// Hard cap on either decoded dimension, independent of the pixel budget — a
/// 1×2_000_000_000 strip is cheap in pixels but still nonsense.
const MAX_IMAGE_SIDE: u32 = 32_768;

/// Positive `usize` from the environment, or `default`.
pub(crate) fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .unwrap_or(default)
}

/// Reader over `encoded` carrying the configured decode limits.
///
/// Returned rather than reused because `into_dimensions` consumes the reader.
fn bounded_reader(encoded: &[u8]) -> Result<image::ImageReader<std::io::Cursor<&[u8]>>, String> {
    let max_bytes = env_usize("LUMEN_VISION_MAX_IMAGE_BYTES", DEFAULT_MAX_ENCODED_BYTES);
    if encoded.len() > max_bytes {
        return Err(format!(
            "image is {} bytes, over the {max_bytes}-byte limit \
             (raise LUMEN_VISION_MAX_IMAGE_BYTES to allow it)",
            encoded.len()
        ));
    }
    let max_pixels = env_usize("LUMEN_VISION_MAX_IMAGE_PIXELS", DEFAULT_MAX_PIXELS as usize) as u64;

    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    // 4 bytes/pixel covers the widest intermediate buffer (RGBA8) the decoder
    // may materialize before `to_rgb8`.
    limits.max_alloc = Some(max_pixels.saturating_mul(4));

    let mut r = image::ImageReader::new(std::io::Cursor::new(encoded))
        .with_guessed_format()
        .map_err(|e| format!("read image header: {e}"))?;
    r.limits(limits);
    Ok(r)
}

/// `(width, height)` from the header alone — no pixel decode.
pub(crate) fn dimensions_bounded(encoded: &[u8]) -> Result<(u32, u32), String> {
    let max_pixels = env_usize("LUMEN_VISION_MAX_IMAGE_PIXELS", DEFAULT_MAX_PIXELS as usize) as u64;
    let (w, h) = bounded_reader(encoded)?
        .into_dimensions()
        .map_err(|e| format!("read image dimensions: {e}"))?;
    let pixels = u64::from(w) * u64::from(h);
    if pixels > max_pixels {
        return Err(format!(
            "image is {w}×{h} = {pixels} pixels, over the {max_pixels}-pixel limit \
             (raise LUMEN_VISION_MAX_IMAGE_PIXELS to allow it)"
        ));
    }
    Ok((w, h))
}

/// Decode with explicit resource limits.
pub(crate) fn decode_bounded(encoded: &[u8]) -> Result<image::DynamicImage, String> {
    // Dimensions come from the header, so an oversized image is rejected
    // before anything is allocated for its pixels.
    dimensions_bounded(encoded)?;
    bounded_reader(encoded)?
        .decode()
        .map_err(|e| format!("decode image: {e}"))
}

/// One image laid out for `tower` by its family's `fit`, or the reason it cannot be. A missing
/// tower and a file that is no image are the client's to fix, so each is a 400 and not a 5xx an
/// SDK would retry (a streamed reply has sent its 200 by then and carries the error as an event).
///
/// Shared because a family that worded its own refusal answered 500. Inkling 2 needs no flag and
/// says which image it means, so it takes only [`unreadable`].
#[cfg(feature = "mlx-native")]
pub(crate) fn prepare_for<T, P>(
    tower: Option<&T>,
    fit: impl FnOnce(&T) -> Result<P, String>,
) -> anyhow::Result<P> {
    let Some(tower) = tower else {
        let why = "image input requires LUMEN_VISION=1 and a checkpoint with a vision tower";
        return Err(UnsupportedRequest(why.into()).into());
    };
    fit(tower).map_err(|why| unreadable("image", why).into())
}

/// The refusal of a file that `which` image turned out to be.
#[cfg(feature = "mlx-native")]
pub(crate) fn unreadable(
    which: impl std::fmt::Display,
    why: impl std::fmt::Display,
) -> UnsupportedRequest {
    UnsupportedRequest(format!("{which} cannot be read: {why}"))
}

#[cfg(all(test, feature = "mlx-native"))]
mod tests {
    use super::*;

    #[test]
    fn a_refused_image_is_the_clients_error() {
        let refused = |tower: Option<&()>, encoded: &[u8]| -> String {
            let fit = |_: &()| decode_bounded(encoded).map(|image| image.width());
            let error = prepare_for(tower, fit).expect_err("the image was taken");
            let client = error.downcast_ref::<UnsupportedRequest>();
            client.expect("a client error, not a server one").0.clone()
        };
        assert!(refused(None, b"").contains("LUMEN_VISION=1"));
        assert!(refused(Some(&()), b"not an image").contains("image cannot be read"));
        assert_eq!(prepare_for(Some(&3), |n| Ok(n + 1)).unwrap(), 4);
    }

    /// Through the models' own entry points: tiny ones, which have no tower.
    #[test]
    fn both_qwen_model_types_refuse_an_image_as_the_clients_error() {
        let dir = crate::read_weights_tests::tiny_qwen35(false);
        let qwen35 = crate::qwen3_5_moe::NativeQwen3_5MoeModel::load(dir.path()).unwrap();
        let qwen4 = crate::qwen4_exp::runner::tests::tiny_runner(8);
        for (name, answer) in [
            ("Qwen 3.5", qwen35.prepare_image(b"")),
            ("Qwen4", qwen4.prepare_image(b"")),
        ] {
            let error = answer
                .err()
                .unwrap_or_else(|| panic!("{name} took an image"));
            assert!(error.is::<UnsupportedRequest>(), "{name}: {error}");
        }
    }
}

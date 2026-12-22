//! A Qwen3-VL-style image tower (`vision.safetensors` + `vision_config`, as the Qwen4 MoE
//! converter writes them) encoding one image, its inputs and outputs written out so another
//! implementation can be held against them.
//!
//! ```text
//! cargo run --release -p lumen-mlx --features mlx-native --example qwen_vision_dump -- \
//!     <model_dir> <image.png> <out.safetensors> [clip|half]
//! ```
//!
//! The file holds `patches` (`[rows, 1536]`, f32: the normalized pixels as the tower takes them,
//! each row `(t, py, px, c)`), `grid` (`[2]`, i32) and `features` (`[tokens, out_hidden]`, f32).
//! `scripts/golden/qwen_vision_ref.py` reads it and runs the reference tower on the same pixels.

#![cfg(feature = "mlx-native")]

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use lumen_mlx::qwen36_vision::{
    ImageNorm, NativeQwen36VisionConfig, NativeQwen36VisionTower, prepare_image_with,
};
use mlx_rs::Array;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(dir), Some(image), Some(out)) = (args.next(), args.next(), args.next()) else {
        bail!("usage: qwen_vision_dump <model_dir> <image.png> <out.safetensors> [clip|half]");
    };
    let norm = match args.next().as_deref() {
        None | Some("clip") => ImageNorm::CLIP,
        Some("half") => ImageNorm {
            mean: [0.5; 3],
            std: [0.5; 3],
        },
        Some(other) => bail!("unknown normalization {other}"),
    };
    let dir = PathBuf::from(dir);
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let cfg: NativeQwen36VisionConfig = serde_json::from_value(config["vision_config"].clone())
        .context("config.json: vision_config")?;
    let weights = Array::load_safetensors(dir.join("vision.safetensors"))
        .map_err(|e| anyhow::anyhow!("load vision.safetensors: {e}"))?;
    let tower = NativeQwen36VisionTower::load(&weights, cfg)?;
    mlx_rs::transforms::eval(tower.weights())?;

    let bytes = std::fs::read(&image).with_context(|| format!("read {image}"))?;
    let prepared = prepare_image_with(&bytes, tower.config(), norm).map_err(anyhow::Error::msg)?;
    let (gh, gw) = prepared.grid;
    let per_patch = (tower.config().temporal_patch_size
        * tower.config().patch_size
        * tower.config().patch_size
        * tower.config().in_channels) as i32;
    let rows = (gh * gw) as i32;
    let px = Array::from_slice(&prepared.patches, &[rows, per_patch]);
    let features = tower.forward(&px, prepared.grid)?;
    let features = features.as_dtype(mlx_rs::Dtype::Float32)?;
    features.eval()?;
    eprintln!(
        "{image}: grid {gh}x{gw}, {} tokens, features {:?}",
        prepared.num_tokens,
        features.shape()
    );

    let mut tensors: HashMap<String, Array> = HashMap::new();
    tensors.insert("patches".into(), px);
    tensors.insert(
        "grid".into(),
        Array::from_slice(&[gh as i32, gw as i32], &[2]),
    );
    tensors.insert("features".into(), features);
    Array::save_safetensors(tensors, None, &out).map_err(|e| anyhow::anyhow!("save {out}: {e}"))?;
    Ok(())
}

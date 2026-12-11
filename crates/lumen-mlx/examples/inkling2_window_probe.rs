//! What the sliding-window KV cache of `inkling2` saves on the real `Inkling-2-Mini` checkpoint,
//! and that it changes nothing else: one process prefills a prompt of about `--tokens` tokens in
//! chunks of 512 (what the server feeds), then decodes `--new` tokens greedily, and prints MLX's
//! peak memory, the KV bytes the cache holds, a hash of the last prompt token's logits and the
//! decoded tokens. Run it twice, with `LUMEN_INKLING2_WINDOW_KV=0` and `=1`: the hashes and the
//! tokens must be the same, the peak and the KV bytes are what the flag changes.
//!
//! ```text
//! LUMEN_INKLING2_WINDOW_KV=1 cargo run --release -p lumen-mlx --features mlx-native \
//!     --example inkling2_window_probe -- <model_dir> <text_file> --tokens 24000 [--new 64]
//! ```
//!
//! The prompt is the text file's tokens, repeated until there are enough: real text, so attention
//! sees something other than noise, and long enough prompts do not need a long file.

#![cfg(feature = "mlx-native")]

use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use lumen_mlx::inkling2::{Inkling2Model, LoadOptions};
use lumen_mlx::metal_memory;
use mlx_rs::Array;
use tokenizers::Tokenizer;

const CHUNK: usize = 512;

fn host_f32(a: &Array) -> Result<Vec<f32>> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32)?;
    a.eval()?;
    Ok(a.try_as_slice::<f32>()?.to_vec())
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn gb(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut flag_value = |name: &str| -> Option<String> {
        let at = args.iter().position(|a| a == name)?;
        let value = args.get(at + 1).cloned();
        args.drain(at..(at + 2).min(args.len()));
        value
    };
    let tokens: usize = flag_value("--tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let new_tokens: usize = flag_value("--new")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let dir = PathBuf::from(
        args.first()
            .ok_or_else(|| anyhow!("usage: <model_dir> <text_file> --tokens N [--new N]"))?,
    );
    let text = std::fs::read_to_string(args.get(1).ok_or_else(|| anyhow!("no text file"))?)
        .context("read the text file")?;
    let tok =
        Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer: {e}"))?;
    let base = tok
        .encode(text.as_str(), false)
        .map_err(|e| anyhow!("encode: {e}"))?
        .get_ids()
        .to_vec();
    anyhow::ensure!(!base.is_empty(), "the text file has no tokens");
    let ids: Vec<u32> = (0..tokens).map(|i| base[i % base.len()]).collect();

    let model = Inkling2Model::load(&dir, LoadOptions::default()).context("load the checkpoint")?;
    let weights = metal_memory::get_active_memory().unwrap_or(0);
    println!(
        "window KV flag LUMEN_INKLING2_WINDOW_KV={}; weights {:.2} GB resident",
        std::env::var("LUMEN_INKLING2_WINDOW_KV").unwrap_or_else(|_| "(default)".into()),
        gb(weights)
    );

    metal_memory::reset_peak_memory();
    let mut cache = model.make_cache();
    let t = Instant::now();
    let (last, body) = ids.split_last().expect("some tokens");
    for chunk in body.chunks(CHUNK) {
        model.advance(chunk, &mut cache)?;
    }
    let logits = host_f32(&model.forward(&[*last], &mut cache, true)?)?;
    cache.eval_state()?;
    let prefill_secs = t.elapsed().as_secs_f64();
    let prefill_peak = metal_memory::get_peak_memory().unwrap_or(0);
    let after_prefill = metal_memory::get_active_memory().unwrap_or(0);
    let kv = cache.kv_bytes()?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    logits.iter().for_each(|x| x.to_bits().hash(&mut hasher));
    let logits_hash = hasher.finish();

    let live = model.args().unpadded_vocab_size;
    let mut next = argmax(&logits[..live]);
    let mut generated = Vec::new();
    let t = Instant::now();
    for _ in 0..new_tokens {
        generated.push(next);
        let step = host_f32(&model.forward(&[next], &mut cache, true)?)?;
        next = argmax(&step[..live]);
    }
    let decode_secs = t.elapsed().as_secs_f64();
    let peak = metal_memory::get_peak_memory().unwrap_or(0);
    println!(
        "prompt {} tokens: prefill {:.1}s; peak {:.2} GB ({:.2} GB over the weights), active after \
         {:.2} GB; KV {:.2} GB held ({:.1} KiB per token)",
        ids.len(),
        prefill_secs,
        gb(prefill_peak),
        gb(prefill_peak.saturating_sub(weights)),
        gb(after_prefill),
        gb(kv),
        kv as f64 / 1024.0 / ids.len() as f64
    );
    println!(
        "decode {new_tokens} tokens: {:.1} tok/s; peak over the whole run {:.2} GB",
        new_tokens as f64 / decode_secs,
        gb(peak)
    );
    println!("logits hash {logits_hash:016x}");
    println!("tokens {generated:?}");
    Ok(())
}

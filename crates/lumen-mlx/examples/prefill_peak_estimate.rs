//! Print what the prefill memory guard predicts for this model on this machine, at a few
//! prompt lengths, without prefilling anything: the resident memory after load, the predicted
//! peak a prefill of each length adds, and the GPU working set the guard refuses past.
//!
//! With `MEASURE=1` (Gemma 4 only) each length is then prefilled for real, from nothing, and the
//! high-water mark above what was in use before it is printed beside the prediction, so the model
//! can be checked against the machine: a prediction under the measure refuses too little.
//!
//! Usage:
//!   MODEL_ID=~/models/Qwen3.6-27B-MTPLX-Speed \
//!     cargo run --release -p lumen-mlx --features mlx-native --example prefill_peak_estimate \
//!       -- 4096 32768 65536
//!   MEASURE=1 MODEL_ID=~/models/gemma-4-26b-a4b-it-4bit \
//!     cargo run --release -p lumen-mlx --features mlx-native --example prefill_peak_estimate \
//!       -- 4096 16384 32768

use anyhow::Result;
use lumen_mlx::MlxBackend;

/// A prompt of `len` token ids that does not repeat on a short period, so every position is a
/// different key to attend to.
fn synthetic_prompt(len: usize, vocab: u32) -> Vec<u32> {
    let span = vocab.saturating_sub(20).max(200);
    (0..len)
        .map(|i| 10 + ((i as u32 * 7919 + 13) % span))
        .collect()
}

/// The high-water mark above what was in use, for one real prefill of `len` tokens.
fn measured_growth(backend: &mut MlxBackend, len: usize) -> Result<(u64, u64)> {
    use lumen_mlx::metal_memory::{get_active_memory, get_peak_memory, reset_peak_memory};
    let gemma = backend
        .as_gemma4_mut()
        .ok_or_else(|| anyhow::anyhow!("MEASURE=1 supports Gemma 4 only"))?;
    let ids = synthetic_prompt(len, 200_000);
    let before = get_active_memory()? as u64;
    reset_peak_memory();
    gemma.generate(&ids, 1, 0.0, 1.0, &Default::default())?;
    let peak = get_peak_memory()? as u64;
    Ok((before, peak.saturating_sub(before)))
}

fn main() -> Result<()> {
    let model_id = std::env::var("MODEL_ID")?;
    let lengths: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let measure = std::env::var("MEASURE").is_ok_and(|v| v == "1");
    let mut backend = MlxBackend::load(&model_id)?;
    let gb = |b: u64| b as f64 / 1e9;
    println!(
        "in use after load: {:.2} GB",
        gb(lumen_mlx::metal_memory::get_active_memory()? as u64)
    );
    if measure {
        // The first forward maps the weights; what is measured is a prefill's, not the load's.
        measured_growth(&mut backend, 16)?;
    }
    for len in lengths {
        let Some(p) = backend.prefill_peak(len) else {
            println!("tokens={len:>7}  no prediction for this backend");
            continue;
        };
        print!(
            "tokens={len:>7}  resident={:.2} GB  prefill={:.2} GB  peak={:.2} GB  working_set={:.2} GB  refused={}",
            gb(p.resident),
            gb(p.transient),
            gb(p.resident + p.transient),
            gb(p.working_set),
            p.exceeds()
        );
        if measure {
            let (before, growth) = measured_growth(&mut backend, len)?;
            print!(
                "  | measured: in use before={:.2} GB  grew={:.2} GB  predicted/measured={:.3}",
                gb(before),
                gb(growth),
                p.transient as f64 / growth as f64
            );
        }
        println!();
    }
    Ok(())
}

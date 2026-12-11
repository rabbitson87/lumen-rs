//! What the KV-quantization settings resolve to under the environment this process was started
//! with: one line per family, then whatever the resolver had to say about the values.
//!
//! ```text
//! LUMEN_KV_QUANT_MODE=auto LUMEN_KV_QUANT_BITS=8 \
//!   cargo run -p lumen-mlx --example kv_quant_resolve
//! ```
//!
//! No model, no GPU: it reads the same variables the servers read, through the same resolver.
//! Use it to check what a launcher's environment means before starting a server on it.

use lumen_mlx::kv_quant::{KvFamily, KvQuantConfig, ProcessEnv, gate_is_one};

fn main() {
    // Each family's old on/off switch, as its backend reads it.
    let gates: [(KvFamily, &str, Box<dyn Fn() -> bool>); 3] = [
        (
            KvFamily::Gemma4,
            "gemma4",
            Box::new(|| gate_is_one(&ProcessEnv, "LUMEN_GEMMA4_QUANT_KV")),
        ),
        (
            KvFamily::Qwen35,
            "qwen35",
            Box::new(|| gate_is_one(&ProcessEnv, "LUMEN_QWEN35_QUANT_KV")),
        ),
        // Inkling 2 has no older switch: only the neutral names turn it on.
        (KvFamily::Inkling2, "inkling2", Box::new(|| false)),
    ];
    for (family, name, gate) in gates {
        let (config, notes) = KvQuantConfig::resolve(family, &ProcessEnv, gate);
        println!(
            "{name}: mode={:?} bits={} group_size={} auto_threshold_tokens={}",
            config.mode, config.bits, config.group_size, config.auto_threshold_tokens
        );
        for note in notes {
            println!("{name}: note: {note}");
        }
    }
}

//! The server loads a model on one thread and runs it on another. MLX streams are per thread, so a
//! weight still lazy after the start fails the first request that needs it: "There is no
//! Stream(cpu, 0) in current thread". Tiny random models; Gemma 4's test is beside its fixture.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use mlx_rs::{Array, Dtype, random};
use serde_json::json;
use tempfile::TempDir;

use crate::embedding::EmbeddingModel;
use crate::native_quant::{MODE_AFFINE, quantize_with_mode};
use crate::qwen3_5_moe::NativeQwen3_5MoeModel;
use crate::qwen3_5_mtp::{MtpLoadQuant, load_block_from_hf, mtp_shape_from_text_config};
use crate::runner_native::NativeMlxRunner;
use crate::{DraftRunner, Handoff, MlxQwen35Backend, RunnerImpl, test_support};

const VOCAB: i32 = 512;
/// A width and an expert size the MoE decode kernels take, with eight of the experts routed.
const H: i32 = 512;
const INTER: i32 = 512;
const EXPERTS: i32 = 10;
const LAYERS: usize = 2;

#[derive(Default)]
struct Weights(HashMap<String, Array>);

impl Weights {
    fn dense(&mut self, name: impl Into<String>, shape: &[i32]) {
        let w = random::normal::<f32>(shape, None, Some(0.05), &test_support::key()).unwrap();
        self.0
            .insert(name.into(), w.as_dtype(Dtype::Bfloat16).unwrap());
    }

    /// Affine, group 64: `{name}.weight`, `.scales` and `.biases`.
    fn quant(&mut self, name: &str, shape: &[i32], bits: i32) {
        self.dense("", shape);
        let w = self.0.remove("").unwrap();
        let (q, s, b) = quantize_with_mode(&w, 64, bits, MODE_AFFINE).unwrap();
        let parts = [("weight", q), ("scales", s), ("biases", b.unwrap())];
        self.0
            .extend(parts.map(|(part, a)| (format!("{name}.{part}"), a)));
    }

    fn save(self, path: &Path) {
        mlx_rs::transforms::eval(self.0.values()).unwrap();
        Array::save_safetensors(&self.0, None, path).unwrap();
    }
}

/// A Qwen 3.5 with one linear-attention and one full-attention layer, and a draft head beside it.
pub(crate) fn tiny_qwen35(moe: bool) -> TempDir {
    test_support::seed(29);
    let dir = tempfile::tempdir().unwrap();
    let mut quantization = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    for l in 0..LAYERS {
        for gate in ["gate", "shared_expert_gate"] {
            let name = format!("language_model.model.layers.{l}.mlp.{gate}");
            quantization[name] = json!({"group_size": 64, "bits": 8});
        }
    }
    let mut config = json!({
        "model_type": "qwen3_5",
        "eos_token_id": 1,
        "quantization_config": quantization,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": H, "num_hidden_layers": LAYERS, "vocab_size": VOCAB,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 32, "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 4096, "intermediate_size": INTER,
        }
    });
    if moe {
        config["model_type"] = json!("qwen3_5_moe");
        let text = &mut config["text_config"];
        text["model_type"] = json!("qwen3_5_moe_text");
        text["num_experts"] = json!(EXPERTS);
        text["num_experts_per_tok"] = json!(8);
        text["moe_intermediate_size"] = json!(INTER);
        text["shared_expert_intermediate_size"] = json!(INTER);
    }
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();

    let mlp = [
        ("gate_proj", [INTER, H]),
        ("up_proj", [INTER, H]),
        ("down_proj", [H, INTER]),
    ];
    let attention = [
        ("q_proj", [2 * 2 * 64, H]),
        ("k_proj", [64, H]),
        ("v_proj", [64, H]),
        ("o_proj", [H, 2 * 64]),
    ];
    let norms = ["input_layernorm", "post_attention_layernorm"];

    let mut w = Weights::default();
    w.quant("language_model.model.embed_tokens", &[VOCAB, H], 4);
    w.quant("language_model.lm_head", &[VOCAB, H], 4);
    w.dense("language_model.model.norm.weight", &[H]);
    for l in 0..LAYERS {
        let b = format!("language_model.model.layers.{l}");
        for n in norms {
            w.dense(format!("{b}.{n}.weight"), &[H]);
        }
        if moe {
            w.quant(&format!("{b}.mlp.gate"), &[EXPERTS, H], 8);
            w.quant(&format!("{b}.mlp.shared_expert_gate"), &[1, H], 8);
            for (proj, [out, inputs]) in mlp {
                w.quant(
                    &format!("{b}.mlp.switch_mlp.{proj}"),
                    &[EXPERTS, out, inputs],
                    4,
                );
                w.quant(&format!("{b}.mlp.shared_expert.{proj}"), &[out, inputs], 4);
            }
        } else {
            for (proj, shape) in mlp {
                w.quant(&format!("{b}.mlp.{proj}"), &shape, 4);
            }
        }
    }
    let linear = "language_model.model.layers.0.linear_attn";
    for (proj, shape) in [
        ("in_proj_qkv", [192, H]),
        ("in_proj_z", [64, H]),
        ("in_proj_b", [2, H]),
        ("in_proj_a", [2, H]),
        ("out_proj", [H, 64]),
    ] {
        w.quant(&format!("{linear}.{proj}"), &shape, 4);
    }
    w.dense(format!("{linear}.conv1d.weight"), &[192, 4, 1]);
    w.dense(format!("{linear}.A_log"), &[2]);
    w.dense(format!("{linear}.dt_bias"), &[2]);
    w.dense(format!("{linear}.norm.weight"), &[32]);
    let full = "language_model.model.layers.1.self_attn";
    for (proj, shape) in attention {
        w.quant(&format!("{full}.{proj}"), &shape, 4);
    }
    for n in ["q_norm", "k_norm"] {
        w.dense(format!("{full}.{n}.weight"), &[64]);
    }
    w.save(&dir.path().join("model.safetensors"));

    // The head ships unquantized, in a file the index does not name.
    let mut head = Weights::default();
    head.dense("mtp.fc.weight", &[H, 2 * H]);
    for n in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
        head.dense(format!("mtp.{n}.weight"), &[H]);
    }
    let b = "mtp.layers.0";
    for n in norms {
        head.dense(format!("{b}.{n}.weight"), &[H]);
    }
    for (proj, shape) in attention {
        head.dense(format!("{b}.self_attn.{proj}.weight"), &shape);
    }
    for n in ["q_norm", "k_norm"] {
        head.dense(format!("{b}.self_attn.{n}.weight"), &[64]);
    }
    let mlp_name = if moe { "mlp.shared_expert" } else { "mlp" };
    for (proj, shape) in mlp {
        head.dense(format!("{b}.{mlp_name}.{proj}.weight"), &shape);
    }
    if moe {
        head.dense(format!("{b}.mlp.gate.weight"), &[EXPERTS, H]);
        head.dense(format!("{b}.mlp.shared_expert_gate.weight"), &[1, H]);
        let experts = format!("{b}.mlp.experts");
        head.dense(format!("{experts}.gate_up_proj"), &[EXPERTS, 2 * INTER, H]);
        head.dense(format!("{experts}.down_proj"), &[EXPERTS, H, INTER]);
    }
    std::fs::create_dir(dir.path().join("mtp")).unwrap();
    head.save(&dir.path().join("mtp/weights.safetensors"));
    let index = json!({"weight_map": {}}).to_string();
    std::fs::write(dir.path().join("model.safetensors.index.json"), index).unwrap();
    dir
}

/// What the server holds after a load: the model with its draft head, and a draft model.
fn backend(dir: &Path) -> MlxQwen35Backend {
    let runner = || NativeMlxRunner::with_model(NativeQwen3_5MoeModel::load(dir).unwrap());
    let tokenizer = tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
    let mut backend = MlxQwen35Backend::with_token_script(vec![], 1, tokenizer, VOCAB as usize);
    backend.runner = RunnerImpl::Native(runner());
    let config = crate::qwen35_config::NativeModelConfig::load(&dir.join("config.json")).unwrap();
    let (dims, mlp) = mtp_shape_from_text_config(&config.text_config).unwrap();
    let quant = MtpLoadQuant::Affine4 { group_size: 64 };
    let head = load_block_from_hf(dir, dims, mlp, quant).unwrap();
    backend.enable_qwen35_mtp(head).unwrap();
    backend.draft = Some(DraftRunner {
        runner: runner(),
        cfg: crate::spec_decode::DraftConfig {
            model: String::new(),
            n_max: 1,
            p_min: 0.0,
        },
        eos_tokens: vec![1],
    });
    backend
}

fn on_another_thread<T: 'static, R: Send + 'static>(
    value: T,
    run: impl FnOnce(&mut T) -> R + Send + 'static,
) -> (R, T) {
    let value = Handoff::new(value);
    let (result, value) = std::thread::spawn(move || {
        let mut value = value.into_inner();
        (run(&mut value), Handoff::new(value))
    })
    .join()
    .unwrap();
    (result, value.into_inner())
}

/// The prompt's token, a decode step's, a draft cycle's, and the draft model's for the prompt.
fn tokens(backend: &mut MlxQwen35Backend) -> Result<Vec<u32>> {
    const SEQ: u64 = 1;
    let prompt: Vec<u32> = (0..40).map(|i| (i * 37 + 11) % VOCAB as u32).collect();
    let greedy = lumen_core::sampling::SamplingConfig {
        temperature: 0.0,
        ..Default::default()
    };
    let (first, at) = backend.prefill(SEQ, &prompt)?;
    let (second, _) = backend.decode_step(SEQ, first, at)?;
    let cycle = backend.qwen35_mtp_step(SEQ, second, 2, &greedy)?;
    backend.remove_seq(SEQ)?;
    let draft = &mut backend.draft.as_mut().unwrap().runner;
    let (drafted, _) = draft.prefill(SEQ, &prompt)?;
    draft.remove_seq(SEQ)?;
    Ok([vec![first, second], cycle.committed, vec![drafted]].concat())
}

#[test]
fn a_qwen35_answers_on_a_thread_that_did_not_load_it() {
    for moe in [false, true] {
        let dir = tiny_qwen35(moe);
        let backend = backend(dir.path());
        backend.read_weights().unwrap();
        let (there, mut backend) = on_another_thread(backend, tokens);
        let there = there.unwrap_or_else(|e| panic!("moe {moe}: {e:#}"));
        assert_eq!(there, tokens(&mut backend).unwrap(), "moe {moe}");
    }
}

/// Reading them would load what the pool is there to keep out of memory.
#[test]
fn experts_served_from_disk_are_not_read() {
    let dir = tiny_qwen35(true);
    let bytes_read = |pool: Option<u64>| -> usize {
        let model = NativeQwen3_5MoeModel::load_with_offload(dir.path(), pool).unwrap();
        model.weights_to_read().iter().map(|a| a.nbytes()).sum()
    };
    // Four bits a weight, three projections.
    let experts = LAYERS * (EXPERTS * 3 * H * INTER / 2) as usize;
    let (resident, pooled) = (bytes_read(None), bytes_read(Some(4_000_000)));
    assert!(resident >= experts, "{resident} bytes with the experts");
    assert!(pooled < experts, "{pooled} bytes with the experts on disk");
}

#[test]
fn an_embedding_model_answers_on_a_thread_that_did_not_load_it() {
    test_support::seed(31);
    let dir = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "qwen3", "hidden_size": 128, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64,
        "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "quantization": {"group_size": 64, "bits": 4},
    });
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "unk_token": "a", "vocab": {"a": 0, "b": 1, "c": 2}},
    });
    std::fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let mut w = Weights::default();
    w.quant("model.embed_tokens", &[64, 128], 4);
    w.dense("model.norm.weight", &[128]);
    let b = "model.layers.0";
    for (name, shape) in [
        ("self_attn.q_proj", [128, 128]),
        ("self_attn.k_proj", [64, 128]),
        ("self_attn.v_proj", [64, 128]),
        ("self_attn.o_proj", [128, 128]),
        ("mlp.gate_proj", [128, 128]),
        ("mlp.up_proj", [128, 128]),
        ("mlp.down_proj", [128, 128]),
    ] {
        w.quant(&format!("{b}.{name}"), &shape, 4);
    }
    for (name, size) in [
        ("input_layernorm", 128),
        ("post_attention_layernorm", 128),
        ("self_attn.q_norm", 64),
        ("self_attn.k_norm", 64),
    ] {
        w.dense(format!("{b}.{name}.weight"), &[size]);
    }
    w.save(&dir.path().join("model.safetensors"));

    let model = EmbeddingModel::load(dir.path().to_str().unwrap()).unwrap();
    let embed = |model: &mut EmbeddingModel| model.embed(&["a b c".into()]).map(|b| b.embeddings);
    let (there, mut model) = on_another_thread(model, embed);
    assert_eq!(there.unwrap(), embed(&mut model).unwrap());
}

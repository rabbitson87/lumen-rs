//! Supported-model catalog.
//!
//! Single source of truth for "what can lumen-server actually serve" — both
//! the family enum and the curated recommended-model list. The lumen-app
//! desktop control plane fetches this via the `--catalog` CLI flag so the
//! MODELS card only surfaces serveable entries instead of letting the user
//! download arbitrary HF repos and hit obscure load errors later.
//!
//! Adding a new family:
//! 1. Add a variant to `ModelFamily`
//! 2. Append a `FamilyInfo` entry to `FAMILIES` (with backend + notes)
//! 3. Append `RecommendedModel` entries to `RECOMMENDED`
//! 4. Extend `family_of()` to detect repo-id patterns for that family
//! 5. Hook the actual loader into `engine::load()` (separate concern)
//! 6. Regenerate the README's model tables and describe the family there
//!    (`docs/maintainer-workflow.md` §7; `tests/readme_models.rs` fails until both are done)
//!
//! A change to a model's entry or notes, or to what it can do, follows step 6 too.

use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFamily {
    /// Qwen 2 / 2.5 dense. Recognised by id only: the native loader cannot read it.
    Qwen25,
    /// Qwen 3.5 / 3.6 Dense (27B). mlx-native backend, requires `qwen3_5_moe`
    /// feature flag (the dense path shares the MoE loader).
    Qwen35Dense,
    /// Qwen 3.5 / 3.6 Mixture-of-Experts (A3B-MXFP4). mlx-native backend.
    Qwen35Moe,
    /// Gemma 4 (26B-A4B / E4B). mlx-native backend.
    Gemma4,
    /// Qwen 3.8 Flash-Next (`qwen4_exp`, 125B-A6B): its routed experts and n-gram
    /// table are served from the SSD. mlx-native backend.
    Qwen4Exp,
    /// Qwen4 35B-A3B (`qwen4_moe`) in the layout `scripts/convert_qwen4.py` writes: the runner of
    /// Flash-Next, but its experts are held in memory when they fit.
    Qwen4Moe,
    /// Thinking Machines Inkling 2 (`inkling2_loop`, Inkling-2-Mini 26.4B-A3.4B): a looped MoE
    /// whose middle 12 layers run three times per token. mlx-native backend: chat, images and a
    /// bundled draft head.
    Inkling2,
}

#[derive(Debug, Clone, Serialize)]
pub struct FamilyInfo {
    pub family: ModelFamily,
    pub label: &'static str,
    pub backend: &'static str,
    pub notes: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecommendedModel {
    pub id: &'static str,
    /// The Hugging Face commit the app downloads, and checks for updates against, instead of
    /// `main`. Set where files are built from the weights (Flash-Next's pack and 3-bit copy, tens
    /// of GB): an upstream commit would otherwise flag the install out of date, and the update
    /// deletes the folder with them. Moving it is a release change, measured like any other.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<&'static str>,
    /// The folder of the repository that is this model, when the repository holds several builds
    /// of one model side by side (`Inkling-2-Mini-abliterated-MLX-16GB`). The app downloads that
    /// folder alone, into the model's own directory with its files at the top, where the loader
    /// looks for them; without it the repository's root is the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subfolder: Option<&'static str>,
    /// A file the weight index does not list, which the app fetches into the model's own directory
    /// with the model: the draft head (`mtp.safetensors`) of another repository, for a build that
    /// ships without the one its family decodes with, or the image tower (`vision.safetensors`)
    /// of the model's own.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub companion: Option<Companion>,
    /// The repository's terms have to be accepted on its model page, by the account whose token
    /// the app sends, before the Hub lets its files out: it answers an anonymous request with
    /// 401 and one from an account that has not accepted with 403. The app marks such a row and
    /// asks the Hub whether this machine's login may download it before it starts.
    pub gated: bool,
    pub family: ModelFamily,
    pub label: &'static str,
    pub approx_size_gb: u32,
    pub min_ram_gb: u32,
    pub notes: &'static str,
}

/// One file of a Hugging Face repository, at one commit.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct Companion {
    pub repo: &'static str,
    /// A commit, never `main`: the file is tested against the weights it is paired with.
    pub revision: &'static str,
    pub file: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecommendedEmbedding {
    pub id: &'static str,
    pub label: &'static str,
    pub approx_size_gb: u32,
    pub min_ram_gb: u32,
    pub notes: &'static str,
}

/// Recommended text-to-image (diffusion) model. Unlike chat/embedding models
/// these are served via `POST /v1/images/generations` with the server launched
/// in `LUMEN_SERVE=image` mode (the diffusion pipeline cannot co-reside with an
/// LLM on a 36 GB Mac). The desktop app surfaces these in their own card and
/// launches the server in image mode when one is selected.
#[derive(Debug, Clone, Serialize)]
pub struct RecommendedImageModel {
    pub id: &'static str,
    pub label: &'static str,
    pub approx_size_gb: u32,
    pub min_ram_gb: u32,
    pub notes: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct Catalog {
    pub families: Vec<FamilyInfo>,
    pub recommended: Vec<RecommendedModel>,
    pub embeddings: Vec<RecommendedEmbedding>,
    pub image_models: Vec<RecommendedImageModel>,
}

pub const FAMILIES: &[FamilyInfo] = &[
    // Qwen 2.5 omitted: mlx-native runner doesn't parse Qwen 2.5's flat
    // config.json shape (expects `text_config` nesting). Re-add when the
    // native loader gains a Qwen 2.5 path.
    FamilyInfo {
        family: ModelFamily::Qwen35Dense,
        label: "Qwen 3.5/3.6 Dense",
        backend: "mlx-native",
        notes: "Dense variant of the Qwen 3 family (27B). Higher quality, more RAM.",
    },
    FamilyInfo {
        family: ModelFamily::Qwen35Moe,
        label: "Qwen 3.5/3.6 MoE",
        backend: "mlx-native",
        notes: "Mixture-of-Experts with ~A3B activation. Best quality-per-token on M-series.",
    },
    FamilyInfo {
        family: ModelFamily::Qwen4Exp,
        label: "Qwen 3.8 Flash-Next",
        backend: "mlx-native",
        notes: "125B-A6B hybrid MoE streamed from the SSD (experts and a 32 GB n-gram table stay on disk): runs on 16-36 GB Macs at SSD-bound speed.",
    },
    FamilyInfo {
        family: ModelFamily::Qwen4Moe,
        label: "Qwen4 35B-A3B",
        backend: "mlx-native",
        notes: "Mixture-of-experts, 35B parameters with about 3B active. Holds all 18 GB of its experts in memory when they fit, else reads a part from the SSD. Chat with reasoning and tool calls, and image input.",
    },
    FamilyInfo {
        family: ModelFamily::Inkling2,
        label: "Inkling 2",
        backend: "mlx-native",
        notes: "Thinking Machines' looped mixture-of-experts (Mini: 26.4B total, 3.4B active; the middle 12 layers run three times per token). Chat with reasoning and tool calls, and image input (any size up to about 2,560 x 2,560 pixels; one token per 40-pixel block); no response_format yet. Requests decode with the bundled draft head: greedy ones 1.1 to 2.1 times faster, sampled ones from the plain speed up to about 1.9 times (the more predictable the text, the more it gains).",
    },
    FamilyInfo {
        family: ModelFamily::Gemma4,
        label: "Gemma 4",
        backend: "mlx-native",
        notes: "Google Gemma 4 MoE family (26B-A4B / E4B).",
    },
];

pub const RECOMMENDED: &[RecommendedModel] = &[
    // Qwen 2.5 entries are intentionally excluded from the recommended catalog:
    // the mlx-native runner (now the default backend) expects a nested
    // `text_config` object in `config.json` which only Gemma 4 and other
    // multimodal models ship.  Qwen 2.5's flat config fails parsing at load
    // time, so surfacing them as "recommended" misleads users into a broken
    // download.  Re-add once the native runner gains a Qwen 2.5 config path.
    RecommendedModel {
        // 125B total / 6B active, the mixed 4/8-bit build: routed experts at 4 bits, the other
        // 498 matrices at 8 bits (+1.3% wikitext perplexity over bf16 on its card, against +20.6%
        // for the uniform 4-bit build below; natural-text perplexity 3.469 vs 3.921 measured).
        // ~5.1 GB stays in memory (the server sizes it from the headers); the routed experts
        // (69 GB) are read from the SSD through the slot pool, the n-gram table (32 GB) row by
        // row. The app builds the 3-bit copy of the experts on request (54 GB, `lumen-server
        // --build-expert-copy <dir> 3,64,top`) and serves it: ppl 3.570, 96% of tokens the build's
        // own, and on an M3 Max 36 GB at the uniform build's memory 9.46 / 13.01 tok/s against its
        // 8.97 / 11.78 (6.7 / 15 GB of pool for the uniform build; docs/flash-next.md).
        id: "pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit",
        revision: Some("b2c422f3c643e36f04227a64d61796b44a4b1029"),
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Qwen4Exp,
        label: "Qwen 3.8 — Flash-Next 125B-A6B mixed 4/8-bit (SSD-streamed)",
        approx_size_gb: 106,
        min_ram_gb: 16,
        notes: "**Newest Qwen MoE, run from the SSD; the more accurate Flash-Next build.** 125B parameters, ~6B active: routed experts at 4 bits, everything else at 8 bits (perplexity 11.5% below the 4-bit build's). Needs ~106 GB of free disk and 16 GB of RAM: the experts and the n-gram table are read from the SSD on demand. Once it is downloaded, build its 3-bit expert copy in Tuning → Flash-Next (54 GB more disk): each expert gets 22% smaller, so the cache holds more of them and decode runs faster than the 4-bit build at the same memory, with replies that differ slightly from this build's own (96% of tokens the same). Reuses a conversation's state across turns and restarts (the disk KV cache, on by default). Reads images too with LUMEN_VISION=1.",
    },
    RecommendedModel {
        // The same model, uniform 4-bit: the smaller download (104 GB), kept for disks that cannot
        // hold the mixed build and its copy. Only ~3.0 GB of the 104 GB has to be in memory; the
        // routed experts (68 GB) are read from the SSD through a slot pool sized to the
        // GPU's memory (`LUMEN_MOE_EXPERT_CACHE_GB` overrides it) and the n-gram table
        // (32 GB) row by row. Output is identical to holding everything in memory.
        // Measured on an M3 Max 36 GB with a 6.7 / 10 / 15 GB pool: 4.8 / 6.3 / 8.3 tok/s
        // (Slotstream, a Swift engine for the same model, measures 6.4 / 7.2 at the first
        // two); the SSD is the limit, so a 16 GB Mac with a base-model SSD will see ~1.5.
        // The gs64 build is used because its experts are 10% smaller to read than the
        // mlx-community group-32 build (104 GB vs 112 GB on disk), which also loads.
        id: "pipenetwork/Qwen3.8-Flash-Next-MLX-4bit",
        revision: Some("aa7c790e804bbf9d491ddb109c3d61bc4a555f7c"),
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Qwen4Exp,
        label: "Qwen 3.8 — Flash-Next 125B-A6B 4-bit (SSD-streamed, smaller download)",
        approx_size_gb: 104,
        min_ram_gb: 16,
        notes: "**The smaller Flash-Next download.** The same model as the mixed 4/8-bit build above, every matrix at 4 bits (group-64): 2 GB less disk, a less accurate model. 125B parameters, ~6B active. Needs ~104 GB of free disk but only 16 GB of RAM: the experts and the n-gram table are read from the SSD on demand, bit-identical to a run with everything in memory. Speed is set by the SSD and by how much RAM the expert cache can use: about 8 tok/s with 15 GB of cache on a 36 GB Mac, ~5-6 tok/s on 24 GB, 1.5-3 on a 16 GB Mac. Reuses a conversation's state across turns and restarts (the disk KV cache, on by default). Reads images too with LUMEN_VISION=1 (its 0.9 GB image tower comes out of the expert cache); no thinking-budget or MTP support yet.",
    },
    RecommendedModel {
        // Bibek's merge of the Baguvics and LPFchan adapters, converted by scripts/convert_qwen4.py.
        // The tower lies outside the weight index, so the download takes it as a companion file.
        id: "hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit",
        revision: Some("7ca3dbd8fce0baff0e1fedf4bc734c931ee1f1e4"),
        subfolder: None,
        companion: Some(Companion {
            repo: "hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit",
            revision: "7ca3dbd8fce0baff0e1fedf4bc734c931ee1f1e4",
            file: "vision.safetensors",
        }),
        gated: false,
        family: ModelFamily::Qwen4Moe,
        label: "Qwen4 — 35B-A3B, Korean fix (4-bit)",
        approx_size_gb: 32,
        min_ram_gb: 16,
        notes: "**The Qwen4 to pick for Korean.** Qwen4 35B-A3B with two community adapters merged in that keep Chinese characters out of Korean answers: 0 of 48 answers to general questions had them, against 30 of 48 without the fix, at the same speed and about the same KMMLU score. Terms from history or law still often get their Chinese characters in brackets. Chat, reasoning, tool calls, and images with LUMEN_VISION=1. Needs 35 GB of free disk. A Mac with 36 GB or more keeps all 18 GB of its experts in memory (about 72 tok/s on an M3 Max); with less memory it keeps a part and reads the rest from the SSD (about 42 tok/s with 12 GB of experts in memory, 34 with 8 GB, 24 with 4.6 GB, all on that M3 Max; other chips and SSDs are slower).",
    },
    RecommendedModel {
        // The official checkpoint, converted by scripts/convert_qwen4.py; the tower as above.
        id: "hsng95/Qwen4-35B-A3B-Lumen-4bit",
        revision: Some("51d31870362dc2f3dd31658925de6781320c800b"),
        subfolder: None,
        companion: Some(Companion {
            repo: "hsng95/Qwen4-35B-A3B-Lumen-4bit",
            revision: "51d31870362dc2f3dd31658925de6781320c800b",
            file: "vision.safetensors",
        }),
        gated: false,
        family: ModelFamily::Qwen4Moe,
        label: "Qwen4 — 35B-A3B (4-bit)",
        approx_size_gb: 32,
        min_ram_gb: 16,
        notes: "**The original Qwen4 35B-A3B.** Mixture of experts, 35B parameters with about 3B active, converted from Qwen's official weights. Chat, reasoning, tool calls, and images with LUMEN_VISION=1. Its Korean answers often contain Chinese characters: for Korean, take the Korean fix above. Needs 35 GB of free disk. A Mac with 36 GB or more keeps all 18 GB of its experts in memory (about 72 tok/s on an M3 Max); with less memory it keeps a part and reads the rest from the SSD (about 42 tok/s with 12 GB of experts in memory, 34 with 8 GB, 24 with 4.6 GB, all on that M3 Max; other chips and SSDs are slower).",
    },
    RecommendedModel {
        // The Korean fix plus the refusal edit of OS-Software's Heretic v3 (44 tensors, no expert).
        id: "hsng95/Qwen4-35B-A3B-Korean-Fix-Uncensored-Lumen-4bit",
        revision: Some("afa996a89c0402e055f1c72d50135cdf913b6140"),
        subfolder: None,
        companion: Some(Companion {
            repo: "hsng95/Qwen4-35B-A3B-Korean-Fix-Uncensored-Lumen-4bit",
            revision: "afa996a89c0402e055f1c72d50135cdf913b6140",
            file: "vision.safetensors",
        }),
        gated: false,
        family: ModelFamily::Qwen4Moe,
        label: "Qwen4 — 35B-A3B, Korean fix, uncensored (4-bit)",
        approx_size_gb: 32,
        min_ram_gb: 16,
        notes: "**The Korean fix with its refusals removed: its safety alignment is substantially reduced, so it answers many requests the original declines.** For research and experiments, not for a public service; what it generates, and the safeguards around it, are up to you. It refused 0 of 40 Korean requests that the original and the Korean fix all refused. On such topics it also invents facts, so check what it says. Korean answers stay as clean as the Korean fix's (Chinese characters in 2 of 108, both in brackets), at the same speed and about the same KMMLU score. Chat, reasoning, tool calls, and images with LUMEN_VISION=1. Needs 35 GB of free disk. A Mac with 36 GB or more keeps all 18 GB of its experts in memory (about 72 tok/s on an M3 Max); with less memory it keeps a part and reads the rest from the SSD (about 42 tok/s with 12 GB of experts in memory, 34 with 8 GB, 24 with 4.6 GB, all on that M3 Max; other chips and SSDs are slower).",
    },
    RecommendedModel {
        id: "mlx-community/Qwen3.6-35B-A3B-mxfp4",
        revision: None,
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Qwen35Moe,
        label: "Qwen 3.6 — 35B A3B (MXFP4)",
        approx_size_gb: 19,
        min_ram_gb: 24,
        notes: "MoE flagship. 35B params, ~3B active per token. Best speed/quality on M3 Max.",
    },
    RecommendedModel {
        // Dense 27B with a built-in MTP self-speculative head (mtp/weights.safetensors
        // sidecar in the repo). 4-bit affine (group-64), ~16 GB. The dense trunk
        // gives higher MTP draft-accept than the 35B MoE, so self-spec decode nets
        // ~17.5 tok/s on M3 Max (≈19 with 3-bit requant via LUMEN_NATIVE_REQUANT_BITS=3).
        // The plain `Qwen/Qwen3.6-27B` base has NO mtp head → no speculative speedup,
        // so prefer this MTPLX build. The head turns on by itself when the model carries one
        // (LUMEN_QWEN35_MTP=0 turns it off).
        id: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed",
        revision: None,
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Qwen35Dense,
        label: "Qwen 3.6 — 27B Dense (MTPLX)",
        approx_size_gb: 16,
        min_ram_gb: 24,
        notes: "Dense 27B, 4-bit affine, with a built-in MTP self-speculative head. Stronger English / math / code than the 35B MoE; ~17.5 tok/s decode on M3 Max with MTP (≈19 at 3-bit). ~16 GB, needs ~24 GB RAM. The head turns on by itself (`LUMEN_QWEN35_MTP=0` turns it off).",
    },
    RecommendedModel {
        // Qwen3.8's trunk is the SAME architecture as the 3.6-27B above — its
        // `text_config` is byte-identical (64 layers, hidden 5120,
        // full_attention_interval 4, same linear-attn dims, same vision tower),
        // and the MLX build carries the same tensor names. It is a newer, more
        // capable generation on that backbone, not a new model to port.
        //
        // Heavier on disk than the 3.6 row despite the same shape: this build is
        // 4-bit group-32 with per-tensor 8-bit group-64 on lm_head, embed_tokens,
        // every linear_attn.out_proj and the last layers' MLP — so 21 GB, not 16,
        // and it wants ~32 GB of RAM rather than 24.
        //
        // MTP measured on this checkpoint (M3 Max, K=2, greedy, 320 tokens):
        // accept 0.494, output bit-exact against the non-MTP baseline (320/320),
        // roughly 2x the baseline decode rate. Needs no env vars — the head
        // auto-enables from the repo's own `mtp.safetensors`.
        id: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        revision: None,
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Qwen35Dense,
        label: "Qwen 3.8 — 27B Dense (MTPLX)",
        approx_size_gb: 21,
        min_ram_gb: 32,
        notes: "**Newest Qwen dense.** Same 27B hybrid backbone as the 3.6 entry (Gated DeltaNet linear-attn + 1-in-4 full attention, 262k context, vision tower) with a stronger 3.8-generation checkpoint — Qwen reports large agentic/coding gains over 3.6-27B. Ships a built-in MTP self-speculative head that auto-enables with **no env vars**: measured accept 0.494 at K=2 and ~2× baseline decode on M3 Max, with output bit-exact against the non-MTP path (320/320 tokens). Mixed precision (4-bit group-32 + 8-bit group-64 on lm_head / embeddings / attention out-projections / late MLP), so it is larger than the 3.6 build: ~21 GB, wants ~32 GB RAM. Prefer the 3.6-27B row on a 24 GB machine.",
    },
    // Gemma 4 lineup — the NVFP4 base + two derived hybrids that share its fast
    // NVFP4 expert core. Built + measured 2026-06-02 (see the hsng95
    // `…-nvfp4-{smin,qmax}-mlx` model cards). NVFP4's finer per-group scales
    // preserve the channel-close token (id 101) so the whole trio reliably
    // enters AND exits thinking mode — unlike uniform affine 4-bit. Korean-first
    // specialty; for English fact / math / heavy code prefer the Qwen 3.6 entry.
    RecommendedModel {
        // The shared NVFP4 base (4-bit, group-16, E4M3 per-group scales),
        // instruction-tuned. The smin / qmax variants below derive from this by
        // re-quantizing select tensors. Fastest decode + best clean/Korean
        // perplexity of the family; same weights Ollama's `gemma4:26b-mlx` serves.
        id: "mlx-community/gemma-4-26b-a4b-it-nvfp4",
        revision: None,
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Gemma4,
        label: "Gemma 4 — Basic (Community NVFP4)",
        approx_size_gb: 16,
        min_ram_gb: 22,
        notes: "**Basic tier — base of the trio.** NVFP4 (4-bit, group-16, E4M3 scales) instruction-tuned build. Finer per-group scales preserve the thinking channel-close token, so it reliably enters *and exits* thinking mode (no affine-4bit infinite-reasoning failure). Fastest decode + best clean/Korean perplexity of the Gemma 4 family. Same weights Ollama serves for `gemma4:26b-mlx`. Pick this for a balanced default; pick Quality-Max or Size-Min below to trade toward output quality or footprint. English / math / heavy code remain weak across Gemma 4 — consider Qwen 3.6.",
    },
    RecommendedModel {
        // Quality-max derivation of the NVFP4 base: tied embed_tokens + the last
        // 13 layers' attention (q/k/v/o) re-quantized to 8-bit affine. Restores
        // input+output precision on the tied embed and late-layer hidden state.
        // Measured: perplexity 53.9 (vs base 56.5 — better) and the closest token
        // agreement of any variant (KL 0.96 / top-1 72.7% vs base). Decode 59.7
        // tok/s — far faster than the retired full-affine hybrid route (52.9).
        id: "hsng95/gemma-4-26b-a4b-nvfp4-qmax-mlx",
        revision: None,
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Gemma4,
        label: "Gemma 4 — Quality-Max (NVFP4 hybrid)",
        approx_size_gb: 16,
        min_ram_gb: 22,
        notes: "**Quality tier** — NVFP4 base + 8-bit tied embed_tokens + 8-bit attention on the last 13 layers. Lower perplexity than the base (53.9 vs 56.5) and the closest token agreement of any variant — a refined NVFP4. Best for: output quality, tool-calling / agentic robustness, thinking-mode tasks. GSM8K 84% (base 88%, within noise). ~16 GB, ~60 tok/s decode. Tool calls are held to their schema by a grammar (`LUMEN_GEMMA4_GRAMMAR_LARK=0` turns it off). `LUMEN_GEMMA4_LM_HEAD_4BIT=1` reads a 4-bit copy of the output head instead: about 7% faster decode for 92.6% top-token agreement with the 8-bit head (+0.46 GB).",
    },
    RecommendedModel {
        // Size-min derivation: the MoE experts (the size bulk) re-quantized to
        // 3-bit affine + dense MLP to 4-bit. 12.5 GB (−20% vs base). Decode 77.9
        // tok/s — FASTER than the base (3-bit affine has no NVFP4 per-group
        // fp-scale matmul overhead). GSM8K 84% ≈ base 88%: the MoE top-8 routing
        // average absorbs the 3-bit expert reconstruction noise. Closer to the
        // base (KL 1.42) than stock affine it-4bit (1.95) despite being smaller.
        id: "hsng95/gemma-4-26b-a4b-nvfp4-smin-mlx",
        revision: None,
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Gemma4,
        label: "Gemma 4 — Size-Min (NVFP4 hybrid)",
        approx_size_gb: 12,
        min_ram_gb: 16,
        notes: "**Size / speed tier** — NVFP4 base with 3-bit MoE experts + 4-bit dense MLP. 12.5 GB and the fastest decode of the family (~78 tok/s, even faster than the base). GSM8K 84% (base 88%, within noise) — 3-bit expert noise absorbed by MoE top-8 routing; closer to the base than stock it-4bit despite 3 GB smaller. Best for: 16 GB Macs, max throughput, or running alongside other models. Korean + thinking-mode retained from the NVFP4 base.",
    },
    RecommendedModel {
        // Inkling-2-Mini, oMLX's oQ4e build: experts of layers 0-19 in their NVFP4 source format,
        // 20-23 affine 4-bit, attention / embeddings / head 8-bit (4.9 bits per weight). The text
        // model is ~15.5 GiB in memory; the 0.6 GiB vision tower is read the first time an image
        // arrives and stays, the 0.6 GiB draft head is read with the first greedy request and stays (`LUMEN_INKLING2_DRAFT=0` leaves it out).
        // Measured on an M3 Max: a 5,167-token prompt
        // peaks at 17.2 GiB (allocator); prefill about 600 tok/s, plain decode about 42 tok/s
        // (2026-12); only the 8 layer visits of the global layers keep every token (32 KiB a
        // token), the 40 sliding-window ones keep their window, and a 65,000-token prompt peaks
        // 5.0 GB over the weights (20.6 GB in all); the context is capped at 64K tokens.
        id: "mlx-community/Inkling-2-Mini-oQ4e-mtp",
        revision: None,
        subfolder: None,
        companion: None,
        gated: false,
        family: ModelFamily::Inkling2,
        label: "Inkling 2 Mini — 26.4B-A3.4B looped MoE (oQ4e)",
        approx_size_gb: 17,
        min_ram_gb: 24,
        notes: "**A looped reasoning MoE: 26.4B parameters, 3.4B active, its middle 12 layers run three times per token.** 4.9 bits per weight, ~16 GB of RAM for the weights plus about 32 KB per token of context (64K tokens at most; a 64K-token prompt peaks about 5 GB above the weights). Chat with reasoning (`reasoning_effort`: none, minimal, low, medium, high, xhigh, max, or a number up to 0.99), tool calls and image input (a picture costs one token per 40-pixel block, no resizing; the 0.6 GB vision tower loads with the first image); reuses the previous turn's state, so a follow-up feeds only the new tokens, pictures included. Optional: the app's CACHE card (or `LUMEN_KV_QUANT_MODE=on`) stores the global layers' keys and values in 4 bits, which takes 1.2 GB off a 64K-token prompt's peak at about 0.35% more perplexity (about 2% on mostly-Korean text); off by default. Requests decode with the bundled draft head, which measured 1.1 to 2.1 times the plain speed for greedy ones and the plain speed up to about 1.9 times for sampled ones on an M3 Max (it adds 0.7 GB; `LUMEN_INKLING2_DRAFT=0` turns it off). Not yet: `response_format` and a forced `tool_choice`. On an M3 Max it reads a prompt at about 600 tok/s and decodes about 42 tok/s without the draft head, up to about 79 with it on very predictable text.",
    },
    RecommendedModel {
        // OrcaRouter's abliterated Inkling-2-Mini, its 16 GB build (the repository also holds a
        // 12 GB one, whose experts go down to 2 bits: not served). The checkpoint is mlx-vlm's
        // layout of the same model, read through `inkling2/layout.rs`: experts of layers 0-19
        // NVFP4, 20-23 affine 4-bit with NVFP4 `down_proj`, attention / head 8-bit, embedding
        // 6-bit, a quantized vision tower (dequantized to bf16 when an image arrives, the size the
        // oQ4e build's tower has). No draft head ships with it: the row takes the oQ4e build's
        // `mtp.safetensors` (the same model's head, Apache-2.0, bf16, 0.6 GB; pinned, and the file
        // tested is the one at that commit, sha256 7c3b6513...) as a companion file. The head
        // reads the target's hidden states and shares its embedding and LM head, and it agrees on
        // about as many drafts here as on the original (greedy 41-84% against 39-76%). The repository is gated (terms
        // accepted automatically), hence the pin: the Hub's `main` moves when the publisher adds a
        // build, and an update would delete the folder with its 15.7 GB.
        // Measured on an M3 Max (2026-12): loads in 11-22 s, a 9,924-token prompt is read at
        // about 580 tok/s, plain decode 45 tok/s on a short prompt and 40 tok/s at 10K tokens of
        // context; with the draft head, three prompts three times each: greedy 1.05x (prose), 1.39x
        // (code) and 2.09x (a list of primes) the plain 44 tok/s, sampled (T 0.7) 1.01x, 1.26x and
        // 1.83x.
        id: "orcarouter/Inkling-2-Mini-abliterated-MLX",
        revision: Some("90da167bfc092104a3611b67337475e8d9accdce"),
        subfolder: Some("Inkling-2-Mini-abliterated-MLX-16GB"),
        companion: Some(Companion {
            repo: "mlx-community/Inkling-2-Mini-oQ4e-mtp",
            revision: "3eea042751cd296b7266628a8342c1749242e1fe",
            file: "mtp.safetensors",
        }),
        gated: true,
        family: ModelFamily::Inkling2,
        label: "Inkling 2 Mini — abliterated, 16 GB build (OrcaRouter)",
        approx_size_gb: 16,
        min_ram_gb: 24,
        notes: "**The abliterated Inkling 2 Mini: its safety alignment is substantially reduced, so it complies with many requests the original declines.** Its publisher (OrcaRouter) releases it for research — interpretability, refusal-mechanism study, red teaming — and leaves what it generates, and the safeguards around it, to you. The same looped MoE as the oQ4e row (26.4B parameters, 3.4B active, its middle 12 layers run three times per token), quantized with MLX's own formats: 4.77 bits per weight, 15.7 GB of weights, and the publisher measures 96.8% of the BF16's next tokens kept. **The repository is gated** (terms accepted automatically): accept them on the model page and log in with `hf auth login` (the app reads the token file it writes; `HF_TOKEN` works too) before the download. Chat with reasoning, tool calls and image input work as in the oQ4e row (a picture costs one token per 40-pixel block; the vision tower is read when the first image arrives), and so does the context: about 32 KB a token, 64K tokens at most. This build ships no draft head, so the app downloads the oQ4e build's `mtp.safetensors` (0.6 GB; the same model's head, Apache-2.0, pinned to one commit) into its folder, and requests decode with it as in the oQ4e row: on an M3 Max greedy ones measured 1.0 to 2.1 times the plain speed and sampled ones 1.0 to 1.8 times (it adds 0.7 GB; `LUMEN_INKLING2_DRAFT=0` turns it off). A copy of the folder made some other way decodes at the plain speed until that file is added next to the weights. The CACHE card's 4-bit global KV applies to it as to the other. On an M3 Max it loads in 11 to 22 s, reads a 9,900-token prompt at about 580 tok/s and, without the draft head, decodes about 45 tok/s on a short prompt and 40 tok/s at 10K tokens of context. The publisher scored it on MLX's CUDA backend and had not run it on a Mac; this app's Mac runs are the first. Not served: the repository's 12 GB build (its experts go down to 2 bits).",
    },
];

/// Recommended embedding models. Curated list of Qwen3-Embedding family —
/// shown in the API card of the desktop app; user downloads explicitly,
/// then selects from the downloaded set. Selection writes `EMBEDDING_MODEL_ID`
/// into the spawned server's env; when unset the `/v1/embeddings` endpoint
/// returns 503.
pub const EMBEDDINGS: &[RecommendedEmbedding] = &[
    RecommendedEmbedding {
        id: "mlx-community/Qwen3-Embedding-0.6B-8bit",
        label: "Qwen 3 Embedding — 0.6B (8-bit)",
        approx_size_gb: 1,
        min_ram_gb: 4,
        notes: "Small, fast embedding model. Good default for retrieval / semantic search. Runs on the fused 8-bit Metal kernel — packed weights stay GPU-resident (~600 MB).",
    },
    RecommendedEmbedding {
        id: "mlx-community/Qwen3-Embedding-4B-4bit-DWQ",
        label: "Qwen 3 Embedding — 4B (4-bit DWQ)",
        approx_size_gb: 3,
        min_ram_gb: 6,
        notes: "Mid-size, distilled-weight quant (DWQ). Noticeably better recall on long passages and multilingual queries vs 0.6B. Runs on the fused 4-bit Metal kernel (`affine4_qmv_fast_bf16in_bf16out`) — packed weights stay GPU-resident (~2.3 GB), no eager dequant.",
    },
    RecommendedEmbedding {
        id: "mlx-community/Qwen3-Embedding-8B-4bit-DWQ",
        label: "Qwen 3 Embedding — 8B (4-bit DWQ)",
        approx_size_gb: 5,
        min_ram_gb: 10,
        notes: "Top-of-family accuracy. Use when retrieval quality matters more than per-request latency. Fused 4-bit Metal kernel — packed weights stay GPU-resident (~4.3 GB), no eager dequant.",
    },
];

/// Recommended text-to-image models. Served via `POST /v1/images/generations`
/// (OpenAI-compatible) with the server launched in `LUMEN_SERVE=image` mode.
/// FLUX.2-dev is assembled from three 4-bit MLX repos (DiT+VAE, text encoder);
/// the desktop app downloads them and launches the diffusion backend.
pub const IMAGE_MODELS: &[RecommendedImageModel] = &[
    RecommendedImageModel {
        id: "flux2-dev",
        label: "FLUX.2 dev — text-to-image (4-bit)",
        approx_size_gb: 31,
        min_ram_gb: 36,
        notes: "**Black Forest Labs FLUX.2 [dev]** — 32B rectified-flow image model, native MLX 4-bit. Generates images from text via `POST /v1/images/generations` (OpenAI-compatible). Components: DiT+VAE (`AITRADER/FLUX2-dev-mlx-4bit`, ~18 GB) + Mistral-Small-3.2 text encoder (`mlx-community/Mistral-Small-3.2-24B-Instruct-2506-4bit`, ~13 GB). Served in dedicated image mode (cannot co-reside with an LLM on 36 GB). ~140 s / 256² image on M3 Max; 512²/28-step for full quality. Knobs: size, steps, seed, guidance.",
    },
    RecommendedImageModel {
        // Full-precision (bf16) sibling of `flux2-dev`. The DiT auto-detects
        // dense vs quantized per linear; the text encoder does the same via the
        // `Linear` enum (`.scales`-presence). When this id is the active image
        // model the diffusion engine auto-resolves the downloaded repo's
        // `transformer/` `text_encoder/` `vae/` subdirs (or set the 3
        // `LUMEN_FLUX2_*` env vars explicitly).
        id: "black-forest-labs/FLUX.2-dev",
        label: "FLUX.2 dev — full precision (bf16)",
        approx_size_gb: 113,
        min_ram_gb: 128,
        notes: "**Black Forest Labs FLUX.2 [dev] — full precision (bf16).** The official non-quantized repo (`black-forest-labs/FLUX.2-dev`, gated — auto-accept on download). Identical 32B rectified-flow architecture as the 4-bit `flux2-dev` entry but every weight is dense BF16: maximum image quality, no quantization loss. ~113 GB on disk, needs ≥128 GB RAM (≈64 GB peak just for the encoder is not enough — the full pipeline is large). Components are the repo's own `transformer/` (bf16 DiT), `text_encoder/` (bf16 Mistral-Small-3.2) and `vae/` subdirs — the engine resolves them automatically once downloaded, or point at them with `LUMEN_FLUX2_DIT_DIR` / `LUMEN_FLUX2_ENCODER_DIR` / `LUMEN_FLUX2_VAE_PATH`. Served in dedicated image mode. Use the 4-bit entry on 36–64 GB machines.",
    },
];

/// Detect which family a repo id / local dir name belongs to. Mirrors the
/// detection logic in `engine::detect_architecture` but maps to the catalog
/// enum (one variant per loader path) — the engine's `"qwen2"` fallback is
/// excluded because we don't want arbitrary repo ids slipping through as
/// "supported".
pub fn family_of(model_id: &str) -> Option<ModelFamily> {
    let lower = model_id.to_lowercase();

    // Flash-Next is its own architecture (`qwen4_exp`) that happens to carry a 3.8
    // version marker; it must be told apart before the Qwen 3.5 family test claims it.
    if lower.contains("flash-next") || lower.contains("qwen4_exp") || lower.contains("qwen4-exp") {
        return Some(ModelFamily::Qwen4Exp);
    }
    if lower.contains("qwen4-35b") || lower.contains("qwen4_moe") {
        return Some(ModelFamily::Qwen4Moe);
    }

    if is_qwen3_5_dense(&lower) {
        return Some(ModelFamily::Qwen35Dense);
    }
    if is_qwen35_family(&lower) || lower.contains("qwen3-next") || lower.contains("a3b-mxfp4") {
        return Some(ModelFamily::Qwen35Moe);
    }
    if is_gemma4(&lower) {
        return Some(ModelFamily::Gemma4);
    }
    if is_inkling2(&lower) {
        return Some(ModelFamily::Inkling2);
    }
    // Strict match — don't accept arbitrary IDs as "Qwen 2.5". Must contain
    // the explicit version marker.
    if lower.contains("qwen2.5") || lower.contains("qwen2_5") {
        return Some(ModelFamily::Qwen25);
    }
    None
}

fn is_inkling2(lower_id: &str) -> bool {
    lower_id.contains("inkling-2")
        || lower_id.contains("inkling2")
        || lower_id.contains("inkling_2")
}

fn is_gemma4(lower_id: &str) -> bool {
    lower_id.contains("gemma-4")
        || lower_id.contains("gemma4-")
        || lower_id.contains("gemma_4")
        || lower_id.contains("gemma4_")
}

/// Repo-id spellings that mean "this is the `qwen3_5` architecture family".
///
/// One list, because it has already been copied enough times to go wrong: the
/// MTP loader used to select its head shape from this same set of substrings and
/// silently mis-shaped any release outside it. Version markers accumulate here
/// (3.5, 3.6, 3.8 …) since Qwen keeps the `model_type: "qwen3_5"` backbone
/// across generations.
///
/// This is a *display* heuristic — it decides what the app's MODELS card offers.
/// Load-time behaviour reads the checkpoint's own config.json, never this.
/// NOTE the absent spelling: `"qwen3.5"` with a dot is deliberately NOT here.
/// The dot-spelled 3.5 repos in the wild are dense 9B builds whose ids carry no
/// size marker, so `is_qwen3_5_dense` would reject them and `family_of` would
/// label them MoE — a wrong answer where the current one is `None` ("not a
/// catalog model"). Add it only together with a size rule that gets 9B right.
fn is_qwen35_family(lower_id: &str) -> bool {
    lower_id.contains("qwen3_5") || lower_id.contains("qwen3.6") || lower_id.contains("qwen3.8")
}

fn is_qwen3_5_dense(lower_id: &str) -> bool {
    if !is_qwen35_family(lower_id) {
        return false;
    }
    if lower_id.contains("-dense") || lower_id.contains("_dense") {
        return true;
    }
    if lower_id.contains("a3b") || lower_id.contains("moe") {
        return false;
    }
    lower_id.contains("27b") || lower_id.contains("-27-")
}

pub fn catalog() -> Catalog {
    Catalog {
        families: FAMILIES.to_vec(),
        recommended: RECOMMENDED.to_vec(),
        embeddings: EMBEDDINGS.to_vec(),
        image_models: IMAGE_MODELS.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::{Catalog, Companion, ModelFamily, RecommendedModel, catalog, family_of};

    #[test]
    fn the_qwen38_row_is_serveable_and_downloadable() {
        let Catalog { recommended, .. } = catalog();
        let row = recommended
            .iter()
            .find(|r| r.id == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed")
            .expect(
                "Qwen3.8-27B must be in the recommended list — the app's MODELS card and its \
                     hf-cache scan are both filtered by these ids, so an absent row means the \
                     model cannot be downloaded or selected",
            );
        assert!(matches!(row.family, ModelFamily::Qwen35Dense));
        // Sized from the shipped repo (19.5 GB trunk + 0.92 GB vision + the
        // head), not copied from the 3.6 row — this build is mixed 4/8-bit and
        // genuinely larger.
        assert_eq!(row.approx_size_gb, 21);
        assert_eq!(row.min_ram_gb, 32);
    }

    #[test]
    fn the_36_row_survives_the_38_row() {
        // The 3.8 entry was added ALONGSIDE 3.6, not in place of it: the hf-cache
        // scan only surfaces ids present in this list, so dropping 3.6 would make
        // an already-downloaded 3.6 vanish from the app.
        let ids: Vec<&str> = catalog().recommended.iter().map(|r| r.id).collect();
        assert!(ids.contains(&"Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed"));
        assert!(ids.contains(&"Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"));
    }

    #[test]
    fn a_38_id_resolves_to_the_dense_family() {
        // RED before the `is_qwen35_family` hoist: `family_of` tested only for
        // "qwen3.6" / "qwen3_5", so every 3.8 id returned None.
        assert_eq!(
            family_of("Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"),
            Some(ModelFamily::Qwen35Dense)
        );
        assert_eq!(
            family_of("mlx-community/Qwen3.8-27B-4bit"),
            Some(ModelFamily::Qwen35Dense)
        );
    }

    #[test]
    fn flash_next_is_its_own_family_and_the_neighbours_keep_theirs() {
        for id in [
            "pipenetwork/Qwen3.8-Flash-Next-MLX-4bit",
            "mlx-community/Qwen3.8-Flash-Next-4bit",
            "qwen38-flash-next-gs64",
        ] {
            assert_eq!(family_of(id), Some(ModelFamily::Qwen4Exp), "{id}");
        }
        assert_eq!(
            family_of("Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"),
            Some(ModelFamily::Qwen35Dense)
        );
        assert_eq!(
            family_of("mlx-community/Qwen3.6-35B-A3B-mxfp4"),
            Some(ModelFamily::Qwen35Moe)
        );
        let Catalog {
            recommended,
            families,
            ..
        } = catalog();
        let flash: Vec<&str> = recommended
            .iter()
            .filter(|r| matches!(r.family, ModelFamily::Qwen4Exp))
            .map(|r| r.id)
            .collect();
        // The mixed build is the recommendation; the uniform one stays as the smaller download.
        assert_eq!(
            flash,
            [
                "pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit",
                "pipenetwork/Qwen3.8-Flash-Next-MLX-4bit"
            ]
        );
        for id in &flash {
            assert_eq!(family_of(id), Some(ModelFamily::Qwen4Exp), "{id}");
        }
        let row = recommended
            .iter()
            .find(|r| r.id == "pipenetwork/Qwen3.8-Flash-Next-MLX-4bit")
            .expect("the Flash-Next row is recommended");
        assert!(matches!(row.family, ModelFamily::Qwen4Exp));
        assert!(
            families
                .iter()
                .any(|f| matches!(f.family, ModelFamily::Qwen4Exp))
        );
        assert_eq!(family_of(row.id), Some(row.family));
    }

    /// A companion file is fetched into the model's folder beside the weights, so it must name one
    /// commit (a moved `main` would swap the file under a tested pairing) and a plain file name
    /// (it lands at the top of the folder). One of the model's own repository is of the commit the
    /// weights are.
    #[test]
    fn a_companion_file_is_pinned_to_a_commit_and_named_plainly() {
        let Catalog { recommended, .. } = catalog();
        let with: Vec<(&str, Companion)> = recommended
            .iter()
            .filter_map(|r| Some((r.id, r.companion?)))
            .collect();
        let orca = with
            .iter()
            .find(|(id, _)| *id == "orcarouter/Inkling-2-Mini-abliterated-MLX")
            .expect("the abliterated build takes the draft head of the oQ4e build");
        assert_eq!(orca.1.file, "mtp.safetensors");
        assert_eq!(orca.1.repo, "mlx-community/Inkling-2-Mini-oQ4e-mtp");
        for (id, c) in with {
            if c.repo == id {
                let row = recommended.iter().find(|r| r.id == id).unwrap();
                assert_eq!(
                    row.revision,
                    Some(c.revision),
                    "{id}: two commits of one repository"
                );
            }
            assert!(
                c.revision.len() == 40 && c.revision.bytes().all(|b| b.is_ascii_hexdigit()),
                "{id}: `{}` is not a commit",
                c.revision
            );
            assert!(
                !c.file.is_empty() && !c.file.contains('/'),
                "{id}: `{}` is not a file at the top of a folder",
                c.file
            );
        }
    }

    /// The converted Qwen4 builds: each its own family's row, pinned, and downloaded with the image
    /// tower, which lies outside the weight index and so would be left behind without a word.
    #[test]
    fn the_qwen4_builds_download_a_pinned_commit_with_their_image_tower() {
        let Catalog {
            recommended,
            families,
            ..
        } = catalog();
        let rows: Vec<&RecommendedModel> = recommended
            .iter()
            .filter(|r| matches!(r.family, ModelFamily::Qwen4Moe))
            .collect();
        assert_eq!(
            rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            [
                "hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit",
                "hsng95/Qwen4-35B-A3B-Lumen-4bit",
                "hsng95/Qwen4-35B-A3B-Korean-Fix-Uncensored-Lumen-4bit"
            ]
        );
        for row in rows {
            assert_eq!(family_of(row.id), Some(ModelFamily::Qwen4Moe), "{}", row.id);
            let tower = row.companion.expect("the image tower comes along");
            assert_eq!((tower.repo, tower.file), (row.id, "vision.safetensors"));
            assert_eq!(row.revision, Some(tower.revision), "{}", row.id);
        }
        assert!(
            families
                .iter()
                .any(|f| matches!(f.family, ModelFamily::Qwen4Moe))
        );
        // Not Flash-Next, though the same runner serves both.
        assert_eq!(family_of("qwen4_exp-local"), Some(ModelFamily::Qwen4Exp));
    }

    /// A repository that asks for terms is marked, so the app can say so and check the login
    /// before the download; and it is pinned, because terms and weights move under a gate too.
    #[test]
    fn a_row_whose_repository_asks_for_terms_is_marked_and_pinned() {
        let Catalog { recommended, .. } = catalog();
        let gated: Vec<_> = recommended.iter().filter(|r| r.gated).collect();
        assert!(
            gated
                .iter()
                .any(|r| r.id == "orcarouter/Inkling-2-Mini-abliterated-MLX"),
            "the abliterated build's repository is gated (terms accepted on its model page)"
        );
        for r in gated {
            assert!(
                r.revision.is_some(),
                "{}: a gated repository is pinned to a commit",
                r.id
            );
        }
    }

    #[test]
    fn inkling2_is_its_own_family_with_a_recommended_row() {
        for id in [
            "mlx-community/Inkling-2-Mini-oQ4e-mtp",
            "thinkingmachines/Inkling-2-Mini",
            "my-inkling2-copy",
        ] {
            assert_eq!(family_of(id), Some(ModelFamily::Inkling2), "{id}");
        }
        let Catalog {
            recommended,
            families,
            ..
        } = catalog();
        let row = recommended
            .iter()
            .find(|r| r.id == "mlx-community/Inkling-2-Mini-oQ4e-mtp")
            .expect("the Inkling 2 row is recommended");
        assert!(matches!(row.family, ModelFamily::Inkling2));
        assert_eq!(family_of(row.id), Some(row.family));
        assert!(
            families
                .iter()
                .any(|f| matches!(f.family, ModelFamily::Inkling2))
        );
    }

    /// A row that is one folder of a repository holding several builds is pinned to a commit: the
    /// Hub's `main` moves whenever the publisher adds a build, and the app reads a moved `main` as
    /// "this install is out of date" and an update deletes the folder.
    #[test]
    fn a_row_that_is_a_folder_of_a_repository_is_pinned_and_names_a_plain_folder() {
        let Catalog { recommended, .. } = catalog();
        let folders: Vec<&RecommendedModel> = recommended
            .iter()
            .filter(|r| r.subfolder.is_some())
            .collect();
        let abliterated = folders
            .iter()
            .find(|r| r.id == "orcarouter/Inkling-2-Mini-abliterated-MLX")
            .expect("the abliterated Inkling 2 build is a folder row");
        assert_eq!(
            abliterated.subfolder,
            Some("Inkling-2-Mini-abliterated-MLX-16GB")
        );
        assert_eq!(family_of(abliterated.id), Some(ModelFamily::Inkling2));
        for row in folders {
            let folder = row.subfolder.unwrap();
            assert!(row.revision.is_some(), "{}: a folder row is pinned", row.id);
            assert!(
                !folder.is_empty() && !folder.starts_with('/') && !folder.ends_with('/'),
                "{}: `{folder}` is not a folder name",
                row.id
            );
        }
    }

    #[test]
    fn flash_next_downloads_a_pinned_commit() {
        let cat = catalog();
        for r in cat
            .recommended
            .iter()
            .filter(|r| matches!(r.family, ModelFamily::Qwen4Exp))
        {
            let rev = r
                .revision
                .unwrap_or_else(|| panic!("{} has no revision", r.id));
            assert!(
                rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()),
                "{}: {rev} is not a full commit id",
                r.id
            );
        }
        let json = serde_json::to_value(&cat).unwrap();
        let rows = json["recommended"].as_array().unwrap();
        let mixed = rows
            .iter()
            .find(|r| r["id"] == "pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit")
            .unwrap();
        assert_eq!(
            mixed["revision"],
            "b2c422f3c643e36f04227a64d61796b44a4b1029"
        );
        let unpinned = rows
            .iter()
            .find(|r| r["id"] == "mlx-community/Qwen3.6-35B-A3B-mxfp4")
            .unwrap();
        assert!(unpinned.get("revision").is_none());
    }

    #[test]
    fn the_previously_known_families_are_unchanged() {
        assert_eq!(
            family_of("Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed"),
            Some(ModelFamily::Qwen35Dense)
        );
        assert_eq!(
            family_of("mlx-community/Qwen3.6-35B-A3B-mxfp4"),
            Some(ModelFamily::Qwen35Moe)
        );
        assert_eq!(
            family_of("mlx-community/gemma-4-26b-a4b-it-nvfp4"),
            Some(ModelFamily::Gemma4)
        );
        assert_eq!(
            family_of("Qwen/Qwen2.5-7B-Instruct"),
            Some(ModelFamily::Qwen25)
        );
        assert_eq!(family_of("meta-llama/Llama-3-8B"), None);
    }

    #[test]
    fn a_dot_spelled_35_id_stays_unknown_rather_than_being_called_moe() {
        // The dot-spelled 3.5 repos are dense 9B builds carrying no size marker,
        // so admitting them to `is_qwen35_family` without a size rule would label
        // them MoE. `None` ("not a catalog model") is the honest answer until the
        // dense heuristic can tell 9B apart.
        assert_eq!(
            family_of("Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed"),
            None
        );
    }
}

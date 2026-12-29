<p align="center">
  <img src="crates/lumen-app/icons/icon.png" alt="Lumen app icon" width="96" height="96">
</p>

<h1 align="center">lumen-rs</h1>

<p align="center">
  <a href="#quick-walkthrough">Watch the 19-second desktop walkthrough</a>
</p>

> Experimental in-process LLM inference server in Rust for Apple Silicon.
> OpenAI-compatible HTTP endpoints, custom Metal kernels, MLX-quantized
> weights, single binary. No Python subprocess, no PyO3 hops.

**Status: alpha / experimental.** This is a working-in-progress snapshot of
a personal research project. Apple Silicon only. What it serves:

- **Chat** (`/v1/chat/completions`, `/v1/completions`, Anthropic-style
  `/v1/messages`): Qwen 3.5 / 3.6 / 3.8 (dense and MoE), Qwen 3.8 Flash-Next
  (125B, run from the SSD), Qwen4 35B-A3B, Gemma 4 26B-A4B and Inkling 2
  Mini.
- **Image input**: all of those families, on checkpoints that carry vision
  weights (see [Image input](#image-input)).
- **Embeddings** (`/v1/embeddings`): Qwen3-Embedding.
- **Text to image** (`/v1/images/generations`): FLUX.2 [dev].

Ships in two forms:

1. **Desktop app (`lumen-app`)** — a Tauri 2.x app that wraps the server as
   a sidecar process, exposes its settings as typed UI fields, and
   self-updates via GitHub Releases. Recommended for end users who just
   want to run a local LLM.
2. **CLI server (`lumen-server`)** — the same engine as a plain HTTP
   binary you launch with env vars. Recommended for headless deployments
   and library/research use.

MLX is the only inference path (the earlier Candle backend and its GGUF loader
were removed).

---

## Table of contents

- [Requirements](#requirements)
- [Desktop app](#desktop-app) — install + run the GUI
- [Install](#install) — CLI / library / source build
- [Models](#models)
- [Run the server](#run-the-server)
- [API reference](#api-reference)
- [Run the bundled examples](#run-the-bundled-examples)
- [Environment variables](#environment-variables)
- [Architecture](#architecture)
- [Build flags / Cargo features](#build-flags--cargo-features)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [Repo layout](#repo-layout)
- [License](#license)

For a step-by-step walkthrough from a clean clone, see
[**docs/getting-started.md**](docs/getting-started.md). The rest of
this README is reference material.

For maintainers (and AI agents operating on this repo): see
[**docs/maintainer-workflow.md**](docs/maintainer-workflow.md) for the
commit-message conventions, fork-SHA bump procedure, validated-path
table, perf-regression gates, feature-flag policy, and the rule that model
changes update the docs. Read it before authoring a commit on this repo.

---

## Requirements

| | |
|---|---|
| Hardware | Apple Silicon (M1 or later) |
| OS | macOS 14+ |
| Toolchain | Rust 1.87+ (edition 2024), via `rustup` (source builds only) |
| Disk | The model download (see [Models](#models)), plus several GB for a source build |
| Memory | See **Min RAM** in the model tables |

Optional (only if running mlx-lm parity benches or regenerating fixtures):

- Python 3.10+ with `mlx-lm`
- A separate clone of the [mlx](https://github.com/ml-explore/mlx) source
  pointed to by `MLX_LOCAL_SOURCE_DIR` (used by some benchmark scripts)

---

## Desktop app

The Tauri-based GUI (`crates/lumen-app`) is the recommended onboarding
path. It wraps `lumen-server` as a sidecar, manages model downloads from
HuggingFace Hub, exposes the memory/context/generation settings the engine
reads, and self-updates from GitHub Releases.

### Quick walkthrough

Choose an installed model in **Simple** mode and adjust **Memory allowance**
to see the estimated context per chat. Click **Start server**. Once the server
is running, click **Connect an app** and copy the base URL into your
OpenAI-compatible client.

[![Lumen desktop walkthrough showing model selection, memory sizing, server startup and the local API URL](docs/assets/lumen-quickstart.gif)](docs/assets/lumen-quickstart.mp4?raw=true)

[Download the silent MP4](docs/assets/lumen-quickstart.mp4?raw=true) ·
The demo uses sample data and shows an accelerated startup.

### Install from a release

1. Open the [latest GitHub Release](https://github.com/rabbitson87/lumen-rs/releases/latest).
2. Download the `aarch64` `.dmg`. **Apple Silicon only, macOS 14 or
   later** — MLX is ARM64-native and refuses to build on x86_64, so there
   is no Intel Mac bundle. The release's Metal kernels are compiled for
   macOS 14, which leaves out the M5 Neural Accelerator prefill kernels.
   Source builds use the same macOS 14 target by default
   (`.cargo/config.toml`); setting `MACOSX_DEPLOYMENT_TARGET` to 26.2 or later
   turns those kernels on, but the pinned MLX does not yet compile them
   against the Xcode 27.2 SDK.
3. Drag `Lumen.app` to `/Applications`. Releases are built without an
   Apple Developer ID certificate and are not notarized, so macOS blocks
   the first launch of the download ("Apple could not verify “Lumen” is
   free of malware…"). Clear the download's quarantine once, in Terminal:

   ```sh
   xattr -dr com.apple.quarantine /Applications/Lumen.app
   ```

   Then launch it. From then on it opens normally, and in-app updates
   install without this step: the app's own downloads are not quarantined.
   Without Terminal, allow it once instead:
   - **macOS 15 and later:** launch it, click **Done**, open **System
     Settings → Privacy & Security**, scroll to *“Lumen” was blocked*, click
     **Open Anyway** and confirm with your password.
   - **macOS 14:** Control-click `Lumen.app` → **Open** → **Open**.
4. On the **Models & Server** tab, pick a recommended model from the
   dropdown and hit **Download**. Wait for completion, then **Use** →
   **Start**.

The app handles the rest:

- Metal memory caps are auto-tuned to the active model + context size
  (wired = byte-precise model size via `LUMEN_WIRED_LIMIT_BYTES`, cache
  = flat 2 GB, memory = ceil(model + 2 + ctx/8K)).
- The **API** tab generates copy-pasteable `curl` examples in
  OpenAI-style or Claude-style with your configured API key already
  interpolated.
- **Doctor** runs preflight diagnostics (RAM / disk / port / HF
  reachability) and auto-opens when anything is `blocked` or
  `degraded`.
- **Update** checks GitHub Releases on demand; signed installs
  atomically swap both the `.app` bundle and the sidecar
  `lumen-server` binary.

### Build the desktop app from source

```bash
cargo build --release -p lumen-server    # the app runs this binary
cd crates/lumen-app/frontend
npm install
cd ..
cargo install tauri-cli --version "^2"   # if not already installed
cargo tauri dev                          # hot-reloading dev mode
# or
cargo tauri build                        # release .app + .dmg bundle
```

The desktop app is excluded from `default-members` in the workspace
`Cargo.toml`, so `cargo build` at the repo root still builds only the
core crates (no Tauri / webview dependencies). Build it explicitly with
`cargo build -p lumen-app` when you do need the Rust side without the
frontend.

For release maintainers (signing keys, GitHub Actions workflow,
schema-migration policy), see
[crates/lumen-app/docs/release.md](crates/lumen-app/docs/release.md).

---

## Install

### 1. Clone

```bash
git clone https://github.com/rabbitson87/lumen-rs
cd lumen-rs
```

No sibling checkouts are needed. The MLX forks are pinned by git URL + SHA in
`Cargo.toml`; see [DEPENDENCIES.md](DEPENDENCIES.md).

### 2. Build

```bash
cargo build --release      # mlx-native is on by default
```

The first build compiles MLX from source (CMake + the Metal shader compiler).
Allow ~10 minutes on a clean M-series machine.

### 3. Smoke test (no checkpoint setup required)

```bash
cargo test -p lumen-mlx
# the tests that need neither a GPU nor model weights
```

---

## Models

`lumen-rs` does not bundle any model weights. These are the models it
recommends (the desktop app offers the same list); each table row links to its
Hugging Face repository. The tables are generated from
[the server's model catalog](crates/lumen-server/src/catalog.rs) and a test
keeps them in step.

<!-- catalog:begin -->
### Chat models

| Model | Repository | Family | Download | Min RAM |
|---|---|---|---|---|
| Qwen 3.8 — Flash-Next 125B-A6B mixed 4/8-bit (SSD-streamed) | [`pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit`](https://huggingface.co/pipenetwork/Qwen3.8-Flash-Next-MLX-mixed-4_8bit) | Qwen 3.8 Flash-Next | 106 GB | 16 GB |
| Qwen 3.8 — Flash-Next 125B-A6B 4-bit (SSD-streamed, smaller download) | [`pipenetwork/Qwen3.8-Flash-Next-MLX-4bit`](https://huggingface.co/pipenetwork/Qwen3.8-Flash-Next-MLX-4bit) | Qwen 3.8 Flash-Next | 104 GB | 16 GB |
| Qwen4 — 35B-A3B, Korean fix (4-bit) | [`hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit`](https://huggingface.co/hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit) | Qwen4 35B-A3B | 32 GB | 16 GB |
| Qwen4 — 35B-A3B (4-bit) | [`hsng95/Qwen4-35B-A3B-Lumen-4bit`](https://huggingface.co/hsng95/Qwen4-35B-A3B-Lumen-4bit) | Qwen4 35B-A3B | 32 GB | 16 GB |
| Qwen4 — 35B-A3B, Korean fix, uncensored (4-bit) | [`hsng95/Qwen4-35B-A3B-Korean-Fix-Uncensored-Lumen-4bit`](https://huggingface.co/hsng95/Qwen4-35B-A3B-Korean-Fix-Uncensored-Lumen-4bit) | Qwen4 35B-A3B | 32 GB | 16 GB |
| Qwen 3.6 — 35B A3B (MXFP4) | [`mlx-community/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-mxfp4) | Qwen 3.5/3.6 MoE | 19 GB | 24 GB |
| Qwen 3.6 — 27B Dense (MTPLX) | [`Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed`](https://huggingface.co/Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed) | Qwen 3.5/3.6 Dense | 16 GB | 24 GB |
| Qwen 3.8 — 27B Dense (MTPLX) | [`Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed`](https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed) | Qwen 3.5/3.6 Dense | 21 GB | 32 GB |
| Gemma 4 — Basic (Community NVFP4) | [`mlx-community/gemma-4-26b-a4b-it-nvfp4`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-nvfp4) | Gemma 4 | 16 GB | 22 GB |
| Gemma 4 — Quality-Max (NVFP4 hybrid) | [`hsng95/gemma-4-26b-a4b-nvfp4-qmax-mlx`](https://huggingface.co/hsng95/gemma-4-26b-a4b-nvfp4-qmax-mlx) | Gemma 4 | 16 GB | 22 GB |
| Gemma 4 — Size-Min (NVFP4 hybrid) | [`hsng95/gemma-4-26b-a4b-nvfp4-smin-mlx`](https://huggingface.co/hsng95/gemma-4-26b-a4b-nvfp4-smin-mlx) | Gemma 4 | 12 GB | 16 GB |
| Inkling 2 Mini — 26.4B-A3.4B looped MoE (oQ4e) | [`mlx-community/Inkling-2-Mini-oQ4e-mtp`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp) | Inkling 2 | 17 GB | 24 GB |
| Inkling 2 Mini — abliterated, 16 GB build (OrcaRouter) | [`orcarouter/Inkling-2-Mini-abliterated-MLX`](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-MLX/tree/90da167bfc092104a3611b67337475e8d9accdce/Inkling-2-Mini-abliterated-MLX-16GB), folder `Inkling-2-Mini-abliterated-MLX-16GB`, plus `mtp.safetensors` of [`mlx-community/Inkling-2-Mini-oQ4e-mtp`](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp/tree/3eea042751cd296b7266628a8342c1749242e1fe) | Inkling 2 | 16 GB | 24 GB |

### Embedding models

| Model | Repository | Download | Min RAM |
|---|---|---|---|
| Qwen 3 Embedding — 0.6B (8-bit) | [`mlx-community/Qwen3-Embedding-0.6B-8bit`](https://huggingface.co/mlx-community/Qwen3-Embedding-0.6B-8bit) | 1 GB | 4 GB |
| Qwen 3 Embedding — 4B (4-bit DWQ) | [`mlx-community/Qwen3-Embedding-4B-4bit-DWQ`](https://huggingface.co/mlx-community/Qwen3-Embedding-4B-4bit-DWQ) | 3 GB | 6 GB |
| Qwen 3 Embedding — 8B (4-bit DWQ) | [`mlx-community/Qwen3-Embedding-8B-4bit-DWQ`](https://huggingface.co/mlx-community/Qwen3-Embedding-8B-4bit-DWQ) | 5 GB | 10 GB |

### Image models (text to image)

| Model | Repository | Download | Min RAM |
|---|---|---|---|
| FLUX.2 dev — text-to-image (4-bit) | `flux2-dev` | 31 GB | 36 GB |
| FLUX.2 dev — full precision (bf16) | [`black-forest-labs/FLUX.2-dev`](https://huggingface.co/black-forest-labs/FLUX.2-dev) | 113 GB | 128 GB |

<!-- catalog:end -->

### Getting a model

- **Qwen** (including Flash-Next): `MODEL_ID` may be a Hugging Face repo id,
  downloaded on first start, or a local directory. Give **Qwen 3.8** as a
  directory: with a repo id its reasoning-effort levels are off.
- **Gemma 4** and **Inkling 2** need a local directory. Gemma 4 is recognised
  by the directory name containing `gemma-4` (`LUMEN_MLX_FAMILY` overrides).
- **Qwen4 35B-A3B** takes a build converted for Lumen, one of the three in the
  table or your own. Give it as a directory. See
  [Qwen4 35B-A3B](#qwen4-35b-a3b) below.
- **Embeddings**: `EMBEDDING_MODEL_ID`, a directory or a repo id.

```bash
hf download mlx-community/Inkling-2-Mini-oQ4e-mtp \
  --local-dir ~/models/Inkling-2-Mini-oQ4e-mtp
hf download mlx-community/gemma-4-26b-a4b-it-nvfp4 \
  --local-dir ~/models/gemma-4-26b-a4b-it-nvfp4
hf download mlx-community/Qwen3-Embedding-0.6B-8bit \
  --local-dir ~/models/qwen3-embedding-0.6b-8bit
```

The OrcaRouter build of Inkling 2 is one folder of a repository that holds two
builds, and the repository is gated (see [Inkling 2](#inkling-2) below). Accept its
terms on the model page, log in (`hf auth login`), and download the folder alone;
`MODEL_ID` is then the folder inside `--local-dir`:

```bash
hf download orcarouter/Inkling-2-Mini-abliterated-MLX \
  --include "Inkling-2-Mini-abliterated-MLX-16GB/*" \
  --local-dir ~/models/Inkling-2-Mini-abliterated-MLX
# MODEL_ID=~/models/Inkling-2-Mini-abliterated-MLX/Inkling-2-Mini-abliterated-MLX-16GB
```

That build ships no draft head. The oQ4e build's is the same model's and works
with it; add it next to the weights, from the commit the app uses, to decode with
it (about 1.0 to 2.1 times the plain speed, see [Inkling 2](#inkling-2)):

```bash
hf download mlx-community/Inkling-2-Mini-oQ4e-mtp mtp.safetensors \
  --revision 3eea042751cd296b7266628a8342c1749242e1fe \
  --local-dir ~/models/Inkling-2-Mini-abliterated-MLX/Inkling-2-Mini-abliterated-MLX-16GB
```

The app's MODELS card downloads that folder into a directory of its own, and the
`mtp.safetensors` above next to it. It attaches your Hugging Face token to the
download: the one in `HF_TOKEN` when the app has it, else the one `hf auth login`
left in `~/.cache/huggingface/token` (or where `HF_TOKEN_PATH` or `HF_HOME` point),
which an app opened from Finder reads too, as it does not see your shell's
variables. A gated model needs one of them, and its terms accepted on the model page.
The picker marks such a model with a lock; once you pick it, the card asks the Hub
whether this login may download it and says which step is missing — no login, a token
the Hub does not accept, or terms not yet accepted — with buttons that open the token
page and the model page, and keeps Download off until the login is ready. It never asks
for the token itself.

(`huggingface-cli download` does the same on older `huggingface_hub`.)

### What each family does

#### Inkling 2

Thinking Machines' looped mixture-of-experts (Mini: 26.4B parameters, 3.4B
active; its middle 12 layers run three times per token). Two builds of Mini are
listed: oMLX's oQ4e, and OrcaRouter's abliterated 16 GB build, which is read as
it is, in the layout mlx-vlm writes (the loader maps its tensor names and joins
its separate projections at load time; a checkpoint in oMLX's layout is read
untouched).

- Chat with reasoning and tool calls. `reasoning_effort` takes `none`,
  `minimal`, `low`, `medium`, `high`, `xhigh`, `max` or a number up to 0.99.
  It can still write a short reasoning passage when none was asked for.
- Image input without a flag: one token per 40-pixel block, up to about
  2,560 x 2,560 pixels (a larger image is refused, not resized); the vision
  tower (0.6 GB) loads with the first image.
- Decodes with the draft head bundled in the checkpoint
  (`LUMEN_INKLING2_DRAFT=0` turns it off). The OrcaRouter build ships none: the app
  downloads the oQ4e build's `mtp.safetensors` (0.6 GB, the same model's head,
  Apache-2.0, one pinned commit) into its folder, and a folder made with `hf
  download` gets it from the command under [Getting a model](#getting-a-model);
  without the file it decodes at the plain speed. With it on an M3 Max, greedy
  requests ran 1.0 to 2.1 times the plain speed (prose the least, a list of primes
  the most) and sampled ones 1.0 to 1.8 times; it adds 0.7 GB.
- The OrcaRouter build is the **abliterated** model: its safety alignment is
  substantially reduced and it complies with many requests the original
  declines. Its publisher releases it for research (interpretability,
  refusal-mechanism study, red teaming) and leaves its use and the safeguards
  around it to you; its [model page](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-MLX)
  carries the full disclaimer. Its 12 GB sibling is not served: that build's
  experts go down to 2 bits, which the loader does not accept.
- Keeps the previous turn's state, so a follow-up reads only the new tokens.
- Context is at most 64K tokens. Only the four global layers keep every token (about 32 KB
  of memory per token); the sliding-window layers keep their window, so a 64K-token prompt
  peaks about 5 GB above the weights. The server's [prompt limit](#run-the-server) applies
  below that.
- Can store those global layers' keys and values in 4 bits (groups of 32) instead of
  bfloat16. Off by default; turn it on with the app's CACHE card or
  `LUMEN_KV_QUANT_MODE=on` (`LUMEN_KV_QUANT_BITS=8` for 8 bits; `auto` is not available).
  Measured on an M3 Max in December 2026: a 64K-token prompt peaks 1.2 GB lower (5.0 to
  3.8 GB above the weights), plain decoding at 12K tokens went from 37.1 to 41.1 tok/s,
  and perplexity rose about 0.35 % (about 2 % on text that is mostly Korean).
- Not yet: `response_format` and `parallel_tool_calls`; a forced `tool_choice`
  is treated as `auto`; requests are not batched.

The text model, vision tower and draft head follow the
[oMLX](https://github.com/jundot/omlx) reference implementation (Apache-2.0).

#### Qwen 3.5/3.6 MoE

Mixture-of-experts builds such as the 35B-A3B. Tool calls (a forced
`tool_choice` is held by a grammar), `response_format`, reasoning, and image
input with `LUMEN_VISION=1`. A checkpoint's MTP draft head stays off unless
`LUMEN_QWEN35_MTP=1`: on these builds it is slower than plain decoding and does
not give exactly the same output. A reply stuck in a loop is ended, for every
Qwen model by the same rule: see [Qwen4 35B-A3B](#qwen4-35b-a3b).

#### Qwen 3.5/3.6 Dense

The dense 27B builds, **including Qwen 3.8 27B**, which shares the
architecture. As above; a checkpoint that ships an MTP draft head uses it
without any setting (`LUMEN_QWEN35_MTP=0` turns it off). Reasoning effort
levels apply to the chat templates that declare them (Qwen 3.8, given as a
local directory).

#### Qwen 3.8 Flash-Next

125B parameters, about 6B active. The routed experts and the n-gram table stay
on the SSD and are read on demand, so it runs from 16 GB of RAM at SSD-bound
speed; a 3-bit copy of the experts can be built to make it faster, with replies
that differ slightly. Image input
with `LUMEN_VISION=1`. Setup, memory and speed:
[docs/flash-next.md](docs/flash-next.md).

#### Qwen4 35B-A3B

A mixture-of-experts model (35B parameters, about 3B active) that runs on the
same runner as Flash-Next (`qwen4_exp`), from weights in Lumen's own 4-bit
layout. Three builds are ready to download, in the app or with `hf download`:

- [`hsng95/Qwen4-35B-A3B-Lumen-4bit`](https://huggingface.co/hsng95/Qwen4-35B-A3B-Lumen-4bit):
  Qwen's official checkpoint, converted. Its Korean answers often contain
  Chinese characters (30 of 48 in our test).
- [`hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit`](https://huggingface.co/hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit):
  the same model with two community adapters merged in against that (0 of 48),
  at the same speed. Terms from history or law still often get their Chinese
  characters in brackets. The model page names the adapters and their authors.
- [`hsng95/Qwen4-35B-A3B-Korean-Fix-Uncensored-Lumen-4bit`](https://huggingface.co/hsng95/Qwen4-35B-A3B-Korean-Fix-Uncensored-Lumen-4bit):
  the Korean fix with its refusals removed by a published edit (OS-Software's
  Heretic v3). Its safety alignment is substantially reduced: it refused none of
  40 Korean requests that the other two refused, and on such topics it also
  invents facts. For research and experiments, not for a public service; what it
  generates is your responsibility.

```bash
hf download hsng95/Qwen4-35B-A3B-Korean-Fix-Lumen-4bit \
  --local-dir ~/models/hsng95--Qwen4-35B-A3B-Korean-Fix-Lumen-4bit
```

Keep the `hsng95--` in the folder's name: it is how the app knows the model as
the one in its list.

To convert a checkpoint yourself, run
`uv run scripts/convert_qwen4.py SOURCE OUTPUT` on a BF16 snapshot (the official
revision and its download command are in the script's header). It writes 4-bit
affine weights (group size 64; the config lists any tensor that differs), keeps
the image tower beside them untouched as `vision.safetensors` (BF16, 0.9 GB,
outside the weight index), and refuses a checkpoint that is already quantized.
The app recognises the result by its `config.json`
(`lumen_layout: qwen4_moe_affine_v1`), not by the folder's name.

- Chat with reasoning and tool definitions, written the way the checkpoint's own
  template writes them. Reasoning is off unless the request asks for it
  (`chat_template_kwargs.enable_thinking`, `thinking: true` or a
  `reasoning_effort`, which takes `low`, `high` or `xhigh` here);
  `LUMEN_BACKEND_THINKING_DEFAULT=on` asks for it on every request.
- Image input with `LUMEN_VISION=1` (see [Image input](#image-input)): off by
  default, so a text-only run keeps its memory; on, the tower adds 0.9 GB. A
  checkpoint converted before the tower was kept gets it with
  `uv run scripts/convert_qwen4.py --vision-only SOURCE OUTPUT` (its weight
  shards are not touched, but an expert pack or low-bit copy already made from
  the folder is: make it again, see
  [docs/flash-next.md](docs/flash-next.md)); `--no-vision` leaves it out of a
  new conversion. An
  image goes through the same chat template as the official one
  (`<|vision_start|><|image_pad|><|vision_end|>` inside its message) and the
  prompt's images are read in order, in the OpenAI and the Anthropic request
  shapes. A prompt with images is decoded without the draft head, speculation,
  the prefix cache and conversation reuse. Pixels are normalized with CLIP's
  constants, not the 0.5 / 0.5 of the checkpoint's `preprocessor_config.json`:
  the same weights read 80 of 96 random five-letter codes exactly that way and
  51 of 96 the other way.
- **Expert memory is your choice**, in the app's memory card (Resident or Pool)
  or with `LUMEN_QWEN4_RESIDENT_EXPERTS=0` for the pool. Resident holds all
  18.1 GB of routed experts in memory and needs about 22.5 GB of the GPU's share
  at the default prompt reserve (a 36 GB Mac has 26.6); if other apps hold the
  memory, the system compresses or swaps them once, at load. The pool is sized to
  the memory free at launch and reads the rest from the SSD: about half the speed,
  other apps left alone, more room for a long prompt. A Mac whose share is
  smaller than the plan's need serves from the pool on its own.
- **A reply stuck in a loop is ended**, here and on every other Qwen model. Now
  and then quantized weights fall into one word or character and say nothing else
  up to the token limit. The server ends such a reply once the same block of
  tokens has come more than 512 times in a row with nothing changed, and logs `[runaway] ... aborted`. Repetition you ask
  for passes up to that count, such as a line two hundred times or a table of 512
  zeros. The reply reports `stop`, or `length` when it holds nothing whole yet: a
  loop inside the reasoning, a tool call or a `response_format` value.
  `LUMEN_RUNAWAY_DETECT=0` turns this off.
- No draft head ships with it. An `mtp.safetensors` next to the weights is read,
  and the greedy text with it is the plain text; but with every expert resident it
  does not pay, so a load with a head is served from the pool. Numbers and the
  checks behind them: [docs/flash-next.md](docs/flash-next.md).

#### Gemma 4

The 26B-A4B mixture-of-experts, recommended in NVFP4 builds. Tool calls,
`response_format`, reasoning, and image input with `LUMEN_VISION=1` on a
checkpoint that kept its `vision_tower.*` weights (some requantizations drop
them; the server then logs a warning and leaves images off). Korean-first; for
English, math and heavy code prefer a Qwen model.

---

## Run the server

```bash
EMBEDDING_MODEL_ID=~/models/qwen3-embedding-0.6b-8bit \
MODEL_ID=~/models/Inkling-2-Mini-oQ4e-mtp \
  cargo run --release -p lumen-server
```

**There is no default model**: without `MODEL_ID` (or, for Gemma 4,
`LUMEN_GEMMA4_DIR`) the server exits and says what to set.
`EMBEDDING_MODEL_ID` is optional: without it `/v1/embeddings` returns 503.

**Prompts over 16,384 tokens are refused by default.** Raise
`LUMEN_MAX_PROMPT_TOKENS` for longer ones (the model's own context is still the
ceiling; the desktop app sets its own limit under **Tuning**).

The server listens on `127.0.0.1:41110` by default. Override with
`LUMEN_HOST` / `PORT` (`HOST` is accepted too, as an IP address). Binding
anything but loopback exposes the API to the network: set `LUMEN_API_KEY`
first.

`LUMEN_SERVE` chooses what is loaded:

| Value | Loads |
|---|---|
| `chat` (default) | the chat model |
| `image` | FLUX.2 only (`IMAGE_MODEL_ID`, default `flux2-dev`); chat routes return 503. The server downloads nothing for it: the FLUX.2 component repositories must already be in the Hugging Face cache (the desktop app downloads them) |
| `hybrid` | both; needs a large-memory Mac (64 GB or more) |

---

## API reference

| Route | |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat |
| `POST /v1/completions` | legacy completions (`prompt`) |
| `POST /v1/messages` | Anthropic-style messages |
| `POST /v1/embeddings` | OpenAI-compatible embeddings |
| `POST /v1/images/generations` | text to image (`LUMEN_SERVE=image` or `hybrid`) |
| `GET /v1/models`, `GET /health`, `GET /v1/loads` | the chat model (503 in image mode), liveness, load statistics |
| `DELETE /v1/sessions/{id}`, `DELETE /v1/prefix-cache[/{key}]` | drop retained state |

### `POST /v1/chat/completions`

Streaming (`"stream": true`, with `stream_options.include_usage`) and sampling
(`temperature`, `top_p`, `top_k`, `min_p`, `seed`, repeat / presence /
frequency penalties, `stop`) are supported, as are `tools`, `tool_choice`,
`parallel_tool_calls`, `response_format`, `reasoning_effort` and
`chat_template_kwargs.enable_thinking`. `max_tokens` defaults to 2048. Where a
model family lacks one of these, [its section](#what-each-family-does) says so.

Reasoning is returned apart from the answer, as `message.reasoning`
(`delta.reasoning` when streaming); `LUMEN_REASONING_IN_CONTENT=1` also copies it
into `content` as a `<think>` block. Thinking is off unless a request asks for it.
`usage.completion_tokens` (`output_tokens` on `/v1/messages`) counts every token the
model wrote, the reasoning and the end-of-turn token too, as `max_tokens` does.

Requests are served one at a time by default. `LUMEN_MLX_BATCH_DECODE=1`
batches the decode of streaming chat requests that are greedy
(`temperature: 0`), have thinking off and carry no tools, `response_format`,
`stop` or images (Qwen and Gemma 4); the rest still run one at a time.

```bash
curl -s localhost:41110/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "inkling-2-mini",
    "messages": [
      {"role": "user", "content": "What is the capital of South Korea?"}
    ],
    "max_tokens": 256
  }' | jq .
```

### Image input

The endpoint accepts OpenAI-style `image_url` content parts. Inkling 2 reads
images as it is; Qwen and Gemma 4 need `LUMEN_VISION=1`; all of them need a
checkpoint that carries vision weights.

```bash
B64=$(base64 -i photo.png)
curl -s localhost:41110/v1/chat/completions \
  -H 'content-type: application/json' \
  -d "{
    \"model\": \"inkling-2-mini\",
    \"max_tokens\": 256,
    \"messages\": [{\"role\": \"user\", \"content\": [
      {\"type\": \"text\", \"text\": \"Describe this image.\"},
      {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}}
    ]}]
  }" | jq -r '.choices[0].message.content'
```

For every family:

- **Only `data:` URLs.** Remote URLs are rejected rather than fetched —
  the server does not issue outbound requests on a caller's behalf.
- `POST /v1/messages` takes the same images in Anthropic's shape —
  `{"type": "image", "source": {"type": "base64", "media_type": …, "data": …}}`.
  A `url` source is refused for the same SSRF reason, and an unrecognized
  block type fails the request rather than being silently ignored.
- PNG, JPEG and WebP decode.
- A file that is not an image, or is over the size limits, is answered with
  error 400. So is an image sent to a server that did not load an image tower.
  A streamed reply has already begun, so it carries the error as an event.

For Qwen and Gemma 4:

- The image is resized preserving aspect ratio onto the patch grid, so no
  particular input size is required.
- Images are placed at the **start** of their turn, before that
  message's text. A message that interleaves text/image/text renders
  with both text runs after the image.
- `"stream": true` works. Images are encoded once before prefill and spliced
  into whichever prefill chunk covers them; decode is pure text.
- Image requests bypass the prefix cache — it is keyed on text alone, and
  a vision prompt's placeholder rows only mean anything together with the
  image they were spliced from. On Qwen they also bypass MTP and
  speculative decode, for the same reason.
- `response_format` works alongside images — describing a picture as
  structured JSON is a first-class path. When a request carries both a schema
  and tools, the schema wins, matching the text path.
- Set `"additionalProperties": false` on a `json_schema`. Without it the schema
  permits any extra key, and a model handed that freedom invents keys until
  `max_tokens`. lumen leaves this to the caller because the schema means what it
  says, but it is the first thing to check when a structured reply looks wrong.
- Tools work alongside images on both APIs, including a tool-calling history
  (an assistant `tool_calls` turn or a `role:"tool"` / `tool_result` message):
  the structured renderers carry images on their `User` turns. On
  `/v1/messages` one message expands into several turns — N `tool_result`
  blocks become N tool turns before the user turn — and the images are indexed
  per *turn* so they stay put.
- An image may only be attached to a **user** message. Attaching one to an
  assistant turn is refused, because the renderers place the placeholder run
  at the head of a user turn and an assistant turn carrying tool calls may
  render no text at all.

Qwen sizes each image to a **token** budget rather than a pixel one,
since tokens are what the prompt and KV cache pay for:

| Var | Purpose |
|---|---|
| `LUMEN_VISION_MAX_IMAGE_TOKENS` | Cap on merged tokens per image (default `1024`). One token covers `merge² × patch²` = 32×32 pixels. |
| `LUMEN_VISION_MIN_IMAGE_TOKENS` | Floor, so a thumbnail still gets enough patches to read (default `16`). |

### `POST /v1/embeddings`

OpenAI-compatible. Single string or array of strings.

```bash
curl -s localhost:41110/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen3-embedding-0.6b",
    "input": ["hello world", "안녕 세계"]
  }' | jq '.data[0].embedding | length'
# 1024
```

Vectors are L2-normalized (1024-dimensional for the 0.6B model).

---

## Run the bundled examples

### Embedding parity + quality

```bash
EMBEDDING_MODEL_ID=~/models/qwen3-embedding-0.6b-8bit \
  cargo run --release --features mlx-native -p lumen-mlx --example embedding_parity
```

Embeds a 25-item KR/EN multi-domain corpus (KBO baseball, NBA basketball,
programming languages, Korean cities, Korean food) and checks it against the
reference vectors committed in `crates/lumen-mlx/tests/golden/` — the output of
the Candle implementation this replaced, captured before it was deleted.

```
[parity] embedded 25 texts: cold 107 ms, warm 55 ms (2.20 ms/item warm)
[parity] worst per-item cosine vs candle = 0.998829
[parity] largest deviation from unit norm = 1.110e-16
[parity] MLX    P@1 =0.9600  P@3 =0.8800  MRR =0.9800
[parity] PASS — the MLX port reproduces the candle model
```

### Batched vs unbatched embedding

```bash
# one sequence at a time (A/B lever; the default is length-bucketed batches of up to 32 rows)
LUMEN_EMBEDDING_BATCH_ROWS=1 EMBEDDING_MODEL_ID=~/models/qwen3-embedding-0.6b-8bit \
  cargo run --release --features mlx-native -p lumen-mlx --example embedding_parity
```

On an M3 Max: 2.20 ms/item batched vs 8.80 ms unbatched, with per-item cosine
unchanged to six decimal places — the speedup does not move the output.

---

## Environment variables

| Var | Purpose |
|---|---|
| `MODEL_ID` | The chat model: a local directory, or a repo id for Qwen. The server has no default. |
| `LUMEN_GEMMA4_DIR` | A Gemma 4 directory (its name containing `gemma-4`), used when `MODEL_ID` is unset or is a Gemma 4 name rather than a directory. |
| `EMBEDDING_MODEL_ID` | A Qwen3-Embedding MLX checkpoint; enables `/v1/embeddings`. |
| `PORT`, `LUMEN_HOST` | HTTP listen address (defaults `127.0.0.1:41110`). `HOST` is honoured when it is an IP address. |
| `LUMEN_API_KEY` | Require this key on every route but `/health`, as `Authorization: Bearer <key>` or `x-api-key: <key>`. Unset = no auth. |
| `LUMEN_CORS` | `off` (default) \| `localhost` \| `all` — which browser origins may read responses. |
| `LUMEN_MAX_PROMPT_TOKENS` | Longest prompt accepted (default `16384`, capped by the model's context). |
| `LUMEN_SERVE` | `chat` (default) \| `image` \| `hybrid`. |
| `LUMEN_MLX_FAMILY` | Override the model family detected from the checkpoint. |
| `LUMEN_VISION=1` | Load the image tower of a Qwen or Gemma 4 checkpoint. Off by default, so a text-only deployment keeps its memory footprint. |
| `LUMEN_EMBEDDING_BATCH_ROWS` | Rows per padded embedding forward pass (default 32; `1` disables batching). |

Image towers (the soft-token budget is Gemma 4's; the other two apply to Qwen too):

| Var | Purpose |
|---|---|
| `LUMEN_VISION_MAX_SOFT_TOKENS` | Per-image soft-token budget: `70` \| `140` \| `280` \| `560` \| `1120` (default: the checkpoint's `vision_soft_tokens_per_image`, 280 on 26B-A4B). Lower values shrink the patch grid, which cuts attention cost quadratically and activation memory linearly. |
| `LUMEN_VISION_EVAL_EVERY` | Drain the lazy graph every N encoder layers (default `4`; `0` disables). Without it, all 27 layers' activations stay live until the first eval and peak memory climbs by several GB. |
| `LUMEN_VISION_F32` | Run the tower in float32 instead of the checkpoint's bf16. Used by the parity test; not for production. |

The registered performance and behaviour flags, with their defaults, are listed
in [**docs/env-flags.md**](docs/env-flags.md) (generated).

---

## Architecture

- **Model code** (`lumen-mlx`): every family assembled natively on the
  [mlx-rs](https://github.com/rabbitson87/mlx-rs) bindings — Qwen, Flash-Next,
  Gemma 4, Inkling 2, the embedding encoder and the vision towers — with custom
  Metal kernels and compiled graphs where they pay. Most of that speed work is
  behind a flag that restores the plain operations.
- **Serving** (`lumen-server`): an
  [atomic_http](https://crates.io/crates/atomic_http)-based OpenAI-compatible
  HTTP server.
- **Image generation** (`lumen-diffusion`): FLUX.2 [dev].
- **Quantization codec** (`lumen-core`): pure Rust, hardware-agnostic
  Lloyd-Max scalar quantization + random orthogonal rotation + 1-bit QJL
  residual, after the [TurboQuant ICLR'26
  paper](https://arxiv.org/abs/2504.19874). It backs the optional quantized KV
  caches (`LUMEN_QWEN35_TQ_KV=1` for Qwen; off by default).

### Gemma 4 vision tower

`crates/lumen-mlx/src/gemma4_vision.rs`. Gemma 4's image encoder is **not**
the SigLIP tower Gemma 3 used — it is a native-resolution ViT
(`model_type: "gemma4_vision"`):

- linear patch embedding over 16×16 RGB patches (no conv), plus a
  factorized 2-D absolute position table (`[2, 10240, 1152]`, x + y),
- 27 Gemma-shaped blocks (RMSNorm pre/post around both attention and
  MLP, QK-norm, GeGLU) with **2-D RoPE** and **bidirectional** attention,
- 3×3 average pooling → ×√hidden → standardize, then a quantized
  1152 → 2816 projection into the language model's embedding space.

Two conventions differ from the text tower and are easy to get wrong: the
vision RMSNorm is a plain `normed * weight` (**not** the text
`normed * (1 + weight)`), and the attention scale is `1.0` (the q_norm
absorbs the `1/√head_dim`).

Soft tokens are spliced over the `<|image|>` placeholder rows **after**
the text embeddings are scaled by `√hidden_size`, matching upstream's
`masked_scatter` ordering — the image features themselves are unscaled.

A single image is processed unpadded: upstream pads only to batch
differently-sized images, and the padded and unpadded paths were verified
to produce identical soft tokens, which lets this port skip the attention
mask entirely.

---

## Build flags / Cargo features

| Crate | Feature | Effect |
|---|---|---|
| `lumen-mlx` | `mlx-native` | The MLX runner: all chat families, the embedding encoder and the vision towers. On by default via `lumen-server`. |
| `lumen-mlx` | `mlx-native-metal` | `mlx-native` + `mlx-rs/metal`. |
| `lumen-diffusion` | `mlx-native` | FLUX.2-dev text-to-image backend. |
| `lumen-server` | `mlx-native` *(default)* | Pulls both of the above. |

`lumen-mlx` builds with `default = []` too, and its GPU-free tests run in a
couple of seconds — that configuration is part of the pre-commit gate because it
is the one that silently rotted before.

```bash
cargo build --release -p lumen-server    # mlx-native is on by default
```

---

## Performance

Indicative numbers on an Apple M3 Max (36 GB). Speed depends on the machine,
the context length and the text, and the model notes in the catalog carry more
detail.

| Model | Figures | Source |
|---|---|---|
| Inkling 2 Mini | reads a prompt at about 600 tok/s; decodes about 42 tok/s without the draft head, about 45 (prose) to 79 (very predictable text) with it; first token about 70 ms after a short prompt | measured 2026-12 over HTTP |
| Inkling 2 Mini, OrcaRouter 16 GB | reads a 9,900-token prompt at about 580 tok/s; decodes about 45 tok/s after a short prompt and about 40 at 10K tokens of context without the draft head, and with the oQ4e build's head 1.0 to 2.1 times that (about 47 tok/s on prose, 61 on code, 92 on a list of primes, greedy); loads in 11 to 22 s | measured 2026-12 over HTTP |
| Gemma 4 26B-A4B (NVFP4) | about 60 tok/s decode (Quality-Max), about 78 (Size-Min) | catalog |
| Qwen 3.6 27B dense, MTP | about 17.5 tok/s decode | catalog |
| Qwen 3.8 Flash-Next 4-bit | about 8 tok/s with 15 GB of expert cache (36 GB Mac); less with less memory, see [docs/flash-next.md](docs/flash-next.md) | catalog |
| Qwen4 35B-A3B (4-bit) | 71–73 tok/s decode with every expert in memory, 42–43 from a 12 GB expert pool (greedy, 600 tokens, December 2026) | [docs/flash-next.md](docs/flash-next.md) |
| Qwen3-Embedding 0.6B | 2.2 ms/item batched | [bundled example](#run-the-bundled-examples) |

---

## Troubleshooting

**The server exits at start** — "no chat model" means `MODEL_ID` is not set.
"failed to load model" with a repo id: Gemma 4 and Inkling 2 need a local
directory.

**`/v1/embeddings` returns 503** — `EMBEDDING_MODEL_ID` is not set or the path
doesn't exist. It should hold `config.json`, `tokenizer.json` and safetensors
shards.

**`/v1/chat/completions` returns 503** — the server runs with
`LUMEN_SERVE=image`.

**Images are refused or ignored** — Qwen and Gemma 4 need `LUMEN_VISION=1`, and
every family needs a checkpoint that kept its vision weights (Qwen and Gemma 4
log a warning at load when they are missing).

**Out of memory** — pick a model by the **Min RAM** column of the
[model tables](#models). Flash-Next is the one that runs a very large model in
little memory.

**The server stopped by itself** — the desktop app writes how it ended, and the
last lines it printed, to `server-exits.log` beside `config.toml`
(`~/Library/Application Support/ai.lumen.app/`). *killed by SIGKILL* is macOS
ending the process, usually for memory, and leaves no other trace; *SIGABRT*
is an uncaught C++ exception, named in the lines under it; *exited with code 1*
is an error the server returned, named there too. A failed accept (a client
that left, no free file descriptor) is logged as `[serve] accept failed` and
retried, and the server raises its own open-file limit at start, so neither
ends it. With `LUMEN_DUMP_PROMPT` on, one stderr line can be a whole prompt;
the file keeps the first 400 characters of each line.

---

## Repo layout

```
crates/
  lumen-core/         pure-Rust quantization codec (Lloyd-Max + QJL, hardware-agnostic)
  lumen-flags/        the registry behind the LUMEN_* feature flags
  lumen-mlx/          MLX-native model assemblies, vision towers and custom kernels
  lumen-diffusion/    FLUX.2-dev text-to-image backend
  lumen-server/       the HTTP server and the model catalog
  lumen-app/          the desktop app (Tauri; not built by default)
  lumen-testkit/      test-only helpers (numeric comparison, deterministic data)
  turboquant-cache/   KVCache trait + SimpleCache

xtask/                the gate, test runs and doc generators (`cargo xtask`)
vendor/               patched copies of dependencies
deploy/               example .env + launchd plist for macOS service install
docs/                 design notes and guides
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## Acknowledgements

- [mlx](https://github.com/ml-explore/mlx),
  [mlx-lm](https://github.com/ml-explore/mlx-lm) and
  [mlx-rs](https://github.com/oxiglade/mlx-rs) — the framework lumen runs on and
  the reference point for parity comparisons.
- [oMLX](https://github.com/jundot/omlx) (Apache-2.0) — the Inkling 2
  implementation follows its reference.
- Google ICLR 2026 [**TurboQuant**](https://arxiv.org/abs/2504.19874)
  paper — the KV-cache compression algorithm in the codec crate.

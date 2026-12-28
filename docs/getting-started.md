# Getting started

Step-by-step walkthrough for setting up `lumen-rs` from a clean clone
and exercising it. Companion to the top-level
[README](../README.md) — the README is the reference; this doc is the
copy-paste recipe.

## 0. Prerequisites

| | |
|---|---|
| Hardware | Apple Silicon (M1 or later) |
| OS | macOS 14+ |
| Rust | `rustup` with stable 1.87+ (edition 2024) |
| Build tools | Xcode (for the Metal shader compiler) and CMake |
| Python | 3.10+ with `mlx-lm`, only for parity comparisons |
| Disk | the model download plus several GB for `target/` |
| Memory | see **Min RAM** in the [README's model tables](../README.md#models) |

## 1. Clone

```bash
git clone https://github.com/rabbitson87/lumen-rs.git
cd lumen-rs
```

No sibling checkouts are needed: the forks are pinned by git URL and SHA in
`Cargo.toml` ([DEPENDENCIES.md](../DEPENDENCIES.md)).

## 2. Build

```bash
cargo build --release -p lumen-server    # mlx-native is on by default
```

The first build downloads the dependencies and compiles MLX from source —
allow about 10 minutes on a clean machine. Later builds are incremental.

Verify:

```bash
cargo test -p lumen-mlx    # the tests that need neither a GPU nor weights
```

## 3. Download models

`lumen-rs` does not bundle any weights. The
[README's model tables](../README.md#models) list what it recommends. Three to
start with:

```bash
# Embeddings
hf download mlx-community/Qwen3-Embedding-0.6B-8bit \
  --local-dir ~/models/qwen3-embedding-0.6b-8bit

# Chat: Inkling 2 Mini (text and images, 24 GB of RAM or more)
hf download mlx-community/Inkling-2-Mini-oQ4e-mtp \
  --local-dir ~/models/Inkling-2-Mini-oQ4e-mtp

# Chat: Gemma 4 26B-A4B (NVFP4)
hf download mlx-community/gemma-4-26b-a4b-it-nvfp4 \
  --local-dir ~/models/gemma-4-26b-a4b-it-nvfp4
```

(`huggingface-cli download` does the same on older `huggingface_hub`.) Qwen
chat models can also be given as a repo id in `MODEL_ID`; the server downloads
them on first start. A model that is one folder of a gated repository (the
OrcaRouter build of Inkling 2) needs the repository's terms accepted, a login
(`hf auth login`; the app reads the token file it writes, and marks such a model with a lock
and checks the login before it downloads) and `--include` for its folder: the README's
[Getting a model](../README.md#getting-a-model) has the command, and the one that
adds the draft head that build lacks (the app fetches it for you).

## 4. Run the bundled examples

### Embedding parity and quality

```bash
EMBEDDING_MODEL_ID=~/models/qwen3-embedding-0.6b-8bit \
  cargo run --release --features mlx-native -p lumen-mlx --example embedding_parity
```

It ends with `[parity] PASS` and prints the retrieval scores (P@1 0.96 on the
bundled 25-item KR/EN corpus). Add `LUMEN_EMBEDDING_BATCH_ROWS=1` to embed one
sequence at a time and compare the speed.

### Decode benches

```bash
# Gemma 4
MODEL_ID=~/models/gemma-4-26b-a4b-it-nvfp4 \
PROMPT_LEN=4096 STEPS=32 WARMUP=8 \
  cargo run --release --features mlx-native -p lumen-mlx --example bench_gemma4_native_e2e

# Qwen
MODEL_ID=mlx-community/Qwen3.6-35B-A3B-mxfp4 \
PROMPT_LEN=2048 STEPS=32 WARMUP=8 \
  cargo run --release --features mlx-native -p lumen-mlx --example bench_mlx_e2e
```

Compare against your own earlier runs;
[`maintainer-workflow.md`](maintainer-workflow.md) §8 has reference numbers.

## 5. Run the HTTP server

```bash
EMBEDDING_MODEL_ID=~/models/qwen3-embedding-0.6b-8bit \
MODEL_ID=~/models/Inkling-2-Mini-oQ4e-mtp \
  cargo run --release -p lumen-server
```

Set `MODEL_ID`: there is no default model, and the server says so and exits
without one. `EMBEDDING_MODEL_ID` is optional.

Prompts over 16,384 tokens are refused unless `LUMEN_MAX_PROMPT_TOKENS` is
raised.

Default listen address: `127.0.0.1:41110`. Override with `LUMEN_HOST` /
`PORT` (`HOST` is accepted too, as an IP address). Before binding anything but
loopback, set `LUMEN_API_KEY`: every route but `/health` then needs
`Authorization: Bearer <key>` or `x-api-key: <key>`. `LUMEN_CORS`
(`off` | `localhost` | `all`) controls which browser origins may read responses.

### Smoke-test the endpoints

```bash
# Embeddings
curl -s localhost:41110/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3-embedding-0.6b","input":["hello","안녕"]}' \
  | jq '.data[0].embedding | length'   # → 1024

# Chat
curl -s localhost:41110/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "local",
    "messages": [{"role":"user","content":"Capital of South Korea?"}],
    "max_tokens": 256
  }' | jq '.choices[0].message'
```

A reasoning model returns its reasoning apart from the answer, in
`message.reasoning`. `usage.completion_tokens` counts both.

### Image input

Inkling 2 reads images as it is (the server started above is enough). Gemma 4 and
Qwen ship an image tower that is loaded only if you ask for it — it costs about
1.1 GB (Gemma 4) or 0.9 GB (Qwen) on top of the text weights. Point `MODEL_ID`
at a checkpoint that kept its `vision_tower.*` weights:

```bash
LUMEN_VISION=1 \
LUMEN_VISION_MAX_SOFT_TOKENS=140 \
MODEL_ID=/path/to/gemma-4-checkpoint-with-vision \
  cargo run --release -p lumen-server
```

`LUMEN_VISION_MAX_SOFT_TOKENS=140` halves the patch grid versus the
checkpoint default of 280, which keeps peak memory near the text-only
footprint on a 36 GB machine.

Qwen takes the same flag, with a token budget instead of a soft-token one
(`LUMEN_VISION_MAX_IMAGE_TOKENS`, default 1024):

```bash
LUMEN_VISION=1 \
LUMEN_VISION_MAX_IMAGE_TOKENS=512 \
MODEL_ID=/path/to/qwen-checkpoint-with-vision \
  cargo run --release -p lumen-server
```

Qwen4 35B-A3B keeps its tower as `vision.safetensors` next to the shards, in the builds to download and
in one you convert yourself, so the same flag works on it; a checkpoint converted before the tower was
kept gets it with
`uv run scripts/convert_qwen4.py --vision-only SOURCE OUTPUT`. That adds a file to the folder, so an
expert pack or low-bit copy made from it earlier has to be made again
([docs/flash-next.md](flash-next.md)).

Either way, the request looks the same:

```bash
B64=$(base64 -i some-image.png)
curl -s localhost:41110/v1/chat/completions \
  -H 'content-type: application/json' \
  -d "{
    \"model\": \"local\",
    \"max_tokens\": 256,
    \"messages\": [{\"role\": \"user\", \"content\": [
      {\"type\": \"text\", \"text\": \"Describe this image in one sentence.\"},
      {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}}
    ]}]
  }" | jq -r '.choices[0].message.content'
```

Only `data:` URLs are accepted — the server will not fetch remote ones.
If the reply ignores the image, check the startup log: checkpoints that
were requantized without their `vision_tower.*` weights print a warning
and leave image input disabled. There is also a CLI path that skips HTTP
entirely:

```bash
LUMEN_VISION=1 MODEL_ID=/path/to/gemma-4-checkpoint-with-vision \
  cargo run --release --features mlx-native -p lumen-mlx \
  --example gemma4_vision_describe -- some-image.png "What is this?"
```

### Reasoning effort

```bash
curl -s localhost:41110/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"..."}],
       "reasoning_effort":"low"}'
```

- **Inkling 2** takes `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
  `max` or a number up to 0.99.
- **Qwen 3.8** (give it as a local directory: with a repo id the levels are
  off). Its chat template prepends an instruction sentence to the system
  prompt when thinking is on, and the model was tuned with it there. lumen
  injects it automatically — the capability is read from the checkpoint's own
  `chat_template.jinja`, so 3.5 / 3.6 render exactly as before. OpenAI's scale
  (`minimal|low|medium|high`) is mapped onto Qwen's (`low|medium|xhigh`):
  `high` becomes `xhigh`, `minimal` turns thinking off entirely, and an
  unrecognized value falls back to the default rather than failing the request.
  `medium` deliberately injects nothing — that is upstream's own behaviour.
  Thinking on with no level named gets `xhigh`, matching the template's
  `default('xhigh')`. `LUMEN_QWEN35_REASONING_EFFORT=0` suppresses the block on
  a checkpoint that declares it (an A/B hatch); there is no force-on.
- **Qwen4 35B-A3B** (see the README's
  [Qwen4 35B-A3B](../README.md#qwen4-35b-a3b)) takes `low`, `high` or `xhigh`.
  A request that names no level and no `enable_thinking` runs with reasoning
  off, unless the server was started with `LUMEN_BACKEND_THINKING_DEFAULT=on`.

## 6. Common A/B switches

| Env | Default | Effect |
|---|---|---|
| `LUMEN_EMBEDDING_BATCH_ROWS=1` | 32 | Embed one sequence at a time |
| `LUMEN_INKLING2_DRAFT=0` | on | Inkling 2 without its draft head |
| `LUMEN_KV_QUANT_MODE=on` | off | Inkling 2 stores its global layers' KV in 4 bits (`LUMEN_KV_QUANT_BITS=8` for 8): about 1.2 GB less at a 64K-token prompt |
| `LUMEN_QWEN35_MTP=0` | auto | Qwen without a checkpoint's MTP head |
| `LUMEN_QWEN4_RESIDENT_EXPERTS=0` | on | Qwen4 35B-A3B serves its experts from a pool sized to the free memory instead of holding all 18 GB: about half the speed, other apps left alone |
| `LUMEN_GEMMA4_CUSTOM_FLASH_ATTN=0` | on | Gemma 4 without the custom flash-attention kernel |
| `LUMEN_RUNAWAY_DETECT=0` | on | Gemma 4 and the Qwen models (Qwen4 and Flash-Next included) do not end a reply that is stuck in a loop; it runs to the token limit |

The registered flags and their defaults are in
**[`env-flags.md`](env-flags.md)**, which is generated from the source and
verified by `cargo xtask flags --check`. Prefer that file; it cannot drift.
`cargo xtask flags --check` also fails when a committed doc names an env var the
source does not define.

## 7. Troubleshooting

See the [README's Troubleshooting section](../README.md#troubleshooting) for the
standard pitfalls. Two that concern measuring:

### Thermal throttling skews A/B numbers

The mean step latency reported by a bench is sensitive to thermal state. After a
hot run, the mean can drift +50 % even though the algorithmic comparison is
unchanged. Use `p50` (printed alongside `mean`) as the apples-to-apples metric;
let the machine cool for 60 s between A/B runs.

### Slow `cargo build` the first time

The default build compiles MLX from source (CMake and the Metal shader
compiler), which dominates the first build. Set `CARGO_BUILD_JOBS` to your
performance-core count to avoid scheduler thrash on small M-series machines.

## 8. What next?

- The TurboQuant codec (`lumen-core`) is hardware-agnostic — a CUDA backend
  would only need a new dispatcher.
- PagedAttention is **not** on the roadmap. It was measured before being built
  and would reclaim under 1% of process memory on this workload; the
  scaffolding crate was deleted. `docs/maintainer-workflow.md` §9 has the
  numbers.

For day-to-day questions, the source-level docstrings under `crates/*/src/` are
the authoritative answer — most non-obvious behavior is annotated where it
lives.

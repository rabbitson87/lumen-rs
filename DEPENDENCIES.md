# External dependencies

This is an experimental Phase-1 release. A few dependencies need explicit setup
beyond `cargo build` because the workspace currently depends on local-path
versions of some libraries.

## Fork dependencies (auto-fetched)

`lumen-rs` consumes three upstream-fork dependencies pinned to specific
commit SHAs on `github.com/rabbitson87/<fork>` branches named
`lumen-rs-patches-v0.32.5` (MLX v0.32.5, mlx-rs 0.34; MLX v0.32.3 stays on
`lumen-rs-patches-v0.32`, the MLX 0.30 line on `lumen-rs-patches`). A clean
`cargo build` fetches them automatically —
**no sibling clones required**.
The `mlx-native` feature triggers a longer first build (cmake +
fetched mlx C++ source) but works end-to-end without manual setup.

| Fork | Source | Why we fork |
|---|---|---|
| `rabbitson87/mlx-rs` | `oxiglade/mlx-rs` | Kestrel / TurboQuant primitive bindings and the Metal buffer bridge for direct kernel dispatch, op and timing counters, a `MLX_LOCAL_SOURCE_DIR` build hook, the IOKit link MLX v0.32.5 needs. |
| `rabbitson87/mlx-c` | `ml-explore/mlx-c` | Kestrel C ABI (`lumen.h` / `lumen.cpp`) + array byte_offset / metal_buffer accessors. |
| `rabbitson87/mlx` | `ml-explore/mlx` | Kestrel custom primitive declarations + Metal-backend telemetry counters consumed by the perf-gate infrastructure. |

The older branches (`lumen-rs-patches`, `lumen-rs-patches-v0.32`) each carry
a single squashed commit on top of a known upstream baseline. The
`lumen-rs-patches-v0.32.5` branches are the previous fork branch with the
upstream release merged in (a merge commit, not a rebase), so the fork's own
history stays reachable. The Cargo.toml pins to specific commit SHAs —
upstream churn does not affect lumen-rs until the SHA is explicitly bumped.

`mlx-sys` builds `mlx.metallib` once and caches it under `$HOME/.mlx/lib/`
(keyed by the mlx-c commit, target and build type); set `MLX_RS_METAL_PATH=<dir>`
to build into a directory of your choice, for example to keep a scratch build
apart from the cache.

### Local override for fork development

The top-level `Cargo.toml` has a commented `[patch]` section that
redirects the git dep back to a sibling local clone
(`../../../mlx-rs/`). Uncomment it when iterating on the fork's
`lumen-rs-patches` branch:

```toml
[patch."https://github.com/rabbitson87/mlx-rs"]
mlx-rs  = { path = "../../../mlx-rs/mlx-rs" }
mlx-sys = { path = "../../../mlx-rs/mlx-sys" }
```

A `[patch]` for mlx-c / mlx is handled by mlx-c's CMakeLists.txt env
override: set `MLX_LOCAL_SOURCE_DIR=<your-mlx-checkout>` to redirect
the FetchContent call to a local mlx source tree.

## Vendored crates (in-tree)

`vendor/` holds third-party crates lumen-rs changes, each with its upstream
license and notices and a `PATCHES.md` listing the changes (see
`vendor/README.md`). Today that is `fastokens` 0.3.2 (Apache-2.0), the encoder
behind `LUMEN_FASTOKENS`. It links PCRE2 (BSD-3) through `pcre2-sys`, built
from the bundled source and statically linked: `.cargo/config.toml` sets
`PCRE2_SYS_STATIC=1`, so a system `libpcre2` is never picked up.

## Model checkpoints (required at runtime)

Examples and the server expect environment variables pointing at local
MLX-quantized model checkpoints (`config.json` + `tokenizer.json` +
safetensors shards). None of the model weights are committed to this
repo. Useful env vars:

- `EMBEDDING_MODEL_ID` — Qwen3-Embedding-0.6B (MLX 8-bit quant)
- `MODEL_ID` — the chat model, as a Hub id or a local checkpoint directory:
  Gemma 4 26B-A4B (MLX 3- or 4-bit), Qwen3.5/3.6 (mxfp4)
- `LUMEN_GEMMA4_DIR` — where Gemma 4 weights live when `MODEL_ID` is a Hub id

See each example's module docs for the exact format expected.

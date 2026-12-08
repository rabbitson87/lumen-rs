# lumen-app

Tauri 2.x desktop control plane for the `lumen-server` inference engine. A single-window
card-grid dashboard for model management, quantization settings, server lifecycle, and
live metrics — no chat UI in v1 (chat lives in third-party clients via `/v1/*`).

## Prerequisites

- Rust 1.90+ (Tauri 2.12's minimum; the server alone builds with 1.87+)
- Node.js 22+ and npm
- macOS 14+ on Apple Silicon, for source builds and the release bundle alike
  (the bundle's Metal kernels are compiled for macOS 14 — see
  `docs/release.md`). Linux/Windows untested.
- `cargo install tauri-cli --version "^2"` (the `cargo tauri` subcommand)

## First-time setup

```bash
# 1. Install frontend deps
cd crates/lumen-app/frontend
npm install
cd ..

# 2. Build the inference server (the desktop app spawns this as a subprocess)
cargo build -p lumen-server --release

# 3. Icons are committed under icons/. To replace the brand mark, run
#    `cargo tauri icon <a 1024x1024 PNG>`.
```

## Dev loop

```bash
# From crates/lumen-app/
cargo tauri dev
```

`cargo tauri dev` starts vite on :5173, builds the Rust binary with `cargo run -p lumen-app`,
and opens the native window. Hot-reload works on the Svelte side; Rust changes require a
restart.

## Production bundle (.app + DMG)

```bash
cargo tauri build
```

Outputs land in `target/release/bundle/macos/Lumen.app` and `target/release/bundle/dmg/`.
The bundle is signed ad-hoc (`signingIdentity: "-"` in `tauri.conf.json::bundle.macOS`) and
not notarized. Releases ship that way; users clear the download's quarantine once
(`xattr -dr com.apple.quarantine /Applications/Lumen.app`, see the top-level README). See
[docs/release.md](docs/release.md).

## Architecture

```
┌─ Tauri main process (Rust) ──────────────────────────────────────┐
│  • spawns `lumen-server` as a subprocess via tokio::process     │
│  • streams stdout/stderr → frontend via Tauri events             │
│  • persists config to ~/Library/Application Support/ai.lumen.app │
│  • scans + downloads HF Hub models via hf-hub                    │
└────────────────────────────────────────────────────────────────┘
                       ▲  invoke() / event listen
                       ▼
┌─ Webview (Svelte 5) ────────────────────────────────────────────┐
│  • tabs: Models & Server, Tuning, API, Debug, Language          │
│  • no routing — everything editable in place                    │
└────────────────────────────────────────────────────────────────┘
```

## Server binary resolution

The supervisor looks for `lumen-server` in this order:

1. `config.toml::server_binary_path` (explicit override)
2. Sibling to the running app binary (production .app: `Resources/lumen-server`)
3. `LUMEN_SERVER_BIN` env var
4. `lumen-server` on `$PATH`
5. Workspace target dir (`target/{release,debug}/lumen-server`) — dev fallback

## Config file

Lives at `~/Library/Application Support/ai.lumen.app/config.toml`. Edit manually or via
the UI; the file is rewritten on every UI mutation. The MODELS card's "Download" action
writes weights under `~/models/<owner>--<name>/` by default.

The models the app offers come from the server's catalog
(`lumen-server --catalog`, `crates/lumen-server/src/catalog.rs`); the top-level README
lists them.

## What's not in v1

- Chat UI — deferred. Third-party clients use `/v1/chat/completions` directly.
- KV-cache size in the server metrics (`kv_cache_mb` is not reported).
- Windows / Linux builds.

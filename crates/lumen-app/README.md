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

## Server exits

When the server ends without being stopped from the app, the status shows how
(`server exited unexpectedly: killed by SIGKILL (signal 9): …`) and
`server-exits.log`, beside `config.toml`, gets one record: when, pid, model, how
long it ran, the exit code or signal, and the last 200 lines it printed on stderr
(each cut at 400 characters). The log is restarted past 256 KB, the old one kept as
`server-exits.log.1`. `crates/lumen-app/src/server_exit.rs` holds it.

## Config file

Lives at `~/Library/Application Support/ai.lumen.app/config.toml`. Edit manually or via
the UI; the file is rewritten on every UI mutation. The MODELS card's "Download" action
writes weights under `~/models/<owner>--<name>/` by default.

The models the app offers come from the server's catalog
(`lumen-server --catalog`, `crates/lumen-server/src/catalog.rs`); the top-level README
lists them. A row can be one folder of a repository that holds several builds (its
`subfolder`): the app downloads that folder alone, at the commit the row pins, into the
model's own directory with the files at the top. A gated repository (the OrcaRouter
Inkling 2 build) needs its terms accepted on the Hub and a token: `HF_TOKEN` in the
app's environment, else the file `hf auth login` writes (`~/.cache/huggingface/token`,
or where `HF_TOKEN_PATH` / `HF_HOME` point; read on every request, so a login made while
the app runs counts, and an app opened from Finder finds it). Without them the download
stops with a message that says so. The app logs where its token came from at start,
never the token. A gated row is marked in the picker (`gated` in the catalog, shown as a
lock); selecting it runs `check_model_access`, which sends one `HEAD` of the row's
`config.json` (at the pinned commit and folder) and asks the Hub for the account name, and
the card shows the answer: ready, no login, token not accepted, terms not accepted, no such
file, or Hub unreachable. Download stays off while the check runs and while the answer is no
login, token not accepted or terms not accepted; "no such file" and "unreachable" leave it on,
since the download then reports its own error. The card links to the token page
and the model page and re-checks when the window gets focus again; it never takes a token
from the user. A row can
also carry a `companion`: one file of another repository, at a commit, that the app
downloads into the same directory once the model's own files are in (the abliterated
build takes the oQ4e build's `mtp.safetensors`, the draft head it lacks). A download
whose companion cannot be had has failed and carries no marker; the next click fetches
only what is missing.

## What's not in v1

- Chat UI — deferred. Third-party clients use `/v1/chat/completions` directly.
- KV-cache size in the server metrics (`kv_cache_mb` is not reported).
- Windows / Linux builds.

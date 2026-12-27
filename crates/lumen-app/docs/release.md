# Releasing Lumen

The app ships from **GitHub Releases** with the **Tauri auto-updater** doing the
heavy lifting. Each release atomically updates the `.app` bundle **and** the
sidecar `lumen-server` binary so users can't end up with a UI/server version
mismatch.

## One-time setup (per maintainer machine)

### 1. Generate the signing keypair

The updater verifies every download against an Ed25519 public key embedded in
the app. Generate the keypair once and **keep the private key offline** (it
lives outside the repo; the backup GitHub workflow gets it through a secret).

```bash
cargo install tauri-cli --version "^2"  # if not already installed
# Verify install — should print 2.x.y
cargo tauri --version
# Generate keypair (note: `cargo tauri ...`, not standalone `tauri ...` —
# cargo-tauri is a cargo subcommand, not a top-level binary on PATH).
cargo tauri signer generate -w ~/.tauri/lumen.key
```

This produces:
- `~/.tauri/lumen.key` — **private** key (PEM). Treat like an SSH key.
- `~/.tauri/lumen.key.pub` — public key (base64). Goes into `tauri.conf.json`.

Paste the base64 line from the `.pub` file into
[crates/lumen-app/tauri.conf.json](../tauri.conf.json) →
`plugins.updater.pubkey`, replacing `REPLACE_ME_WITH_GENERATED_ED25519_PUBKEY`.

Commit this — the **public** key in the repo is correct and required for the
auto-updater to validate signatures.

### 2. Store the private key as a GitHub Actions secret

Only the [backup workflow](#backup-the-github-workflow) needs this.

In the GitHub repo: Settings → Secrets and variables → Actions → New secret.

- Name: `TAURI_SIGNING_PRIVATE_KEY`
- Value: the full contents of `~/.tauri/lumen.key`

Also add:
- `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` — if you set a passphrase during generation.

## Cutting a release

Releases are built on a maintainer's Mac and uploaded from there. The GitHub
workflow is a [backup](#backup-the-github-workflow) that has to be started by
hand.

### 1. Bump the version

Three places must agree on the version string, and `Cargo.lock` with them:

```bash
# crates/lumen-app/Cargo.toml         → [package].version = "0.2.0"
# crates/lumen-app/tauri.conf.json    → "version": "0.2.0"
# crates/lumen-app/frontend/package.json → "version": "0.2.0"
cargo update -p lumen-app   # writes the new version into Cargo.lock
```

Commit all four before tagging: the build below uses `--locked`, which stops on
a `Cargo.lock` that still names the old version.

If a config-schema change landed, also bump `CURRENT_SCHEMA_VERSION` in
[`config.rs`](../src/config.rs) and add a migration step.

### 2. Tag, then build from the tag

```bash
git tag v0.2.0
git push origin v0.2.0
```

Build from a fresh clone of that tag, with nothing under your home folder:
the binaries record the paths they were built from, your user name included.
MLX records `$HOME`, panic messages record cargo's home and the clone, and the
standard library records its own source if `rust-src` is installed. A mounted
disk image gives neutral paths. Start in the repository, in a `bash` shell: the
comments below have apostrophes, which an interactive zsh reads as open quotes.

```bash
bash
```

```bash
hdiutil create -size 45g -type SPARSE -fs APFS -volname lumenbuild /tmp/lumenbuild
hdiutil attach -nobrowse /tmp/lumenbuild.sparseimage
git clone --branch v0.2.0 . /Volumes/lumenbuild/repo
cd /Volumes/lumenbuild/repo

export RUSTUP_HOME="$HOME/.rustup" PATH="$HOME/.cargo/bin:$PATH"
export RUSTFLAGS="--remap-path-prefix=$(rustc --print sysroot)/lib/rustlib/src/rust=/rustc/$(rustc -vV | awk '/^commit-hash/{print $2}')"
export HOME=/Volumes/lumenbuild/home CARGO_HOME=/Volumes/lumenbuild/cargo
mkdir -p "$HOME"
```

Then, in the same shell:

```bash
(cd crates/lumen-app/frontend && npm ci)
cd crates/lumen-app

# Build the lumen-server binary for the target triple.
# Apple Silicon only — MLX (mlx-sys) refuses to build on x86_64, so there
# is no Intel Mac target.
TARGET=aarch64-apple-darwin
# The oldest macOS the release supports, for every compiler including the
# `metal` one that builds MLX's kernel library: without it the metallib is
# bound to this machine's SDK version. Must equal
# `bundle.macOS.minimumSystemVersion` in tauri.conf.json (14.0: MLX's own
# minimum; the kernels compile as Metal 3.1, without the M5 NAX kernels, which
# need a 26.2 target).
export MACOSX_DEPLOYMENT_TARGET=14.0
cargo build -p lumen-server --release --locked --target "$TARGET"

# Tauri's sidecar feature requires the binary at a specific name.
mkdir -p binaries
cp ../../target/$TARGET/release/lumen-server \
   binaries/lumen-server-$TARGET

# MLX's kernel library goes in the bundle's Contents/Resources, written out by
# the server so it is exactly the copy it embeds. Skip this and the server
# unpacks it next to itself inside the signed Contents/MacOS, which fails when
# the app runs from its read-only DMG or a translocated copy ("Failed to load
# the default metallib").
binaries/lumen-server-$TARGET --write-metallib binaries/mlx.metallib

# Build the .app bundle. The --config flag injects the sidecar binding and its
# kernel library so the default tauri.conf.json stays clean for `cargo tauri dev`.
cargo tauri build --target "$TARGET" --config '{"bundle":{"externalBin":["binaries/lumen-server"],"resources":{"binaries/mlx.metallib":"mlx.metallib"}}}'
```

The bundle needs an MLX build that looks in `Contents/Resources`
(rabbitson87/mlx `lumen-rs-patches` from 97685a09, carried on by
`lumen-rs-patches-v0.32.5`). mlx-c fetches that branch when `mlx-sys` builds
from scratch, as it does in a fresh clone; a cached older MLX build would still
load the library from the build machine's own path and hide the problem until the
app runs elsewhere.

`createUpdaterArtifacts` is on, so without `TAURI_SIGNING_PRIVATE_KEY` in the
environment the last command exits 1 with "A public key has been found, but no
private key". The bundles are complete by then; only the signature is missing,
and the next step makes it.

Outputs, in `target/$TARGET/release/bundle/`:
- `macos/Lumen.app`
- `macos/Lumen.app.tar.gz`: what the updater downloads
- `dmg/Lumen_0.2.0_aarch64.dmg`

Before going on, search the two binaries in `Lumen.app/Contents/MacOS` for your
user name (`strings … | grep`), and send the bundled server a request or two.

The files to publish go into one folder; the archive takes the name it is
published under:

```bash
mkdir -p /Volumes/lumenbuild/publish
cd /Volumes/lumenbuild/repo/target/$TARGET/release/bundle
cp macos/Lumen.app.tar.gz /Volumes/lumenbuild/publish/Lumen_aarch64.app.tar.gz
cp dmg/Lumen_0.2.0_aarch64.dmg /Volumes/lumenbuild/publish/
```

### 3. Sign the update

In a new terminal, because the one above has another `HOME`:

```bash
cd /Volumes/lumenbuild/publish
cargo tauri signer sign -f ~/.tauri/lumen.key Lumen_aarch64.app.tar.gz
```

It asks for the key's password and writes `Lumen_aarch64.app.tar.gz.sig`. The
remaining steps run in this folder too.

### 4. Generate the update manifest

The Tauri updater fetches a JSON file describing the latest release. For the
GitHub Releases pattern (referenced by `tauri.conf.json::plugins.updater.endpoints`):

```json
{
  "version": "0.2.0",
  "notes": "## 0.2.0 — 2026-06-01\n\n- New ADVANCED card with spec-decoding toggle\n- Fixed: KV cache memory limit not applying on M3 Max",
  "pub_date": "2026-06-01T12:00:00Z",
  "platforms": {
    "darwin-aarch64": {
      "signature": "<contents of Lumen_aarch64.app.tar.gz.sig>",
      "url": "https://github.com/rabbitson87/lumen-rs/releases/download/v0.2.0/Lumen_aarch64.app.tar.gz"
    }
  }
}
```

Save as `latest.json`.

### 5. Publish to GitHub Releases

Write the release notes to `notes.md` first. They start with the install steps,
which the workflow's last step has in full: macOS blocks the first launch (see
[below](#code-signing-and-notarization-none-needed)).

Upload to a draft. `-R` names the repository, since this folder is in none.

```bash
gh release create v0.2.0 -R rabbitson87/lumen-rs --draft --title "Lumen v0.2.0" --notes-file notes.md \
  Lumen_aarch64.app.tar.gz Lumen_aarch64.app.tar.gz.sig \
  Lumen_0.2.0_aarch64.dmg latest.json
```

Look at the draft, then publish it. Publishing is what puts `latest.json` at the
URL the updater reads.

```bash
gh release edit v0.2.0 -R rabbitson87/lumen-rs --draft=false --latest
```

When the release is out, close the shells that are inside the disk image, run
`hdiutil detach /Volumes/lumenbuild` and delete `/tmp/lumenbuild.sparseimage`.

Existing v0.1.0 users will see the new version next time they hit **Update →
Check for updates** in the app (or on next launch once you flip the policy to
auto-check).

## Backup: the GitHub workflow

[`.github/workflows/release.yml`](../../../.github/workflows/release.yml) does
the same on a hosted runner, for when no Mac is at hand. A tag does not start
it: for two releases in a row the job waited for a runner that never came. Start
it on the tag:

```bash
gh workflow run release.yml --ref v0.2.0
```

On a branch it is a trial run and uploads to a draft `vTEST-<sha>` release.
`tauri-action` signs the `.app.tar.gz`, uploads the bundle and its signature to a
draft GitHub Release, and writes `latest.json`.
Publish the draft to expose it at `releases/latest/download/latest.json`, the
URL baked into `tauri.conf.json`. The workflow's comments explain its runner and
toolchain choices (macOS 26 for an SDK that knows MLX's availability guards, the separately
downloaded Metal toolchain, why `mlx-sys` is cleaned first).

### Code signing and notarization: none needed

Releases are built **without an Apple certificate** and are **not
notarized**. The workflow reads no Apple secret, so cutting a release needs
no Apple Developer Program membership: the only secrets it uses are the
updater key (`TAURI_SIGNING_PRIVATE_KEY`, and its password if set) and the
provisioned `GITHUB_TOKEN`. Any `APPLE_*` secrets or a `MACOS_NOTARIZE`
variable left in the repository are ignored and can be deleted.

Why: notarization needs an **active** membership. A lapsed one is what stopped
the v0.12.0 run — `failed to notarize app: Error: HTTP status code: 401.
Invalid credentials` after a successful build and code signature — even though
the Developer ID certificate was still valid.

What users see and do:
- Tauri signs the bundle **ad-hoc** (`signingIdentity: "-"` in
  `tauri.conf.json`). That seals it. A bundle with only the linker's signature
  is reported as **damaged**, with no way to open it.
- macOS blocks the first launch of a downloaded copy. The release notes start
  with the install steps (the workflow's last step writes them onto its draft),
  with the one command that clears the download's quarantine:

  ```sh
  xattr -dr com.apple.quarantine /Applications/Lumen.app
  ```

  Add your own notes to the draft below them before publishing. The command
  also appears in README → Install from a release; a packaging test keeps the
  two the same.
- After that the app opens normally. In-app updates install without the
  command, because the updater's own downloads are not quarantined.
- The install notes are not tauri-action's `releaseBody`: that body becomes
  the `notes` of `latest.json`, which the app shows when it offers an update.

## Config schema migrations

Bump [`CURRENT_SCHEMA_VERSION`](../src/config.rs) and append a step to
`migrate_in_place`:

```rust
while cfg.schema_version < 2 {
    // v1 -> v2: rename `server.api_key: Option<String>` to
    // `server.api_keys: Vec<String>` for multi-key support.
    if let Some(k) = cfg.server.api_key.take() {
        cfg.server.api_keys.push(k);
    }
    cfg.schema_version = 2;
}
```

`load_or_default` automatically writes a `.toml.bak` next to the live config
before running the chain, so a botched migration is recoverable by hand.

## Rollback

If a release introduces a critical regression:

1. Mark the GitHub Release as **draft** (or delete it). This pulls
   `releases/latest/download/latest.json` back to the previous version.
2. Users who haven't auto-updated yet see no notification.
3. Users on the bad version stay on it — the updater never auto-downgrades. The
   recommended path is to cut **v0.2.1** with the fix, not roll back the
   binary.
4. If schema migrations ran on the bad version, the `.toml.bak` is the recovery
   artifact; surface a fix-up command on next release if needed.

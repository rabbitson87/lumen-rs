use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::catalog::{Catalog, Companion};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    /// HF-style id (`Qwen/Qwen2.5-1.5B`) or local-only short name.
    pub id: String,
    /// Absolute path to the model directory.
    pub path: PathBuf,
    /// Total size of weight files in bytes. The expert pack and draft head a Flash-Next
    /// directory gains later are not weights and are left out (see `is_derived_file`).
    pub size_bytes: u64,
    /// `true` if this directory looks like a complete HF snapshot
    /// (`config.json` + at least one `.safetensors`).
    pub ready: bool,
    /// `true` if the model id matches a curated entry in the server-side
    /// catalog. The MODELS card hides unsupported entries by default — the
    /// user can flip a debug toggle to see everything.
    #[serde(default)]
    pub supported: bool,
    #[serde(default)]
    pub supports_batch: Option<bool>,
    /// Catalog label if matched (e.g., "Qwen 2.5 — 1.5B Instruct"). `None`
    /// means unsupported / unknown.
    #[serde(default)]
    pub label: Option<String>,
    /// HF Hub commit SHA recorded when this snapshot was downloaded. `None`
    /// for legacy installs from before v0.1.3 (no SHA was tracked at the time)
    /// and for local-only models without an HF id. Used by `check_model_updates`
    /// to detect when the Hub-side repo has been re-uploaded (same id, new
    /// weights — e.g. `hsng95/gemma-4-26b-a4b-mlx-imatrix3plus-awq` after the imatrix
    /// rebuild). Persisted in a small `.lumen_hub_sha` text file inside the
    /// model directory.
    #[serde(default)]
    pub local_sha: Option<String>,
}

/// Files a model directory gains after download that are not part of its weights: the expert
/// pack the server builds from the shards (68 GB for Flash-Next), its low-bit copies of the
/// experts (`experts.3b64.top.lpack`, 54 GB) and the draft head fetched alongside them. They count
/// against the disk, not against what the model is: this size becomes `LUMEN_WIRED_LIMIT_BYTES`,
/// and a pack would put ~70 GB on a 97 GB model.
fn is_derived_file(name: &str) -> bool {
    matches!(name, "mtp.safetensors" | "mtp.json")
        || (name.starts_with("experts.") && name.ends_with(".lpack"))
}

/// Total size of the model's weight files under `path` (the first four levels), without the
/// derived files above. `follow_links` stays off, so symlinks in HF snapshots aren't counted
/// twice.
fn weights_size_bytes(path: &Path) -> u64 {
    WalkDir::new(path)
        .max_depth(4)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .filter(|e| !e.file_name().to_str().is_some_and(is_derived_file))
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum()
}

/// File where we persist the HF Hub commit SHA at download time. Sits next
/// to `config.json` etc. — small (~40 bytes), purely informational, ignored
/// by every other consumer of the model directory.
pub const SHA_MARKER_FILE: &str = ".lumen_hub_sha";

/// Write the SHA marker. Called by `download()` after all files transfer.
/// Best-effort: a failure here is logged but doesn't abort the install,
/// because the model files are already on disk and usable — we just can't
/// detect future Hub updates.
pub fn write_sha_marker(model_dir: &Path, sha: &str) {
    let marker = model_dir.join(SHA_MARKER_FILE);
    if let Err(e) = std::fs::write(&marker, sha.trim()) {
        eprintln!(
            "lumen-app: could not write {}: {e} (model still usable, just won't detect future updates)",
            marker.display()
        );
    }
}

/// Read the SHA marker if present. Trims whitespace so future formats can
/// add trailing newlines / metadata lines without breaking older readers.
fn read_sha_marker(model_dir: &Path) -> Option<String> {
    std::fs::read_to_string(model_dir.join(SHA_MARKER_FILE))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Scan `models_dir` and return one entry per model-bearing subdirectory.
/// Handles two on-disk layouts:
///
/// 1. **Flat** (README convention `huggingface-cli download --local-dir
///    ~/models/<name>`): the directory `<name>/` contains `config.json` and
///    weight files directly. `id` = `<name>` as-is.
///
/// 2. **HF cache** (default `huggingface-cli download` output, also what
///    hf-hub crate produces): directory is `models--<org>--<repo>/`, with
///    actual files under `snapshots/<commit_sha>/` (symlinks to `blobs/`).
///    `id` = `<org>/<repo>`.
///
/// HuggingFace Hub repo id grammar: `<org>/<repo>` where each segment is
/// `[A-Za-z0-9._-]+`. Rejects empty parts, missing slash, multiple slashes,
/// and any character HF wouldn't accept in a repo URL — notably whitespace
/// (Finder's "Item 2" duplicate convention) which would 401 every update
/// check and never resolve to a real Hub URL.
fn is_valid_hf_repo_id(id: &str) -> bool {
    let mut parts = id.split('/');
    let (Some(org), Some(repo), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !org.is_empty() && !repo.is_empty() && is_hf_segment(org) && is_hf_segment(repo)
}

/// Plain flat (no-org) local-only model directory name. Same character class
/// as an HF segment — no whitespace, no slash. Skips Finder duplicates and
/// scratch dirs that would otherwise surface as bogus model entries.
fn is_valid_flat_id(name: &str) -> bool {
    !name.is_empty() && is_hf_segment(name)
}

fn is_hf_segment(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

/// HuggingFace's default on-disk cache layout, where `hf-hub` (and the
/// `huggingface-cli download` CLI without `--local-dir`) writes downloads.
/// Honours `HF_HOME` if set, falling back to the platform cache dir.
/// Returns `None` only when the platform doesn't expose a cache dir at all,
/// which is exceedingly rare on macOS / Linux.
fn hf_hub_cache_dir() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("HF_HOME") {
        return Some(PathBuf::from(home).join("hub"));
    }
    directories::BaseDirs::new().map(|d| d.cache_dir().join("huggingface").join("hub"))
}

/// Resolve only the selected checkpoint for interactive memory previews.
pub(crate) fn selected_weights_dir(models_dir: &Path, id: &str) -> Option<PathBuf> {
    if !is_valid_hf_repo_id(id) && !is_valid_flat_id(id) {
        return None;
    }
    let flat = local_path_for(models_dir, id);
    let cached = format!("models--{}", id.replace('/', "--"));
    crate::flash_next::weights_dir(&flat)
        .or_else(|| resolve_hf_snapshot(&models_dir.join(&cached)))
        .or_else(|| resolve_hf_snapshot(&hf_hub_cache_dir()?.join(cached)))
}

/// Scan the hf-hub cache directory for entries whose id matches any model
/// in the catalog (chat families OR embeddings). Catalog-bound on purpose:
/// the cache also accumulates unrelated downloads from other tools, and
/// surfacing them in the UI would be noise.
///
/// Returns one [`ModelEntry`] per matched cache entry. Cache layout:
/// `models--<org>--<repo>/snapshots/<sha>/<files>`.
fn scan_hf_hub_cache(cache_dir: &Path, catalog: &Catalog) -> Result<Vec<ModelEntry>> {
    if !cache_dir.exists() {
        return Ok(Vec::new());
    }

    // Build the set of catalog ids we'll surface. Empty catalog = nothing
    // to surface; that's still a valid call (e.g. before the catalog has
    // been refreshed) so we just return early.
    let known_ids: std::collections::HashSet<String> = catalog
        .recommended
        .iter()
        .map(|r| r.id.clone())
        .chain(catalog.embeddings.iter().map(|e| e.id.clone()))
        .collect();
    if known_ids.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    for entry in
        std::fs::read_dir(cache_dir).with_context(|| format!("read_dir {}", cache_dir.display()))?
    {
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(rest) = name.strip_prefix("models--") else {
            continue;
        };
        let id = rest.replacen("--", "/", 1);
        if !is_valid_hf_repo_id(&id) || !known_ids.contains(&id) {
            continue;
        }
        let Some(snap) = resolve_hf_snapshot(&path) else {
            continue;
        };
        let config_present = snap.join("config.json").exists();
        let weight_present = WalkDir::new(&snap)
            .max_depth(2)
            .into_iter()
            .filter_map(|e| e.ok())
            .any(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|ext| ext == "safetensors" || ext == "gguf")
                    .unwrap_or(false)
            });
        let shards_complete = verify_shards_complete(&snap);
        let size_bytes = weights_size_bytes(&path);
        let rec = catalog.find_recommended(&id);
        let local_sha = read_sha_marker(&snap);
        // A launch hands the server this entry's folder, and Qwen4 is read from a flat one only
        // (`scan_local`): the row stays on offer as a download.
        let supported = rec.is_some() && qwen4_layout(&snap).is_none();
        out.push(ModelEntry {
            supports_batch: crate::memory_plan::supports_batch(&snap, rec.map(|r| r.family)),
            id,
            path,
            size_bytes,
            ready: config_present && weight_present && shards_complete,
            supported,
            label: rec.map(|r| r.label.clone()),
            local_sha,
        });
    }
    Ok(out)
}

/// The official BF16 source and locally converted model share a model type.
/// Only the latter has Lumen's split experts and row-addressable embeddings.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Qwen4Layout {
    Converted,
    Unsupported,
}

/// Identify Qwen4 MoE by its checkpoint metadata, independent of the folder name.
pub fn qwen4_layout(dir: &Path) -> Option<Qwen4Layout> {
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    qwen4_config_layout(&config)
}

/// Whether a converted Qwen4 checkpoint carries its image tower (`vision.safetensors` and the
/// config that describes it). The server loads it only under `LUMEN_VISION=1`.
fn qwen4_has_image_tower(dir: &Path) -> bool {
    qwen4_names_an_image_tower(dir) && dir.join("vision.safetensors").is_file()
}

/// Whether the config describes an image tower. The weight index does not list the tower's file, so
/// this is what tells a download that ended before it from a text-only conversion.
fn qwen4_names_an_image_tower(dir: &Path) -> bool {
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|config| config["vision_config"].is_object())
}

pub(crate) fn qwen4_config_layout(config: &serde_json::Value) -> Option<Qwen4Layout> {
    if config["model_type"] != "qwen4_moe" {
        return None;
    }
    let text = &config["text_config"];
    Some(
        if config["lumen_layout"] == "qwen4_moe_affine_v1"
            && config["language_model_only"] == true
            && config["quantization"]["mode"] == "affine"
            && text["model_type"] == "qwen4_moe_text"
            && text["output_gate_type"] == "sigmoid"
            && text["eos_token_id"].is_u64()
        {
            Qwen4Layout::Converted
        } else {
            Qwen4Layout::Unsupported
        },
    )
}

/// `catalog` is consulted to set the `supported` / `label` flags.
///
/// Also scans the hf-hub cache directory (`HF_HOME/hub` or platform default)
/// for entries whose id matches the catalog. Without this, models that were
/// auto-fetched by the server (e.g. the embedding model whose
/// `EMBEDDING_MODEL_ID` is read by `hf-hub`) would never appear in the
/// "downloaded" UI even though they're sitting on disk and live in use.
pub fn scan_local(models_dir: &Path, catalog: &Catalog) -> Result<Vec<ModelEntry>> {
    if !models_dir.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in std::fs::read_dir(models_dir)
        .with_context(|| format!("read_dir {}", models_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        // Skip dotfiles + hf-hub internal dirs.
        if name.starts_with('.') {
            continue;
        }

        let (id, scan_dir) = if let Some(rest) = name.strip_prefix("models--") {
            // hf-hub cache layout: `models--<org>--<repo>/snapshots/<sha>/<files>`
            let id = rest.replacen("--", "/", 1);
            if !is_valid_hf_repo_id(&id) {
                continue;
            }
            let snapshot = resolve_hf_snapshot(&path);
            match snapshot {
                Some(snap) => (id, snap),
                None => continue, // empty / partial cache entry
            }
        } else if name.contains("--") {
            // Lumen flat hf layout: `<org>--<repo>/<files>` — what the
            // in-app downloader (`models::download`) writes. Restore the
            // canonical `<org>/<repo>` id so catalog matching works the
            // same as for hf-hub-style caches.
            let id = name.replacen("--", "/", 1);
            // Strict HF naming check filters Finder duplicates (`… 2`),
            // .DS_Store siblings, and anything else that wouldn't round-trip
            // to a valid Hub URL. Avoids spamming HF API with 401s on the
            // periodic update check.
            if !is_valid_hf_repo_id(&id) {
                continue;
            }
            (id, path.clone())
        } else {
            // Plain flat (README convention, no org prefix in dir name).
            // Skip names with whitespace or other non-HF-id characters —
            // these are almost always Finder duplicates or scratch dirs,
            // never real local-only models.
            if !is_valid_flat_id(&name) {
                continue;
            }
            (name, path.clone())
        };

        let config_present = scan_dir.join("config.json").exists();
        let weight_present = WalkDir::new(&scan_dir)
            .max_depth(2)
            .into_iter()
            .filter_map(|e| e.ok())
            .any(|e| {
                e.path()
                    .extension()
                    .and_then(|x| x.to_str())
                    .map(|ext| ext == "safetensors" || ext == "gguf")
                    .unwrap_or(false)
            });
        // Multi-shard models advertise their shard set in
        // `model.safetensors.index.json`. A snapshot is only "ready" if every
        // listed shard actually exists on disk — otherwise the loader will
        // crash with a missing-tensor error mid-decode. This catches the case
        // where the in-app downloader is killed between shards or the user
        // closes the app before all shards finish.
        let shards_complete = verify_shards_complete(&scan_dir);
        // Size is summed from the original entry path (covers both HF blobs/
        // and flat layout), derived files (expert pack, draft head) excluded.
        let size_bytes = weights_size_bytes(&path);
        let rec = catalog.find_recommended(&id);
        let local_sha = read_sha_marker(&scan_dir);
        let layout = qwen4_layout(&scan_dir);
        let converted = layout == Some(Qwen4Layout::Converted) && scan_dir == path;
        let supported = if layout.is_some() {
            converted
        } else {
            rec.is_some()
        };
        let assets_ready = layout.is_none()
            || (converted
                && [
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "generation_config.json",
                    "chat_template.jinja",
                    "model.safetensors.index.json",
                ]
                .iter()
                .all(|name| scan_dir.join(name).is_file())
                && qwen4_names_an_image_tower(&scan_dir) == qwen4_has_image_tower(&scan_dir));
        out.push(ModelEntry {
            supports_batch: if converted {
                Some(true)
            } else {
                crate::memory_plan::supports_batch(&scan_dir, rec.map(|r| r.family))
            },
            id,
            path,
            size_bytes,
            ready: config_present && weight_present && shards_complete && assets_ready,
            supported,
            label: if let Some(rec) = rec {
                Some(rec.label.clone())
            } else if converted {
                Some(
                    if qwen4_has_image_tower(&scan_dir) {
                        "Qwen4 MoE · Lumen 4-bit (text + image)"
                    } else {
                        "Qwen4 MoE · Lumen 4-bit (text)"
                    }
                    .into(),
                )
            } else {
                None
            },
            local_sha,
        });
    }
    // Merge in hf-hub cache entries that aren't already represented under
    // `models_dir`. id-collisions (rare — would require both layouts to
    // store the same repo) prefer the flat-layout copy because that's
    // what the user explicitly fetched via the UI.
    let seen_ids: std::collections::HashSet<String> = out.iter().map(|e| e.id.clone()).collect();
    if let Some(cache_dir) = hf_hub_cache_dir() {
        for cached in scan_hf_hub_cache(&cache_dir, catalog)? {
            if !seen_ids.contains(&cached.id) {
                out.push(cached);
            }
        }
    }
    // When both layouts exist locally, launch the same flat copy as the
    // memory preview, independent of the filesystem's enumeration order.
    out.sort_by(|a, b| {
        a.id.cmp(&b.id).then_with(|| {
            let flat = local_path_for(models_dir, &a.id);
            (a.path != flat).cmp(&(b.path != flat))
        })
    });
    Ok(out)
}

/// Parse a `.safetensors` file's header and return the EXPECTED total file
/// size in bytes (8-byte length prefix + JSON header + tensor body). Reads
/// ONLY the prefix + header (typically < 1 MB) — the body is never touched.
///
/// safetensors layout:
///   [u64 LE: header_len][JSON header of header_len bytes][raw tensor body]
///
/// The JSON header maps each tensor name to its `data_offsets: [start, end]`
/// **relative to the body start** (i.e. byte 8 + header_len of the file).
/// The body's total length is therefore `max(end over all tensors)`.
///
/// Returns `None` on any I/O / parse error so the caller can fall back to
/// presence-only checks.
fn expected_safetensors_size(path: &Path) -> Option<u64> {
    let (header_len, json) = safetensors_header(path)?;
    let mut max_end = 0;
    for (key, v) in json.as_object()? {
        if key != "__metadata__" {
            let offsets = v.get("data_offsets")?.as_array()?;
            if offsets.len() != 2 {
                return None;
            }
            max_end = max_end.max(offsets[1].as_u64()?);
        }
    }
    (8 + header_len).checked_add(max_end)
}

pub(crate) fn safetensors_header(path: &Path) -> Option<(u64, serde_json::Value)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut header_len_buf = [0u8; 8];
    f.read_exact(&mut header_len_buf).ok()?;
    let header_len = u64::from_le_bytes(header_len_buf);
    // Sanity bounds: real safetensors headers are KB-MB range. Reject
    // anything < 2 (invalid JSON) or > 100 MB (likely truncated /
    // corrupted file producing a bogus length).
    if !(2..=100 * 1024 * 1024).contains(&header_len) {
        return None;
    }
    let mut header_buf = vec![0u8; header_len as usize];
    f.read_exact(&mut header_buf).ok()?;
    Some((header_len, serde_json::from_slice(&header_buf).ok()?))
}

/// Verify every shard referenced by `model.safetensors.index.json` is
/// present on disk AND has the byte length its safetensors header
/// promises. Also rejects any directory that still contains in-progress
/// `*.part` files (the new downloader's atomic-rename sentinel).
///
/// Returns `true` when:
///   - the index exists, parses cleanly, every shard exists, every
///     shard's actual size matches `expected_safetensors_size`, AND no
///     `.part` files linger, OR
///   - no index file is present (single-shard / non-safetensors model
///     — covered by `verify_no_part_files` + the surrounding
///     `weight_present` check), AND no `.part` files linger
///
/// The in-app downloader (see [`download`]) streams shards sequentially.
/// Failure modes this catches:
///   1. Killed BETWEEN shards: later shard files are missing → not
///      ready (also caught by the legacy check this replaces).
///   2. Killed MID shard: previously the truncated 1.8 GB shard was
///      treated as "ready" because the filename existed. Now the
///      header-vs-actual size check rejects it, AND the new
///      `<shard>.part` sidecar makes the in-flight state explicit so
///      a clean re-launch re-downloads.
fn verify_shards_complete(scan_dir: &Path) -> bool {
    if !verify_no_part_files(scan_dir) {
        return false;
    }
    // Filename-pattern check FIRST — covers the case where
    // `model.safetensors.index.json` itself never finished downloading
    // but some shards already landed. Returns Some(false) if shards
    // exist but the `MMMMM` total claims more than are present.
    if let Some(filename_complete) = verify_shard_filename_completeness(scan_dir) {
        if !filename_complete {
            return false;
        }
    }
    let index_path = scan_dir.join("model.safetensors.index.json");
    if !index_path.exists() {
        // Non-sharded: still validate any standalone `model.safetensors`
        // against its own header so a single-file truncation is caught.
        let single = scan_dir.join("model.safetensors");
        if single.exists() {
            return safetensors_size_matches(&single);
        }
        return true;
    }
    let Ok(text) = std::fs::read_to_string(&index_path) else {
        return false;
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let Some(weight_map) = json.get("weight_map").and_then(|v| v.as_object()) else {
        return false;
    };
    let mut shards: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for v in weight_map.values() {
        if let Some(s) = v.as_str() {
            shards.insert(s);
        }
    }
    shards.iter().all(|shard| {
        let path = scan_dir.join(shard);
        path.is_file() && safetensors_size_matches(&path)
    })
}

/// Compare a `.safetensors` file's on-disk size with the size its header
/// promises. Returns `true` when they match exactly, OR when the header
/// can't be parsed (we don't want to false-positive on legitimately
/// unusual / future formats — the loader will catch real corruption).
fn safetensors_size_matches(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let actual = meta.len();
    match expected_safetensors_size(path) {
        Some(expected) => actual == expected,
        // Header unreadable. Could be a truncation so severe it can't
        // even hold an 8-byte length prefix, or a non-safetensors file
        // that happens to be named `.safetensors`. Conservative: only
        // reject when the file is implausibly small (< 1 KB — every
        // real safetensors has at least an 8-byte prefix + a non-empty
        // JSON header that easily exceeds 1 KB for multi-tensor files).
        None => actual >= 1024,
    }
}

/// Reject directories containing any `*.part` file (the new download
/// sentinel — see [`download`]). A `.part` file means a previous
/// download was killed mid-write and the corresponding final file is
/// missing or incomplete.
fn verify_no_part_files(scan_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(scan_dir) else {
        return true; // Don't reject on missing dir — surrounding code handles that.
    };
    for e in entries.flatten() {
        if let Some(name) = e.file_name().to_str() {
            if name.ends_with(".part") {
                return false;
            }
        }
    }
    true
}

/// Catch the failure mode where the downloader was killed BEFORE writing
/// `model.safetensors.index.json` but some shards already landed. Without
/// the index file, `verify_shards_complete` can't tell that shards are
/// missing — but the surviving shards' filenames advertise the total
/// shard count via the canonical HF pattern `model-NNNNN-of-MMMMM.safetensors`.
///
/// This pulls `MMMMM` out of any shard's filename and verifies that all
/// `NNNNN` from 1 to `MMMMM` exist on disk. Returns:
///   - `Some(true)` if a complete shard set is present.
///   - `Some(false)` if shards exist but are missing some sequence
///     numbers (the truncation case).
///   - `None` if NO sharded filenames are present (caller should fall
///     back to single-file checks).
fn verify_shard_filename_completeness(scan_dir: &Path) -> Option<bool> {
    use std::collections::BTreeSet;
    let entries = std::fs::read_dir(scan_dir).ok()?;
    let mut seen_total: Option<u32> = None;
    let mut present_indices: BTreeSet<u32> = BTreeSet::new();
    for e in entries.flatten() {
        let Some(name) = e.file_name().to_str().map(|s| s.to_string()) else {
            continue;
        };
        // Match `model-NNNNN-of-MMMMM.safetensors` (also tolerate
        // 1-6 digit widths since some HF repos pad differently).
        let Some(rest) = name
            .strip_prefix("model-")
            .and_then(|s| s.strip_suffix(".safetensors"))
        else {
            continue;
        };
        let parts: Vec<&str> = rest.splitn(2, "-of-").collect();
        if parts.len() != 2 {
            continue;
        }
        let (Ok(n), Ok(m)) = (parts[0].parse::<u32>(), parts[1].parse::<u32>()) else {
            continue;
        };
        if m == 0 {
            continue;
        }
        match seen_total {
            Some(prev) if prev != m => {
                // Inconsistent `-of-MMMMM` across shards — likely a
                // mix-up. Treat as broken.
                return Some(false);
            }
            _ => seen_total = Some(m),
        }
        present_indices.insert(n);
    }
    let total = seen_total?;
    // HF shard numbering is 1-based, contiguous.
    for i in 1..=total {
        if !present_indices.contains(&i) {
            return Some(false);
        }
    }
    Some(true)
}

/// Locate the active snapshot directory inside an `models--<org>--<repo>/`
/// HF cache entry. Tries `refs/main` first (the canonical pointer), then
/// falls back to the first available `snapshots/*` directory.
pub fn resolve_hf_snapshot(hf_dir: &Path) -> Option<PathBuf> {
    let refs_main = hf_dir.join("refs").join("main");
    if let Ok(sha) = std::fs::read_to_string(&refs_main) {
        let sha = sha.trim();
        if !sha.is_empty() {
            let snap = hf_dir.join("snapshots").join(sha);
            if snap.exists() {
                return Some(snap);
            }
        }
    }
    // Fallback: pick any snapshot subdir.
    std::fs::read_dir(hf_dir.join("snapshots"))
        .ok()?
        .filter_map(|e| e.ok())
        .find(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .map(|e| e.path())
}

/// Resolve a repo id to a local directory under `models_dir`. Mirrors the
/// hf-hub on-disk layout so existing caches are reused.
pub fn local_path_for(models_dir: &Path, repo_id: &str) -> PathBuf {
    let flat = repo_id.replacen('/', "--", 1);
    models_dir.join(flat)
}

/// Where the Hub token in use came from. It never carries the token itself, so it is safe to log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenSource {
    /// An environment variable of this name.
    Env(&'static str),
    /// The file `hf auth login` writes.
    File(PathBuf),
}

/// The environment variables a Hub token is read from, in the order they win.
const TOKEN_ENVS: [&str; 2] = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"];

/// A Hub token is about forty bytes; a file longer than this holds something else.
const TOKEN_FILE_MAX_BYTES: u64 = 512;

/// The file `hf auth login` leaves the active token in, found the way `huggingface_hub` finds
/// it: `HF_TOKEN_PATH`, else `token` in `HF_HOME`, else in `$XDG_CACHE_HOME/huggingface`, else in
/// `~/.cache/huggingface`. A relative path is ignored: an app opened from Finder runs in `/`, so
/// it would name a different file than the shell that set it.
fn token_file(env: &dyn Fn(&str) -> Option<String>, home: Option<&Path>) -> Option<PathBuf> {
    let absolute = |key: &str| {
        env(key)
            .map(|v| PathBuf::from(v.trim()))
            .filter(|p| p.is_absolute())
    };
    if let Some(path) = absolute("HF_TOKEN_PATH") {
        return Some(path);
    }
    let hf_home = absolute("HF_HOME")
        .or_else(|| absolute("XDG_CACHE_HOME").map(|x| x.join("huggingface")))
        .or_else(|| home.map(|h| h.join(".cache").join("huggingface")))?;
    Some(hf_home.join("token"))
}

/// The token in the file at `path`, or `None` when the file is not one: missing, not a regular
/// file, longer than a token, empty, or holding anything but visible ASCII. A file that is not a
/// token is ignored rather than sent: its bytes would break the request header and, with it,
/// every download, public models included.
fn read_token_file(path: &Path) -> Option<String> {
    use std::io::Read;
    // A named pipe would block the open; only a regular file is read.
    if !std::fs::metadata(path).ok()?.is_file() {
        return None;
    }
    let mut raw = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(TOKEN_FILE_MAX_BYTES + 1)
        .read_to_string(&mut raw)
        .ok()?;
    let token = raw.trim();
    let fits = token.len() as u64 <= TOKEN_FILE_MAX_BYTES;
    (fits && !token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()))
        .then(|| token.to_owned())
}

/// The Hub token, and where it came from, for an environment and a home directory: a variable
/// of [`TOKEN_ENVS`] first (a blank one counts as unset), else the file `hf auth login` wrote.
fn hub_token_from(
    env: &dyn Fn(&str) -> Option<String>,
    home: Option<&Path>,
) -> Option<(String, TokenSource)> {
    for name in TOKEN_ENVS {
        if let Some(token) = env(name)
            .map(|t| t.trim().to_owned())
            .filter(|t| !t.is_empty())
        {
            return Some((token, TokenSource::Env(name)));
        }
    }
    let path = token_file(env, home)?;
    read_token_file(&path).map(|token| (token, TokenSource::File(path)))
}

/// The token the app sends to the Hub, and where it came from; `None` when there is none.
///
/// Read on every call, so a login made while the app runs applies to the next request. An app
/// opened from Finder has none of a shell's variables, which is why the file counts.
pub fn hub_token() -> Option<(String, TokenSource)> {
    let home = directories::UserDirs::new().map(|d| d.home_dir().to_path_buf());
    hub_token_from(&|key| std::env::var(key).ok(), home.as_deref())
}

/// Build a `reqwest::Client` configured for HuggingFace Hub calls.
///
/// Attaches `Authorization: Bearer <token>` automatically when [`hub_token`] finds one: the
/// `HF_TOKEN` variable (what `huggingface_hub` reads; preferred), the legacy
/// `HUGGING_FACE_HUB_TOKEN`, or the file `hf auth login` writes. The header is marked sensitive,
/// and `reqwest` drops it when a redirect leaves the host (the Hub sends large files to its CDN).
///
/// Without a token the client behaves identically to before — anonymous
/// access works for any non-gated repo.
///
/// Single source of truth so `fetch_hub_sha`, `download`, and the
/// periodic `check_model_updates` path all auth-up consistently. Adding a
/// new HTTP call site? Use this builder, don't roll your own.
pub fn hf_client(timeout: Option<std::time::Duration>) -> Result<reqwest::Client> {
    hf_client_with(hub_token().map(|(token, _)| token).as_deref(), timeout)
}

/// [`hf_client`] with the token given instead of looked up.
fn hf_client_with(
    token: Option<&str>,
    timeout: Option<std::time::Duration>,
) -> Result<reqwest::Client> {
    let mut builder =
        reqwest::Client::builder().user_agent(concat!("lumen-app/", env!("CARGO_PKG_VERSION")));
    if let Some(d) = timeout {
        builder = builder.timeout(d);
    }
    if let Some(t) = token {
        use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
        let mut headers = HeaderMap::new();
        let mut val = HeaderValue::try_from(format!("Bearer {t}"))
            .context("invalid Hub token — must be ASCII (no newline / non-printable bytes)")?;
        val.set_sensitive(true);
        headers.insert(AUTHORIZATION, val);
        builder = builder.default_headers(headers);
    }
    builder.build().context("init hf http client")
}

/// Whether this machine's Hugging Face login may download a repository, from how the Hub answers
/// a request for one of its files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessState {
    /// The Hub let the request through.
    Allowed,
    /// The Hub asked for a login and the app has no token.
    NoToken,
    /// The app sent a token and the Hub did not accept it: revoked, expired or mistyped.
    InvalidToken,
    /// The token is good, and the account has not accepted the repository's terms (or the
    /// publisher has not approved the request yet).
    TermsNotAccepted,
    /// The Hub has no such repository or file for this login.
    NotFound,
    /// The Hub did not answer, or answered with an error of its own.
    Unreachable,
}

/// What the app can say about the login before it starts a download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HubAccess {
    pub state: AccessState,
    /// The account the token belongs to, when the Hub could be asked.
    pub account: Option<String>,
    /// Where the token came from: a variable's name, or the file's path. Never the token.
    pub token_source: Option<String>,
}

/// What a request's status says about the login. `None` is a request that got no answer.
fn access_state(status: Option<reqwest::StatusCode>, has_token: bool) -> AccessState {
    use reqwest::StatusCode as S;
    match status {
        None => AccessState::Unreachable,
        Some(s) if s.is_success() => AccessState::Allowed,
        // An anonymous request is told to log in either way.
        Some(S::UNAUTHORIZED | S::FORBIDDEN) if !has_token => AccessState::NoToken,
        Some(S::UNAUTHORIZED) => AccessState::InvalidToken,
        Some(S::FORBIDDEN) => AccessState::TermsNotAccepted,
        Some(S::NOT_FOUND) => AccessState::NotFound,
        Some(_) => AccessState::Unreachable,
    }
}

/// Ask the Hub, at `hub`, whether the login `client` carries may download `repo_id`: a `HEAD` of
/// its `config.json` (every model has one) at the commit and folder the download would read, and
/// the account the token belongs to. `source` is where that token came from, for the answer.
async fn hub_access_from(
    client: &reqwest::Client,
    hub: &str,
    repo_id: &str,
    revision: Option<&str>,
    subfolder: Option<&str>,
    source: Option<&TokenSource>,
) -> HubAccess {
    let url = resolve_url(hub, repo_id, revision, subfolder, "config.json");
    let status = client.head(&url).send().await.ok().map(|r| r.status());
    let account = match source {
        Some(_) => hub_account(client, hub).await,
        None => None,
    };
    HubAccess {
        state: access_state(status, source.is_some()),
        account,
        token_source: source.map(|s| match s {
            TokenSource::Env(name) => (*name).to_owned(),
            TokenSource::File(path) => path.display().to_string(),
        }),
    }
}

/// The account name of the token `client` carries, or `None` when the Hub does not say.
async fn hub_account(client: &reqwest::Client, hub: &str) -> Option<String> {
    let resp = client
        .get(format!("{hub}/api/whoami-v2"))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let body: serde_json::Value = resp.json().await.ok()?;
    Some(body.get("name")?.as_str()?.to_owned())
}

/// [`hub_access_from`] on the real Hub, with the login this machine has (see [`hub_token`]).
/// Short timeout: a screen waits on it.
pub async fn check_access(
    repo_id: &str,
    revision: Option<&str>,
    subfolder: Option<&str>,
) -> Result<HubAccess> {
    let token = hub_token();
    let client = hf_client_with(
        token.as_ref().map(|(t, _)| t.as_str()),
        Some(std::time::Duration::from_secs(8)),
    )?;
    let source = token.map(|(_, source)| source);
    Ok(hub_access_from(&client, HUB, repo_id, revision, subfolder, source.as_ref()).await)
}

/// Latest commit SHA for the `main` branch of an HF Hub repo. Used to detect
/// "same repo id, new weights" the way `hsng95/gemma-4-26b-a4b-mlx-imatrix3plus-awq` was
/// rebuilt in v0.1.3 — the old broken-3bit and the new imatrix mixed-precision
/// build live at the same id, so byte-for-byte comparison would require
/// re-downloading.  The Hub commit SHA is the single 40-char string that
/// changes on every weight rebuild and is cheap to query (one HTTPS call).
///
/// API: `GET https://huggingface.co/api/models/<repo_id>` → JSON with `sha`.
/// Falls back to `None` on any error (offline, repo gone, etc.) — the caller
/// treats unknown remote SHA as "can't determine update status, allow use".
pub async fn fetch_hub_sha(client: &reqwest::Client, repo_id: &str) -> Result<String> {
    let url = format!("https://huggingface.co/api/models/{repo_id}");
    let resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("GET {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(anyhow::anyhow!("HF API for {repo_id}: HTTP {status}"));
    }
    let body: serde_json::Value = resp
        .json()
        .await
        .with_context(|| format!("parse HF API json for {repo_id}"))?;
    body.get("sha")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("HF API for {repo_id} missing sha field"))
}

/// Result of an update check for a single model. `needs_update` is true iff
/// both the local SHA and the remote SHA are known AND they differ.  When
/// either is unknown (legacy install / offline) we report `needs_update: false`
/// — silent, don't block the user.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateStatus {
    pub repo_id: String,
    pub local_sha: Option<String>,
    pub remote_sha: Option<String>,
    pub needs_update: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub repo_id: String,
    pub file: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub done: bool,
}

/// Download a HF repo via plain HTTPS (no `hf-hub` crate, no external CLI).
/// Files land under `models_dir/<org>--<repo>/<file>` — the flat layout
/// `scan_local()` already understands.
///
/// Streams one file at a time, emitting `DownloadProgress` per chunk so the
/// frontend can render a progress bar. Multi-shard repos (Gemma-4, MoE,
/// 3B+ Qwen) are handled by probing `model.safetensors.index.json` and
/// enumerating every shard listed in `weight_map`. Single-file repos
/// (Qwen 0.5B/1.5B) fall through to plain `model.safetensors`.
///
/// HF resolve URL pattern:
///   `https://huggingface.co/<repo_id>/resolve/<revision>/<file>`
/// 302-redirects to the LFS storage for large files. `reqwest` follows
/// redirects by default (up to 10 hops). `revision` is the commit a catalog row
/// pins the repo to, else `main`. `subfolder` is the folder of the repo that is the
/// model when the repo holds several builds side by side: its files are fetched
/// from there and land at the top of the model's own directory. `companion` is a file at a
/// commit that belongs with the model but is not in its weight index (a draft head of another
/// repository, the image tower of the model's own): it lands in the same directory once the
/// model's own files are in, and a download without it is not done.
pub async fn download(
    models_dir: &Path,
    repo_id: &str,
    revision: Option<&str>,
    subfolder: Option<&str>,
    companion: Option<&Companion>,
    files: Option<Vec<String>>,
    tx: tokio::sync::mpsc::Sender<DownloadProgress>,
) -> Result<PathBuf> {
    let main = Source {
        hub: HUB,
        repo_id,
        revision,
        subfolder,
    };
    let client = hf_client(None).context("init hf http client for download")?;
    download_from(&client, models_dir, &main, companion, files, tx).await
}

/// [`download`] from `main`, on whatever server `main.hub` is, with `client`.
async fn download_from(
    client: &reqwest::Client,
    models_dir: &Path,
    main: &Source<'_>,
    companion: Option<&Companion>,
    files: Option<Vec<String>>,
    tx: tokio::sync::mpsc::Sender<DownloadProgress>,
) -> Result<PathBuf> {
    let Source {
        repo_id,
        revision,
        subfolder,
        ..
    } = *main;
    let _awake = StayAwake::hold();

    let target = local_path_for(models_dir, repo_id);
    // The model's own folder is made only once the download fits: an empty one left by a refusal
    // would list as an incomplete model.
    std::fs::create_dir_all(models_dir)
        .with_context(|| format!("create_dir_all {}", models_dir.display()))?;

    let url_of = |file: &str| resolve_url(main.hub, repo_id, revision, subfolder, file);

    // Resolve file list: caller-supplied OR probe repo for standard layout.
    let files = match files {
        Some(f) => f,
        None => {
            let mut list: Vec<String> = vec![
                "config.json".into(),
                "tokenizer.json".into(),
                "tokenizer.model".into(),
                "tokenizer_config.json".into(),
                "special_tokens_map.json".into(),
                "added_tokens.json".into(),
                "generation_config.json".into(),
                "chat_template.jinja".into(),
                "preprocessor_config.json".into(),
            ];

            // Probe for sharded weights.
            let idx_url = url_of("model.safetensors.index.json");
            let idx_resp = client
                .get(&idx_url)
                .send()
                .await
                .with_context(|| format!("probe index for {repo_id}"))?;
            if idx_resp.status().is_success() {
                list.push("model.safetensors.index.json".into());
                let idx_text = idx_resp.text().await.context("read index body")?;
                let v: serde_json::Value =
                    serde_json::from_str(&idx_text).context("parse safetensors index")?;
                if let Some(wm) = v.get("weight_map").and_then(|w| w.as_object()) {
                    let mut shards = std::collections::BTreeSet::new();
                    for (_k, vv) in wm {
                        if let Some(s) = vv.as_str() {
                            shards.insert(s.to_string());
                        }
                    }
                    list.extend(shards);
                }
            } else if idx_resp.status() == reqwest::StatusCode::NOT_FOUND {
                // Single-file repo — fall through to plain `model.safetensors`.
                list.push("model.safetensors".into());
            } else if let Some(refusal) = hub_refusal(idx_resp.status(), repo_id) {
                return Err(refusal);
            } else {
                return Err(anyhow::anyhow!(
                    "probe safetensors index for {repo_id}: HTTP {}",
                    idx_resp.status()
                ));
            }
            list
        }
    };

    // Refuse a download the volume cannot hold before the first byte, not at the shard that fills
    // the disk an hour in. A leftover `.part` restarts from zero anyway, so its space counts as
    // free. When the Hub does not list sizes (offline, an API change) the download goes ahead.
    let extra = match companion {
        Some(c) => {
            let src = Source {
                hub: main.hub,
                repo_id: &c.repo,
                revision: Some(&c.revision),
                subfolder: None,
            };
            let sizes = remote_sizes(client, &src).await;
            Some((src, vec![c.file.clone()], sizes))
        }
        None => None,
    };
    for file in files.iter().chain(extra.iter().flat_map(|(_, f, _)| f)) {
        let _ = std::fs::remove_file(target.join(format!("{file}.part")));
    }
    let sizes = remote_sizes(client, main).await;
    if let Some(sizes) = &sizes {
        let companion_need = extra.as_ref().map_or(0, |(_, f, s)| {
            s.as_ref().map_or(0, |s| bytes_to_fetch(&target, f, s))
        });
        check_fits(
            repo_id,
            bytes_to_fetch(&target, &files, sizes) + companion_need,
            crate::doctor::statvfs_free(models_dir),
        )?;
    }
    std::fs::create_dir_all(&target)
        .with_context(|| format!("create_dir_all {}", target.display()))?;

    fetch_files(client, main, &target, repo_id, &files, sizes.as_ref(), &tx).await?;
    if let Some((src, files, sizes)) = &extra {
        fetch_companion(client, src, files, &target, repo_id, sizes.as_ref(), &tx).await?;
    }

    // Stamp the HF Hub commit SHA so future revision checks can detect when
    // the same repo id has been re-uploaded with different weights.  Best-
    // effort — `fetch_hub_sha` failure (offline finish, transient 5xx) just
    // skips the marker; the model is still usable, the user just won't see
    // an Update notification if the repo changes later. A pinned download
    // is that commit's files, so the pin is the marker.
    if let Some(pin) = revision {
        write_sha_marker(&target, pin);
        return Ok(target);
    }
    match fetch_hub_sha(client, repo_id).await {
        Ok(sha) => write_sha_marker(&target, &sha),
        Err(e) => eprintln!(
            "lumen-app: could not fetch HF Hub SHA for {repo_id} post-download: {e} \
             (download succeeded; future update detection disabled for this install)"
        ),
    }

    Ok(target)
}

/// Where files of a download come from: a repository at a commit (`main` when `revision` is
/// `None`), inside `subfolder` when the model is one folder of it.
struct Source<'a> {
    /// The server the repository is on: the Hub, or a local one in the tests.
    hub: &'a str,
    repo_id: &'a str,
    revision: Option<&'a str>,
    subfolder: Option<&'a str>,
}

/// Fetches `files` of `src` into `target`, one at a time, into `.part` files promoted when whole.
/// A file already there at the size the Hub lists is kept. `progress_id` names the model in the
/// progress events: a companion's bytes count for the model they belong to.
async fn fetch_files(
    client: &reqwest::Client,
    src: &Source<'_>,
    target: &Path,
    progress_id: &str,
    files: &[String],
    sizes: Option<&std::collections::HashMap<String, u64>>,
    tx: &tokio::sync::mpsc::Sender<DownloadProgress>,
) -> Result<()> {
    for file in files {
        let url = resolve_url(src.hub, src.repo_id, src.revision, src.subfolder, file);
        let dest = target.join(file);
        let part = target.join(format!("{file}.part"));

        // Skip the network round-trip only when the destination file
        // ALREADY exists at its full advertised size. Truncated files
        // (downloader killed mid-write before .part rename existed)
        // are detected here by HEAD-ing the remote size and comparing
        // — mismatched local size triggers re-download.
        if let Ok(meta) = std::fs::metadata(&dest) {
            if meta.len() > 0 {
                // The Hub's listing sizes the file; a HEAD only when it does not.
                let expected = match sizes.and_then(|s| s.get(file)) {
                    Some(&n) => Some(n),
                    None => {
                        let head = client
                            .head(&url)
                            .send()
                            .await
                            .with_context(|| format!("HEAD {url}"))?;
                        header_length(head.headers())
                    }
                };
                let local_ok = match expected {
                    Some(n) => meta.len() == n,
                    // HEAD didn't report size (rare on HF) — fall back to
                    // safetensors header self-check for known shard files.
                    None => {
                        if file.ends_with(".safetensors") {
                            safetensors_size_matches(&dest)
                        } else {
                            true
                        }
                    }
                };
                if local_ok {
                    let _ = tx
                        .send(DownloadProgress {
                            repo_id: progress_id.into(),
                            file: file.clone(),
                            downloaded_bytes: meta.len(),
                            total_bytes: Some(meta.len()),
                            done: true,
                        })
                        .await;
                    continue;
                }
                // Truncated — drop the bogus file so the loop below
                // can re-fetch from scratch.
                eprintln!(
                    "[lumen-app] {} is {} bytes but remote reports {} — re-downloading",
                    dest.display(),
                    meta.len(),
                    expected
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "?".into()),
                );
                let _ = std::fs::remove_file(&dest);
            }
        }

        // Clean up any stale `.part` from a prior killed run so we
        // restart from byte 0. (Real Range/resume support is a later
        // enhancement — for now, the safer simpler thing is to throw
        // away the partial bytes and re-download cleanly.)
        let _ = std::fs::remove_file(&part);

        let _ = tx
            .send(DownloadProgress {
                repo_id: progress_id.into(),
                file: file.clone(),
                downloaded_bytes: 0,
                total_bytes: None,
                done: false,
            })
            .await;

        let resp = client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("GET {url}"))?;
        let status = resp.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            // File not present in this repo — skip silently. Common for the
            // optional metadata files in the default list.
            continue;
        }
        if let Some(refusal) = hub_refusal(status, src.repo_id) {
            // The refused file was the first one: an empty folder would list as an incomplete
            // model. `remove_dir` only takes a folder with nothing in it.
            let _ = std::fs::remove_dir(target);
            return Err(refusal);
        }
        let mut resp = resp
            .error_for_status()
            .with_context(|| format!("GET {url}"))?;
        let total = resp.content_length();

        let mut file_w = tokio::fs::File::create(&part)
            .await
            .with_context(|| format!("create {}", part.display()))?;
        let mut downloaded: u64 = 0;
        let mut last_emit: u64 = 0;
        while let Some(chunk) = resp
            .chunk()
            .await
            .with_context(|| format!("read chunk from {url}"))?
        {
            use tokio::io::AsyncWriteExt;
            file_w
                .write_all(&chunk)
                .await
                .with_context(|| format!("write {}", part.display()))?;
            downloaded += chunk.len() as u64;
            // Throttle progress events to every ~512 KB so the frontend isn't
            // flooded on large shards (5+ GB).
            if downloaded - last_emit >= 512 * 1024 {
                let _ = tx
                    .send(DownloadProgress {
                        repo_id: progress_id.into(),
                        file: file.clone(),
                        downloaded_bytes: downloaded,
                        total_bytes: total,
                        done: false,
                    })
                    .await;
                last_emit = downloaded;
            }
        }
        use tokio::io::AsyncWriteExt;
        file_w
            .flush()
            .await
            .with_context(|| format!("flush {}", part.display()))?;
        // Drop the handle BEFORE the rename so Windows-style locks
        // (no-op on macOS / Linux but cheap insurance) don't bite.
        drop(file_w);

        // Post-write sanity: if the server told us the content length,
        // verify the bytes on disk match before promoting to the final
        // name. A short read (server dropped connection silently) gets
        // surfaced here instead of leaking a truncated file under the
        // canonical name.
        if let Some(expected) = total {
            if downloaded != expected {
                let _ = std::fs::remove_file(&part);
                return Err(anyhow::anyhow!(
                    "short read for {file}: got {downloaded} bytes, expected {expected}"
                ));
            }
        }

        // Atomic promotion: `.part` → final filename. On any sane FS
        // (HFS+ / APFS / ext4) this is a single inode rename, so a
        // crash between flush and rename leaves the `.part` for the
        // scan to detect — never a half-named final file.
        std::fs::rename(&part, &dest)
            .with_context(|| format!("rename {} -> {}", part.display(), dest.display()))?;

        let _ = tx
            .send(DownloadProgress {
                repo_id: progress_id.into(),
                file: file.clone(),
                downloaded_bytes: downloaded,
                total_bytes: total.or(Some(downloaded)),
                done: true,
            })
            .await;
    }
    Ok(())
}

/// Fetches the files outside a model's weight index that belong with it (`fetch_files`). A file the
/// Hub does not have at that commit is skipped by the loop, as the optional metadata files of a
/// model are; a companion is not optional.
async fn fetch_companion(
    client: &reqwest::Client,
    src: &Source<'_>,
    files: &[String],
    target: &Path,
    progress_id: &str,
    sizes: Option<&std::collections::HashMap<String, u64>>,
    tx: &tokio::sync::mpsc::Sender<DownloadProgress>,
) -> Result<()> {
    fetch_files(client, src, target, progress_id, files, sizes, tx).await?;
    for file in files {
        anyhow::ensure!(
            target.join(file).is_file(),
            "{} has no {file} at commit {}",
            src.repo_id,
            src.revision.unwrap_or("main")
        );
    }
    Ok(())
}

/// Keeps the Mac from idle-sleeping while it lives: a sleep drops the connection, and the file
/// in flight (a 10 GB shard for Flash-Next) starts over. `caffeinate -w` also lets go when the
/// app exits first. Where there is no `caffeinate` it holds nothing.
struct StayAwake(Option<std::process::Child>);

impl StayAwake {
    fn hold() -> Self {
        use std::process::{Command, Stdio};
        let child = Command::new("/usr/bin/caffeinate")
            .args(["-i", "-w", &std::process::id().to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok();
        Self(child)
    }
}

impl Drop for StayAwake {
    fn drop(&mut self) {
        if let Some(child) = &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// The `Content-Length` header's value. Not `Response::content_length`, which for a HEAD response
/// reports the empty body instead.
fn header_length(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

/// What a download leaves free on the volume, for the system and the app's own files.
const DOWNLOAD_HEADROOM_BYTES: u64 = 2_000_000_000;

/// The size of each file at the top of `src` (of its `subfolder`, when the model is one) at its
/// commit, from the Hub's tree listing, keyed by the name the file has inside the model. `None`
/// when the Hub does not answer with one.
async fn remote_sizes(
    client: &reqwest::Client,
    src: &Source<'_>,
) -> Option<std::collections::HashMap<String, u64>> {
    let Source {
        hub,
        repo_id,
        revision,
        subfolder,
    } = *src;
    let rev = revision.unwrap_or("main");
    let at = subfolder.map_or_else(String::new, |f| format!("/{f}"));
    let url = format!("{hub}/api/models/{repo_id}/tree/{rev}{at}");
    let resp = client
        .get(&url)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let entries: Vec<serde_json::Value> = resp.json().await.ok()?;
    Some(sizes_in_folder(&entries, subfolder))
}

/// The file sizes of a Hub tree listing, each under its name inside `subfolder` (the listing names
/// them from the repository's root).
fn sizes_in_folder(
    entries: &[serde_json::Value],
    subfolder: Option<&str>,
) -> std::collections::HashMap<String, u64> {
    let prefix = subfolder.map(|f| format!("{f}/"));
    entries
        .iter()
        .filter_map(|e| {
            let path = e.get("path")?.as_str()?;
            let name = match &prefix {
                Some(p) => path.strip_prefix(p.as_str())?,
                None => path,
            };
            Some((name.to_owned(), e.get("size")?.as_u64()?))
        })
        .collect()
}

/// What to tell the user when the Hub refuses a download for want of a login: the repository is
/// gated or private, and the app attaches the token of `HF_TOKEN`, or of the file `hf auth login`
/// writes, when it has one.
fn hub_refusal(status: reqwest::StatusCode, repo_id: &str) -> Option<anyhow::Error> {
    matches!(
        status,
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
    )
    .then(|| {
        anyhow::anyhow!(
            "the Hub refused the download of {repo_id} (HTTP {status}): the repository is gated or \
             private. Accept its terms at https://huggingface.co/{repo_id} with your account, then \
             log in with `hf auth login` (the app reads the token file it writes) or start the app \
             with that account's token in HF_TOKEN"
        )
    })
}

/// The bytes a download of `files` into `target` still has to fetch: each file the Hub sizes,
/// except those already on disk at that size (the loop skips them).
fn bytes_to_fetch(
    target: &Path,
    files: &[String],
    sizes: &std::collections::HashMap<String, u64>,
) -> u64 {
    files
        .iter()
        .filter_map(|f| {
            let size = *sizes.get(f)?;
            let have = std::fs::metadata(target.join(f)).map(|m| m.len()).ok();
            (have != Some(size)).then_some(size)
        })
        .sum()
}

/// `Err` when `need` bytes and the headroom do not fit in `free`; `Ok` when they do or `free` is
/// unknown.
fn check_fits(repo_id: &str, need: u64, free: Option<u64>) -> Result<()> {
    match free {
        Some(free) if need.saturating_add(DOWNLOAD_HEADROOM_BYTES) > free => Err(anyhow::anyhow!(
            "{repo_id} needs {:.1} GB more disk and {:.1} GB is free: free up {:.1} GB and \
                 download again",
            need as f64 / 1e9,
            free as f64 / 1e9,
            (need + DOWNLOAD_HEADROOM_BYTES - free) as f64 / 1e9
        )),
        _ => Ok(()),
    }
}

/// The server of the Hub.
const HUB: &str = "https://huggingface.co";

/// The URL of `file` in `repo_id` at `revision` (`main` when the catalog pins none) on the server
/// `hub`, inside `subfolder` when the model is one folder of the repository.
fn resolve_url(
    hub: &str,
    repo_id: &str,
    revision: Option<&str>,
    subfolder: Option<&str>,
    file: &str,
) -> String {
    let rev = revision.unwrap_or("main");
    match subfolder {
        Some(folder) => format!("{hub}/{repo_id}/resolve/{rev}/{folder}/{file}"),
        None => format!("{hub}/{repo_id}/resolve/{rev}/{file}"),
    }
}

pub async fn delete(models_dir: &Path, repo_id: &str) -> Result<()> {
    let target = local_path_for(models_dir, repo_id);
    if target.exists() {
        std::fs::remove_dir_all(&target)
            .with_context(|| format!("remove_dir_all {}", target.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmpdir(name: &str) -> PathBuf {
        let p =
            std::env::temp_dir().join(format!("lumen-models-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_index(dir: &Path, shards: &[&str]) {
        let map: serde_json::Map<String, serde_json::Value> = shards
            .iter()
            .enumerate()
            .map(|(i, s)| {
                (
                    format!("tensor.{i}"),
                    serde_json::Value::String((*s).to_string()),
                )
            })
            .collect();
        let json = serde_json::json!({ "metadata": {}, "weight_map": map });
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string(&json).unwrap(),
        )
        .unwrap();
    }

    /// A well-formed shard: the header and the body agree.
    fn write_safetensors(path: &Path, body_len: u64) {
        write_truncated_safetensors(path, body_len, body_len);
    }

    /// Write a syntactically-valid (but tiny) safetensors file whose
    /// header advertises an `advertised_body`-byte body and which carries
    /// `actual_body` bytes of it. Used to fabricate both "well-formed" and
    /// "truncated" shards in tests without pulling in the real
    /// `safetensors` crate.
    fn write_truncated_safetensors(path: &Path, advertised_body: u64, actual_body: u64) {
        let header_json = format!(
            "{{\"t\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
            advertised_body / 4,
            advertised_body,
        );
        let header_bytes = header_json.as_bytes();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(header_bytes).unwrap();
        f.write_all(&vec![0u8; actual_body as usize]).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_download_keeps_the_mac_awake_until_it_ends() {
        let mut awake = StayAwake::hold();
        let child = awake.0.as_mut().expect("caffeinate starts");
        let pid = child.id();
        assert!(
            child.try_wait().unwrap().is_none(),
            "caffeinate exited early"
        );
        drop(awake);
        // Reaped by the drop: the pid no longer names a process of ours.
        assert_ne!(unsafe { libc::kill(pid as i32, 0) }, 0);
    }

    #[test]
    fn a_download_counts_only_what_it_still_has_to_fetch() {
        let dir = tmpdir("fits");
        std::fs::write(dir.join("done.safetensors"), vec![0u8; 100]).unwrap();
        std::fs::write(dir.join("short.safetensors"), vec![0u8; 10]).unwrap();
        let sizes: std::collections::HashMap<String, u64> = [
            ("done.safetensors", 100),
            ("short.safetensors", 300),
            ("missing.safetensors", 5_000),
        ]
        .into_iter()
        .map(|(f, n)| (f.to_owned(), n))
        .collect();
        let files: Vec<String> = [
            "done.safetensors",
            "short.safetensors",
            "missing.safetensors",
            "unlisted.json",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        // The complete file is skipped, the short one is fetched again in full, the one the
        // Hub does not size counts nothing.
        assert_eq!(bytes_to_fetch(&dir, &files, &sizes), 300 + 5_000);
    }

    #[test]
    fn a_download_that_does_not_fit_is_refused_with_the_numbers() {
        let gb = 1_000_000_000u64;
        assert!(check_fits("org/repo", 100 * gb, Some(103 * gb)).is_ok());
        let err = check_fits("org/repo", 106 * gb, Some(29 * gb))
            .unwrap_err()
            .to_string();
        assert!(err.contains("needs 106.0 GB"), "{err}");
        assert!(err.contains("29.0 GB is free"), "{err}");
        assert!(err.contains("free up 79.0 GB"), "{err}");
        // The headroom is part of the need.
        assert!(check_fits("org/repo", 100 * gb, Some(101 * gb)).is_err());
        assert!(check_fits("org/repo", 106 * gb, None).is_ok());
    }

    /// A file already on disk is skipped only if its size matches the remote one. reqwest reports
    /// a HEAD response's `content_length()` from the (empty) body, not the header, so the size
    /// has to come from the header: otherwise every complete file is fetched again.
    #[tokio::test]
    async fn a_head_reports_the_remote_size_from_its_header() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).unwrap();
            sock.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 10131671103\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        });
        let client = reqwest::Client::new();
        let head = client
            .head(format!("http://{addr}/model-00001.safetensors"))
            .send()
            .await
            .unwrap();
        assert_eq!(header_length(head.headers()), Some(10_131_671_103));
        server.join().unwrap();
    }

    #[test]
    fn a_pinned_download_reads_that_commit() {
        assert_eq!(
            resolve_url(
                HUB,
                "org/repo",
                Some("b2c422f3"),
                None,
                "model-00001.safetensors"
            ),
            "https://huggingface.co/org/repo/resolve/b2c422f3/model-00001.safetensors"
        );
        assert_eq!(
            resolve_url(HUB, "org/repo", None, None, "config.json"),
            "https://huggingface.co/org/repo/resolve/main/config.json"
        );
    }

    /// A model that is one folder of a repository is fetched from that folder, and its files'
    /// sizes are looked up under the names they have inside it.
    #[test]
    fn a_folder_of_a_repository_is_fetched_from_its_folder() {
        assert_eq!(
            resolve_url(
                HUB,
                "org/repo",
                Some("b2c422f3"),
                Some("Model-16GB"),
                "config.json"
            ),
            "https://huggingface.co/org/repo/resolve/b2c422f3/Model-16GB/config.json"
        );
        let listing: Vec<serde_json::Value> = serde_json::from_str(
            r#"[
                {"type": "file", "path": "Model-16GB/config.json", "size": 92},
                {"type": "file", "path": "Model-16GB/model-00001-of-00002.safetensors", "size": 2598},
                {"type": "directory", "path": "Model-16GB/tiktoken"},
                {"type": "file", "path": "Model-12GB/config.json", "size": 80}
            ]"#,
        )
        .unwrap();
        let sizes = sizes_in_folder(&listing, Some("Model-16GB"));
        assert_eq!(sizes.len(), 2, "{sizes:?}");
        assert_eq!(sizes["config.json"], 92);
        assert_eq!(sizes["model-00001-of-00002.safetensors"], 2598);
        // Without a folder the names are the repository's own.
        let top = sizes_in_folder(&listing, None);
        assert_eq!(top["Model-16GB/config.json"], 92);
    }

    /// A local stand-in for the Hub: answers each of `routes` (path, body) with its body and any
    /// other path with 404, for `requests` connections or until three seconds pass without one.
    /// Returns its address and, once joined, the paths it was asked for.
    fn fake_hub(
        routes: Vec<(&'static str, &'static [u8])>,
        requests: usize,
    ) -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let hub = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut asked = Vec::new();
            let mut idle = std::time::Instant::now();
            while asked.len() < requests && idle.elapsed() < std::time::Duration::from_secs(3) {
                let Ok((mut sock, _)) = listener.accept() else {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                };
                idle = std::time::Instant::now();
                sock.set_nonblocking(false).unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).unwrap();
                let head = String::from_utf8_lossy(&buf[..n]);
                let path = head.split_whitespace().nth(1).unwrap_or("").to_owned();
                let reply = match routes.iter().find(|(p, _)| *p == path) {
                    Some((_, body)) => {
                        let mut r = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        r.extend_from_slice(body);
                        r
                    }
                    None => {
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_vec()
                    }
                };
                sock.write_all(&reply).unwrap();
                asked.push(path);
            }
            asked
        });
        (hub, handle)
    }

    /// The draft head of another repository lands at the top of the model's folder, beside the
    /// model's own files; it is fetched from its own repository at its own commit, and its
    /// progress is the model's.
    #[tokio::test]
    async fn a_companion_lands_beside_the_model_from_its_own_repository() {
        let (hub, server) = fake_hub(
            vec![
                ("/org/model/resolve/aaaa/Folder/config.json", b"{}"),
                ("/org/other/resolve/bbbb/mtp.safetensors", b"draft-head"),
            ],
            2,
        );
        let dir = tmpdir("companion-lands");
        let client = reqwest::Client::new();
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let model = Source {
            hub: &hub,
            repo_id: "org/model",
            revision: Some("aaaa"),
            subfolder: Some("Folder"),
        };
        let other = Source {
            hub: &hub,
            repo_id: "org/other",
            revision: Some("bbbb"),
            subfolder: None,
        };
        fetch_files(
            &client,
            &model,
            &dir,
            "org/model",
            &["config.json".into()],
            None,
            &tx,
        )
        .await
        .unwrap();
        fetch_companion(
            &client,
            &other,
            &["mtp.safetensors".into()],
            &dir,
            "org/model",
            None,
            &tx,
        )
        .await
        .unwrap();
        drop(tx);

        assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), b"{}");
        assert_eq!(
            std::fs::read(dir.join("mtp.safetensors")).unwrap(),
            b"draft-head"
        );
        assert_eq!(
            server.join().unwrap(),
            [
                "/org/model/resolve/aaaa/Folder/config.json",
                "/org/other/resolve/bbbb/mtp.safetensors"
            ]
        );
        let mut events = Vec::new();
        while let Some(e) = rx.recv().await {
            events.push(e);
        }
        assert!(
            events.iter().all(|e| e.repo_id == "org/model"),
            "{events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| e.file == "mtp.safetensors" && e.done && e.downloaded_bytes == 10),
            "{events:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The routes of a fake Hub that holds a model (one folder of `org/model` at `aaaa`) and, in
    /// another repository, its companion.
    fn routes_with_companion(companion_file: bool) -> Vec<(&'static str, &'static [u8])> {
        let mut routes: Vec<(&'static str, &'static [u8])> = vec![
            (
                "/api/models/org/model/tree/aaaa/Folder",
                br#"[{"type":"file","path":"Folder/config.json","size":2}]"#,
            ),
            (
                "/api/models/org/other/tree/bbbb",
                br#"[{"type":"file","path":"mtp.safetensors","size":10}]"#,
            ),
            ("/org/model/resolve/aaaa/Folder/config.json", b"{}"),
        ];
        if companion_file {
            routes.push(("/org/other/resolve/bbbb/mtp.safetensors", b"draft-head"));
        }
        routes
    }

    fn companion_of_the_fake_hub() -> Companion {
        Companion {
            repo: "org/other".into(),
            revision: "bbbb".into(),
            file: "mtp.safetensors".into(),
        }
    }

    /// The whole download of a catalog row with a companion: the model's own files, then the
    /// companion's, in the model's folder, with the commit the row pins as its marker.
    #[tokio::test]
    async fn a_download_takes_the_catalogs_companion_along() {
        let (hub, server) = fake_hub(routes_with_companion(true), 4);
        let models = tmpdir("download-companion");
        let main = Source {
            hub: &hub,
            repo_id: "org/model",
            revision: Some("aaaa"),
            subfolder: Some("Folder"),
        };
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let dir = download_from(
            &reqwest::Client::new(),
            &models,
            &main,
            Some(&companion_of_the_fake_hub()),
            Some(vec!["config.json".into()]),
            tx,
        )
        .await
        .unwrap();

        assert_eq!(dir, local_path_for(&models, "org/model"));
        assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), b"{}");
        assert_eq!(
            std::fs::read(dir.join("mtp.safetensors")).unwrap(),
            b"draft-head"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join(".lumen_hub_sha")).unwrap(),
            "aaaa"
        );
        let asked = server.join().unwrap();
        assert!(
            asked.contains(&"/org/other/resolve/bbbb/mtp.safetensors".to_string()),
            "{asked:?}"
        );
        let mut files = Vec::new();
        while let Ok(e) = rx.try_recv() {
            assert_eq!(e.repo_id, "org/model");
            files.push(e.file);
        }
        assert!(files.iter().any(|f| f == "mtp.safetensors"), "{files:?}");
        std::fs::remove_dir_all(&models).ok();
    }

    /// A Qwen4 row's companion is a file of the model's own repository that its index leaves out.
    #[tokio::test]
    async fn a_companion_of_the_models_own_repository_comes_along() {
        let (hub, server) = fake_hub(
            vec![
                (
                    "/api/models/org/model/tree/aaaa",
                    br#"[{"type":"file","path":"config.json","size":2},
                        {"type":"file","path":"vision.safetensors","size":5}]"#,
                ),
                ("/org/model/resolve/aaaa/config.json", b"{}"),
                ("/org/model/resolve/aaaa/vision.safetensors", b"tower"),
            ],
            4,
        );
        let models = tmpdir("download-own-companion");
        let main = Source {
            hub: &hub,
            repo_id: "org/model",
            revision: Some("aaaa"),
            subfolder: None,
        };
        let tower = Companion {
            repo: "org/model".into(),
            revision: "aaaa".into(),
            file: "vision.safetensors".into(),
        };
        let (tx, _rx) = tokio::sync::mpsc::channel(64);
        let dir = download_from(
            &reqwest::Client::new(),
            &models,
            &main,
            Some(&tower),
            Some(vec!["config.json".into()]),
            tx,
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), b"{}");
        assert_eq!(
            std::fs::read(dir.join("vision.safetensors")).unwrap(),
            b"tower"
        );
        assert_eq!(server.join().unwrap().len(), 4);
        std::fs::remove_dir_all(&models).ok();
    }

    /// A model without a companion downloads as before.
    #[tokio::test]
    async fn a_download_without_a_companion_fetches_only_the_model() {
        let (hub, server) = fake_hub(routes_with_companion(true), 2);
        let models = tmpdir("download-plain");
        let main = Source {
            hub: &hub,
            repo_id: "org/model",
            revision: Some("aaaa"),
            subfolder: Some("Folder"),
        };
        let (tx, _rx) = tokio::sync::mpsc::channel(64);
        let dir = download_from(
            &reqwest::Client::new(),
            &models,
            &main,
            None,
            Some(vec!["config.json".into()]),
            tx,
        )
        .await
        .unwrap();
        assert!(dir.join("config.json").is_file());
        assert!(!dir.join("mtp.safetensors").exists());
        assert_eq!(server.join().unwrap().len(), 2);
        std::fs::remove_dir_all(&models).ok();
    }

    /// When the companion cannot be had the download has failed, said by name, and it carries no
    /// marker; the model's own files stay, so the next try fetches only what is missing. A second
    /// try with the file there asks for the two listings and nothing else.
    #[tokio::test]
    async fn a_missing_companion_fails_the_download_and_a_retry_fetches_only_it() {
        let (hub, server) = fake_hub(routes_with_companion(false), 4);
        let models = tmpdir("download-retry");
        let main = Source {
            hub: &hub,
            repo_id: "org/model",
            revision: Some("aaaa"),
            subfolder: Some("Folder"),
        };
        let companion = companion_of_the_fake_hub();
        let (tx, _rx) = tokio::sync::mpsc::channel(64);
        let err = download_from(
            &reqwest::Client::new(),
            &models,
            &main,
            Some(&companion),
            Some(vec!["config.json".into()]),
            tx,
        )
        .await
        .unwrap_err()
        .to_string();
        server.join().unwrap();
        assert!(
            err.contains("org/other") && err.contains("mtp.safetensors"),
            "{err}"
        );
        let dir = local_path_for(&models, "org/model");
        assert!(dir.join("config.json").is_file());
        assert!(
            !dir.join(".lumen_hub_sha").exists(),
            "an unfinished download has no marker"
        );

        // The file arrives: the retry asks for the companion alone, not for the model again.
        let (hub, server) = fake_hub(routes_with_companion(true), 3);
        let main = Source { hub: &hub, ..main };
        let (tx, _rx) = tokio::sync::mpsc::channel(64);
        download_from(
            &reqwest::Client::new(),
            &models,
            &main,
            Some(&companion),
            Some(vec!["config.json".into()]),
            tx,
        )
        .await
        .unwrap();
        let asked = server.join().unwrap();
        assert!(
            !asked.contains(&"/org/model/resolve/aaaa/Folder/config.json".to_string()),
            "the model's file was fetched again: {asked:?}"
        );
        assert!(dir.join("mtp.safetensors").is_file());
        assert!(dir.join(".lumen_hub_sha").is_file());
        std::fs::remove_dir_all(&models).ok();
    }

    /// The Hub answering 404 for the file at that commit is skipped by the file loop (the optional
    /// metadata files of a model); for a companion it is a failed download, said by name.
    #[tokio::test]
    async fn a_companion_the_hub_does_not_have_fails_the_download() {
        let (hub, server) = fake_hub(vec![], 1);
        let dir = tmpdir("companion-missing");
        let (tx, _rx) = tokio::sync::mpsc::channel(64);
        let other = Source {
            hub: &hub,
            repo_id: "org/other",
            revision: Some("bbbb"),
            subfolder: None,
        };
        let err = fetch_companion(
            &reqwest::Client::new(),
            &other,
            &["mtp.safetensors".into()],
            &dir,
            "org/model",
            None,
            &tx,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("org/other") && err.contains("mtp.safetensors") && err.contains("bbbb"),
            "{err}"
        );
        assert!(!dir.join("mtp.safetensors").exists());
        assert_eq!(server.join().unwrap().len(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A retry after the model's own files came in does not fetch the head again: a file on disk
    /// at the size the Hub lists is kept.
    #[tokio::test]
    async fn a_companion_already_there_at_its_size_is_not_fetched_again() {
        let (hub, server) = fake_hub(vec![], 0);
        let dir = tmpdir("companion-kept");
        std::fs::write(dir.join("mtp.safetensors"), b"draft-head").unwrap();
        let (tx, _rx) = tokio::sync::mpsc::channel(64);
        let other = Source {
            hub: &hub,
            repo_id: "org/other",
            revision: Some("bbbb"),
            subfolder: None,
        };
        let sizes = std::collections::HashMap::from([("mtp.safetensors".to_string(), 10u64)]);
        fetch_companion(
            &reqwest::Client::new(),
            &other,
            &["mtp.safetensors".into()],
            &dir,
            "org/model",
            Some(&sizes),
            &tx,
        )
        .await
        .unwrap();
        assert_eq!(
            std::fs::read(dir.join("mtp.safetensors")).unwrap(),
            b"draft-head"
        );
        assert!(server.join().unwrap().is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_refusal_for_want_of_a_login_says_what_to_do() {
        for status in [
            reqwest::StatusCode::UNAUTHORIZED,
            reqwest::StatusCode::FORBIDDEN,
        ] {
            let msg = hub_refusal(status, "org/gated")
                .expect("a login refusal")
                .to_string();
            assert!(
                msg.contains("org/gated") && msg.contains("HF_TOKEN"),
                "{msg}"
            );
            assert!(msg.contains("https://huggingface.co/org/gated"), "{msg}");
            assert!(msg.contains("hf auth login"), "{msg}");
        }
        assert!(hub_refusal(reqwest::StatusCode::NOT_FOUND, "org/repo").is_none());
        assert!(hub_refusal(reqwest::StatusCode::INTERNAL_SERVER_ERROR, "org/repo").is_none());
    }

    /// An environment for the token lookup that holds `vars` and nothing else.
    fn env_of(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let vars: Vec<(String, String)> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |key| vars.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    fn put(dir: &Path, rel: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// The default place `hf auth login` writes to, under a home directory.
    const LOGIN_FILE: &str = ".cache/huggingface/token";

    #[test]
    fn a_token_in_the_environment_beats_the_file() {
        let home = tmpdir("token-env-wins");
        put(&home, LOGIN_FILE, b"hf_file\n");
        let token = |vars: &[(&str, &str)]| hub_token_from(&env_of(vars), Some(&home));

        assert_eq!(
            token(&[("HF_TOKEN", "hf_env")]),
            Some(("hf_env".into(), TokenSource::Env("HF_TOKEN")))
        );
        assert_eq!(
            token(&[("HUGGING_FACE_HUB_TOKEN", " hf_legacy \n")]),
            Some((
                "hf_legacy".into(),
                TokenSource::Env("HUGGING_FACE_HUB_TOKEN")
            ))
        );
        // `HF_TOKEN` is the one `huggingface_hub` reads first.
        assert_eq!(
            token(&[
                ("HUGGING_FACE_HUB_TOKEN", "hf_legacy"),
                ("HF_TOKEN", "hf_env")
            ])
            .map(|(t, _)| t),
            Some("hf_env".to_owned())
        );
    }

    /// An app opened from Finder has no variable of the shell's, only the file `hf auth login`
    /// wrote: the download of a gated repository must still carry that login.
    #[test]
    fn a_token_file_is_read_when_the_environment_has_none() {
        let home = tmpdir("token-file-read");
        let path = put(&home, LOGIN_FILE, b"hf_file\n");

        assert_eq!(
            hub_token_from(&env_of(&[]), Some(&home)),
            Some(("hf_file".into(), TokenSource::File(path.clone())))
        );
        // A blank variable is unset, not a token.
        assert_eq!(
            hub_token_from(&env_of(&[("HF_TOKEN", "  \n")]), Some(&home)),
            Some(("hf_file".into(), TokenSource::File(path)))
        );
        // No file, no variable: anonymous.
        assert_eq!(
            hub_token_from(&env_of(&[]), Some(&tmpdir("token-none"))),
            None
        );
        assert_eq!(hub_token_from(&env_of(&[]), None), None);
    }

    #[test]
    fn the_token_file_is_found_where_huggingface_hub_looks() {
        let root = tmpdir("token-file-places");
        let at = |rel: &str| put(&root, rel, rel.as_bytes());
        let explicit = at("explicit/token-file");
        at("hf-home/token");
        at("xdg/huggingface/token");
        at("home/.cache/huggingface/token");
        let path = |p: &Path| root.join(p).to_string_lossy().into_owned();
        let which = |vars: &[(&str, String)]| {
            let vars: Vec<(&str, &str)> = vars.iter().map(|(k, v)| (*k, v.as_str())).collect();
            hub_token_from(&env_of(&vars), Some(&root.join("home")))
                .map(|(t, _)| t)
                .unwrap_or_default()
        };
        let hf_home = ("HF_HOME", path(Path::new("hf-home")));
        let xdg = ("XDG_CACHE_HOME", path(Path::new("xdg")));
        let token_path = ("HF_TOKEN_PATH", explicit.to_string_lossy().into_owned());

        assert_eq!(
            which(&[token_path.clone(), hf_home.clone(), xdg.clone()]),
            "explicit/token-file"
        );
        assert_eq!(which(&[hf_home.clone(), xdg.clone()]), "hf-home/token");
        assert_eq!(which(&[xdg]), "xdg/huggingface/token");
        assert_eq!(which(&[]), "home/.cache/huggingface/token");
        // A relative path names a different file for a program that runs in `/`: not used.
        assert_eq!(
            which(&[("HF_HOME", "hf-home".to_owned())]),
            "home/.cache/huggingface/token"
        );
    }

    /// What is in the file reaches the request header, and a file that is not a token would
    /// break that header and with it every download, public models included.
    #[test]
    fn a_token_file_that_is_not_a_token_is_ignored() {
        let root = tmpdir("token-file-garbage");
        let read = |name: &str, bytes: &[u8]| read_token_file(&put(&root, name, bytes));

        assert_eq!(read("ok", b"hf_ok").as_deref(), Some("hf_ok"));
        assert_eq!(read("crlf", b"hf_ok\r\n").as_deref(), Some("hf_ok"));
        let longest = "a".repeat(512);
        assert_eq!(
            read("longest", format!("{longest}\n").as_bytes()).as_deref(),
            Some(longest.as_str())
        );
        for (name, bytes) in [
            ("empty", &b""[..]),
            ("blank", b"  \n\n"),
            ("space", b"hf_a hf_b"),
            ("two-lines", b"hf_a\nhf_b"),
            ("not-ascii", "hf_\u{e9}".as_bytes()),
            ("binary", &[0, 159, 146, 150][..]),
            ("too-long", "a".repeat(513).as_bytes()),
        ] {
            assert_eq!(read(name, bytes), None, "{name}");
        }
        std::fs::create_dir_all(root.join("a-directory")).unwrap();
        assert_eq!(read_token_file(&root.join("a-directory")), None);
        assert_eq!(read_token_file(&root.join("missing")), None);
    }

    /// Serves one connection with `reply` and returns the head of the request it got.
    fn serve_once(reply: String) -> (std::net::SocketAddr, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let started = std::time::Instant::now();
            while started.elapsed() < std::time::Duration::from_secs(5) {
                if let Ok((mut sock, _)) = listener.accept() {
                    sock.set_nonblocking(false).unwrap();
                    let mut buf = [0u8; 4096];
                    let n = sock.read(&mut buf).unwrap();
                    sock.write_all(reply.as_bytes()).unwrap();
                    return String::from_utf8_lossy(&buf[..n]).to_lowercase();
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            String::new()
        });
        (addr, handle)
    }

    const OK_BODY: &str = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";

    /// The token a login left in the file goes to the Hub as a bearer; the Hub sends big files
    /// to another host, and the token must not follow it there.
    #[tokio::test]
    async fn a_token_from_the_file_goes_to_the_hub_and_not_past_a_redirect_to_another_host() {
        let home = tmpdir("token-file-bearer");
        put(&home, LOGIN_FILE, b"hf_secret_from_file\n");
        let (token, source) = hub_token_from(&env_of(&[]), Some(&home)).unwrap();
        assert!(matches!(source, TokenSource::File(_)), "{source:?}");

        let (cdn, cdn_head) = serve_once(OK_BODY.to_owned());
        // `localhost` is another host than `127.0.0.1`, as the Hub's CDN is than the Hub.
        let (hub, hub_head) = serve_once(format!(
            "HTTP/1.1 302 Found\r\nLocation: http://localhost:{}/blob\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            cdn.port()
        ));
        let client = hf_client_with(Some(&token), None).unwrap();
        let body = client
            .get(format!("http://{hub}/file"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert_eq!(body, "ok");

        let hub_head = hub_head.join().unwrap();
        assert!(
            hub_head.contains("authorization: bearer hf_secret_from_file"),
            "{hub_head}"
        );
        let cdn_head = cdn_head.join().unwrap();
        assert!(cdn_head.starts_with("get /blob"), "{cdn_head}");
        assert!(
            !cdn_head.contains("authorization") && !cdn_head.contains("hf_secret"),
            "the token followed the redirect to another host: {cdn_head}"
        );
    }

    /// Serves each path of `routes` with its raw reply (any other path with 404), for `n`
    /// connections or until three seconds pass without one; returns the request heads.
    fn serve_paths(
        routes: Vec<(&'static str, String)>,
        n: usize,
    ) -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let hub = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut heads = Vec::new();
            let mut idle = std::time::Instant::now();
            while heads.len() < n && idle.elapsed() < std::time::Duration::from_secs(3) {
                let Ok((mut sock, _)) = listener.accept() else {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                };
                idle = std::time::Instant::now();
                sock.set_nonblocking(false).unwrap();
                let mut buf = [0u8; 4096];
                let got = sock.read(&mut buf).unwrap();
                let head = String::from_utf8_lossy(&buf[..got]).to_lowercase();
                let path = head.split_whitespace().nth(1).unwrap_or("").to_owned();
                let reply = routes
                    .iter()
                    .find(|(p, _)| *p == path)
                    .map(|(_, r)| r.clone())
                    .unwrap_or_else(|| STATUS_404.to_owned());
                sock.write_all(reply.as_bytes()).unwrap();
                heads.push(head);
            }
            heads
        });
        (hub, handle)
    }

    const STATUS_404: &str =
        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

    fn json_reply(body: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn status_reply(line: &str) -> String {
        format!("HTTP/1.1 {line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    }

    #[test]
    fn what_the_hub_answers_says_what_the_login_may_do() {
        use reqwest::StatusCode as S;
        let table = [
            (Some(S::OK), true, AccessState::Allowed),
            (Some(S::OK), false, AccessState::Allowed),
            // No login: the Hub asks for one, as 401 or as 403.
            (Some(S::UNAUTHORIZED), false, AccessState::NoToken),
            (Some(S::FORBIDDEN), false, AccessState::NoToken),
            // A login the Hub does not know, and one that has not accepted the terms.
            (Some(S::UNAUTHORIZED), true, AccessState::InvalidToken),
            (Some(S::FORBIDDEN), true, AccessState::TermsNotAccepted),
            (Some(S::NOT_FOUND), true, AccessState::NotFound),
            (Some(S::BAD_GATEWAY), true, AccessState::Unreachable),
            (Some(S::TOO_MANY_REQUESTS), false, AccessState::Unreachable),
            (None, true, AccessState::Unreachable),
        ];
        for (status, has_token, want) in table {
            assert_eq!(
                access_state(status, has_token),
                want,
                "{status:?} {has_token}"
            );
        }
    }

    /// The probe asks for the `config.json` the download would read, at its commit and folder,
    /// and a login whose account has accepted the terms is told so with its account name.
    #[tokio::test]
    async fn an_account_that_may_download_is_told_so_with_its_name() {
        let (hub, heads) = serve_paths(
            vec![
                (
                    "/org/gated/resolve/aaaa/folder/config.json",
                    status_reply("200 OK"),
                ),
                (
                    "/api/whoami-v2",
                    json_reply(r#"{"name":"alice","type":"user"}"#),
                ),
            ],
            2,
        );
        let client = hf_client_with(Some("hf_test"), None).unwrap();
        let source = TokenSource::Env("HF_TOKEN");
        let access = hub_access_from(
            &client,
            &hub,
            "org/gated",
            Some("aaaa"),
            Some("folder"),
            Some(&source),
        )
        .await;
        assert_eq!(
            access,
            HubAccess {
                state: AccessState::Allowed,
                account: Some("alice".into()),
                token_source: Some("HF_TOKEN".into()),
            }
        );
        let heads = heads.join().unwrap();
        assert!(
            heads[0].starts_with("head /org/gated/resolve/aaaa/folder/config.json"),
            "{heads:?}"
        );
        assert!(
            heads
                .iter()
                .all(|h| h.contains("authorization: bearer hf_test")),
            "{heads:?}"
        );
    }

    #[tokio::test]
    async fn a_login_the_hub_turns_away_is_told_which_way() {
        let probe = |reply: &'static str, token: Option<&'static str>| async move {
            let (hub, heads) = serve_paths(
                vec![("/org/gated/resolve/main/config.json", status_reply(reply))],
                1,
            );
            let client = hf_client_with(token, None).unwrap();
            let source =
                token.map(|_| TokenSource::File("/home/u/.cache/huggingface/token".into()));
            let access =
                hub_access_from(&client, &hub, "org/gated", None, None, source.as_ref()).await;
            let _ = heads.join();
            access
        };
        let anonymous = probe("401 Unauthorized", None).await;
        assert_eq!(anonymous.state, AccessState::NoToken);
        assert_eq!((anonymous.account, anonymous.token_source), (None, None));

        let refused = probe("401 Unauthorized", Some("hf_old")).await;
        assert_eq!(refused.state, AccessState::InvalidToken);

        let not_accepted = probe("403 Forbidden", Some("hf_ok")).await;
        assert_eq!(not_accepted.state, AccessState::TermsNotAccepted);
        assert_eq!(
            not_accepted.token_source.as_deref(),
            Some("/home/u/.cache/huggingface/token")
        );

        assert_eq!(
            probe("404 Not Found", Some("hf_ok")).await.state,
            AccessState::NotFound
        );
    }

    /// A Hub that is not there is an answer, not an error that blanks the card.
    #[tokio::test]
    async fn a_hub_that_does_not_answer_is_unreachable() {
        let closed = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", l.local_addr().unwrap())
        };
        let client = hf_client_with(None, Some(std::time::Duration::from_secs(2))).unwrap();
        let access = hub_access_from(&client, &closed, "org/gated", None, None, None).await;
        assert_eq!(access.state, AccessState::Unreachable);
    }

    #[tokio::test]
    async fn without_a_token_a_request_to_the_hub_carries_no_authorization() {
        let (hub, head) = serve_once(OK_BODY.to_owned());
        let client = hf_client_with(None, None).unwrap();
        client
            .get(format!("http://{hub}/file"))
            .send()
            .await
            .unwrap();
        let head = head.join().unwrap();
        assert!(head.starts_with("get /file"), "{head}");
        assert!(!head.contains("authorization"), "{head}");
    }

    #[test]
    fn shards_complete_returns_true_when_no_index() {
        let dir = tmpdir("no-index");
        assert!(verify_shards_complete(&dir));
    }

    #[test]
    fn shards_complete_returns_true_when_all_shards_present() {
        let dir = tmpdir("all-present");
        write_index(&dir, &["shard-a.safetensors", "shard-b.safetensors"]);
        write_safetensors(&dir.join("shard-a.safetensors"), 4096);
        write_safetensors(&dir.join("shard-b.safetensors"), 4096);
        assert!(verify_shards_complete(&dir));
    }

    #[test]
    fn shards_complete_returns_false_when_shard_missing() {
        let dir = tmpdir("missing");
        write_index(
            &dir,
            &["s1.safetensors", "s2.safetensors", "s3.safetensors"],
        );
        write_safetensors(&dir.join("s1.safetensors"), 4096);
        // s2 + s3 missing — mirrors the killed-between-shards case
        assert!(!verify_shards_complete(&dir));
    }

    #[test]
    fn shards_complete_returns_false_when_shard_truncated() {
        // The exact scenario the user reported: shard file exists on
        // disk, has substantial bytes, but is short of what its own
        // safetensors header claims (e.g. 1.8 GB of a 5 GB shard).
        let dir = tmpdir("truncated");
        write_index(&dir, &["only.safetensors"]);
        write_truncated_safetensors(&dir.join("only.safetensors"), 4096, 1024);
        assert!(!verify_shards_complete(&dir));
    }

    #[test]
    fn shards_complete_returns_false_when_part_file_present() {
        let dir = tmpdir("part-sentinel");
        write_index(&dir, &["a.safetensors"]);
        write_safetensors(&dir.join("a.safetensors"), 4096);
        // Stale `.part` from an interrupted run.
        std::fs::write(dir.join("a.safetensors.part"), b"in-progress").unwrap();
        assert!(!verify_shards_complete(&dir));
    }

    #[test]
    fn shards_complete_catches_missing_index_with_partial_shards() {
        // index.json never finished downloading, but the model dir has
        // 2/8 advertised shards. Filename pattern reveals MMMMM=8.
        let dir = tmpdir("no-index-partial");
        write_safetensors(&dir.join("model-00001-of-00008.safetensors"), 4096);
        write_safetensors(&dir.join("model-00002-of-00008.safetensors"), 4096);
        assert!(!verify_shards_complete(&dir));
    }

    #[test]
    fn shards_complete_passes_complete_shard_set_without_index() {
        // All 3 shards present, no index file (legacy / partial download
        // of optional metadata). Filename pattern says MMMMM=3 → ready.
        let dir = tmpdir("no-index-complete");
        write_safetensors(&dir.join("model-00001-of-00003.safetensors"), 4096);
        write_safetensors(&dir.join("model-00002-of-00003.safetensors"), 4096);
        write_safetensors(&dir.join("model-00003-of-00003.safetensors"), 4096);
        assert!(verify_shards_complete(&dir));
    }

    #[test]
    fn expected_safetensors_size_matches_actual_for_valid_file() {
        let dir = tmpdir("expected-size");
        let path = dir.join("t.safetensors");
        write_safetensors(&path, 8192);
        let expected = expected_safetensors_size(&path).expect("header parse");
        let actual = std::fs::metadata(&path).unwrap().len();
        assert_eq!(expected, actual);
    }

    #[test]
    fn expected_safetensors_size_detects_truncation() {
        let dir = tmpdir("expected-size-trunc");
        let path = dir.join("t.safetensors");
        write_truncated_safetensors(&path, 8192, 2048);
        let expected = expected_safetensors_size(&path).expect("header parse");
        let actual = std::fs::metadata(&path).unwrap().len();
        assert_ne!(expected, actual);
        assert!(!safetensors_size_matches(&path));
    }
    /// A Flash-Next directory with its shipped weights, and optionally the two files added later.
    fn flash_next_dir(models: &Path, derived: bool) -> PathBuf {
        let dir = models.join("pipenetwork--Qwen3.8-Flash-Next-MLX-4bit");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), b"{}").unwrap();
        std::fs::write(dir.join("model-00001.safetensors"), vec![1u8; 4000]).unwrap();
        std::fs::write(dir.join("model-00002.safetensors"), vec![1u8; 6000]).unwrap();
        if derived {
            std::fs::write(dir.join("experts.lpack"), vec![2u8; 70_000]).unwrap();
            std::fs::write(dir.join("experts.3b64.top.lpack"), vec![2u8; 50_000]).unwrap();
            std::fs::write(dir.join("mtp.safetensors"), vec![3u8; 1500]).unwrap();
            std::fs::write(dir.join("mtp.json"), b"{}").unwrap();
        }
        dir
    }

    /// `size_bytes` becomes `LUMEN_WIRED_LIMIT_BYTES`, and the SERVER card prints it. With the
    /// pack built the directory is 165 GB, ~70 GB of it a layout of bytes already counted.
    #[test]
    fn the_expert_pack_and_draft_head_are_not_part_of_the_models_size() {
        let models = tmpdir("size-derived");
        let dir = flash_next_dir(&models, true);
        // config.json is 2 bytes; the pack, head and its json are left out.
        assert_eq!(weights_size_bytes(&dir), 2 + 4000 + 6000);
        std::fs::remove_dir_all(&models).ok();
    }

    #[test]
    fn building_the_pack_does_not_change_the_size_the_scan_reports() {
        let without = tmpdir("size-before");
        flash_next_dir(&without, false);
        let with = tmpdir("size-after");
        flash_next_dir(&with, true);
        let size = |dir: &Path| {
            let entries = scan_local(dir, &Catalog::default()).unwrap();
            let e = entries
                .iter()
                .find(|e| e.id.contains("Flash-Next"))
                .unwrap();
            (e.ready, e.size_bytes)
        };
        assert_eq!(size(&without), (true, 10_002));
        assert_eq!(size(&with), size(&without));
        std::fs::remove_dir_all(&without).ok();
        std::fs::remove_dir_all(&with).ok();
    }

    /// Only the derived names are skipped: a weights file that merely resembles one still counts.
    #[test]
    fn a_file_with_a_similar_name_still_counts() {
        let models = tmpdir("size-similar");
        let dir = flash_next_dir(&models, false);
        std::fs::write(dir.join("experts.lpack.part"), vec![0u8; 100]).unwrap();
        std::fs::write(dir.join("mtp-extra.safetensors"), vec![0u8; 50]).unwrap();
        assert_eq!(weights_size_bytes(&dir), 2 + 4000 + 6000 + 100 + 50);
        std::fs::remove_dir_all(&models).ok();
    }

    #[test]
    fn only_complete_converted_qwen4_text_models_are_launchable() {
        use crate::config::PersistentConfig;
        use crate::server::{ServeKind, launch_env};
        let models = tmpdir("converted_qwen4");
        let dir = models.join("Local-Test");
        std::fs::create_dir_all(&dir).unwrap();
        let scan = || {
            scan_local(&models, &Catalog::default())
                .unwrap()
                .into_iter()
                .find(|entry| entry.id == "Local-Test")
                .unwrap()
        };
        let mut config = serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {"model_type":"qwen4_moe_text","eos_token_id":7,"output_gate_type":"sigmoid"}
        });
        let save = |value: &serde_json::Value| {
            std::fs::write(dir.join("config.json"), value.to_string()).unwrap()
        };
        save(&config);
        write_index(&dir, &["model.safetensors"]);
        write_safetensors(&dir.join("model.safetensors"), 4096);
        let raw = scan();
        assert!(!raw.supported && !raw.ready);
        config["lumen_layout"] = "qwen4_moe_affine_v1".into();
        config["language_model_only"] = true.into();
        config["quantization"] = serde_json::json!({"mode":"affine","bits":4,"group_size":64});
        save(&config);
        assert!(!scan().ready);
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ] {
            std::fs::write(dir.join(name), "{}").unwrap();
        }
        let entry = scan();
        assert!(entry.supported && entry.ready);
        assert_eq!(entry.supports_batch, Some(true));
        let env = launch_env(
            &PersistentConfig::default(),
            &dir.to_string_lossy(),
            Some(entry.size_bytes),
            None,
            ServeKind::Chat,
        );
        assert!(!env.contains_key("LUMEN_WIRED_LIMIT_BYTES"));
        assert!(env.contains_key("LUMEN_MAX_PROMPT_TOKENS"));
        let mut manual = PersistentConfig::default();
        manual.context.auto_memory = false;
        manual.context.prefill = 2048;
        let env = launch_env(
            &manual,
            &dir.to_string_lossy(),
            Some(entry.size_bytes),
            None,
            ServeKind::Chat,
        );
        assert!(!env.contains_key("LUMEN_MAX_PROMPT_TOKENS"));
        assert_eq!(env["LUMEN_PREFILL_CHUNK"], "2048");
        assert_eq!(
            entry.label.as_deref(),
            Some("Qwen4 MoE · Lumen 4-bit (text)")
        );
        // The tower counts once both its file and the config that describes it are there; either
        // alone is a text model, and the size the card shows takes the file in with the weights.
        let text_only = entry.size_bytes;
        write_safetensors(&dir.join("vision.safetensors"), 2048);
        let file_only = scan();
        assert_eq!(file_only.label, entry.label);
        let tower_bytes = std::fs::metadata(dir.join("vision.safetensors"))
            .unwrap()
            .len();
        assert_eq!(file_only.size_bytes, text_only + tower_bytes);
        config["vision_config"] = serde_json::json!({"model_type": "qwen4_moe_vision"});
        save(&config);
        let with_tower = scan();
        assert!(with_tower.supported && with_tower.ready);
        assert_eq!(
            with_tower.label.as_deref(),
            Some("Qwen4 MoE · Lumen 4-bit (text + image)")
        );
        std::fs::remove_file(dir.join("model.safetensors")).unwrap();
        assert!(!scan().ready);
        std::fs::remove_dir_all(models).unwrap();
    }

    /// A converted Qwen4 of the catalog: `org/Qwen4-Lumen`, one shard, everything a launch needs.
    fn catalog_qwen4(dir: &Path) -> Catalog {
        std::fs::create_dir_all(dir).unwrap();
        let config = serde_json::json!({
            "model_type": "qwen4_moe",
            "lumen_layout": "qwen4_moe_affine_v1",
            "language_model_only": true,
            "text_config": {"model_type": "qwen4_moe_text", "eos_token_id": 7,
                "output_gate_type": "sigmoid"},
            "vision_config": {"model_type": "qwen4_moe_vision"},
            "quantization": {"mode": "affine", "bits": 4, "group_size": 64}
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        write_index(dir, &["model.safetensors"]);
        write_safetensors(&dir.join("model.safetensors"), 4096);
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
        ] {
            std::fs::write(dir.join(name), "{}").unwrap();
        }
        write_safetensors(&dir.join("vision.safetensors"), 2048);
        serde_json::from_value(serde_json::json!({
            "recommended": [{"id": "org/Qwen4-Lumen", "family": "qwen4-moe",
                "label": "Qwen4 (4-bit)", "approx_size_gb": 32, "min_ram_gb": 16, "notes": ""}],
            "families": []
        }))
        .unwrap()
    }

    /// Downloaded by the app or into a folder of the repository's name, a Qwen4 of the catalog is
    /// launchable and carries the catalog's label, so the two builds can be told apart.
    #[test]
    fn a_downloaded_qwen4_carries_the_catalogs_label() {
        for folder in ["org--Qwen4-Lumen", "Qwen4-Lumen"] {
            let models = tmpdir("catalog_qwen4");
            let catalog = catalog_qwen4(&models.join(folder));
            let id = folder.replacen("--", "/", 1);
            let entries = scan_local(&models, &catalog).unwrap();
            let entry = entries.iter().find(|e| e.id == id).unwrap();
            assert!(entry.supported && entry.ready, "{folder}");
            assert_eq!(entry.label.as_deref(), Some("Qwen4 (4-bit)"), "{folder}");
            assert_eq!(entry.supports_batch, Some(true), "{folder}");
            std::fs::remove_dir_all(models).unwrap();
        }
    }

    /// The image tower is fetched last and no index lists it: a download that ended before it is not
    /// complete, or the model would answer text and refuse images with nothing to say why.
    #[test]
    fn a_qwen4_download_without_its_image_tower_is_not_ready() {
        let models = tmpdir("catalog_qwen4_no_tower");
        let dir = models.join("org--Qwen4-Lumen");
        let catalog = catalog_qwen4(&dir);
        std::fs::remove_file(dir.join("vision.safetensors")).unwrap();
        let entries = scan_local(&models, &catalog).unwrap();
        assert!(entries[0].supported && !entries[0].ready);
        std::fs::remove_dir_all(models).unwrap();
    }

    /// The same model in the Hugging Face cache: a launch would hand the server the cache folder,
    /// which holds no `config.json`, so the entry is not launchable and the row stays a download.
    #[test]
    fn a_qwen4_in_the_hugging_face_cache_is_not_launchable() {
        let cache = tmpdir("catalog_qwen4_cache");
        let catalog = catalog_qwen4(&cache.join("models--org--Qwen4-Lumen/snapshots/aaaa"));
        let entries = scan_hf_hub_cache(&cache, &catalog).unwrap();
        let entry = entries.iter().find(|e| e.id == "org/Qwen4-Lumen").unwrap();
        assert!(entry.ready && !entry.supported);
        std::fs::remove_dir_all(cache).unwrap();
    }

    /// The path the SERVER card's "(exact)" wired limit takes: scan -> `start_server` -> env. A
    /// streamed Flash-Next sends none: its weight files (even without the pack) are bigger than the
    /// machine, so a limit of their size is only refused by the OS.
    #[test]
    fn a_streamed_model_launch_asks_for_no_wired_limit() {
        use crate::config::PersistentConfig;
        use crate::server::{ServeKind, launch_env};
        let models = tmpdir("wired");
        flash_next_dir(&models, true);
        let entries = scan_local(&models, &Catalog::default()).unwrap();
        let entry = entries
            .iter()
            .find(|e| e.id.contains("Flash-Next"))
            .unwrap();
        let mut cfg = PersistentConfig::default();
        cfg.server.wired_limit_gb = None;
        cfg.server.disable_wired_limit = false;
        let env = launch_env(
            &cfg,
            &entry.path.to_string_lossy(),
            Some(entry.size_bytes),
            None,
            ServeKind::Chat,
        );
        assert_eq!(env.get("LUMEN_WIRED_LIMIT_BYTES"), None);
        // The size the card shows still leaves out the pack and the draft head.
        assert_eq!(entry.size_bytes, 10002);
        std::fs::remove_dir_all(&models).ok();
    }
}

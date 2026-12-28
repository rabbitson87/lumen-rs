//! Catalog mirror types — deserialize the JSON emitted by
//! `lumen-server --catalog` so the desktop app can filter the MODELS card
//! to "actually serveable" entries instead of letting users download
//! arbitrary HF repos.
//!
//! The lumen-server side (`crates/lumen-server/src/catalog.rs`) is the
//! single source of truth. These types mirror its `Serialize` output with
//! `Deserialize` impls on the desktop side.

use std::process::Command;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ModelFamily {
    Qwen25,
    Qwen35Dense,
    Qwen35Moe,
    Gemma4,
    Qwen4Exp,
    Qwen4Moe,
    Inkling2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilyInfo {
    pub family: ModelFamily,
    pub label: String,
    pub backend: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedModel {
    pub id: String,
    /// The commit to download and to check for updates against, instead of `main`.
    #[serde(default)]
    pub revision: Option<String>,
    /// The folder of the repository that is this model, when the repository holds several builds.
    #[serde(default)]
    pub subfolder: Option<String>,
    /// A file the weight index does not list, downloaded into the model's folder with the model.
    #[serde(default)]
    pub companion: Option<Companion>,
    /// The repository asks for its terms to be accepted: the card is marked, and the login is
    /// checked with the Hub before the download.
    #[serde(default)]
    pub gated: bool,
    pub family: ModelFamily,
    pub label: String,
    pub approx_size_gb: u32,
    pub min_ram_gb: u32,
    pub notes: String,
}

/// One file of a Hugging Face repository, at one commit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Companion {
    pub repo: String,
    pub revision: String,
    pub file: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedEmbedding {
    pub id: String,
    pub label: String,
    pub approx_size_gb: u32,
    pub min_ram_gb: u32,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedImageModel {
    pub id: String,
    pub label: String,
    pub approx_size_gb: u32,
    pub min_ram_gb: u32,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Catalog {
    pub families: Vec<FamilyInfo>,
    pub recommended: Vec<RecommendedModel>,
    #[serde(default)]
    pub embeddings: Vec<RecommendedEmbedding>,
    /// Text-to-image (diffusion) models. Served in `LUMEN_SERVE=image` mode via
    /// `POST /v1/images/generations`. `#[serde(default)]` keeps older servers
    /// (no `image_models` field) deserializing cleanly.
    #[serde(default)]
    pub image_models: Vec<RecommendedImageModel>,
}

impl Catalog {
    /// Find the catalog entry matching this id, if any.
    ///
    /// Match strategy (most specific → most permissive):
    /// 1. Exact id match
    /// 2. Trailing path component match
    /// 3. Case-insensitive variants of (1) or (2)
    /// 4. **Canonical match** — `-mlx-` / `mlx-` / `-mlx` tokens stripped on
    ///    both sides. Catches naming drift: local cache
    ///    `gemma-4-26b-a4b-mlx-4bit` ↔ canonical HF id
    ///    `mlx-community/gemma-4-26b-a4b-4bit` (org prefix already says "mlx",
    ///    so the infix is redundant and the canonical repo omits it).
    pub fn find_recommended(&self, id: &str) -> Option<&RecommendedModel> {
        if let Some(r) = self.recommended.iter().find(|r| r.id == id) {
            return Some(r);
        }
        let suffix = id.rsplit('/').next().unwrap_or(id);
        if let Some(r) = self
            .recommended
            .iter()
            .find(|r| r.id.rsplit('/').next().unwrap_or(&r.id) == suffix)
        {
            return Some(r);
        }
        let id_low = id.to_lowercase();
        let suf_low = suffix.to_lowercase();
        if let Some(r) = self.recommended.iter().find(|r| {
            let rid_low = r.id.to_lowercase();
            let rsuf_low = r.id.rsplit('/').next().unwrap_or(&r.id).to_lowercase();
            rid_low == id_low || rsuf_low == suf_low
        }) {
            return Some(r);
        }
        let id_canon = canonical_name(&id_low);
        let suf_canon = canonical_name(&suf_low);
        self.recommended.iter().find(|r| {
            let rid_canon = canonical_name(&r.id.to_lowercase());
            let rsuf_canon =
                canonical_name(&r.id.rsplit('/').next().unwrap_or(&r.id).to_lowercase());
            rid_canon == id_canon || rsuf_canon == suf_canon
        })
    }

    /// What a launch hands the server for a chat model that is not on disk: the repository it
    /// fetches itself. Not for Qwen4: the server would take 32 GB of the newest commit, and the
    /// memory plan, which reads the folder, would not reach it.
    pub fn repo_to_serve(&self, id: &str) -> Result<String, String> {
        match self.find_recommended(id) {
            Some(r) if r.family == ModelFamily::Qwen4Moe => Err(format!(
                "Qwen4 model `{id}` is not in the models folder. Download it from the MODELS card, or choose another model."
            )),
            Some(r) => Ok(r.id.clone()),
            None => Ok(id.to_owned()),
        }
    }

    /// The commit a catalog row pins `repo_id` to. Exact ids only: a pin names one repo's commit.
    pub fn pinned_revision(&self, repo_id: &str) -> Option<&str> {
        self.recommended
            .iter()
            .find(|r| r.id == repo_id)
            .and_then(|r| r.revision.as_deref())
    }

    /// The folder of `repo_id` that a catalog row downloads as the model, when it is one.
    pub fn subfolder(&self, repo_id: &str) -> Option<&str> {
        self.recommended
            .iter()
            .find(|r| r.id == repo_id)
            .and_then(|r| r.subfolder.as_deref())
    }

    /// The file outside the weight index that a catalog row downloads into `repo_id`'s folder.
    pub fn companion(&self, repo_id: &str) -> Option<&Companion> {
        self.recommended
            .iter()
            .find(|r| r.id == repo_id)
            .and_then(|r| r.companion.as_ref())
    }

    /// Find a text-to-image model entry by id (exact or trailing-component).
    pub fn find_image_model(&self, id: &str) -> Option<&RecommendedImageModel> {
        let suffix = id.rsplit('/').next().unwrap_or(id);
        self.image_models
            .iter()
            .find(|m| m.id == id || m.id.rsplit('/').next().unwrap_or(&m.id) == suffix)
    }

    /// Whether the given active-model id refers to a diffusion image model
    /// (→ launch the server in `LUMEN_SERVE=image` mode).
    pub fn is_image_model(&self, id: &str) -> bool {
        self.find_image_model(id).is_some()
    }
}

/// Normalize away the optional `-mlx-` / `mlx-` / `-mlx` tokens that some
/// repos sprinkle into MLX-quantized names. Lets us match a local cache
/// like `gemma-4-26b-a4b-mlx-4bit` against catalog id
/// `mlx-community/gemma-4-26b-a4b-4bit` (and the inverse) without listing
/// every spelling in the catalog.
fn canonical_name(s: &str) -> String {
    s.replace("-mlx-", "-")
        .replace("mlx-", "")
        .replace("-mlx", "")
}

/// Spawn `lumen-server --catalog` and parse the JSON it prints. Fast — the
/// server early-exits before any model load, env probing, or HTTP listener.
/// Total time on cold disk: ~50ms.
pub fn fetch(binary: &std::path::Path) -> Result<Catalog> {
    let out = Command::new(binary)
        .arg("--catalog")
        .output()
        .with_context(|| format!("spawn {} --catalog", binary.display()))?;
    if !out.status.success() {
        anyhow::bail!(
            "{} --catalog exited {}: {}",
            binary.display(),
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let cat: Catalog = serde_json::from_slice(&out.stdout)
        .context("parse catalog JSON from lumen-server --catalog")?;
    Ok(cat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_pins_its_own_repo_only() {
        let cat: Catalog = serde_json::from_str(
            r#"{"families": [], "recommended": [
                {"id": "org/pinned", "revision": "b2c422f3", "family": "qwen4-exp", "label": "",
                 "approx_size_gb": 1, "min_ram_gb": 1, "notes": ""},
                {"id": "org/free", "family": "gemma4", "label": "",
                 "approx_size_gb": 1, "min_ram_gb": 1, "notes": ""}]}"#,
        )
        .unwrap();
        assert_eq!(cat.pinned_revision("org/pinned"), Some("b2c422f3"));
        assert_eq!(cat.pinned_revision("org/free"), None);
        // A local folder that only shares the name is not that commit.
        assert_eq!(cat.pinned_revision("other/pinned"), None);
        assert_eq!(cat.pinned_revision("pinned"), None);
    }

    /// A folder that is gone (deleted, renamed, on a disk that is not there) must not turn Start
    /// into a 32 GB download nobody asked for. The other models keep their fetch by the server.
    #[test]
    fn a_missing_qwen4_is_not_fetched_by_the_server() {
        let cat: Catalog = serde_json::from_str(
            r#"{"families": [], "recommended": [
                {"id": "org/Qwen4-Lumen", "family": "qwen4-moe", "label": "",
                 "approx_size_gb": 1, "min_ram_gb": 1, "notes": ""},
                {"id": "org/dense", "family": "qwen35-dense", "label": "",
                 "approx_size_gb": 1, "min_ram_gb": 1, "notes": ""}]}"#,
        )
        .unwrap();
        for id in ["org/Qwen4-Lumen", "Qwen4-Lumen"] {
            let told = cat.repo_to_serve(id).unwrap_err();
            assert!(told.contains(id), "{told}");
        }
        assert_eq!(cat.repo_to_serve("dense").unwrap(), "org/dense");
        assert_eq!(cat.repo_to_serve("other/one").unwrap(), "other/one");
    }

    /// The server serializes a row's companion as `{repo, revision, file}`; the app takes it along
    /// for that row's id only.
    #[test]
    fn a_row_names_the_file_of_another_repo_it_takes_along() {
        let cat: Catalog = serde_json::from_str(
            r#"{"families": [], "recommended": [
                {"id": "org/with", "companion": {"repo": "org/other", "revision": "b2c422f3",
                 "file": "mtp.safetensors"}, "family": "inkling2", "label": "",
                 "approx_size_gb": 1, "min_ram_gb": 1, "notes": ""},
                {"id": "org/without", "family": "inkling2", "label": "",
                 "approx_size_gb": 1, "min_ram_gb": 1, "notes": ""}]}"#,
        )
        .unwrap();
        assert_eq!(
            cat.companion("org/with"),
            Some(&Companion {
                repo: "org/other".into(),
                revision: "b2c422f3".into(),
                file: "mtp.safetensors".into(),
            })
        );
        assert_eq!(cat.companion("org/without"), None);
        assert_eq!(cat.companion("other/with"), None);
    }
}

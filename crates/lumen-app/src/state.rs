use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::Result;
use tauri::AppHandle;
use tokio::sync::Mutex;

use crate::catalog::Catalog;
use crate::config::PersistentConfig;
use crate::pack_build::PackBuilder;
use crate::server::{self, ServerSupervisor};

/// Tauri-managed shared state. Mutex-guarded config; the supervisor owns its
/// own internal lock so two concurrent commands (e.g. status poll +
/// start_server) don't serialize on it.
pub struct AppState {
    pub config: Mutex<PersistentConfig>,
    pub supervisor: Arc<ServerSupervisor>,
    /// Cached catalog from `lumen-server --catalog`. Fetched at startup,
    /// refreshable via the `refresh_catalog` Tauri command. Defaults to an
    /// empty catalog if the binary can't be located yet — UI handles that.
    pub catalog: Mutex<Catalog>,
    /// Repo ids whose local SHA differs from the HF Hub `main` SHA. Populated
    /// by the `check_model_updates` command (and refreshed on demand from the
    /// frontend). `start_server` consults this set and refuses to launch the
    /// engine when the active model is in it — forcing the user through the
    /// "Update" flow so the engine never loads stale weights against the new
    /// tokenizer / config / catalog label.
    pub outdated_models: Mutex<HashSet<String>>,
    /// Cancel flag of the Flash-Next SSD read test while one is running (`None`
    /// otherwise), so a second press cannot start a second 1 GB read and the
    /// Cancel button has something to set. A plain mutex: it is never held
    /// across an await.
    pub ssd_probe: std::sync::Mutex<Option<Arc<AtomicBool>>>,
    /// The Flash-Next expert-pack build, when one runs (`lumen-server --pack-experts`).
    pub pack_builder: Arc<PackBuilder>,
}

impl AppState {
    pub fn load(_app: &AppHandle) -> Result<Self> {
        let mut cfg = PersistentConfig::load_or_default()?;
        crate::memory_plan::sync(&mut cfg);
        // Best-effort initial fetch — the server binary may not be on disk
        // yet on a fresh install, and the Doctor panel surfaces that case.
        let catalog = match server::resolve_binary_public(cfg.server_binary_path.as_deref()) {
            Ok(bin) => crate::catalog::fetch(&bin).unwrap_or_default(),
            Err(_) => Catalog::default(),
        };
        Ok(Self {
            config: Mutex::new(cfg),
            supervisor: ServerSupervisor::new(),
            catalog: Mutex::new(catalog),
            outdated_models: Mutex::new(HashSet::new()),
            ssd_probe: std::sync::Mutex::new(None),
            pack_builder: PackBuilder::new(),
        })
    }
}

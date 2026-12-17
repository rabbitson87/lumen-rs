#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

mod commands;
mod state;
mod updater;

// The library half of the crate, imported under the same names so the
// bin-only modules reach it as `crate::config` and friends.
use lumen_app::{
    catalog, config, doctor, flash_next, hardware, memory_plan, models, pack_build, server, sysinfo,
};
use state::AppState;
use tauri::Manager;

fn main() {
    // Surface the Hub token at startup so users who configured one can see it took effect (no
    // token value is logged: only where it came from). A token unlocks gated HF repos and raises
    // the anonymous rate limit ceiling for periodic update checks.
    match models::hub_token().map(|(_, source)| source) {
        Some(models::TokenSource::Env(name)) => {
            eprintln!(
                "[lumen-app] HuggingFace token detected via ${name} — gated repos accessible"
            );
        }
        Some(models::TokenSource::File(path)) => {
            eprintln!(
                "[lumen-app] HuggingFace token read from {} (hf auth login) — gated repos accessible",
                path.display()
            );
        }
        None => {
            eprintln!(
                "[lumen-app] no HuggingFace token configured (HF_TOKEN / HUGGING_FACE_HUB_TOKEN, or `hf auth login`); anonymous HF access only — gated repos will 401"
            );
        }
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        // LaunchAgent (not the AppleScript login item): the latter drives System
        // Events and so raises an Automation permission prompt on first use.
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            None,
        ))
        .setup(|app| {
            let state = AppState::load(app.handle())?;
            app.manage(state);
            // Detached: engine start-up takes a while and must not hold the
            // window back. No-op unless `server.auto_start_server` is set.
            tauri::async_runtime::spawn(commands::auto_start_server(app.handle().clone()));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_config,
            commands::preview_memory_plan,
            commands::update_server_config,
            commands::update_quant_config,
            commands::update_context_config,
            commands::update_advanced_config,
            commands::update_flash_next_config,
            commands::update_env_overrides,
            commands::typed_env_keys,
            commands::list_models,
            commands::get_catalog,
            commands::refresh_catalog,
            commands::set_active_model,
            commands::add_local_model,
            commands::delete_model,
            commands::download_model,
            commands::check_model_updates,
            commands::check_model_access,
            commands::get_launch_at_login,
            commands::set_launch_at_login,
            commands::start_server,
            commands::stop_server,
            commands::server_status,
            commands::server_metrics,
            commands::generate_image,
            commands::open_config_dir,
            commands::get_system_info,
            commands::get_memory_usage,
            commands::reset_memory_caps,
            commands::doctor_run,
            commands::doctor_fix,
            commands::doctor_probe_ssd,
            commands::doctor_probe_cancel,
            commands::measure_hardware,
            commands::cancel_measure,
            commands::flash_next_status,
            commands::start_pack_build,
            commands::start_copy_build,
            commands::cancel_pack_build,
            updater::check_for_updates,
            updater::install_update,
            updater::current_version,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Lumen")
        .run(|app_handle, event| {
            // Tauri may std::process::exit() after this returns, which skips
            // tokio runtime drop and therefore skips Child::kill_on_drop on
            // the sidecar. Send SIGTERM → SIGKILL synchronously here so the
            // server's port + RAM are reclaimed before the app process dies.
            if let tauri::RunEvent::ExitRequested { .. } = event {
                let state: tauri::State<AppState> = app_handle.state();
                state.supervisor.shutdown_blocking();
            }
        });
}

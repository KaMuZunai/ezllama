mod chat;
mod download;
mod model;
mod paths;
mod setup;
mod state;
mod system;
mod tray;
mod update;

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Manager, RunEvent, State, WindowEvent};
use tauri_plugin_autostart::ManagerExt as _;
use tauri_plugin_dialog::DialogExt as _;
use tauri_plugin_notification::NotificationExt as _;
use tauri_plugin_opener::OpenerExt as _;

use state::{Ctx, ModelRt, ModelState, Settings, SetupState, Shared};

#[tauri::command]
async fn system_info() -> system::SystemInfo {
    tokio::task::spawn_blocking(|| system::info(setup::DISK_GB)).await.unwrap_or_default()
}

#[tauri::command]
fn setup_state(ctx: State<Shared>) -> SetupState {
    ctx.setup.lock().unwrap().clone()
}

#[tauri::command]
fn start_setup(ctx: State<Shared>) {
    tauri::async_runtime::spawn(setup::run(ctx.inner().clone()));
}

#[tauri::command]
fn cancel_setup(ctx: State<Shared>) {
    setup::cancel(ctx.inner());
}

/// Moves the data folder (before anything is installed): the folder picked gets an "ezllama" folder inside it.
#[tauri::command]
async fn choose_data_dir(app: AppHandle, ctx: State<'_, Shared>) -> Result<Option<String>, String> {
    if ctx.setup.lock().unwrap().running {
        return Err("Pause the install first.".into());
    }
    let Some(picked) = app.dialog().file().set_title("Where should ezllama keep the model?").blocking_pick_folder() else {
        return Ok(None);
    };
    let mut dir = picked.into_path().map_err(|e| e.to_string())?;
    if dir.file_name().is_none_or(|n| n != "ezllama") {
        dir.push("ezllama");
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("That folder can't be used: {e}"))?;
    paths::set_data_dir(&dir).map_err(|e| e.to_string())?;
    *ctx.setup.lock().unwrap() = setup::initial_state();
    ctx.emit_setup();
    Ok(Some(dir.to_string_lossy().into_owned()))
}

#[tauri::command]
fn get_settings(ctx: State<Shared>) -> Settings {
    ctx.settings.lock().unwrap().clone()
}

#[tauri::command]
async fn save_settings(app: AppHandle, ctx: State<'_, Shared>, settings: Settings) -> Result<(), String> {
    let next = settings.clean();
    let before = {
        let mut s = ctx.settings.lock().unwrap();
        let before = s.clone();
        // the window does not set these: the hint flag, and the key (only `new_api_key` changes it)
        *s = Settings { tray_hint_shown: before.tray_hint_shown, api_key: before.api_key.clone(), ..next.clone() };
        s.save();
        before
    };
    if before.autostart != next.autostart {
        let auto = app.autolaunch();
        let r = if next.autostart { auto.enable() } else { auto.disable() };
        if let Err(e) = r {
            eprintln!("autostart: {e}");
        }
    }
    ctx.set_model(|_| {}); // recomputes "needs a reload"
    if before.thinking != next.thinking {
        model::push_defaults(ctx.inner()).await;
    }
    Ok(())
}

/// Replaces the local API key; the window gets the settings back with the new one.
#[tauri::command]
fn new_api_key(ctx: State<Shared>) -> Settings {
    let s = {
        let mut s = ctx.settings.lock().unwrap();
        s.api_key = state::new_api_key();
        s.save();
        s.clone()
    };
    ctx.set_model(|_| {}); // an enforced key that changed needs a reload
    s
}

#[tauri::command]
fn model_state(ctx: State<Shared>) -> ModelState {
    ctx.model.lock().unwrap().state.clone()
}

#[tauri::command]
fn load_model(ctx: State<Shared>) -> Result<(), String> {
    if !ctx.setup.lock().unwrap().installed {
        return Err("Finish the install first.".into());
    }
    if matches!(ctx.update.lock().unwrap().status.as_str(), "updating" | "restarting") {
        return Err("ezllama is updating. The model can be loaded when that is done.".into());
    }
    tauri::async_runtime::spawn(model::load(ctx.inner().clone()));
    Ok(())
}

#[tauri::command]
fn unload_model(ctx: State<Shared>) {
    tauri::async_runtime::spawn(model::unload(ctx.inner().clone()));
}

/// The meters' numbers.  None while the window is hidden in the tray: asking the graphics driver every two seconds
/// is not something to do behind a game.
#[tauri::command]
async fn stats(app: AppHandle, ctx: State<'_, Shared>) -> Result<Option<model::Stats>, String> {
    let visible = app.get_webview_window("main").and_then(|w| w.is_visible().ok()).unwrap_or(false);
    if !visible {
        return Ok(None);
    }
    Ok(Some(model::stats(ctx.inner().clone()).await))
}

#[tauri::command]
fn chat_send(ctx: State<Shared>, id: String, messages: serde_json::Value) {
    tauri::async_runtime::spawn(chat::send(ctx.inner().clone(), id, messages));
}

#[tauri::command]
fn chat_stop(ctx: State<Shared>, id: String) {
    chat::stop(ctx.inner(), &id);
}

#[tauri::command]
fn open_data_dir(app: AppHandle) {
    let dir = paths::data_dir();
    std::fs::create_dir_all(&dir).ok();
    let _ = app.opener().open_path(dir.to_string_lossy(), None::<&str>);
}

#[tauri::command]
fn open_log(app: AppHandle) {
    let _ = app.opener().open_path(model::server_log().to_string_lossy(), None::<&str>);
}

#[tauri::command]
fn update_state(ctx: State<Shared>) -> update::UpdateState {
    ctx.update.lock().unwrap().clone()
}

#[tauri::command]
fn check_updates(ctx: State<Shared>) {
    tauri::async_runtime::spawn(update::check(ctx.inner().clone(), true));
}

#[tauri::command]
fn apply_update(ctx: State<Shared>) {
    tauri::async_runtime::spawn(update::apply(ctx.inner().clone()));
}

/// Where a newer version can be downloaded by hand (what the banner offers where the app cannot install it).
#[tauri::command]
fn open_update_page(app: AppHandle, ctx: State<Shared>) {
    let page = ctx.update.lock().unwrap().page.clone();
    let _ = app.opener().open_url(page, None::<&str>);
}

/// Unloads the model and ends the app.
pub fn quit(app: &AppHandle) {
    if let Some(ctx) = app.try_state::<Shared>() {
        setup::cancel(ctx.inner());
        model::kill_now(ctx.inner());
    }
    app.exit(0);
}

fn on_close(window: &tauri::Window) -> bool {
    let app = window.app_handle();
    let Some(ctx) = app.try_state::<Shared>() else { return false };
    let (to_tray, hinted) = {
        let s = ctx.settings.lock().unwrap();
        (s.close_to_tray, s.tray_hint_shown)
    };
    let installing = ctx.setup.lock().unwrap().running;
    if !to_tray && !installing {
        return false;
    }
    let _ = window.hide();
    if !hinted {
        let _ = app
            .notification()
            .builder()
            .title("ezllama is still running")
            .body("It sits in the tray, next to the clock. Right-click its icon to quit.")
            .show();
        let mut s = ctx.settings.lock().unwrap();
        s.tray_hint_shown = true;
        s.save();
    }
    true
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // `ezllama --diagnose FILE` writes what the first screen checks to FILE and ends, without a window: for the
    // build's own test, and for looking into a PC the app refuses.
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--diagnose") {
        let report = serde_json::json!({
            "system": system::info(setup::DISK_GB),
            "dataDir": paths::data_dir(),
            "engineDir": paths::engine_dir(),
        });
        let out = args.get(i + 1).cloned().unwrap_or_else(|| "ezllama-diagnose.json".into());
        let _ = std::fs::write(out, serde_json::to_string_pretty(&report).unwrap_or_default());
        return;
    }

    // Linux: WebKitGTK's DMA-BUF renderer ends the app on Wayland with NVIDIA's driver ("Error 71 (Protocol
    // error) dispatching to Wayland display"), and an NVIDIA card is what this app is for.
    #[cfg(target_os = "linux")]
    if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
        // no other thread exists yet
        unsafe { std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1") };
    }

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| tray::show_main(app)))
        .plugin(tauri_plugin_autostart::init(tauri_plugin_autostart::MacosLauncher::LaunchAgent, Some(vec!["--hidden"])))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let settings = Settings::load();
            settings.save(); // a first run keeps the API key it was just given
            model::reap_stale();
            let ctx: Shared = Arc::new(Ctx {
                app: app.handle().clone(),
                setup: Mutex::new(setup::initial_state()),
                setup_cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
                model: Mutex::new(ModelRt {
                    state: model::initial(&settings),
                    pid: None,
                    loaded_with: None,
                    abort: Arc::new(AtomicBool::new(false)),
                }),
                model_op: tokio::sync::Mutex::new(()),
                chats: Mutex::new(HashMap::new()),
                last_tps: Mutex::new(None),
                update: Mutex::new(update::UpdateState::new()),
                http: reqwest::Client::builder()
                    .user_agent("ezllama")
                    .connect_timeout(std::time::Duration::from_secs(20))
                    .build()
                    .expect("http client"),
                settings: Mutex::new(settings.clone()),
            });
            app.manage(ctx.clone());
            if let Err(e) = tray::build(app.handle()) {
                eprintln!("tray: {e}"); // the window still works without it
            }
            if !std::env::args().any(|a| a == "--hidden") {
                tray::show_main(app.handle());
            }
            let installed = ctx.setup.lock().unwrap().installed;
            let upgrade = ctx.setup.lock().unwrap().upgrade;
            if !installed && (upgrade || std::env::args().any(|a| a == "--install")) {
                // the install without the button: an installed ezllama getting this version's engine, and the
                // build's test
                tauri::async_runtime::spawn(setup::run(ctx.clone()));
            }
            if std::env::args().any(|a| a == "--update") {
                update::at_start(ctx.clone());
            } else {
                update::watch(ctx.clone());
            }
            if settings.auto_load && installed {
                tauri::async_runtime::spawn(model::load(ctx));
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if on_close(window) {
                    api.prevent_close();
                } else {
                    api.prevent_close();
                    quit(window.app_handle());
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            system_info,
            setup_state,
            start_setup,
            cancel_setup,
            choose_data_dir,
            get_settings,
            save_settings,
            new_api_key,
            model_state,
            load_model,
            unload_model,
            stats,
            chat_send,
            chat_stop,
            open_data_dir,
            open_log,
            update_state,
            check_updates,
            apply_update,
            open_update_page
        ])
        .build(tauri::generate_context!())
        .expect("error while building ezllama");
    app.run(|app, event| match event {
        // nothing but Quit (tray, or closing the window with "keep running" off) ends the app
        RunEvent::ExitRequested { api, code, .. } => {
            if code.is_none() {
                api.prevent_exit();
            }
        }
        RunEvent::Exit => {
            if let Some(ctx) = app.try_state::<Shared>() {
                model::kill_now(ctx.inner());
            }
        }
        _ => {}
    });
}

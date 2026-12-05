//! The tray icon: closing the window leaves ezllama here, with the model still loaded.
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, Wry};

use crate::state::{ModelState, Shared};

pub struct TrayItems {
    toggle: MenuItem<Wry>,
}

pub fn show_main(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

pub fn build(app: &AppHandle) -> tauri::Result<()> {
    let open = MenuItem::with_id(app, "open", "Open ezllama", true, None::<&str>)?;
    let toggle = MenuItem::with_id(app, "toggle", "Load model", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&open, &toggle, &PredefinedMenuItem::separator(app)?, &quit])?;
    let mut tray = TrayIconBuilder::with_id("main")
        .tooltip("ezllama")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, e| match e.id.as_ref() {
            "open" => show_main(app),
            "toggle" => {
                let ctx = app.state::<Shared>().inner().clone();
                let status = ctx.model.lock().unwrap().state.status.clone();
                let installed = ctx.setup.lock().unwrap().installed;
                if !installed {
                    show_main(app);
                } else if status == "ready" || status == "starting" {
                    tauri::async_runtime::spawn(crate::model::unload(ctx));
                } else {
                    tauri::async_runtime::spawn(crate::model::load(ctx));
                }
            }
            "quit" => crate::quit(app),
            _ => {}
        })
        .on_tray_icon_event(|tray, e| {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = e {
                show_main(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    app.manage(TrayItems { toggle });
    Ok(())
}

pub fn refresh(app: &AppHandle, state: &ModelState) {
    let Some(items) = app.try_state::<TrayItems>() else { return };
    let (text, enabled) = match state.status.as_str() {
        "ready" => ("Unload model", true),
        "starting" => ("Stop loading", true),
        "stopping" => ("Unloading", false),
        _ => ("Load model", true),
    };
    let _ = items.toggle.set_text(text);
    let _ = items.toggle.set_enabled(enabled);
    if let Some(tray) = app.tray_by_id("main") {
        let tip = match state.status.as_str() {
            "ready" => "ezllama: model loaded",
            "starting" => "ezllama: loading the model",
            _ => "ezllama: model not loaded",
        };
        let _ = tray.set_tooltip(Some(tip));
    }
}

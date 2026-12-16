//! Where things live.  One data folder holds everything ezllama downloads; its location can be moved (setup's
//! "Change folder") and is remembered in a small file in the OS config folder.
use std::path::PathBuf;

/// The app's identifier (tauri.conf.json).  Its folders under the user's local and roaming data are the ones the
/// Windows uninstaller removes when "Delete the application data" is ticked, so the 55 GB of model go with the app.
const APP_ID: &str = "com.ezllama.app";

fn location_file() -> PathBuf {
    dirs::config_dir().unwrap_or_else(|| PathBuf::from(".")).join(APP_ID).join("location.json")
}

pub fn default_data_dir() -> PathBuf {
    let dir = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join(APP_ID);
    // The engine opens its files through the C runtime, which on Windows cannot name every path: a user folder
    // with characters outside the system's code page (C:\Users\<name in another script>) would stop the model
    // from loading.  Such a PC gets a plain folder on the system drive instead.
    #[cfg(windows)]
    if !dir.to_string_lossy().is_ascii() {
        let drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into());
        return PathBuf::from(format!("{drive}\\ezllama"));
    }
    dir
}

pub fn data_dir() -> PathBuf {
    if let Ok(d) = std::env::var("EZLLAMA_DATA_DIR") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    if let Ok(text) = std::fs::read_to_string(location_file()) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(d) = v.get("dataDir").and_then(|d| d.as_str()) {
                return PathBuf::from(d);
            }
        }
    }
    default_data_dir()
}

pub fn set_data_dir(dir: &std::path::Path) -> std::io::Result<()> {
    let f = location_file();
    if let Some(p) = f.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(f, serde_json::json!({ "dataDir": dir }).to_string())
}

/// The engine package: a folder with strata/ (the Strata Terminal, with its own Python), tools/ (ezllama's launcher
/// and prepare step) and VERSION.  EZLLAMA_ENGINE_DIR points a development build at a local one (then nothing is
/// downloaded for it).
pub fn engine_dir() -> PathBuf {
    match std::env::var("EZLLAMA_ENGINE_DIR") {
        Ok(d) if !d.is_empty() => PathBuf::from(d),
        _ => data_dir().join("engine"),
    }
}

pub fn engine_is_local() -> bool {
    std::env::var("EZLLAMA_ENGINE_DIR").map(|d| !d.is_empty()).unwrap_or(false)
}

pub fn model_dir() -> PathBuf {
    data_dir().join("model")
}

pub fn run_dir() -> PathBuf {
    data_dir().join("run")
}

pub fn python() -> PathBuf {
    let e = engine_dir().join("strata").join("python");
    if cfg!(windows) { e.join("python.exe") } else { e.join("bin").join("python3") }
}

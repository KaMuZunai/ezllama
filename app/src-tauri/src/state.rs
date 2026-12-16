//! The shapes the window and the backend share (src/api.ts mirrors them), and the app's shared state.
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter};

use crate::paths;

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub context: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub thinking: String,
    pub vision: bool,
    pub auto_load: bool,
    pub autostart: bool,
    pub close_to_tray: bool,
    pub port: u16,
    /// the key shown for apps that ask for one; enforced by the server only with `require_key`
    pub api_key: String,
    pub require_key: bool,
    /// the tray hint is shown once
    pub tray_hint_shown: bool,
}

impl Default for Settings {
    fn default() -> Self {
        // The model makers' recommended sampling (thinking mode) and the model's full native context.
        Settings {
            context: 1_048_576,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            thinking: "high".into(),
            vision: true,
            auto_load: false,
            autostart: false,
            close_to_tray: true,
            port: 8080,
            api_key: new_api_key(),
            require_key: false,
            tray_hint_shown: false,
        }
    }
}

/// A local key: "ez-" and 32 random hex digits.
pub fn new_api_key() -> String {
    format!("ez-{}", uuid::Uuid::new_v4().simple())
}

impl Settings {
    fn file() -> std::path::PathBuf {
        paths::data_dir().join("settings.json")
    }

    pub fn load() -> Settings {
        std::fs::read_to_string(Self::file())
            .ok()
            .and_then(|t| serde_json::from_str::<Settings>(&t).ok())
            .map(Settings::clean)
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let f = Self::file();
        if let Some(p) = f.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        if let Ok(t) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(f, t);
        }
    }

    pub fn clean(mut self) -> Settings {
        self.context = self.context.clamp(16_384, 1_048_576);
        self.temperature = self.temperature.clamp(0.0, 2.0);
        self.top_p = self.top_p.clamp(0.05, 1.0);
        self.top_k = self.top_k.clamp(1, 200);
        if !["off", "low", "high", "xhigh"].contains(&self.thinking.as_str()) {
            self.thinking = "high".into();
        }
        if self.port < 1024 {
            self.port = 8080;
        }
        if self.api_key.len() < 16 || !self.api_key.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
            self.api_key = new_api_key();
        }
        self
    }
}

#[derive(Clone, Serialize, Default, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Step {
    pub id: String,
    pub title: String,
    pub status: String, // pending | running | done | error
    pub detail: String,
    pub progress: Option<f64>,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub speed: f64,
    pub eta_s: Option<u64>,
    pub error: Option<String>,
}

#[derive(Clone, Serialize, Default, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SetupState {
    pub installed: bool,
    /// not a first install: an installed ezllama is getting this version's engine
    pub upgrade: bool,
    pub running: bool,
    pub steps: Vec<Step>,
    pub download_gb: u64,
    pub disk_gb: u64,
}

#[derive(Clone, Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ModelState {
    pub status: String, // stopped | starting | ready | stopping | error
    pub message: String,
    pub error: Option<String>,
    pub port: u16,
    pub context: u64,
    pub needs_reload: bool,
    /// something the person should know about this load (a smaller context than asked, too little RAM)
    pub note: String,
}

/// What a loaded model was started with: a change to any of these needs a reload.
#[derive(Clone, PartialEq, Debug)]
pub struct LoadKey {
    pub context: u64,
    pub vision: bool,
    /// the key the server enforces, if any
    pub key: Option<String>,
}

impl LoadKey {
    pub fn of(s: &Settings) -> LoadKey {
        LoadKey { context: s.context, vision: s.vision, key: s.require_key.then(|| s.api_key.clone()) }
    }
}

pub struct ModelRt {
    pub state: ModelState,
    pub pid: Option<u32>,
    pub loaded_with: Option<LoadKey>,
    /// set by "unload" while a load is still waiting for the engine: the load then ends quietly
    pub abort: Arc<AtomicBool>,
}

pub struct Ctx {
    pub app: AppHandle,
    pub settings: Mutex<Settings>,
    pub setup: Mutex<SetupState>,
    pub setup_cancel: Mutex<Arc<AtomicBool>>,
    pub model: Mutex<ModelRt>,
    /// one load or unload at a time
    pub model_op: tokio::sync::Mutex<()>,
    pub chats: Mutex<HashMap<String, Arc<AtomicBool>>>,
    pub last_tps: Mutex<Option<f64>>,
    pub update: Mutex<crate::update::UpdateState>,
    pub http: reqwest::Client,
}

pub type Shared = Arc<Ctx>;

impl Ctx {
    pub fn emit_setup(&self) {
        let s = self.setup.lock().unwrap().clone();
        let _ = self.app.emit("setup", s);
    }

    pub fn emit_update(&self) {
        let u = self.update.lock().unwrap().clone();
        let _ = self.app.emit("update", u);
    }

    pub fn emit_model(&self) {
        let s = self.model.lock().unwrap().state.clone();
        let _ = self.app.emit("model", s.clone());
        crate::tray::refresh(&self.app, &s);
    }

    pub fn set_model(&self, f: impl FnOnce(&mut ModelRt)) {
        {
            let mut m = self.model.lock().unwrap();
            f(&mut m);
            let key = LoadKey::of(&self.settings.lock().unwrap());
            m.state.needs_reload = m.state.status == "ready" && m.loaded_with.as_ref().is_some_and(|k| *k != key);
        }
        self.emit_model();
    }
}

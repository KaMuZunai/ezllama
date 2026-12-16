//! Updates.  Two things can be newer than what is installed: the app (an installer on the latest release, described
//! by the release's `latest.json`) and the engine package (the same release tag, with a higher build number).
//! The app looks shortly after it starts and every six hours; it installs nothing until the person says so.
//!
//! Trust: both downloads come from the project's GitHub releases over HTTPS and are checked against the SHA-256
//! published beside them, as the engine package is at the first install.
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tauri::Manager;
use tauri_plugin_notification::NotificationExt as _;

use crate::download;
use crate::state::Shared;
use crate::{model, paths, setup};

const MANIFEST: &str = "https://github.com/KaMuZunai/ezllama/releases/latest/download/latest.json";
const RELEASES: &str = "https://github.com/KaMuZunai/ezllama/releases/latest";
const EVERY: Duration = Duration::from_secs(6 * 3600);

#[derive(Clone, Serialize, Default, Debug)]
#[serde(rename_all = "camelCase")]
pub struct UpdateState {
    /// the version that is running
    pub current: String,
    /// idle | checking | updating | restarting
    pub status: String,
    /// a newer app version, if there is one
    pub app_version: Option<String>,
    /// whether this app can install it itself (Windows; Linux when it runs as an AppImage it may replace); elsewhere
    /// the download page is offered
    pub app_installable: bool,
    /// a newer engine package is there
    pub engine: bool,
    /// what the new version brings, in a sentence or two
    pub notes: String,
    pub download_mb: u64,
    /// while updating: what is happening, and how far it is (None: no bar)
    pub detail: String,
    pub progress: Option<f64>,
    pub error: Option<String>,
    /// a check has finished since the app started, and it reached the server
    pub checked: bool,
    pub page: String,
}

impl UpdateState {
    pub fn new() -> UpdateState {
        UpdateState {
            current: env!("CARGO_PKG_VERSION").into(),
            status: "idle".into(),
            app_installable: cfg!(windows) || appimage().is_some(),
            page: RELEASES.into(),
            ..Default::default()
        }
    }

    pub fn available(&self) -> bool {
        self.app_version.is_some() || self.engine
    }
}

#[derive(Deserialize, Clone, Debug)]
struct Installer {
    url: String,
    sha256: String,
    #[serde(default)]
    size: u64,
}

#[derive(Deserialize, Clone, Debug)]
struct Manifest {
    version: String,
    #[serde(default)]
    notes: String,
    #[serde(default)]
    page: String,
    windows: Option<Installer>,
    /// the AppImage
    linux: Option<Installer>,
}

/// On Linux: the AppImage this app runs from, if it is one and its folder can be written to (an AppImage replaces
/// itself; a package from the distribution's installer is the installer's to update).
fn appimage() -> Option<std::path::PathBuf> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let path = std::path::PathBuf::from(std::env::var_os("APPIMAGE")?);
    let dir = path.parent()?;
    let probe = dir.join(format!(".ezllama-write-test-{}", std::process::id()));
    std::fs::write(&probe, b"").ok()?;
    std::fs::remove_file(&probe).ok();
    path.is_file().then_some(path)
}

impl Manifest {
    /// What this app can install itself, on this system.
    fn installer(&self) -> Option<Installer> {
        if cfg!(windows) {
            self.windows.clone()
        } else if appimage().is_some() {
            self.linux.clone()
        } else {
            None
        }
    }
}

#[derive(Deserialize, Debug)]
struct EnginePackage {
    #[serde(default)]
    build: u64,
    #[serde(default)]
    size: u64,
}

fn manifest_url() -> String {
    // EZLLAMA_UPDATE_URL points a test at another latest.json
    std::env::var("EZLLAMA_UPDATE_URL").ok().filter(|u| !u.is_empty()).unwrap_or_else(|| MANIFEST.into())
}

/// "0.10.2" -> [0, 10, 2]; anything that is not a number counts as 0.
fn parts(version: &str) -> Vec<u64> {
    version.trim().trim_start_matches('v').split('.').map(|p| p.parse().unwrap_or(0)).collect()
}

pub fn newer(candidate: &str, than: &str) -> bool {
    let (mut a, mut b) = (parts(candidate), parts(than));
    let n = a.len().max(b.len());
    a.resize(n, 0);
    b.resize(n, 0);
    a > b
}

fn set(ctx: &Shared, f: impl FnOnce(&mut UpdateState)) {
    f(&mut ctx.update.lock().unwrap());
    ctx.emit_update();
}

async fn get_json<T: serde::de::DeserializeOwned>(ctx: &Shared, url: &str) -> Result<Option<T>> {
    let r = ctx.http.get(url).timeout(Duration::from_secs(30)).send().await?;
    if r.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(None); // a release without this file: nothing to say about it
    }
    Ok(Some(r.error_for_status()?.json::<T>().await?))
}

async fn look(ctx: &Shared) -> Result<(Option<Manifest>, Option<EnginePackage>)> {
    let manifest = get_json::<Manifest>(ctx, &manifest_url()).await?;
    let manifest = manifest.filter(|m| newer(&m.version, env!("CARGO_PKG_VERSION")));
    // the engine: only one this app installed itself, and only once the install is complete
    let installed = ctx.setup.lock().unwrap().installed;
    let mut engine = None;
    if installed && !paths::engine_is_local() {
        let name = setup::engine_asset().replace(".zip", ".json");
        if let Some(pkg) = get_json::<EnginePackage>(ctx, &format!("{}{name}", setup::engine_base())).await? {
            if pkg.build > setup::engine_build() {
                engine = Some(pkg);
            }
        }
    }
    Ok((manifest, engine))
}

/// Looks for updates.  `asked`: the person pressed the button, so a failure is worth showing; the app's own checks
/// fail quietly (no network, GitHub unreachable).
pub async fn check(ctx: Shared, asked: bool) {
    {
        let mut u = ctx.update.lock().unwrap();
        if u.status != "idle" {
            return;
        }
        u.status = "checking".into();
        if asked {
            u.error = None;
        }
    }
    ctx.emit_update();
    let found = look(&ctx).await;
    let mut tell = None;
    set(&ctx, |u| {
        u.status = "idle".into();
        match found {
            Ok((manifest, engine)) => {
                let before = u.app_version.clone();
                u.checked = true;
                u.error = None;
                u.engine = engine.is_some();
                u.download_mb = engine.as_ref().map(|e| e.size / 1_000_000).unwrap_or(0);
                match manifest {
                    Some(m) => {
                        let installer = m.installer();
                        u.app_installable = installer.is_some();
                        u.download_mb += installer.map(|w| w.size / 1_000_000).unwrap_or(0);
                        if !m.page.is_empty() {
                            u.page = m.page.clone();
                        }
                        u.notes = m.notes.clone();
                        u.app_version = Some(m.version.clone());
                        if before.as_deref() != Some(m.version.as_str()) {
                            tell = Some(m.version);
                        }
                    }
                    None => {
                        u.app_version = None;
                        u.notes = String::new();
                    }
                }
            }
            Err(e) if asked => u.error = Some(format!("Couldn't look for updates: {}", plain(&e))),
            Err(_) => {}
        }
    });
    // in the tray, a new version is said once; in the window, the banner says it
    if let Some(version) = tell {
        let hidden = ctx.app.get_webview_window("main").and_then(|w| w.is_visible().ok()) == Some(false);
        if hidden {
            let _ = ctx
                .app
                .notification()
                .builder()
                .title(format!("ezllama {version} is available"))
                .body("Open ezllama to update.")
                .show();
        }
    }
}

fn plain(e: &anyhow::Error) -> String {
    let text = format!("{e:#}");
    if text.contains("error sending request") || text.contains("dns error") || text.contains("timed out") {
        "the update server could not be reached. Is this PC online?".into()
    } else {
        text
    }
}

/// The app's own checks: one soon after the start, then one every six hours.
pub fn watch(ctx: Shared) {
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_secs(15)).await;
        loop {
            check(ctx.clone(), false).await;
            tokio::time::sleep(EVERY).await;
        }
    });
}

/// Installs what the last check found: the engine package first (the app stays open), then the app's installer,
/// which closes this app and opens the new one.
pub async fn apply(ctx: Shared) {
    {
        let mut u = ctx.update.lock().unwrap();
        if u.status != "idle" || !u.available() {
            return;
        }
        if ctx.setup.lock().unwrap().running {
            u.error = Some("Wait for the install to finish, then update.".into());
            drop(u);
            ctx.emit_update();
            return;
        }
        u.status = "updating".into();
        u.error = None;
        u.detail = "Getting ready".into();
        u.progress = None;
    }
    ctx.emit_update();
    match run(&ctx).await {
        Ok(true) => {} // the installer runs and this app is about to close
        Ok(false) => set(&ctx, |u| {
            u.status = "idle".into();
            u.detail = String::new();
            u.progress = None;
        }),
        Err(e) => set(&ctx, |u| {
            u.status = "idle".into();
            u.detail = String::new();
            u.progress = None;
            u.error = Some(format!("The update didn't finish: {e:#}"));
        }),
    }
}

/// Ok(true): the app's installer was started.
async fn run(ctx: &Shared) -> Result<bool> {
    // what is there now, not what an hour-old check saw
    let (manifest, engine) = look(ctx).await.map_err(|e| anyhow!(plain(&e)))?;
    let was_loaded = matches!(ctx.model.lock().unwrap().state.status.as_str(), "ready" | "starting");
    let cancel = AtomicBool::new(false);

    if engine.is_some() {
        // the engine's programs cannot be replaced while they run
        set(ctx, |u| u.detail = "Unloading the model".into());
        model::unload(ctx.clone()).await;
        let c = ctx.clone();
        setup::install_engine(&ctx.http, &cancel, |what, done, total, _| {
            set(&c, |u| {
                u.detail = format!("{what} the engine").replace("Checking the download the engine", "Checking the engine");
                u.progress = (total > 0).then(|| done as f64 / total as f64);
            })
        })
        .await?;
        set(ctx, |u| u.engine = false);
    }

    let installer = manifest.as_ref().and_then(|m| m.installer());
    let Some((m, w)) = manifest.zip(installer) else {
        // nothing this app installs itself (no newer app, or a package the system's installer owns): the model
        // comes back if it was loaded
        if engine.is_some() && !setup::prepare_again_if_needed(ctx) && was_loaded {
            tauri::async_runtime::spawn(model::load(ctx.clone()));
        }
        return Ok(false);
    };

    // Windows: the installer, into the downloads folder.  Linux: the new AppImage, next to the one that runs, so
    // that it can take its place in one step.
    let file = match appimage() {
        Some(running) => running.with_file_name(format!(".ezllama-{}.AppImage", m.version)),
        None => paths::data_dir().join("downloads").join(format!("ezllama_{}_x64-setup.exe", m.version)),
    };
    std::fs::remove_file(&file).ok(); // a leftover of an earlier try is not trusted
    std::fs::remove_file(download::part_path(&file)).ok();
    let c = ctx.clone();
    download::fetch(&ctx.http, &w.url, &file, (w.size > 0).then_some(w.size), &cancel, |done, total, _| {
        set(&c, |u| {
            u.detail = format!("Downloading ezllama {}", m.version);
            u.progress = (total > 0).then(|| done as f64 / total as f64);
        })
    })
    .await
    .context("The new version could not be downloaded")?;
    if download::sha256(&file, &cancel, |_, _| {}).await? != w.sha256.to_lowercase() {
        std::fs::remove_file(&file).ok();
        bail!("The download was damaged on the way. Try again.");
    }

    set(ctx, |u| {
        u.status = "restarting".into();
        u.detail = "Installing. ezllama closes and opens again by itself.".into();
        u.progress = None;
    });
    model::unload(ctx.clone()).await;
    match appimage() {
        Some(running) => replace_appimage(&file, &running)?,
        None => start_installer(&file)?,
    }
    // the installer (Windows) or the new AppImage's start (Linux) waits for this app to be gone
    let app = ctx.app.clone();
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(Duration::from_millis(800)).await;
        crate::quit(&app);
    });
    Ok(true)
}

/// The installer in its unattended form: a small progress window, no questions, the same folder as before, and the
/// app started again at the end (/P passive, /R restart, /UPDATE keep what an update keeps).
fn start_installer(file: &std::path::Path) -> Result<()> {
    let mut c = std::process::Command::new(file);
    c.args(["/P", "/R", "/UPDATE"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0000_0008 | 0x0000_0200); // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: it outlives this app
    }
    c.spawn().map(|_| ()).context("The installer could not be started")
}

/// Linux: the new AppImage takes the place of the one that runs (which keeps running from what it has open), and
/// a small shell starts it once this app is gone: started earlier, it would find this one and hand over to it.
fn replace_appimage(new: &std::path::Path, running: &std::path::Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::process::CommandExt;
        std::fs::set_permissions(new, std::fs::Permissions::from_mode(0o755))?;
        std::fs::rename(new, running).context("The new version could not be put in place")?;
        let mut c = std::process::Command::new("sh");
        c.arg("-c")
            .arg(r#"while kill -0 "$1" 2>/dev/null; do sleep 0.2; done; exec "$2""#)
            .arg("sh")
            .arg(std::process::id().to_string())
            .arg(running)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .process_group(0);
        // what the running AppImage set up for itself points into its own mount, which goes away with it
        for (key, value) in crate::system::outside_appimage() {
            match value {
                Some(v) => c.env(key, v),
                None => c.env_remove(key),
            };
        }
        c.spawn().map(|_| ()).context("The new version could not be started")
    }
    #[cfg(not(unix))]
    {
        let _ = (new, running);
        bail!("not an AppImage")
    }
}

static STARTED: AtomicBool = AtomicBool::new(false);

/// `ezllama --update`: look and update without the button (the build's test starts it this way).
pub fn at_start(ctx: Shared) {
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    tauri::async_runtime::spawn(async move {
        check(ctx.clone(), true).await;
        let found = ctx.update.lock().unwrap().clone();
        log(&format!("--update: {found:?}"));
        apply(ctx.clone()).await;
        log(&format!("--update: after {:?}", ctx.update.lock().unwrap().clone()));
    });
}

fn log(line: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(paths::data_dir().join("update.log")) {
        let _ = writeln!(f, "{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::newer;

    #[test]
    fn versions_compare_by_number() {
        assert!(newer("0.1.2", "0.1.1"));
        assert!(newer("0.10.0", "0.9.9"));
        assert!(newer("v1.0", "0.9.9"));
        assert!(newer("0.1.1.1", "0.1.1"));
        assert!(!newer("0.1.1", "0.1.1"));
        assert!(!newer("0.1.0", "0.1.1"));
        assert!(!newer("garbage", "0.1.1"));
    }
}

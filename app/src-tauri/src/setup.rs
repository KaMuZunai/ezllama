//! The first-run install: the engine package, the model's files, and the one-time preparation of the model.
//! Every step can be stopped and started again; what is already on disk is kept.
use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::download::{self, PAUSED};
use crate::paths;
use crate::state::{SetupState, Shared, Step};

/// The engine release this app version installs (a release of the GitHub repository below).
pub const ENGINE_TAG: &str = "engine-v1";
pub const REPO: &str = "KaMuZunai/ezllama";

/// Unsloth's Qwen4-35B-A3B GGUFs at a fixed revision, so every install gets the same bytes.
const HF: &str = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/";

pub struct ModelFile {
    pub url_path: &'static str,
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub label: &'static str,
}

pub const MODEL_FILES: [ModelFile; 4] = [
    ModelFile {
        url_path: "mmproj-F16.gguf",
        name: "mmproj-F16.gguf",
        size: 899_283_200,
        sha256: "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6",
        label: "the part that reads pictures",
    },
    ModelFile {
        url_path: "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        name: "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        size: 2_006_805_984,
        sha256: "397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89",
        label: "the helper for faster answers",
    },
    ModelFile {
        url_path: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        name: "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        size: 11_520_258_240,
        sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        label: "the word table",
    },
    ModelFile {
        url_path: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        name: "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        size: 20_516_282_464,
        sha256: "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
        label: "the model itself",
    },
];

const ENGINE_GB: u64 = 1;
/// Model files, the prepared copy of the model, the engine, and room to breathe.
pub const DISK_GB: u64 = 62;

fn model_bytes() -> u64 {
    MODEL_FILES.iter().map(|f| f.size).sum()
}

pub fn gguf_dir() -> PathBuf {
    paths::model_dir().join("gguf")
}

fn ok_mark(file: &Path) -> PathBuf {
    let mut s = file.as_os_str().to_owned();
    s.push(".ok");
    PathBuf::from(s)
}

fn file_done(f: &ModelFile) -> bool {
    let p = gguf_dir().join(f.name);
    std::fs::metadata(&p).map(|m| m.len() == f.size).unwrap_or(false) && ok_mark(&p).exists()
}

pub fn engine_asset() -> String {
    format!("ezllama-engine-{}-x64.zip", if cfg!(windows) { "windows" } else { "linux" })
}

fn engine_done() -> bool {
    let dir = paths::engine_dir();
    if paths::engine_is_local() {
        return dir.join("serve").is_dir();
    }
    std::fs::read_to_string(dir.join("VERSION")).map(|v| v.trim() == ENGINE_TAG).unwrap_or(false)
}

fn prepared() -> bool {
    paths::model_dir().join("prepared.json").exists()
}

fn step(id: &str, title: &str, done: bool) -> Step {
    Step {
        id: id.into(),
        title: title.into(),
        status: if done { "done" } else { "pending" }.into(),
        ..Default::default()
    }
}

pub fn initial_state() -> SetupState {
    let (e, p) = (engine_done(), prepared());
    // a prepared model needs nothing downloaded any more
    let m = p || MODEL_FILES.iter().all(file_done);
    SetupState {
        installed: e && m && p,
        running: false,
        steps: vec![step("engine", "Engine", e), step("model", "AI model", m), step("prepare", "Getting the model ready", p)],
        download_gb: (model_bytes() as f64 / 1e9).round() as u64 + ENGINE_GB,
        disk_gb: DISK_GB,
    }
}

fn update(ctx: &Shared, id: &str, f: impl FnOnce(&mut Step)) {
    {
        let mut s = ctx.setup.lock().unwrap();
        if let Some(st) = s.steps.iter_mut().find(|s| s.id == id) {
            f(st);
        }
    }
    ctx.emit_setup();
}

fn progress(ctx: &Shared, id: &str, detail: &str, done: u64, total: u64, speed: f64) {
    update(ctx, id, |s| {
        s.detail = detail.into();
        s.bytes_done = done;
        s.bytes_total = total;
        s.speed = speed;
        s.progress = if total > 0 { Some(done as f64 / total as f64) } else { None };
        s.eta_s = if speed > 1.0 && total > done { Some(((total - done) as f64 / speed) as u64) } else { None };
    });
}

pub async fn run(ctx: Shared) {
    let cancel = {
        let mut s = ctx.setup.lock().unwrap();
        if s.running {
            return;
        }
        s.running = true;
        let c = Arc::new(AtomicBool::new(false));
        *ctx.setup_cancel.lock().unwrap() = c.clone();
        c
    };
    let order: [(&str, bool); 3] = [("engine", engine_done()), ("model", prepared() || MODEL_FILES.iter().all(file_done)), ("prepare", prepared())];
    for (id, done) in order {
        if done {
            update(&ctx, id, |s| {
                s.status = "done".into();
                s.error = None;
            });
            continue;
        }
        update(&ctx, id, |s| {
            *s = Step { id: s.id.clone(), title: s.title.clone(), status: "running".into(), ..Default::default() };
        });
        let r = match id {
            "engine" => engine_step(&ctx, &cancel).await,
            "model" => model_step(&ctx, &cancel).await,
            _ => prepare_step(&ctx, &cancel).await,
        };
        match r {
            Ok(()) => update(&ctx, id, |s| {
                s.status = "done".into();
                s.progress = Some(1.0);
                s.detail = String::new();
            }),
            Err(e) => {
                let paused = e.to_string() == PAUSED;
                update(&ctx, id, |s| {
                    s.status = if paused { "pending" } else { "error" }.into();
                    s.error = if paused { None } else { Some(format!("{e:#}")) };
                    s.speed = 0.0;
                    s.eta_s = None;
                });
                ctx.setup.lock().unwrap().running = false;
                ctx.emit_setup();
                return;
            }
        }
    }
    {
        let mut s = ctx.setup.lock().unwrap();
        s.running = false;
        s.installed = true;
    }
    ctx.emit_setup();
}

pub fn cancel(ctx: &Shared) {
    ctx.setup_cancel.lock().unwrap().store(true, Ordering::Relaxed);
}

// ---- the engine --------------------------------------------------------------------------------------------

/// Where the engine package comes from: the engine release.  EZLLAMA_ENGINE_BASE points a test at another place.
pub fn engine_base() -> String {
    match std::env::var("EZLLAMA_ENGINE_BASE") {
        Ok(b) if !b.is_empty() => format!("{}/", b.trim_end_matches('/')),
        _ => format!("https://github.com/{REPO}/releases/download/{ENGINE_TAG}/"),
    }
}

/// The installed engine package's build number (its BUILD.json).  Packages from before the numbers count as 0.
pub fn engine_build() -> u64 {
    std::fs::read_to_string(paths::engine_dir().join("BUILD.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|v| v.get("build")?.as_u64())
        .unwrap_or(0)
}

async fn engine_step(ctx: &Shared, cancel: &AtomicBool) -> Result<()> {
    let c = ctx.clone();
    install_engine(&ctx.http, cancel, |detail, done, total, speed| {
        if total > 0 {
            progress(&c, "engine", detail, done, total, speed);
        } else {
            update(&c, "engine", |s| {
                s.detail = detail.into();
                s.progress = None;
                s.bytes_total = 0;
            });
        }
    })
    .await
}

/// Downloads the engine package, checks it and puts it in place of the one that is there.  `on(what, done, total,
/// bytes per second)` reports; a total of 0 means "no bar for this part".  Used by the install and by an update.
pub async fn install_engine(
    http: &reqwest::Client,
    cancel: &AtomicBool,
    mut on: impl FnMut(&str, u64, u64, f64),
) -> Result<()> {
    let base = engine_base();
    let asset = engine_asset();
    let downloads = paths::data_dir().join("downloads");
    let zip = downloads.join(&asset);
    // the release carries the archive's SHA-256 next to it; a copy left by an earlier try that is not this archive
    // (the package was rebuilt since) is fetched again
    let want = http.get(format!("{base}{asset}.sha256")).send().await?.error_for_status()?.text().await?;
    let want = want.split_whitespace().next().unwrap_or("").to_lowercase();
    if zip.exists() && download::sha256(&zip, cancel, |d, t| on("Checking the download", d, t, 0.0)).await? != want {
        std::fs::remove_file(&zip).ok();
    }
    download::fetch(http, &format!("{base}{asset}"), &zip, None, cancel, |d, t, s| on("Downloading", d, t, s))
        .await
        .context("The engine could not be downloaded")?;
    let got = download::sha256(&zip, cancel, |d, t| on("Checking the download", d, t, 0.0)).await?;
    if want != got {
        std::fs::remove_file(&zip).ok();
        bail!("The engine download was damaged on the way. Try again.");
    }

    on("Unpacking", 0, 0, 0.0);
    let dest = paths::engine_dir();
    let fresh = paths::data_dir().join("engine.new");
    let (z, f) = (zip.clone(), fresh.clone());
    tokio::task::spawn_blocking(move || unzip(&z, &f)).await??;
    std::fs::write(fresh.join("VERSION"), ENGINE_TAG)?;
    if dest.exists() {
        remove_dir_patiently(&dest).context("The old engine could not be replaced (is the model still loaded?)")?;
    }
    download::rename_patiently(&fresh, &dest).context("The engine could not be put in place")?;
    std::fs::remove_file(&zip).ok();
    Ok(())
}

/// remove_dir_all(), tried again for a few seconds: a program of the old engine that was just stopped may still be
/// on its way out, and Windows does not delete a program that runs.
fn remove_dir_patiently(dir: &Path) -> std::io::Result<()> {
    let mut tried = 0;
    loop {
        match std::fs::remove_dir_all(dir) {
            Ok(()) => return Ok(()),
            Err(e) if tried >= 40 || !dir.exists() => return if dir.exists() { Err(e) } else { Ok(()) },
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(250)),
        }
        tried += 1;
    }
}

fn unzip(zip: &Path, dest: &Path) -> Result<()> {
    if dest.exists() {
        std::fs::remove_dir_all(dest)?;
    }
    std::fs::create_dir_all(dest)?;
    let mut ar = zip::ZipArchive::new(std::fs::File::open(zip)?)?;
    for i in 0..ar.len() {
        let mut e = ar.by_index(i)?;
        let Some(rel) = e.enclosed_name() else { continue };
        let out = dest.join(rel);
        if e.is_dir() {
            std::fs::create_dir_all(&out)?;
            continue;
        }
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p)?;
        }
        #[cfg(unix)]
        if e.is_symlink() {
            let mut target = String::new();
            std::io::Read::read_to_string(&mut e, &mut target)?;
            std::os::unix::fs::symlink(target, &out)?;
            continue;
        }
        let mut f = std::fs::File::create(&out)?;
        std::io::copy(&mut e, &mut f)?;
        #[cfg(unix)]
        if let Some(mode) = e.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&out, std::fs::Permissions::from_mode(mode))?;
        }
    }
    Ok(())
}

// ---- the model's files ---------------------------------------------------------------------------------------

async fn model_step(ctx: &Shared, cancel: &AtomicBool) -> Result<()> {
    let dir = gguf_dir();
    let total = model_bytes();
    let mut before = 0u64;
    for (i, f) in MODEL_FILES.iter().enumerate() {
        let dest = dir.join(f.name);
        let detail = format!("Part {} of {}: {}", i + 1, MODEL_FILES.len(), f.label);
        if !file_done(f) {
            let c = ctx.clone();
            download::fetch(&ctx.http, &format!("{HF}{}", f.url_path), &dest, Some(f.size), cancel, |d, _, s| {
                progress(&c, "model", &detail, before + d, total, s)
            })
            .await?;
            let c = ctx.clone();
            let check = format!("Checking part {} of {}", i + 1, MODEL_FILES.len());
            let got = download::sha256(&dest, cancel, |d, _| progress(&c, "model", &check, before + d, total, 0.0)).await?;
            if got != f.sha256 {
                std::fs::remove_file(&dest).ok();
                bail!("A downloaded file was damaged on the way ({}). Try again: only that part is fetched again.", f.name);
            }
            std::fs::write(ok_mark(&dest), f.sha256)?;
        }
        before += f.size;
        progress(ctx, "model", &detail, before, total, 0.0);
    }
    Ok(())
}

// ---- preparing the model -------------------------------------------------------------------------------------

/// A Python tool from the engine package, run with the package's own Python.
pub fn engine_python(script: &str) -> tokio::process::Command {
    let engine = paths::engine_dir();
    let mut c = tokio::process::Command::new(paths::python());
    c.arg("-u").arg(engine.join("tools").join(script));
    c.current_dir(&engine)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    // the engine runs with the system's libraries, not with the ones an AppImage brings for the app
    for (key, value) in crate::system::outside_appimage() {
        match value {
            Some(v) => c.env(key, v),
            None => c.env_remove(key),
        };
    }
    #[cfg(windows)]
    c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    c
}

async fn prepare_step(ctx: &Shared, cancel: &AtomicBool) -> Result<()> {
    let mut child = engine_python("ezllama_prepare.py")
        .arg("--model-dir")
        .arg(paths::model_dir())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("The engine's tools could not be started")?;
    let mut out = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut err = BufReader::new(child.stderr.take().unwrap()).lines();
    let mut tail: Vec<String> = Vec::new();
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(300));
    let (mut out_open, mut err_open) = (true, true);
    while out_open || err_open {
        tokio::select! {
            l = out.next_line(), if out_open => match l? {
                // "PROGRESS 0.42 Rewriting the model" from tools/ezllama_prepare.py
                Some(l) => if let Some(rest) = l.strip_prefix("PROGRESS ") {
                    let (frac, text) = rest.split_once(' ').unwrap_or((rest, ""));
                    let frac: Option<f64> = frac.parse().ok();
                    update(ctx, "prepare", |s| {
                        s.progress = frac;
                        s.detail = text.into();
                    });
                } else {
                    keep(&mut tail, l);
                },
                None => out_open = false,
            },
            l = err.next_line(), if err_open => match l? {
                Some(l) => keep(&mut tail, l),
                None => err_open = false,
            },
            _ = tick.tick() => if cancel.load(Ordering::Relaxed) {
                child.kill().await.ok();
                bail!(PAUSED);
            },
        }
    }
    let status = child.wait().await?;
    if !status.success() {
        return Err(anyhow!("Preparing the model failed.\n{}", tail.join("\n")));
    }
    if !prepared() {
        bail!("Preparing the model ended without finishing.\n{}", tail.join("\n"));
    }
    Ok(())
}

fn keep(tail: &mut Vec<String>, line: String) {
    if !line.trim().is_empty() {
        tail.push(line);
        if tail.len() > 12 {
            tail.remove(0);
        }
    }
}

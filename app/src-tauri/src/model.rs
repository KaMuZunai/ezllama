//! Loading and unloading the model: one server process (the engine package's tools/ezllama_run.py, which starts the
//! engine and its OpenAI-compatible API), watched from here.
use serde::Serialize;
use std::io::Write;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::paths;
use crate::setup::engine_python;
use crate::state::{LoadKey, ModelState, Settings, Shared};
use crate::system;

const LOAD_TIMEOUT: Duration = Duration::from_secs(20 * 60);

pub fn initial(settings: &Settings) -> ModelState {
    ModelState {
        status: "stopped".into(),
        message: String::new(),
        error: None,
        port: settings.port,
        context: settings.context,
        needs_reload: false,
        note: String::new(),
    }
}

/// A request to the local server, with the key when the server enforces one.
pub fn authed(ctx: &Shared, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    let s = ctx.settings.lock().unwrap();
    if s.require_key { req.bearer_auth(&s.api_key) } else { req }
}

fn pid_file() -> std::path::PathBuf {
    paths::run_dir().join("server.pid")
}

pub fn server_log() -> std::path::PathBuf {
    paths::run_dir().join("server.log")
}

fn free_port(first: u16) -> Option<u16> {
    (first..first.saturating_add(20)).find(|p| std::net::TcpListener::bind(("127.0.0.1", *p)).is_ok())
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

/// Stops the server and the engine under it.
pub fn kill_tree(pid: u32, force: bool) {
    #[cfg(unix)]
    unsafe {
        // the server runs in its own process group (see `load`)
        libc::kill(-(pid as i32), if force { libc::SIGKILL } else { libc::SIGTERM });
    }
    #[cfg(windows)]
    {
        let _ = force;
        let _ = system::quiet("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).output();
    }
}

/// A server left behind by a run of the app that did not end cleanly would hold the graphics card.
pub fn reap_stale() {
    let Ok(text) = std::fs::read_to_string(pid_file()) else { return };
    std::fs::remove_file(pid_file()).ok();
    let Ok(pid) = text.trim().parse::<u32>() else { return };
    let mut s = sysinfo::System::new();
    let p = sysinfo::Pid::from_u32(pid);
    s.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[p]), true);
    // only if that process still is a Python (the number may belong to something else by now)
    if s.process(p).is_some_and(|pr| pr.name().to_string_lossy().to_lowercase().contains("python")) {
        kill_tree(pid, true);
    }
}

/// The context the model was loaded with, once the server says it is loaded.
async fn healthy(ctx: &Shared, port: u16) -> Option<u64> {
    let r = ctx.http.get(format!("http://127.0.0.1:{port}/health")).timeout(Duration::from_secs(3)).send().await;
    let v = r.ok()?.json::<serde_json::Value>().await.ok()?;
    if v.get("loaded")?.as_bool()? { Some(v.get("max_context").and_then(|c| c.as_u64()).unwrap_or(0)) } else { None }
}

fn log_tail(lines: usize) -> String {
    let text = std::fs::read_to_string(server_log()).unwrap_or_default();
    let all: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// The reason a start failed, in plain words when the log names one of the usual ones.
fn explain(tail: &str) -> String {
    // the launcher's own words, when it stopped for a reason it knows (tools/ezllama_run.py)
    if let Some(reason) = tail.lines().rev().find_map(|l| l.strip_prefix("FAIL ")) {
        return reason.to_string();
    }
    let t = tail.to_lowercase();
    if t.contains("out of memory") || t.contains("cuda_error_out_of_memory") || t.contains("nor place it in vram") {
        return "The graphics card ran out of memory. Close games and other programs that use it, or pick a smaller \
                Memory setting, and load the model again."
            .into();
    }
    if t.contains("not enough ram") || t.contains("cannot allocate memory") || t.contains("bad_alloc") {
        return "This PC ran out of RAM. Close other programs (browsers use a lot), or pick a smaller Memory setting."
            .into();
    }
    let last = tail.lines().last().unwrap_or("The engine stopped while starting.");
    format!("The engine stopped while starting: {last}")
}

pub async fn load(ctx: Shared) {
    let _op = ctx.model_op.lock().await;
    stop_inner(&ctx).await;

    let settings = ctx.settings.lock().unwrap().clone();
    let key = LoadKey::of(&settings);
    let abort = Arc::new(AtomicBool::new(false));
    let fail = |ctx: &Shared, msg: String| {
        ctx.set_model(|m| {
            m.state.status = "error".into();
            m.state.error = Some(msg);
            m.state.message = String::new();
            m.pid = None;
            m.loaded_with = None;
        })
    };
    let Some(port) = free_port(settings.port) else {
        return fail(&ctx, format!("Ports {} to {} are all in use by other programs.", settings.port, settings.port + 19));
    };
    ctx.set_model(|m| {
        m.state = ModelState {
            status: "starting".into(),
            message: "Starting the engine".into(),
            error: None,
            port,
            context: settings.context,
            needs_reload: false,
            note: String::new(),
        };
        m.abort = abort.clone();
        m.loaded_with = None;
    });

    let run = paths::run_dir();
    std::fs::create_dir_all(&run).ok();
    let log = match std::fs::File::create(server_log()) {
        Ok(f) => Arc::new(std::sync::Mutex::new(f)),
        Err(e) => return fail(&ctx, format!("The log file could not be written: {e}")),
    };
    let mut cmd = engine_python("ezllama_run.py");
    cmd.arg("--model-dir").arg(paths::model_dir()).arg("--run-dir").arg(&run);
    cmd.args(["--port", &port.to_string(), "--context", &settings.context.to_string()]);
    cmd.args(["--temperature", &settings.temperature.to_string(), "--top-p", &settings.top_p.to_string()]);
    cmd.args(["--top-k", &settings.top_k.to_string(), "--thinking", &settings.thinking]);
    cmd.args(["--vision", if settings.vision { "on" } else { "off" }]);
    if settings.require_key {
        cmd.args(["--api-key", &settings.api_key]);
    }
    // An engine package installed before its launcher set this keeps reading long prompts wrongly without it
    // (the engine inherits it; docs/TUNING.md, "Long prompts").
    cmd.env("STRATA_PF_CPU_ROWS", "0");
    // the server ends itself if this app goes away without unloading the model
    cmd.args(["--parent-pid", &std::process::id().to_string()]);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(false);
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return fail(&ctx, format!("The engine could not be started: {e}")),
    };
    let pid = child.id().unwrap_or(0);
    std::fs::write(pid_file(), pid.to_string()).ok();
    ctx.set_model(|m| m.pid = Some(pid));

    // the server's output goes to the log; its "STATUS ..." lines say what it is doing
    for (stream, is_out) in [(child.stdout.take().map(Pipe::Out), true), (child.stderr.take().map(Pipe::Err), false)] {
        let (ctx, log) = (ctx.clone(), log.clone());
        let Some(stream) = stream else { continue };
        tauri::async_runtime::spawn(async move {
            let mut lines = stream.lines();
            while let Ok(Some(l)) = lines.next_line().await {
                if let Ok(mut f) = log.lock() {
                    let _ = writeln!(f, "{l}");
                }
                if is_out {
                    let still = ctx.model.lock().unwrap().pid == Some(pid);
                    if let (true, Some(msg)) = (still, l.strip_prefix("STATUS ")) {
                        let msg = msg.to_string();
                        ctx.set_model(|m| {
                            if m.state.status == "starting" {
                                m.state.message = msg;
                            }
                        });
                    } else if let (true, Some(note)) = (still, l.strip_prefix("NOTE ")) {
                        let note = note.to_string();
                        ctx.set_model(|m| m.state.note = note);
                    }
                }
            }
        });
    }

    let started = Instant::now();
    loop {
        tokio::time::sleep(Duration::from_millis(700)).await;
        if abort.load(Ordering::Relaxed) {
            kill_tree(pid, true);
            let _ = child.wait().await;
            std::fs::remove_file(pid_file()).ok();
            ctx.set_model(|m| {
                m.state.status = "stopped".into();
                m.state.message = String::new();
                m.pid = None;
            });
            return;
        }
        if let Ok(Some(_)) = child.try_wait() {
            tokio::time::sleep(Duration::from_millis(300)).await; // let the log lines land
            std::fs::remove_file(pid_file()).ok();
            return fail(&ctx, explain(&log_tail(8)));
        }
        if let Some(context) = healthy(&ctx, port).await {
            if context > 0 {
                ctx.set_model(|m| m.state.context = context);
            }
            break;
        }
        if started.elapsed() > LOAD_TIMEOUT {
            kill_tree(pid, true);
            let _ = child.wait().await;
            std::fs::remove_file(pid_file()).ok();
            return fail(&ctx, "The model did not finish loading in 20 minutes.".into());
        }
    }
    ctx.set_model(|m| {
        m.state.status = "ready".into();
        m.state.message = String::new();
        m.loaded_with = Some(key);
    });
    push_defaults(&ctx).await;

    // from here on a task owns the process: if it ends on its own, the window says so
    let ctx2 = ctx.clone();
    tauri::async_runtime::spawn(async move {
        let _ = child.wait().await;
        let ours = ctx2.model.lock().unwrap().pid == Some(pid);
        if !ours {
            return;
        }
        std::fs::remove_file(pid_file()).ok();
        let stopping = ctx2.model.lock().unwrap().state.status == "stopping";
        ctx2.set_model(|m| {
            m.pid = None;
            m.loaded_with = None;
            if !stopping {
                m.state.status = "error".into();
                m.state.error = Some(
                    "The engine stopped unexpectedly. This usually means the PC ran out of memory: close other \
                     programs, or pick a smaller Memory setting, and load the model again."
                        .into(),
                );
            }
        });
    });
}

enum Pipe {
    Out(tokio::process::ChildStdout),
    Err(tokio::process::ChildStderr),
}

impl Pipe {
    fn lines(self) -> PipeLines {
        match self {
            Pipe::Out(o) => PipeLines::Out(BufReader::new(o).lines()),
            Pipe::Err(e) => PipeLines::Err(BufReader::new(e).lines()),
        }
    }
}

enum PipeLines {
    Out(tokio::io::Lines<BufReader<tokio::process::ChildStdout>>),
    Err(tokio::io::Lines<BufReader<tokio::process::ChildStderr>>),
}

impl PipeLines {
    async fn next_line(&mut self) -> std::io::Result<Option<String>> {
        match self {
            PipeLines::Out(l) => l.next_line().await,
            PipeLines::Err(l) => l.next_line().await,
        }
    }
}

/// Stops whatever is running; the caller holds `model_op`.
async fn stop_inner(ctx: &Shared) {
    let Some(pid) = ctx.model.lock().unwrap().pid else {
        return;
    };
    ctx.set_model(|m| {
        m.state.status = "stopping".into();
        m.state.message = String::new();
    });
    kill_tree(pid, false);
    let t0 = Instant::now();
    loop {
        tokio::time::sleep(Duration::from_millis(150)).await;
        if ctx.model.lock().unwrap().pid != Some(pid) {
            break; // the watcher saw it end
        }
        if t0.elapsed() > Duration::from_secs(20) {
            kill_tree(pid, true);
        }
        #[cfg(unix)]
        let gone = !alive(pid) || t0.elapsed() > Duration::from_secs(30);
        #[cfg(windows)]
        let gone = t0.elapsed() > Duration::from_secs(10);
        if gone {
            break;
        }
    }
    std::fs::remove_file(pid_file()).ok();
    ctx.set_model(|m| {
        m.pid = None;
        m.loaded_with = None;
        m.state.status = "stopped".into();
        m.state.error = None;
        m.state.note = String::new();
    });
    *ctx.last_tps.lock().unwrap() = None;
}

pub async fn unload(ctx: Shared) {
    // a load that is still waiting for the engine ends as soon as it sees this
    ctx.model.lock().unwrap().abort.store(true, Ordering::Relaxed);
    let _op = ctx.model_op.lock().await;
    stop_inner(&ctx).await;
    ctx.set_model(|m| {
        if m.state.status != "stopped" {
            m.state.status = "stopped".into();
            m.state.error = None;
        }
    });
}

/// At exit: no waiting for a clean shutdown.
pub fn kill_now(ctx: &Shared) {
    let pid = ctx.model.lock().unwrap().pid.take();
    if let Some(pid) = pid {
        kill_tree(pid, false);
        #[cfg(unix)]
        {
            let t0 = Instant::now();
            while alive(pid) && t0.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(100));
            }
            kill_tree(pid, true);
        }
        std::fs::remove_file(pid_file()).ok();
    }
}

/// Other apps that use the local address get the thinking level chosen here unless they ask for their own.
pub async fn push_defaults(ctx: &Shared) {
    let (status, port) = {
        let m = ctx.model.lock().unwrap();
        (m.state.status.clone(), m.state.port)
    };
    if status != "ready" {
        return;
    }
    let effort = ctx.settings.lock().unwrap().thinking.clone();
    let effort = if effort == "off" { "none".to_string() } else { effort };
    let _ = authed(ctx, ctx.http.post(format!("http://127.0.0.1:{port}/settings")))
        .json(&serde_json::json!({ "defaults": { "reasoning_effort": effort } }))
        .timeout(Duration::from_secs(5))
        .send()
        .await;
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    vram_used_mb: u64,
    vram_total_mb: u64,
    ram_used_mb: u64,
    ram_total_mb: u64,
    tokens_per_s: Option<f64>,
    busy: bool,
}

pub async fn stats(ctx: Shared) -> Stats {
    let (gpu, ram) = tokio::task::spawn_blocking(|| (system::gpu_memory(), system::ram_mb())).await.unwrap_or((None, (0, 0)));
    let (status, port) = {
        let m = ctx.model.lock().unwrap();
        (m.state.status.clone(), m.state.port)
    };
    let mut busy = false;
    if status == "ready" {
        let r = authed(&ctx, ctx.http.get(format!("http://127.0.0.1:{port}/status"))).timeout(Duration::from_secs(2)).send().await;
        if let Ok(r) = r {
            if let Ok(v) = r.json::<serde_json::Value>().await {
                busy = v.get("busy").and_then(|b| b.as_bool()).unwrap_or(false);
                if let Some(t) = v.get("tokens_per_s").and_then(|t| t.as_f64()) {
                    if t > 0.0 {
                        *ctx.last_tps.lock().unwrap() = Some(t);
                    }
                }
            }
        }
    }
    let (vu, vt) = gpu.unwrap_or((0, 0));
    Stats {
        vram_used_mb: vu,
        vram_total_mb: vt,
        ram_used_mb: ram.0,
        ram_total_mb: ram.1,
        tokens_per_s: if status == "ready" { *ctx.last_tps.lock().unwrap() } else { None },
        busy,
    }
}

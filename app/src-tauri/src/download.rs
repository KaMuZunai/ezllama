//! Resumable downloads.  A file arrives as `<name>.part` and is renamed when it is complete, so a file under its
//! own name is always whole.  A dropped connection is retried from where it stopped; so is a later run.
use anyhow::{anyhow, bail, Result};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::fs::OpenOptions;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub const PAUSED: &str = "paused";

pub fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}


struct Meter {
    last: Instant,
    last_bytes: u64,
    speed: f64,
}

impl Meter {
    fn new(start: u64) -> Self {
        Meter { last: Instant::now(), last_bytes: start, speed: 0.0 }
    }
    /// True when it is time to report (5 times a second at most).
    fn tick(&mut self, done: u64) -> bool {
        let dt = self.last.elapsed().as_secs_f64();
        if dt < 0.2 {
            return false;
        }
        let now = (done - self.last_bytes) as f64 / dt;
        self.speed = if self.speed == 0.0 { now } else { self.speed * 0.85 + now * 0.15 };
        self.last = Instant::now();
        self.last_bytes = done;
        true
    }
}

/// Downloads `url` to `dest`.  `on(done, total, bytes_per_s)` reports progress.  `size` is the expected size when
/// it is known (the model's files); a finished file of another size is an error.
pub async fn fetch(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    size: Option<u64>,
    cancel: &AtomicBool,
    mut on: impl FnMut(u64, u64, f64),
) -> Result<()> {
    if let Ok(m) = std::fs::metadata(dest) {
        if size.is_none_or(|s| s == m.len()) {
            on(m.len(), m.len(), 0.0);
            return Ok(());
        }
        std::fs::remove_file(dest)?; // not the file expected: fetch it again
    }
    if let Some(p) = dest.parent() {
        tokio::fs::create_dir_all(p).await?;
    }
    let part = part_path(dest);
    let mut failures = 0u32;
    loop {
        if cancel.load(Ordering::Relaxed) {
            bail!(PAUSED);
        }
        let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        if size.is_some_and(|s| have > s) {
            std::fs::remove_file(&part)?;
            continue;
        }
        if size.is_some_and(|s| have == s) {
            break;
        }
        match attempt(http, url, &part, have, size, cancel, &mut on).await {
            Ok(()) => break,
            Err(e) if e.to_string() == PAUSED => return Err(e),
            Err(e) => {
                // progress since the last failure counts as a new start
                let now = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                failures = if now > have { 1 } else { failures + 1 };
                if failures > 8 {
                    return Err(anyhow!("The download kept failing: {e}. Check the internet connection and try again."));
                }
                let wait = Duration::from_secs((2u64 << failures.min(4)).min(30));
                let until = Instant::now() + wait;
                while Instant::now() < until {
                    if cancel.load(Ordering::Relaxed) {
                        bail!(PAUSED);
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            }
        }
    }
    let got = std::fs::metadata(&part)?.len();
    if size.is_some_and(|s| s != got) {
        std::fs::remove_file(&part)?;
        bail!("The download came out {got} bytes long instead of {}. Try again.", size.unwrap());
    }
    let (from, to) = (part.clone(), dest.to_path_buf());
    tokio::task::spawn_blocking(move || rename_patiently(&from, &to)).await??;
    Ok(())
}

async fn attempt(
    http: &reqwest::Client,
    url: &str,
    part: &Path,
    have: u64,
    size: Option<u64>,
    cancel: &AtomicBool,
    on: &mut impl FnMut(u64, u64, f64),
) -> Result<()> {
    let mut req = http.get(url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    let resp = req.send().await?;
    let status = resp.status();
    if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        // the part is already everything the server has (or stale): start over unless the size says it is whole
        if size.is_none() {
            return Ok(());
        }
        tokio::fs::remove_file(part).await.ok();
        bail!("restarting the download");
    }
    if !status.is_success() {
        bail!("the server answered {status}");
    }
    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    let start = if resumed { have } else { 0 };
    let total = size.or_else(|| resp.content_length().map(|l| l + start)).unwrap_or(0);
    let mut file = OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(part).await?;
    let mut done = start;
    let mut meter = Meter::new(done);
    let mut stream = resp.bytes_stream();
    let mut idle = tokio::time::interval(Duration::from_secs(60));
    idle.reset();
    loop {
        tokio::select! {
            chunk = stream.next() => {
                let Some(chunk) = chunk else { break };
                let chunk = chunk?;
                file.write_all(&chunk).await?;
                done += chunk.len() as u64;
                idle.reset();
                if meter.tick(done) {
                    on(done, total, meter.speed);
                    if cancel.load(Ordering::Relaxed) {
                        file.flush().await?;
                        bail!(PAUSED);
                    }
                }
            }
            _ = idle.tick() => {
                file.flush().await?;
                bail!("no data for a minute");
            }
        }
    }
    file.flush().await?;
    on(done, total.max(done), meter.speed);
    Ok(())
}

/// SHA-256 of a file as lowercase hex; `on(done, total)` reports progress.
pub async fn sha256(path: &Path, cancel: &AtomicBool, mut on: impl FnMut(u64, u64)) -> Result<String> {
    let total = tokio::fs::metadata(path).await?.len();
    let mut f = tokio::fs::File::open(path).await?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    let mut done = 0u64;
    let mut last = Instant::now();
    loop {
        let n = f.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        done += n as u64;
        if last.elapsed().as_millis() > 200 {
            last = Instant::now();
            on(done, total);
            if cancel.load(Ordering::Relaxed) {
                bail!(PAUSED);
            }
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}


/// rename(), tried again for a few seconds.  On Windows a virus scanner opens files that were just written, and
/// while it reads them a rename of the file, or of the folder it is in, is refused ("Access is denied").
pub fn rename_patiently(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut tried = 0;
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if tried >= 40 || !from.exists() => return Err(e),
            Err(_) => std::thread::sleep(Duration::from_millis(250)),
        }
        tried += 1;
    }
}

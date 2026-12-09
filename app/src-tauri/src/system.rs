//! What this PC has: the graphics card (asked from nvidia-smi, which every NVIDIA driver installs), RAM, disk.
use serde::Serialize;
use std::path::Path;
use std::process::Command;
use sysinfo::{Disks, System};

use crate::paths;

pub const MIN_VRAM_MB: u64 = 11_000;
pub const MIN_RAM_MB: u64 = 22_000;

#[derive(Serialize, Clone, Default)]
#[serde(rename_all = "camelCase")]
pub struct SystemInfo {
    pub gpu_name: Option<String>,
    pub vram_mb: u64,
    pub driver: Option<String>,
    pub ram_mb: u64,
    pub cpu: String,
    pub disk_free_gb: f64,
    pub data_dir: String,
    pub os: String,
    pub problems: Vec<String>,
    pub warnings: Vec<String>,
}

/// What a program started by this app must not inherit when the app runs as an AppImage: the AppImage puts its own
/// folders (libraries of the system it was built on, programs, data) in front of the system's in LD_LIBRARY_PATH,
/// PATH and the like, and they are meant for the app alone.  Returns (variable, its value without those folders,
/// or None to unset it); empty outside an AppImage.
pub fn outside_appimage() -> Vec<(String, Option<String>)> {
    let Some(appdir) = std::env::var("APPDIR").ok().filter(|d| !d.is_empty()) else { return Vec::new() };
    let mut out: Vec<(String, Option<String>)> =
        ["APPDIR", "APPIMAGE", "ARGV0", "OWD"].iter().map(|k| (k.to_string(), None)).collect();
    for (key, value) in std::env::vars() {
        if !value.contains(&appdir) || out.iter().any(|(k, _)| *k == key) {
            continue;
        }
        let kept: Vec<&str> = value.split(':').filter(|part| !part.starts_with(&appdir)).collect();
        let kept = kept.join(":");
        out.push((key, (!kept.trim_matches(':').is_empty()).then_some(kept)));
    }
    out
}

/// A console program run without a console window flashing up (Windows), and outside the AppImage's own folders.
pub fn quiet(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    for (key, value) in outside_appimage() {
        match value {
            Some(v) => c.env(key, v),
            None => c.env_remove(key),
        };
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    c
}

fn nvidia_smi(query: &str) -> Option<Vec<Vec<String>>> {
    let out = quiet("nvidia-smi")
        .args([&format!("--query-gpu={query}"), "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let rows: Vec<Vec<String>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|c| c.trim().to_string()).collect())
        .collect();
    if rows.is_empty() { None } else { Some(rows) }
}

/// (index, name, total MiB, driver) of the card with the most memory.
pub fn best_gpu() -> Option<(u32, String, u64, String)> {
    let rows = nvidia_smi("index,name,memory.total,driver_version")?;
    rows.into_iter()
        .filter_map(|r| Some((r.first()?.parse().ok()?, r.get(1)?.clone(), r.get(2)?.parse().ok()?, r.get(3)?.clone())))
        .max_by_key(|g: &(u32, String, u64, String)| g.2)
}

/// (used MiB, total MiB) of that card.
pub fn gpu_memory() -> Option<(u64, u64)> {
    let rows = nvidia_smi("memory.used,memory.total")?;
    rows.into_iter()
        .filter_map(|r| Some((r.first()?.parse::<u64>().ok()?, r.get(1)?.parse::<u64>().ok()?)))
        .max_by_key(|g| g.1)
}

pub fn ram_mb() -> (u64, u64) {
    let mut s = System::new();
    s.refresh_memory();
    (s.used_memory() / 1_048_576, s.total_memory() / 1_048_576)
}

/// A path or a mount point in the form they are compared in.  Windows: without the `\\?\` that canonicalize()
/// puts in front (with it, no path is on any drive), without regard to case, with one kind of separator.
fn comparable(path: &str, windows: bool) -> String {
    if windows {
        let p = path.strip_prefix(r"\\?\").unwrap_or(path);
        p.replace('/', "\\").to_lowercase().trim_end_matches('\\').to_string()
    } else {
        path.trim_end_matches('/').to_string()
    }
}

/// Is `path` on the drive mounted at `mount`?
fn is_on(path: &str, mount: &str, windows: bool) -> bool {
    let (p, m) = (comparable(path, windows), comparable(mount, windows));
    p == m || p.starts_with(&format!("{m}{}", if windows { '\\' } else { '/' }))
}

pub fn disk_free_gb(dir: &Path) -> f64 {
    // the folder may not exist yet: walk up to something that does
    let mut p = dir.to_path_buf();
    while !p.exists() {
        if !p.pop() {
            break;
        }
    }
    let p = std::fs::canonicalize(&p).unwrap_or(p);
    let p = p.to_string_lossy();
    let disks = Disks::new_with_refreshed_list();
    disks
        .iter()
        .filter(|d| is_on(&p, &d.mount_point().to_string_lossy(), cfg!(windows)))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space() as f64 / 1e9)
        .unwrap_or(0.0)
}

pub fn info(disk_need_gb: u64) -> SystemInfo {
    let mut s = System::new();
    s.refresh_memory();
    s.refresh_cpu_all();
    let data = paths::data_dir();
    let gpu = best_gpu();
    let mut i = SystemInfo {
        gpu_name: gpu.as_ref().map(|g| g.1.clone()),
        vram_mb: gpu.as_ref().map(|g| g.2).unwrap_or(0),
        driver: gpu.as_ref().map(|g| g.3.clone()),
        ram_mb: s.total_memory() / 1_048_576,
        cpu: s.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default(),
        disk_free_gb: disk_free_gb(&data),
        data_dir: data.to_string_lossy().into_owned(),
        os: std::env::consts::OS.into(),
        ..Default::default()
    };
    if i.gpu_name.is_none() {
        i.problems.push(
            "ezllama needs an NVIDIA graphics card with a current driver, and it didn't find one. If this PC has \
             one, install the latest driver from nvidia.com/drivers and open ezllama again."
                .into(),
        );
    } else if i.vram_mb < MIN_VRAM_MB {
        i.problems.push(format!(
            "The graphics card has {} GB of memory. The model needs a card with 12 GB or more.",
            i.vram_mb / 1024
        ));
    }
    if i.ram_mb < MIN_RAM_MB {
        let gb = (i.ram_mb as f64 / 1024.0).round();
        i.problems.push(format!("This PC has {gb} GB of RAM. The model needs 24 GB or more."));
    } else if i.ram_mb < 30_000 {
        i.warnings.push("With less than 32 GB of RAM, pick a smaller Memory setting after the install (128K or less).".into());
    }
    if i.disk_free_gb < disk_need_gb as f64 {
        i.problems.push(format!(
            "The install needs {disk_need_gb} GB of free space and this drive has {:.0} GB. Free some space, or choose \
             a folder on another drive.",
            i.disk_free_gb
        ));
    }
    i
}

#[cfg(test)]
mod tests {
    use super::is_on;

    #[test]
    fn a_windows_path_is_on_its_drive() {
        // what canonicalize() returns on Windows
        assert!(is_on(r"\\?\C:\Users\me\AppData\Local\com.ezllama.app", r"C:\", true));
        assert!(is_on(r"c:\Users\me", r"C:\", true));
        assert!(is_on(r"D:\", r"D:\", true));
        assert!(is_on("D:/ezllama", r"D:\", true));
        assert!(!is_on(r"\\?\D:\ezllama", r"C:\", true));
        assert!(!is_on(r"C:\Games2\x", r"C:\Games", true));
    }

    #[test]
    fn a_linux_path_is_on_its_mount() {
        assert!(is_on("/home/me/.local/share", "/", false));
        assert!(is_on("/home/me", "/home", false));
        assert!(is_on("/home", "/home", false));
        assert!(!is_on("/home2/me", "/home", false));
    }
}

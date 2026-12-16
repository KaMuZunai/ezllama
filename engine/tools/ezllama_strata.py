"""tools/ezllama_strata.py - what the prepare step and the launcher share: where things are, and Strata's own
installer (setup.py of the Strata Terminal in <package>/strata) run as a script.

The engine is Strata (https://github.com/Niko1221/Strata), as its project publishes it: the package carries the
Strata Terminal unchanged, and the engine program for this PC's graphics card comes from the same release's
signed feed.  The release is fixed (<package>/UPSTREAM.json), so every install runs what ezllama was tested with.

Strata's folders, all inside ezllama's data folder so nothing is shared with a Strata installed beside it:
    <data>/strata/components   the engine program for this graphics card
    <data>/strata/install      the run config Strata writes, and the engine's log
    <data>/strata/data         the model as the engine reads it
    <data>/strata/home         Strata's per-user settings and state
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = Path(os.environ.get("EZLLAMA_ENGINE_ROOT") or HERE.parent)
STRATA = PACKAGE / "strata"                      # the Strata Terminal: setup.py, serve/, python/
FAMILY, MODEL = "qwen4-35b-a3b", "UD-IQ4_XS"
PREP_VERSION = 2                                 # 1: ezllama's own engine (up to 0.1.3)
GIB = 1024 ** 3


def upstream() -> dict:
    try:
        return json.loads((PACKAGE / "UPSTREAM.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def feed() -> str:
    """Where the signed feed and the engine programs are fetched from: a release folder (URL) or a local folder."""
    return os.environ.get("EZLLAMA_STRATA_FEED") or upstream().get("feed") or ""


def home_of(model_dir: Path) -> Path:
    return model_dir.parent / "strata"


def strata_env(home: Path) -> dict:
    """The environment Strata's programs run in: its folders inside ezllama's, and its own Python only."""
    env = dict(os.environ)
    env.update(STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=str(home / "install"),
               STRATA_COMPONENTS_DIR=str(home / "components"), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if feed():
        env["STRATA_UPDATE_FEED"] = feed()
    if os.name == "nt":
        env.update(APPDATA=str(home / "home" / "roaming"), LOCALAPPDATA=str(home / "home" / "local"))
    else:
        env.update(XDG_DATA_HOME=str(home / "home" / "share"), XDG_CONFIG_HOME=str(home / "home" / "config"),
                   XDG_STATE_HOME=str(home / "home" / "state"))
    for key in ("PYTHONHOME", "PYTHONPATH", "STRATA_SETTINGS_FILE"):
        env.pop(key, None)
    return env


def apply_env(home: Path) -> None:
    """strata_env() for this process (the launcher becomes Strata's server)."""
    env = strata_env(home)
    for key in list(os.environ):
        if key not in env:
            del os.environ[key]
    os.environ.update(env)


def model_files(model_dir: Path) -> dict:
    """The four downloaded files, by what they are."""
    gg = model_dir / "gguf"

    def one(pattern: str, what: str) -> Path:
        found = sorted(gg.glob(pattern))
        if len(found) != 1:
            sys.exit(f"{what}: expected one file matching {pattern} in {gg}, found {len(found)}")
        return found[0]

    return {"dir": gg, "model": one("Qwen4-35B-A3B-*-00001-of-00002.gguf", "the model"),
            "table": one("Qwen4-35B-A3B-*-00002-of-00002.gguf", "the word table"),
            "mtp": one("mtp-*.gguf", "the draft layer"), "mmproj": one("mmproj-*.gguf", "the image encoder")}


def setup_args(model_dir: Path, home: Path, *, context: int, kv: str, vision: bool, port: int, gpu=None,
               api_key: str = "") -> list:
    """Strata's installer, asked for exactly this: the model's files that are already here, the draft layer on
    (about one and a half times the answering speed), nothing started and nothing asked."""
    f = model_files(model_dir)
    args = ["--setup", "--family", FAMILY, "--model", MODEL, "--gguf-dir", str(f["dir"]),
            "--gguf-file", f"mmproj={f['mmproj']}", "--gguf-file", f"mtp={f['mtp']}", "--mtp", "on",
            "--data-dir", str(home / "data"), "--context", str(context), "--kv", kv,
            "--vision", "yes" if vision else "no", "--port", str(port), "--host", "127.0.0.1",
            "--source", "huggingface", "--no-browser", "--yes", "--no-start", "--output", "jsonl"]
    if feed():
        args += ["--feed", feed()]
    if gpu is not None:
        args += ["--gpu", str(gpu)]
    if api_key:
        args += ["--api-key", api_key]
    return args


def run_setup(args: list, home: Path, on_event=None, on_text=None) -> dict:
    """Runs Strata's installer and returns its last event: {"event": "done", "run_config": ...} or
    {"event": "error", "message": ..., "hint": ...}.  `on_event` sees every JSON event (step, ok, warning,
    progress); `on_text` every other line it writes (the engine download is narrated on stderr)."""
    for d in ("install", "components", "data", "home"):
        (home / d).mkdir(parents=True, exist_ok=True)
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
    p = subprocess.Popen([sys.executable, "-u", str(STRATA / "setup.py"), *args], cwd=str(STRATA),
                         env=strata_env(home), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **kw)

    def texts() -> None:
        for line in p.stderr:
            if on_text and line.strip():
                on_text(line.rstrip())

    t = threading.Thread(target=texts, daemon=True)
    t.start()
    last: dict = {}
    for line in p.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            e = None
        if not isinstance(e, dict) or "event" not in e:
            if on_text:
                on_text(line)
            continue
        if e["event"] in ("done", "error"):
            last = e
        if on_event:
            on_event(e)
    code = p.wait()
    t.join(timeout=5)
    if last.get("event") == "done" and code == 0 and last.get("run_config"):
        return last
    if last.get("event") != "error":
        last = {"event": "error", "message": f"Strata's installer stopped (exit code {code})", "hint": None}
    return last


def read_prepared(model_dir: Path):
    try:
        d = json.loads((model_dir / "prepared.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("version") == PREP_VERSION else None

"""tools/ezllama_prepare.py - everything between "the model's files are downloaded" and "the engine can load them",
once per install.  The ezllama app runs it and shows its PROGRESS lines.

    python tools/ezllama_prepare.py --model-dir <data>/model

The work is Strata's own installer's (tools/ezllama_strata.py says where it comes from and where it writes):
  1. the engine program for this PC's graphics card, from the signed feed of the Strata release this package is
     tied to (about 550 to 800 MB, checked against the feed's signature and test-started)
  2. the downloaded files are checked, and the model is rewritten into the layout the engine reads (about 20 GB)
  3. the draft layer's runtime files (MTP: it guesses the next tokens and the model checks them)
Then <model-dir>/prepared.json is written; its presence, with this version, means "ready to load".

What an earlier ezllama (up to 0.1.3, its own engine) prepared is deleted first: 21 GB this engine does not read.
A run that was stopped carries on: Strata keeps what is finished.
Output lines the app reads:  PROGRESS <0..1> <what is happening>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ezllama_strata as es  # noqa: E402

# each part's share of the bar (measured on an NVMe SSD with a fast line; the parts without a count of their own
# are followed by the size of what they write)
SPANS = {"engine": (0.00, 0.22), "check": (0.22, 0.45), "model": (0.45, 0.88), "draft": (0.88, 0.99)}
TEXT = {"engine": "Getting the engine for this graphics card", "check": "Checking the model's files",
        "model": "Rewriting the model for the engine", "draft": "Preparing the helper for faster answers"}
MODEL_BYTES = 19.9e9          # what part 2 writes (the model in the engine's layout)
DRAFT_BYTES = 1.5e9           # what part 3 writes (the model's index and the draft layer)


def say(frac: float, text: str) -> None:
    print(f"PROGRESS {min(max(frac, 0.0), 1.0):.4f} {text}", flush=True)


def tree_bytes(root: Path) -> int:
    total = 0
    for base, _dirs, files in os.walk(root):
        for name in files:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                pass
    return total


def remove_old(model_dir: Path) -> None:
    """What ezllama's own engine (up to 0.1.3) made from the downloaded files."""
    # (their prepared.json stays until this run writes its own: to the app it says "this was a complete install")
    old = [model_dir / "strata", model_dir / "pack", model_dir / "mtp-rt"]
    for d in old:
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)


def flush(path: Path) -> None:
    """Have the OS write a file out now.  Freshly written data stays in RAM until it is on the disk, and RAM held
    that way is not free: a model loaded right after this step found 4 GiB less than a minute later and ran at a
    third of its speed (docs/TUNING.md)."""
    try:
        with open(path, "rb+") as f:
            os.fsync(f.fileno())
    except OSError:
        pass


class Progress:
    """Where the bar stands.  Strata's installer says which step it is at; inside a step the bar follows the bytes
    the step reports, or the size of what it has written so far."""

    def __init__(self, model_dir: Path, home: Path) -> None:
        self.home = home
        self.part = "engine"
        self.engine_bytes = 0.0                 # the engine download's size, once the installer has said it
        self.engine_base = tree_bytes(home / "components")
        self.checked: dict = {}                 # file -> bytes checked
        f = es.model_files(model_dir)
        self.check_total = float(sum(f[k].stat().st_size for k in ("model", "table")))
        self.base = {"model": tree_bytes(home / "data")}
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.shown = -1.0

    def show(self, inside: float) -> None:
        lo, hi = SPANS[self.part]
        frac = lo + (hi - lo) * min(max(inside, 0.0), 1.0)
        with self.lock:
            if frac < self.shown and self.part != "engine":
                frac = self.shown
            self.shown = frac
        say(frac, TEXT[self.part])

    def enter(self, part: str) -> None:
        order = list(SPANS)
        if order.index(part) > order.index(self.part):
            self.part = part
            if part == "draft":
                self.base["draft"] = tree_bytes(self.home / "data")
            self.show(0.0)

    def event(self, e: dict) -> None:
        kind = e.get("event")
        if kind == "step":
            n = int(e.get("n") or 0)
            self.enter("engine" if n <= 4 else "check" if n == 5 else "model" if n == 6 else "draft")
        elif kind == "progress":
            label = str(e.get("label") or "")
            if label.startswith("Verifying"):
                self.enter("check")
                self.checked[label] = float(e.get("done_bytes") or 0)
                self.show(sum(self.checked.values()) / self.check_total if self.check_total else 0.0)
        elif kind == "ok" and str(e.get("message") or "").startswith("MTP:"):
            self.show(1.0)

    def text(self, line: str) -> None:
        m = re.search(r"Downloading the engine .*\(([\d.,]+) (MB|GB)\)", line)
        if m:
            self.engine_bytes = float(m.group(1).replace(",", "")) * (1e9 if m.group(2) == "GB" else 1e6)

    def watch(self) -> None:
        """The parts that report nothing while they work, followed by what is on the disk."""
        while not self.stop.wait(1.0):
            if self.part == "engine" and self.engine_bytes:
                # the archive as it arrives; unpacking and the test start that follow take a few seconds
                got = tree_bytes(self.home / "components") - self.engine_base
                self.show(0.95 * got / self.engine_bytes)
            elif self.part == "model":
                self.show((tree_bytes(self.home / "data") - self.base["model"]) / MODEL_BYTES)
            elif self.part == "draft":
                self.show((tree_bytes(self.home / "data") - self.base.get("draft", 0)) / DRAFT_BYTES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, type=Path)
    a = ap.parse_args()
    root: Path = a.model_dir.resolve()
    home = es.home_of(root)
    if not (es.STRATA / "setup.py").is_file():
        sys.exit(f"the engine package is incomplete ({es.STRATA / 'setup.py'} is missing): install the engine again")
    t0 = time.time()
    remove_old(root)
    for d in ("install", "components", "data"):
        (home / d).mkdir(parents=True, exist_ok=True)

    prog = Progress(root, home)
    prog.show(0.0)
    watcher = threading.Thread(target=prog.watch, daemon=True)
    watcher.start()

    def on_event(e: dict) -> None:
        if e.get("event") in ("ok", "warning", "step"):      # for the log; the app keeps the last lines
            print(f"[strata] {e.get('title') or e.get('message')}", flush=True)
        prog.event(e)

    def on_text(line: str) -> None:
        print(f"[strata] {line.strip()}", flush=True)
        prog.text(line)

    # the context and the K/V precision are the launcher's to choose at every load; these are only a first config
    args = es.setup_args(root, home, context=262144, kv="int8", vision=True, port=8080)
    end = es.run_setup(args, home, on_event, on_text)
    prog.stop.set()
    if end.get("event") != "done":
        print(end.get("message") or "Strata's installer failed", flush=True)
        if end.get("hint"):
            print(end["hint"], flush=True)
        sys.exit(1)

    cfg = json.loads(Path(end["run_config"]).read_text(encoding="utf-8"))
    native = next((cfg["args"][i + 1] for i, x in enumerate(cfg["args"][:-1]) if x == "--native"), None)
    if native:
        flush(Path(native))
    (root / "prepared.json").write_text(json.dumps({
        "version": es.PREP_VERSION, "quant": es.MODEL, "strata": es.upstream(),
        "run_config": end["run_config"],
    }, indent=1), encoding="utf-8")
    say(1.0, "Ready")
    print(f"prepared {es.MODEL} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

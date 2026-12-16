"""tools/ezllama_run.py - start the model for the ezllama app: look at this PC, have Strata write its run config for
it, and run Strata's server (strata/serve/server.py) in this process.

    python tools/ezllama_run.py --model-dir <data>/model --run-dir <data>/run --port 8080 --context 1048576
                                [--temperature 1.0 --top-p 0.95 --top-k 20] [--vision on|off] [--api-key KEY]

The engine is Strata as its project publishes it (tools/ezllama_strata.py).  Its installer decides where the
model's parts go for the context that is asked; what this launcher decides (the measurements are in
docs/TUNING.md):
  * the graphics card: the NVIDIA card with the most memory
  * the context that fits: the asked one, or with --fit the largest smaller notch the free RAM holds
  * the K/V precision: INT8, or 4-bit (half the RAM) when INT8's copy would not leave the RAM the model needs
  * on a PC with less than 48 GB of RAM: the engine keeps in RAM only the experts the graphics card does not
    hold (--resident-experts) and leaves 3 GiB free.  Strata's own placement for such a PC keeps all of them in
    RAM, and with a context above 256K that took this 32 GB test PC into swap
  * the draft layer (MTP) is on: about one and a half times the answering speed

Lines the app reads from stdout:  STATUS <what is happening>, NOTE <shown under the Load button>, FAIL <the reason>
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ezllama_strata as es  # noqa: E402

GIB = 1024 ** 3

KV_RESIDENT = 32768                 # cells of each attention layer Strata keeps in VRAM when the K/V is streamed
KV_BYTES = {"int8": 10565, "q4_0": 5765}   # bytes per context token (10 attention layers; measured)
CONTEXTS = [1048576, 524288, 262144, 131072, 65536, 32768, 16384]   # the app's notches
# RAM (GiB; measured with Strata 0.1.81 on a 16 GB card and 32 GB of RAM, docs/TUNING.md): all routed experts; what
# the engine, its server and the image encoder use beside the experts and the K/V; what must stay free for the rest
# of the PC; and what the engine itself leaves free before it stops keeping experts in RAM
EXPERTS = 18.2
ENGINE_RAM = 5.3
MARGIN = 2.5
HEADROOM = 3
# VRAM that is not the expert cache (GiB; measured): dense weights, the draft layer, the K/V window, prompt buffers
# and the reserve; and the tables that grow with the context
VRAM_BASE = 5.7
VRAM_PER_1M_CONTEXT = 2.12


def size(tokens: int) -> str:
    return "1M" if tokens == 1048576 else f"{tokens // 1024}K"


def status(text: str) -> None:
    print(f"STATUS {text}", flush=True)


def best_gpu():
    """(index, name, total MiB, free MiB) of the NVIDIA card with the most memory, or None."""
    fake = os.environ.get("EZLLAMA_TEST_GPU")      # tests on a PC without a card: nvidia-smi's line, as it prints it
    if fake:
        p = [x.strip() for x in fake.split(",")]
        return int(p[0]), p[1], int(p[2]), int(p[3])
    try:
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30, **kw).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    cards = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 4 and p[0].isdigit() and p[2].isdigit() and p[3].isdigit():
            cards.append((int(p[0]), p[1], int(p[2]), int(p[3])))
    return max(cards, key=lambda c: c[2]) if cards else None


def wait_for_vram(gpu, need_mib: int):
    """The card as it is once an engine that was just stopped has let go of it.  A model unloaded a moment ago
    (a reload) is still returning its VRAM for a few seconds, and an engine started into that fails with "out of
    memory".  Waits while the free memory is still growing, at most 15 s; a card that is simply in use by another
    program (a game) stops the wait after 3 s without a change."""
    import time
    best, still, t0 = gpu, 0, time.time()
    while best[3] < need_mib and time.time() - t0 < 15 and still < 3:
        time.sleep(1)
        now = best_gpu()
        if now is None:
            break
        still = still + 1 if now[3] <= best[3] + 64 else 0
        best = now
    return best


def ram_gib():
    import psutil
    m = psutil.virtual_memory()
    return m.total / GIB, m.available / GIB


def layout(context: int, kv: str, ram_total: float, vram_free_mib: int) -> dict:
    """Where everything goes for one context size and K/V precision, and the RAM that takes."""
    stream = context > KV_RESIDENT
    low_ram = ram_total < 48
    fixed = VRAM_BASE + VRAM_PER_1M_CONTEXT * context / 1048576
    cache = min(EXPERTS, max(0.0, vram_free_mib / 1024 - fixed))        # experts the graphics card will hold
    in_ram = EXPERTS - cache if low_ram else EXPERTS
    kv_ram = context * KV_BYTES[kv] / GIB if stream else 0.0
    return {"context": context, "kv": kv, "stream": stream, "low_ram": low_ram, "in_ram_gib": round(in_ram, 1),
            "kv_ram_gib": round(kv_ram, 1), "need_gib": round(kv_ram + in_ram + ENGINE_RAM + MARGIN, 1)}


def plan(context: int, fit: bool, ram_total: float, ram_avail: float, vram_free_mib: int) -> dict:
    """The memory layout for this PC.  The asked context with INT8 K/V if the free RAM holds it; else with 4-bit K/V
    (half the RAM for the context, slightly lower precision); else, with `fit`, the largest smaller context that does.
    A layout that does not fit still runs: the PC then swaps while the model answers, which is many times slower -
    so a smaller context that fits is the better choice."""
    tries = [c for c in CONTEXTS if c <= context] if fit else [context]
    if context not in tries:
        tries.insert(0, context)
    first = None
    for c in tries:
        for kv in ("int8", "q4_0"):
            p = layout(c, kv, ram_total, vram_free_mib)
            first = first or p
            if p["need_gib"] <= ram_avail:
                return {**p, "fits": True, "asked": context}
    # nothing fits: the asked one with the small K/V, or with `fit` the smallest notch
    last = layout(tries[-1] if fit else context, "q4_0", ram_total, vram_free_mib)
    return {**last, "fits": False, "asked": context}


def write_config(a, home: Path, gpu, p: dict) -> Path:
    """Strata's installer writes the run config for this context (a second or two: the model is prepared); then
    the few things that are ezllama's own are set in it."""
    args = es.setup_args(a.model_dir, home, context=p["context"], kv=p["kv"], vision=a.vision == "on", port=a.port,
                         gpu=gpu[0] if gpu is not None else None, api_key=a.api_key)
    # a config left by the last load is not carried over: the installer keeps additions it finds in one
    for old in (home / "install").glob("strata-*.json*"):
        try:
            old.unlink()
        except OSError:
            pass
    said: list = []                 # the installer's own account of the run: for the log when it fails
    end = es.run_setup(args, home, None, said.append)
    if end.get("event") != "done":
        for line in said[-12:]:
            print(f"[strata] {line.strip()}", flush=True)
        hint = f" {end['hint']}" if end.get("hint") else ""
        print(f"FAIL The engine could not be set up: {end.get('message')}.{hint}", flush=True)
        sys.exit(3)
    path = Path(end["run_config"])
    cfg = json.loads(path.read_text(encoding="utf-8"))
    env = cfg.setdefault("env", {})
    if p["low_ram"]:
        if "--resident-experts" not in cfg["args"]:
            cfg["args"].append("--resident-experts")
        env["STRATA_RESIDENT_HEADROOM_GIB"] = str(HEADROOM)
    cfg.update({
        "host": "127.0.0.1", "port": a.port, "open_browser": False, "fit_max_tokens": True,
        "sampling": {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k},
    })
    if a.api_key:
        cfg["api_key"] = a.api_key
    else:
        cfg.pop("api_key", None)
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def watch_parent(pid: int) -> None:
    """End this server, and the engine under it, when the app that started it is gone (closed from the task
    manager, crashed): nothing would ever unload the model, and it would hold the graphics card."""
    import threading
    import time

    import psutil
    try:
        born = psutil.Process(pid).create_time()
    except psutil.Error:
        return

    def gone() -> bool:
        try:
            return psutil.Process(pid).create_time() != born    # another process may get the number later
        except psutil.Error:
            return True

    def loop() -> None:
        while not gone():
            time.sleep(2)
        me = psutil.Process()
        for child in me.children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                pass
        os._exit(0)

    threading.Thread(target=loop, name="parent-watch", daemon=True).start()


class Narrator:
    """stdout, with the server's start-up lines also said as STATUS lines for the app."""
    STEPS = [("loading the vision encoder", "Starting the part that reads pictures"),
             ("reading the model's weights", "Reading the model"),
             ("loading the experts", "Loading the model into memory"),
             ("filling the GPU's expert cache", "Filling the graphics card's memory"),
             ("almost ready", "Almost ready")]

    def __init__(self, out):
        self.out, self.buf, self.waiting = out, "", []

    def write(self, s):
        self.out.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            for key, text in self.STEPS:
                if key in line:
                    self.waiting.append(text)
        if self.waiting and not self.buf:           # only at the start of a line: the app reads whole lines
            for text in self.waiting:
                self.out.write(f"STATUS {text}\n")
            self.waiting = []
        self.out.flush()
        return len(s)

    def flush(self):
        self.out.flush()

    def __getattr__(self, name):
        return getattr(self.out, name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--context", type=int, default=1048576)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--thinking", default="high")           # the app sets it per request and through POST /settings
    ap.add_argument("--vision", choices=["on", "off"], default="on")
    ap.add_argument("--api-key", default="", help="require this key on /v1/* (empty: any key is accepted)")
    ap.add_argument("--fit", choices=["on", "off"], default="on",
                    help="on: load with a smaller context when the asked one does not fit the free RAM")
    ap.add_argument("--parent-pid", type=int, default=0, help="stop when this process is gone (the app)")
    ap.add_argument("--print-config", action="store_true", help="write the config, print it and stop")
    a = ap.parse_args()
    a.model_dir, a.run_dir = a.model_dir.resolve(), a.run_dir.resolve()   # the config's paths must not depend on the cwd

    status("Checking this PC")
    if es.read_prepared(a.model_dir) is None:
        sys.exit("the model is not prepared for this engine yet (prepared.json): run the install again")
    home = es.home_of(a.model_dir)
    gpu = best_gpu()
    if gpu is None:
        sys.exit("no NVIDIA graphics card answered (nvidia-smi): install the current NVIDIA driver")
    # what the model needs on the card before a single expert is cached there (see VRAM_BASE); with less free it
    # would not load, or crawl
    need_mib = int((VRAM_BASE + 1.5) * 1024)
    if gpu[3] < need_mib:
        status("Waiting for the graphics card to be free")
        gpu = wait_for_vram(gpu, need_mib)
    if gpu[3] < need_mib:
        # the app shows a FAIL line as the reason, word for word
        print(f"FAIL The graphics card is busy: other programs are using {(gpu[2] - gpu[3]) / 1024:.1f} of its "
              f"{gpu[2] / 1024:.0f} GB, and the model needs about {need_mib / 1024:.0f} GB free. Close games and "
              f"other programs that use the card, then load the model again.", flush=True)
        sys.exit(3)
    ram_total, ram_avail = ram_gib()
    p = plan(a.context, a.fit == "on", ram_total, ram_avail, gpu[3])
    print(f"[ezllama] {gpu[1]} ({gpu[2]} MiB, {gpu[3]} MiB free), RAM {ram_total:.1f} GiB ({ram_avail:.1f} available); "
          f"context {p['context']}: K/V {p['kv']}" + (f", streamed ({p['kv_ram_gib']} GiB of RAM)" if p["stream"] else ", in VRAM")
          + (f", experts in RAM ~{p['in_ram_gib']} GiB (low-RAM mode)" if p["low_ram"] else ", all experts in RAM")
          + f"; needs about {p['need_gib']} GiB of free RAM", flush=True)
    if p["context"] != a.context:
        # the app shows this line under the Load button
        print(f"NOTE Loaded with {size(p['context'])} of memory instead of {size(a.context)}: "
              f"this PC has {ram_avail:.0f} GB of RAM free right now. Close other programs and reload for more.", flush=True)
    if not p["fits"]:
        print("NOTE Not enough free RAM for this memory size: answers will be slow. Close other programs, or pick a "
              "smaller Memory setting, and reload.", flush=True)

    a.run_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = write_config(a, home, gpu, p)
    if a.print_config:
        print(cfg_path.read_text(encoding="utf-8"))
        return

    status("Starting the engine")
    if a.parent_pid:
        watch_parent(a.parent_pid)
    es.apply_env(home)
    os.chdir(es.STRATA)
    sys.stdout = Narrator(sys.stdout)
    sys.argv = [str(es.STRATA / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path),
                "--port", str(a.port)]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()

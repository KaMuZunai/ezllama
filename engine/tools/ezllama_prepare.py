"""tools/ezllama_prepare.py - everything between "the model's files are downloaded" and "the engine can load them",
once per install.  The ezllama app runs it and shows its PROGRESS lines.

    python tools/ezllama_prepare.py --model-dir <data>/model

Reads   <model-dir>/gguf/   Unsloth's Qwen4-35B-A3B quant (shard 1 = the model, shard 2 = the n-gram table, which is
                            used where it is), mtp-*.gguf (the draft layer) and mmproj-*.gguf (the image encoder)
Writes  <model-dir>/strata/model.gguf         shard 1 in the tensor layout the engine reads (tools/q4_canon.py)
        <model-dir>/pack/                      the dense tensors, the expert index and the tokenizer (tools/iq_pack.py)
        <model-dir>/mtp-rt/                    the draft layer's runtime files (tools/q4_mtp_rt.py)
        <model-dir>/strata/vision-vocab.gguf   the vocabulary alone, for the image encoder
        <model-dir>/prepared.json              what was made from what; its presence means "ready to load"

Every step is skipped when its output is already there, so a run that was stopped carries on where it stopped.
Output lines the app reads:  PROGRESS <0..1> <what is happening>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
sys.path.insert(0, str(HERE))

PREP_VERSION = 1
# each step's share of the time, measured on an NVMe SSD (the rewrite of the 20 GB model file dominates)
SHARE = {"canon": 0.78, "pack": 0.14, "mtp": 0.04, "vision": 0.03, "finish": 0.01}


def say(frac: float, text: str) -> None:
    print(f"PROGRESS {min(max(frac, 0.0), 1.0):.4f} {text}", flush=True)


class Steps:
    def __init__(self) -> None:
        self.done = 0.0

    def span(self, name: str):
        base, share = self.done, SHARE[name]
        self.done += share
        return lambda f, text: say(base + share * f, text)


def run_tool(script: str, args: list, on_line=None) -> None:
    """One of the engine's tools as its own process; its output is passed on (the app keeps the last lines for an
    error message) and `on_line` sees every line."""
    p = subprocess.Popen([sys.executable, "-u", str(HERE / script), *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        line = line.rstrip()
        if on_line:
            on_line(line)
        print(line, flush=True)
    if p.wait() != 0:
        sys.exit(f"{script} failed (exit code {p.returncode})")


def flush(path: Path) -> None:
    """Have the OS write a file out now.  Freshly written data stays in RAM until it is on the disk, and RAM held
    that way is not free: a model loaded right after this step found 4 GiB less than a minute later and ran at a
    third of its speed (docs/TUNING.md)."""
    try:
        with open(path, "rb+") as f:
            os.fsync(f.fileno())
    except OSError:
        pass


def one(folder: Path, pattern: str, what: str) -> Path:
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        sys.exit(f"{what}: expected one file matching {pattern} in {folder}, found {len(found)}")
    return found[0]


def strip_generation_tags(template: Path) -> None:
    """The model's chat template marks the assistant's part with Hugging Face's {% generation %} tags, which plain
    Jinja does not know.  They mark, they do not change the text: without them the template renders the same."""
    text = template.read_text(encoding="utf-8")
    clean = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", text)
    if clean != text:
        orig = template.with_name(template.name + ".orig")
        if not orig.exists():
            orig.write_text(text, encoding="utf-8")
        template.write_text(clean, encoding="utf-8")


def write_vision_vocab(model: Path, out: Path) -> None:
    """The image encoder (strata-vision, llama.cpp's mtmd at the engine's pinned commit) loads the text model for its
    vocabulary only.  It gets a file with the metadata and no tensors, and with the tokenizer's pre-tokenizer named
    "qwen35": that llama.cpp has the same rules under that name and does not know "qwen4" yet."""
    from _paths import add_gguf_py
    add_gguf_py()
    import gguf

    r = gguf.GGUFReader(model, "r")
    arch = r.fields["general.architecture"].contents()
    tmp = out.with_name(out.name + ".part")
    w = gguf.GGUFWriter(tmp, arch, use_temp_file=False)
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == "general.architecture" or f.name.startswith("split."):
            continue
        vt = f.types[0]
        st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = "qwen35" if f.name == "tokenizer.ggml.pre" else f.contents()
        w.add_key_value(f.name, val, vt, sub_type=st)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.close()
    tmp.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, type=Path)
    a = ap.parse_args()
    root: Path = a.model_dir.resolve()
    gg = root / "gguf"
    shard1 = one(gg, "Qwen4-35B-A3B-*-00001-of-00002.gguf", "the model")
    shard2 = one(gg, "Qwen4-35B-A3B-*-00002-of-00002.gguf", "the n-gram table")
    mtp = one(gg, "mtp-*.gguf", "the draft layer")
    mmproj = one(gg, "mmproj-*.gguf", "the image encoder")
    quant = re.match(r"Qwen4-35B-A3B-(.+)-00001-of-00002\.gguf$", shard1.name).group(1)

    steps = Steps()
    t0 = time.time()

    # ---- 1. the model in the engine's tensor layout
    step = steps.span("canon")
    canon = root / "strata" / "model.gguf"
    if not canon.exists():
        canon.parent.mkdir(parents=True, exist_ok=True)
        step(0, "Rewriting the model for the engine")
        total = shard1.stat().st_size / 1e9

        def canon_line(line: str) -> None:
            m = re.match(r"\s+\d+/\d+ ([\d.]+) GB", line)       # "  300/1532 7.9 GB 12 s"
            if m:
                step(float(m.group(1)) / total, "Rewriting the model for the engine")

        run_tool("q4_canon.py", ["--gguf", shard1, "--out", canon], canon_line)
        flush(canon)
    step(1, "Rewriting the model for the engine")

    # ---- 2. the pack: dense tensors, the expert index, the tokenizer
    step = steps.span("pack")
    pack = root / "pack"
    if not (pack / ".done").exists():
        step(0, "Indexing the model")
        run_tool("iq_pack.py", ["--gguf", canon, "--out", pack, "--compat-bf16"])
        strip_generation_tags(pack / "tokenizer" / "chat_template.jinja")
        flush(pack / "dense.bin")
        (pack / ".done").write_text("ok\n")
    step(1, "Indexing the model")

    # ---- 3. the draft layer (MTP: guesses the next tokens, the model checks them)
    step = steps.span("mtp")
    rt = root / "mtp-rt"
    if not (rt / ".done").exists():
        step(0, "Preparing the helper for faster answers")
        run_tool("q4_mtp_rt.py", ["--gguf", mtp, "--out", rt])
        shutil.copyfile(ENGINE / "data" / "draft_vocab.bin", rt / "draft_vocab.bin")
        (rt / "hnorm").write_text("whole\n")        # the hidden norm over all streams: more drafts accepted
        flush(rt / "experts.bin")
        (rt / ".done").write_text("ok\n")
    step(1, "Preparing the helper for faster answers")

    # ---- 4. the vocabulary for the image encoder
    step = steps.span("vision")
    vocab = root / "strata" / "vision-vocab.gguf"
    if not vocab.exists():
        step(0, "Preparing the part that reads pictures")
        write_vision_vocab(canon, vocab)
    step(1, "Preparing the part that reads pictures")

    step = steps.span("finish")
    (root / "prepared.json").write_text(json.dumps({
        "version": PREP_VERSION, "quant": quant,
        "model": str(canon.relative_to(root)), "table": str(shard2.relative_to(root)),
        "pack": "pack", "mtp": "mtp-rt", "mmproj": str(mmproj.relative_to(root)),
        "vision_vocab": str(vocab.relative_to(root)),
    }, indent=1), encoding="utf-8")
    step(1, "Ready")
    print(f"prepared {quant} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

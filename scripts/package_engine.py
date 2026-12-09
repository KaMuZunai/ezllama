#!/usr/bin/env python3
"""scripts/package_engine.py - build the engine package the ezllama app downloads: one zip with everything the model
needs to run, so nothing has to be installed on the PC it goes to.

    python scripts/package_engine.py --strata build/strata.exe --vision build-vision/bin/strata-vision.exe \
        --cuda-libs "C:/.../CUDA/v12.9/bin" --llama third_party/llama.cpp --tag engine-v1 --out out

The package (a folder, then <out>/ezllama-engine-<os>-x64.zip, its .sha256 and a .json that describes it):
    bin/           strata, strata-vision (Windows: with NVIDIA's CUDA runtime DLLs beside them)
    lib/           Linux: NVIDIA's CUDA runtime libraries
    python/        a private Python (python-build-standalone) with the server's packages installed
    serve/ tools/ data/                 the server, the model tools, the expert profile and draft vocabulary
    third_party/llama.cpp/gguf-py/      the GGUF reader/writer the tools use
    VERSION        the tag;  BUILD.json  what it was built from

NVIDIA's cudart and cublas libraries are redistributable under the CUDA EULA (Attachment A).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"
WINDOWS = os.name == "nt"
PBS = "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/cpython-3.12.16%2B20261201-{}-install_only_stripped.tar.gz"
PYTHON_URL = PBS.format("x86_64-pc-windows-msvc" if WINDOWS else "x86_64-unknown-linux-gnu")
# what the engine links: the CUDA runtime and cuBLAS (cublas needs cublasLt)
CUDA_LIBS = ["cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"] if WINDOWS else \
            ["libcudart.so.[0-9]*", "libcublas.so.[0-9]*", "libcublasLt.so.[0-9]*"]


def copy_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "test_*", "*_test.py", "hip", "vision"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--strata", required=True, type=Path)
    ap.add_argument("--vision", required=True, type=Path)
    ap.add_argument("--cuda-libs", required=True, type=Path, action="append", help="folder(s) with the CUDA runtime libraries")
    ap.add_argument("--llama", required=True, type=Path, help="the pinned llama.cpp checkout (for gguf-py)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--build-info", default="{}", help="JSON to merge into BUILD.json (CUDA version, architectures)")
    a = ap.parse_args()
    a.out = a.out.resolve()             # the package's Python is started from other folders below

    name = f"ezllama-engine-{'windows' if WINDOWS else 'linux'}-x64"
    pkg = a.out / name
    if pkg.exists():
        shutil.rmtree(pkg)
    (pkg / "bin").mkdir(parents=True)
    exe = ".exe" if WINDOWS else ""
    shutil.copy2(a.strata, pkg / "bin" / f"strata{exe}")
    shutil.copy2(a.vision, pkg / "bin" / f"strata-vision{exe}")

    # ---- NVIDIA's runtime libraries, under the names the programs load
    libdir = pkg / ("bin" if WINDOWS else "lib")
    libdir.mkdir(exist_ok=True)
    for pattern in CUDA_LIBS:
        found = sorted({p.resolve() for d in a.cuda_libs for p in d.glob(pattern)})
        if not found:
            sys.exit(f"no {pattern} in {[str(d) for d in a.cuda_libs]}")
        src = found[0]
        # Linux: the soname (libcublas.so.13), not the full version the file carries
        dst = src.name if WINDOWS else ".".join(src.name.split(".")[:3])
        shutil.copy2(src, libdir / dst)
        print(f"  {dst}  ({src.stat().st_size / 1e6:.0f} MB)")

    # ---- the server, the tools, the data
    for d in ("serve", "tools", "data"):
        copy_tree(ENGINE / d, pkg / d)
    shutil.copy2(ENGINE / "LICENSE", pkg / "LICENSE")
    gg = pkg / "third_party" / "llama.cpp" / "gguf-py"
    gg.mkdir(parents=True)
    shutil.copytree(a.llama / "gguf-py" / "gguf", gg / "gguf", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(a.llama / "LICENSE", gg / "LICENSE")

    # ---- a private Python with the packages installed
    tar = a.out / "python.tar.gz"
    if not tar.exists():
        print(f"downloading {PYTHON_URL}")
        urllib.request.urlretrieve(PYTHON_URL, tar)
    with tarfile.open(tar) as t:
        t.extractall(pkg, filter="fully_trusted")          # the archive's top folder is python/
    py = pkg / "python" / ("python.exe" if WINDOWS else "bin/python3")
    subprocess.run([str(py), "-m", "pip", "install", "--no-warn-script-location", "--disable-pip-version-check",
                    "-r", str(ENGINE / "requirements.txt")], check=True)
    # a smoke test with the package's own Python: every import the server and the tools make
    subprocess.run([str(py), "-c", "import sys; sys.path[:0] = [r'%s', r'%s', r'%s']; import numpy, jinja2, regex, PIL, psutil, gguf, "
                    "strata_tokenizer; import serve.server; print('python ok', sys.version.split()[0])"
                    % (pkg, pkg / "tools", gg)], check=True, cwd=pkg)
    for cache in pkg.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)

    (pkg / "VERSION").write_text(a.tag)
    # "build" is the number installed apps compare: they offer a published package as an update when its number is
    # higher than the installed one's.  Raise engine/PACKAGE_BUILD when a package should reach the PCs that have one.
    build = int((ENGINE / "PACKAGE_BUILD").read_text().strip())
    info = {"tag": a.tag, "build": build, "os": "windows" if WINDOWS else "linux", **json.loads(a.build_info)}
    try:
        info["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        pass
    (pkg / "BUILD.json").write_text(json.dumps(info, indent=1))

    # ---- the zip (with Unix modes, so the programs stay executable) and its checksum
    out_zip = a.out / f"{name}.zip"
    out_zip.unlink(missing_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(pkg.rglob("*")):
            rel = p.relative_to(pkg).as_posix()
            if p.is_symlink():
                zi = zipfile.ZipInfo(rel)
                zi.create_system = 3
                zi.external_attr = (0o120777 << 16)
                z.writestr(zi, os.readlink(p))
            elif p.is_file():
                z.write(p, rel)
    h = hashlib.sha256()
    with open(out_zip, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    (a.out / f"{name}.zip.sha256").write_text(f"{h.hexdigest()}  {name}.zip\n", newline="\n")    # as sha256sum reads it
    # what the app reads when it looks for updates: this package's build number (and its size, to say it)
    described = {**info, "sha256": h.hexdigest(), "size": out_zip.stat().st_size}
    (a.out / f"{name}.json").write_text(json.dumps(described, indent=1) + "\n", newline="\n")
    print(f"{out_zip}: {out_zip.stat().st_size / 1e6:.0f} MB, sha256 {h.hexdigest()}")


if __name__ == "__main__":
    main()

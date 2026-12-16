#!/usr/bin/env python3
"""scripts/package_engine.py - build the engine package the ezllama app downloads.

    python scripts/package_engine.py --os windows --tag engine-v2 --out out
    python scripts/package_engine.py --os linux   --tag engine-v2 --out out

The engine is Strata (https://github.com/Niko1221/Strata, MIT) as its project publishes it; nothing is compiled
here.  engine/UPSTREAM.json names the Strata release and the SHA-256 of its Terminal archive for each system.
The package (a folder, then <out>/ezllama-engine-<os>-x64.zip, its .sha256 and a .json that describes it):
    strata/        the Strata Terminal, unchanged: its installer, its server and a private Python
    tools/         ezllama's prepare step and launcher (engine/tools)
    UPSTREAM.json  the Strata release, and the feed the engine program for the PC's graphics card comes from
    VERSION        the tag;  BUILD.json  what it was built from

Both packages can be made on either system: the archives are only unpacked and packed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, want: str) -> None:
    if not (dest.exists() and sha256(dest) == want):
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
    got = sha256(dest)
    if got != want:
        dest.unlink()
        raise SystemExit(f"{dest.name}: SHA-256 {got}, engine/UPSTREAM.json expects {want}")


def unpack(archive: Path, dest: Path) -> None:
    """The archive's files under `dest`, with links and modes as the archive has them."""
    dest.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                out = dest / info.filename
                if not out.resolve().is_relative_to(dest.resolve()):
                    raise SystemExit(f"{archive.name}: {info.filename} leaves the folder")
                if info.is_dir():
                    out.mkdir(parents=True, exist_ok=True)
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(out, "wb") as f:
                    shutil.copyfileobj(src, f)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="tar")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--os", required=True, choices=["windows", "linux"], dest="system")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)

    up = json.loads((ENGINE / "UPSTREAM.json").read_text(encoding="utf-8"))
    arc = up["terminal_archives"][a.system]
    archive = a.out / arc["name"]
    fetch(f"https://github.com/{up['repo']}/releases/download/{up['release']}/{arc['name']}", archive, arc["sha256"])

    name = f"ezllama-engine-{a.system}-x64"
    pkg = a.out / name
    if pkg.exists():
        shutil.rmtree(pkg)
    unpack(archive, pkg / "strata")
    for must in ("setup.py", "serve/server.py", "VERSION", "python/python.exe" if a.system == "windows" else "python/bin/python3"):
        if not (pkg / "strata" / must).exists():
            raise SystemExit(f"{arc['name']} has no {must}: not the Terminal archive this script knows")
    if (pkg / "strata" / "VERSION").read_text().strip() != up["terminal"]:
        raise SystemExit(f"{arc['name']} is not Terminal {up['terminal']}")
    shutil.copytree(ENGINE / "tools", pkg / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    # what the installed package reads: the release and the feed, not this script's download list
    (pkg / "UPSTREAM.json").write_text(json.dumps({k: up[k] for k in ("project", "repo", "release", "terminal", "engine", "feed")}, indent=1))
    (pkg / "VERSION").write_text(a.tag)
    # "build" is the number installed apps compare: they offer a published package as an update when its number is
    # higher than the installed one's.  Raise engine/PACKAGE_BUILD when a package should reach the PCs that have one.
    build = int((ENGINE / "PACKAGE_BUILD").read_text().strip())
    info = {"tag": a.tag, "build": build, "os": a.system, "strata": up["release"], "terminal": up["terminal"],
            "engine": up["engine"]}
    try:
        info["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        pass
    (pkg / "BUILD.json").write_text(json.dumps(info, indent=1))

    # ---- the zip (with Unix modes and links, so the Linux programs stay executable) and its checksum
    out_zip = a.out / f"{name}.zip"
    out_zip.unlink(missing_ok=True)
    # strict_timestamps=False: the archive's files carry no date (1970), which a zip cannot say; they get 1980
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6, strict_timestamps=False) as z:
        for p in sorted(pkg.rglob("*")):
            rel = p.relative_to(pkg).as_posix()
            if p.is_symlink():
                zi = zipfile.ZipInfo(rel)
                zi.create_system = 3
                zi.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(zi, os.readlink(p))
            elif p.is_file():
                z.write(p, rel)
    digest = sha256(out_zip)
    (a.out / f"{name}.zip.sha256").write_text(f"{digest}  {name}.zip\n", newline="\n")    # as sha256sum reads it
    # what the app reads when it looks for updates: this package's build number (and its size, to say it)
    described = {**info, "sha256": digest, "size": out_zip.stat().st_size}
    (a.out / f"{name}.json").write_text(json.dumps(described, indent=1) + "\n", newline="\n")
    print(f"{out_zip}: {out_zip.stat().st_size / 1e6:.0f} MB, sha256 {digest}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""scripts/make_manifest.py - write latest.json, the file an installed ezllama reads to learn of a newer version.

    python scripts/make_manifest.py --version 0.1.3 --installer ezllama_0.1.3_x64-setup.exe \
        --appimage ezllama_0.1.3_amd64.AppImage --notes-file app/WHATSNEW.txt --out latest.json

It is attached to every app release; the app asks for releases/latest/download/latest.json.  The app installs what
is named here (Windows: the installer; Linux: the AppImage) only if its SHA-256 is the one given here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = "https://github.com/KaMuZunai/ezllama"


def describe(file: Path, url: str | None, version: str) -> dict:
    data = file.read_bytes()
    return {"url": url or f"{REPO}/releases/download/v{version}/{file.name}",
            "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", required=True)
    ap.add_argument("--installer", type=Path, help="the Windows installer")
    ap.add_argument("--url", help="where the installer is downloaded from (default: the version's release)")
    ap.add_argument("--appimage", type=Path, help="the Linux AppImage")
    ap.add_argument("--appimage-url", help="where the AppImage is downloaded from (default: the version's release)")
    ap.add_argument("--notes-file", type=Path, help="a sentence or two on what the version brings, shown in the app")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    version = a.version.removeprefix("v")
    notes = " ".join(a.notes_file.read_text(encoding="utf-8").split()) if a.notes_file else ""
    manifest = {"version": version, "notes": notes, "page": f"{REPO}/releases/tag/v{version}"}
    if a.installer:
        manifest["windows"] = describe(a.installer, a.url, version)
    if a.appimage:
        manifest["linux"] = describe(a.appimage, a.appimage_url, version)
    a.out.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

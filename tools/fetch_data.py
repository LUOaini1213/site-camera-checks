"""Download the training images, the weights published by Ultralytics and the site videos named in data/sources.json.

    python -m tools.fetch_data                 # everything that is missing
    python -m tools.fetch_data --check         # only re-check SHA-256 of files already here

Files go to data/raw/ (git-ignored). A partial download is continued, and a file is only moved to
its final name after its SHA-256 matches.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

from sitecam.paths import DATA, PPE, RAW

AGENT = {"User-Agent": "site-camera-checks/0.1 (research download script)"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def items(src: dict) -> list[tuple[Path, dict]]:
    out = [(RAW / src["training_images"]["file"], src["training_images"]),
           *((RAW / "weights" / src[k]["file"], src[k]) for k in ("start_weights", "pose_weights"))]
    return out + [(RAW / "video" / v["file"], v) for v in src.get("videos", [])]


def download(url: str, dest: Path, size: int, digest: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have < size:
        req = urllib.request.Request(url, headers=AGENT | ({"Range": f"bytes={have}-"} if have else {}))
        with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if r.status == 206 else "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
    if (got := sha256(part)) != digest:
        raise SystemExit(f"{dest.name}: SHA-256 is {got}, expected {digest}. Delete {part.name} and try again.")
    part.replace(dest)


def unpack(archive: Path) -> None:
    """Extract the training archive, refusing any member that would land outside its folder."""
    if (PPE / "data.yaml").exists():
        return
    root = PPE.parent.resolve()
    with zipfile.ZipFile(archive) as z:
        for n in z.namelist():
            if not (root / n).resolve().is_relative_to(root):
                raise SystemExit(f"unsafe path in archive: {n}")
        z.extractall(root)


def main() -> None:
    src = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    check = "--check" in sys.argv
    for dest, s in items(src):
        if dest.exists():
            if check:
                print(f"{dest.name}: {'ok' if sha256(dest) == s['sha256'] else 'SHA-256 DIFFERS'}")
        elif check:
            print(f"{dest.name}: missing")
        else:
            print(f"downloading {dest.name} ({s['bytes'] / 1e6:.0f} MB)", flush=True)
            download(s["url"], dest, s["bytes"], s["sha256"])
    if not check:
        unpack(RAW / src["training_images"]["file"])


if __name__ == "__main__":
    main()

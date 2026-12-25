"""Numbered sheets for looking through downloaded pictures and removing bad ones and children.

    python -m tools.contact_sheet commons        # the candidates of test C -> var/sheets/commons_*.jpg
    python -m tools.contact_sheet openimages     # the heads found in the Open Images pictures -> var/sheets/openimages_*.jpg

The numbers on the sheets are the ones to write into data/commons_review.json and data/openimages_review.json.
The sheets show people and stay in var/ (git-ignored).
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from sitecam.paths import DATA, RAW, VAR
from tools.common import imread

OUT = VAR / "sheets"


def tile(img: np.ndarray, text: str, side: int) -> np.ndarray:
    """The whole picture fitted into a square with its number in the corner."""
    s = side / max(img.shape[:2])
    img = cv2.resize(img, (max(round(img.shape[1] * s), 1), max(round(img.shape[0] * s), 1)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((side, side, 3), 255, np.uint8)
    out[:img.shape[0], :img.shape[1]] = img
    size = side / 260
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
    cv2.rectangle(out, (0, side - h - 6), (w + 6, side), (0, 0, 0), -1)
    cv2.putText(out, text, (3, side - 4), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def sheets(tiles: list[np.ndarray], columns: int, lines: int) -> list[np.ndarray]:
    """Full pages of tiles; the last one is filled up with white."""
    out = []
    for k in range(0, len(tiles), columns * lines):
        page = tiles[k:k + columns * lines]
        page += [np.full_like(tiles[0], 255)] * (-len(page) % columns)
        out.append(np.vstack([np.hstack(page[i:i + columns]) for i in range(0, len(page), columns)]))
    return out


def save(name: str, pages: list[np.ndarray]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob(f"{name}_*.jpg"):
        old.unlink()
    for i, p in enumerate(pages, 1):
        cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(OUT / f"{name}_{i:02d}.jpg"))
    print(len(pages), "sheets in", OUT.name)


def commons() -> None:
    rows = json.loads((DATA / "commons_candidates.json").read_text(encoding="utf-8"))["candidates"]
    save("commons", sheets([tile(imread(RAW / "commons" / "previews" / f"{r['number']:03d}.jpg"), str(r["number"]), 230) for r in rows], 7, 5))


def openimages() -> None:
    from tools.found_heads import cut_outs
    save("openimages", sheets([tile(img, f"{n}{c}", 130) for n, c, img in cut_outs()], 12, 9))


if __name__ == "__main__":
    {"commons": commons, "openimages": openimages}[sys.argv[1]]()

"""Does a picture of the new tests nearly repeat a training picture? (docs/design.md, "Near-copies")

    python -m tools.check_copies

Compares every frame of tests A and B and every photo of test C with the 800 public training pictures, the 200 labelled frames and
the Open Images pictures: 256 yes/no answers per picture, as in tools/check_split.py. Pairs that differ in fewer than 40 answers go onto
var/sheets/copies_*.jpg to be looked at. Writes results/copies_check.json. No detector and no classifier is loaded.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from sitecam.paths import DATA, FRAMES, PPE, RAW
from tools.check_split import NEAR, fingerprint
from tools.common import imread, manifest, write_result
from tools.contact_sheet import save, sheets, tile


def prints(paths: list) -> np.ndarray:
    return np.array([fingerprint(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)) for p in paths])


def near_pairs(test: np.ndarray, train: np.ndarray, limit: int = NEAR) -> list[tuple[int, int, int]]:
    """(answers that differ, number of the test picture, number of the training picture) for all pairs below the limit."""
    out = []
    for i, t in enumerate(test):
        d = (train != t).sum(1)
        out += [(int(d[j]), i, int(j)) for j in np.where(d < limit)[0]]
    return sorted(out)


def main() -> None:
    train = {"Construction-PPE": sorted((PPE / "images" / "train").glob("*")),
             "labelled frames": [FRAMES / f"{r['name']}.jpg" for k in (1, 2) for r in manifest(k)],
             "Open Images": sorted((RAW / "openimages").glob("*.jpg"))}
    paths = [p for v in train.values() for p in v]
    marks, out, tiles = prints(paths), {"limit": NEAR, "training_pictures": {k: len(v) for k, v in train.items()}, "tests": {}}, []
    for name, files in (("A", [FRAMES / f"{r['name']}.jpg" for r in manifest("3a")]), ("B", [FRAMES / f"{r['name']}.jpg" for r in manifest("3b")]),
                        ("C", [RAW / "commons" / "chosen" / f"{r['name'][2:]}.jpg" for r in manifest("3c")])):
        mine = prints(files)
        pairs = near_pairs(mine, marks)
        closest = min(int((marks != m).sum(1).min()) for m in mine)
        out["tests"][name] = {"pictures": len(files), "closest_difference": closest,
                              "near_pairs": [{"differ": d, "test": files[i].stem, "training": paths[j].stem} for d, i, j in pairs]}
        for n, (d, i, j) in enumerate(pairs, 1):
            tiles += [tile(imread(files[i]), f"{name}{n} {d}", 300), tile(imread(paths[j]), f"{name}{n} train", 300)]
        print(name, len(files), "pictures, closest difference", closest, "| pairs below the limit:", len(pairs))
    if tiles:
        save("copies", sheets(tiles, 6, 4))
    old = DATA.parent / "results" / "copies_check.json"
    if old.exists() and "looked_at" in (was := json.loads(old.read_text(encoding="utf-8"))) and was["tests"] == out["tests"]:
        out["looked_at"] = was["looked_at"]
    write_result("copies_check.json", out)


if __name__ == "__main__":
    main()

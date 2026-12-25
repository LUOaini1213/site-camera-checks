"""Training pictures for the rival, version 3 of the detector (docs/design.md, "What it is compared with").

    python -m tools.rival_pictures        # data/ppe3/: pictures, labels, train.txt, train.yaml, and data/rival_pictures.json

The same pictures as for the second step: the 800 public ones, windows from all 200 labelled frames as for version 2, and the Open
Images pictures with at least one head that was kept. There a head has the class checked on the sheets, a removed or tiny head is
painted grey, and people and vests are boxed by version 2, because nobody has labelled them.

Then:  python -m tools.train --name ppe_y11n_640_v3 --epochs 40 --data data/ppe3/train.yaml --start runs/ppe_y11n_640/weights/best.pt
"""
from __future__ import annotations

import json

import numpy as np

from sitecam.config import HELMET, NO_HELMET
from sitecam.headcheck import head_size
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, LABELS
from sitecam.run import load_thresholds
from tools.common import imread, manifest
from tools.found_heads import FOLDER as PICTURES
from tools.found_heads import load, reviewed
from tools.site_windows import cut_windows, empty_folder, write_lists, write_pair

FOLDER = DATA / "ppe3"
SHELL = 1.2                 # width of a helmet shell divided by its height, as in the labelled frames


def class_box(head: dict) -> list[float]:
    """The box as the labelling rules draw it: only the shell for a helmet, the whole head without one. The finder may
    have drawn the other kind."""
    x1, y1, x2, y2 = head["box"]
    if head["class"] == "no_helmet" and head["box_is"] == "shell":
        return [x1, y1, x2, y1 + 4 / 3 * head_size(head["box"])]
    if head["class"] == "helmet" and head["box_is"] == "whole head":
        return [x1, y1, x2, y1 + (x2 - x1) / SHELL]
    return [x1, y1, x2, y2]


def yolo(cls: int, box, w: int, h: int) -> str:
    x1, y1, x2, y2 = max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)
    return " ".join([str(cls), *(f"{v:.6f}" for v in ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))])


def picture(img: np.ndarray, kept: list[dict], removed: list[dict], others: list, limits: dict[int, float]) -> tuple[np.ndarray, list[str]]:
    """The picture with removed heads painted grey, and its label lines. others: rows of class, score, box from version 2."""
    img, (h, w) = img.copy(), img.shape[:2]
    for r in removed:
        s, (x1, y1, x2, _) = head_size(r["box"]), r["box"]
        img[max(int(y1), 0):int(y1 + 4 / 3 * s) + 1, max(int(x1), 0):int(x2) + 1] = 114
    text = [yolo(HELMET if k["class"] == "helmet" else NO_HELMET, class_box(k), w, h) for k in kept]
    return img, text + [yolo(c, box, w, h) for c, score, *box in others if score >= limits[c]]


def main() -> None:
    empty_folder(FOLDER)
    frames = [f for r in (1, 2) for f in LabelStore(LABELS / "ai_draft", manifest(r)).usable()]
    listed, count = cut_windows(frames, FOLDER)
    found, keep, limits = load(), {}, load_thresholds(DATA / "thresholds_2.json")
    for h in reviewed():
        keep.setdefault(h["picture"], []).append(h)
    numbers = {h["number"] for v in keep.values() for h in v}
    gone: dict[str, list] = {}
    for h in found["heads"]:
        if h["number"] not in numbers:
            gone.setdefault(h["picture"], []).append(h)
    for name, heads in sorted(keep.items()):
        img, text = picture(imread(PICTURES / f"{name}.jpg"), heads, gone.get(name, []), found["people_and_vests"][name], limits)
        listed.append(write_pair(FOLDER, f"oi_{name}", img, text))
    count = {"site_windows": count, "open_images_pictures": len(keep), "open_images_heads": {c: sum(h["class"] == c for v in keep.values() for h in v)
                                                                                         for c in ("helmet", "no_helmet")}} | write_lists(FOLDER, listed)
    (DATA / "rival_pictures.json").write_text(json.dumps(count, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(count)


if __name__ == "__main__":
    main()

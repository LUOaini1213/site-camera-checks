"""Training pictures for the second version of the detector: windows cut from the labelled frames of the first test.

    python -m tools.site_windows          # data/ppe2/: pictures, labels, train.txt, train.yaml

Rules in docs/design.md, "Second version of the detector". A window is 960 x 960 pixels of the frame, stored at 640 x 640.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from sitecam.config import FRAME_H, FRAME_W, HELMET, NAMES, NO_HELMET, NO_VEST, PERSON, VEST
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, PPE
from tools.common import imread, manifest

SIDE, OUT, KEEP = 960, 640, 0.4          # a cut-off box is kept if at least this share of it is inside the window
TIMES, TIMES_NO_HELMET = 2, 4
CLASS = {"person": PERSON, "helmet": HELMET, "no_helmet": NO_HELMET, "vest": VEST, "no_vest": NO_VEST}
FOLDER = DATA / "ppe2"


def windows(people: list[list[float]]) -> list[tuple[int, int]]:
    """Corners of as few windows as a simple greedy choice needs so that every person's centre is well inside one."""
    def corner(b):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return int(min(max(cx - SIDE / 2, 0), FRAME_W - SIDE)), int(min(max(cy - SIDE / 2, 0), FRAME_H - SIDE))

    def holds(w, b):
        return w[0] <= b[0] and b[2] <= w[0] + SIDE and w[1] <= b[1] and b[3] <= w[1] + SIDE

    left, out = list(people), []
    while left:
        best = max((corner(b) for b in left), key=lambda w: sum(holds(w, b) for b in left))
        rest = [b for b in left if not holds(best, b)]
        if len(rest) == len(left):              # the person does not fit into any window whole
            best, rest = corner(left[0]), left[1:]
        out.append(best)
        left = rest
    return out


def lines(boxes: list[dict], x: int, y: int) -> list[str]:
    """YOLO label lines of the boxes inside the window that starts at x, y."""
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        a, c, d, e = max(x1, x), max(y1, y), min(x2, x + SIDE), min(y2, y + SIDE)
        if b["cls"] in CLASS and d > a and e > c and (d - a) * (e - c) >= KEEP * (x2 - x1) * (y2 - y1):
            v = ((a + d) / 2 - x) / SIDE, ((c + e) / 2 - y) / SIDE, (d - a) / SIDE, (e - c) / SIDE
            out.append(" ".join([str(CLASS[b["cls"]]), *(f"{n:.6f}" for n in v)]))
    return out


def cut_windows(frames, folder: Path) -> tuple[list[str], dict]:
    """Write the windows of these labelled frames; returns the lines of the training list (repeated as laid down) and the counts."""
    listed, count = [], {"frames": 0, "windows": 0, "windows_with_no_helmet": 0, "boxes": dict.fromkeys(CLASS, 0)}
    for row, label in frames:
        img = imread(FRAMES / f"{row['name']}.jpg")
        for b in label["boxes"]:
            if b["cls"] == "ignore":
                x1, y1, x2, y2 = (int(v) for v in b["box"])
                img[y1:y2, x1:x2] = 114
        people = [b["box"] for b in label["boxes"] if b["cls"] == "person"]
        count["frames"] += 1
        for k, (x, y) in enumerate(windows(people) or [((FRAME_W - SIDE) // 2, (FRAME_H - SIDE) // 2)]):
            text = lines(label["boxes"], x, y)
            path = write_pair(folder, f"{row['name']}_{k}", cv2.resize(img[y:y + SIDE, x:x + SIDE], (OUT, OUT), interpolation=cv2.INTER_AREA), text)
            bare = any(t.startswith(f"{NO_HELMET} ") for t in text)
            listed += [path] * (TIMES_NO_HELMET if bare else TIMES)
            count["windows"] += 1
            count["windows_with_no_helmet"] += bare
            for t in text:
                count["boxes"][next(n for n, c in CLASS.items() if c == int(t.split()[0]))] += 1
    return listed, count


def write_pair(folder: Path, name: str, pic: np.ndarray, text: list[str]) -> str:
    """One training picture and its label file."""
    path = folder / "images" / "train" / f"{name}.jpg"
    cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(path))
    (folder / "labels" / "train" / f"{name}.txt").write_text("\n".join(text) + "\n" * bool(text), encoding="utf-8")
    return path.as_posix()


def empty_folder(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "images" / "train").mkdir(parents=True)
    (folder / "labels" / "train").mkdir(parents=True)


def write_lists(folder: Path, listed: list[str]) -> dict:
    """train.txt and train.yaml: the public training pictures and the given ones; validation on the public pictures."""
    public = sorted(p.as_posix() for p in (PPE / "images" / "train").glob("*"))
    (folder / "train.txt").write_text("\n".join(public + listed) + "\n", encoding="utf-8")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (folder / "train.yaml").write_text(f"train: {(folder / 'train.txt').as_posix()}\nval: {(PPE / 'images' / 'val').as_posix()}\nnames:\n{names}\n",
                                       encoding="utf-8")
    return {"public_pictures": len(public), "lines_in_the_training_list": len(public) + len(listed)}


def main() -> None:
    empty_folder(FOLDER)
    listed, count = cut_windows(LabelStore(LABELS / "ai_draft", manifest(1)).usable(), FOLDER)
    count |= write_lists(FOLDER, listed)
    (DATA / "site_windows.json").write_text(json.dumps(count, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(count)


if __name__ == "__main__":
    main()

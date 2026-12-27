"""Turn heads into rows of numbers for the second step (docs/design.md, "Third version").

    python -m tools.head_features films         # labelled heads of films 09 to 20, and the heads the finder cuts out there
    python -m tools.head_features ppe           # labelled heads of the Construction-PPE training and validation pictures
    python -m tools.head_features openimages    # heads found in the Open Images pictures, after the sheets were looked at
    python -m tools.head_features films_4       # fourth version: the same for all ten used films, with the heads the new finder cuts out

Writes data/heads/<name>.npz (git-ignored). Uses the graphics card if there is one. The pictures of the new tests are never read.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from sitecam.associate import judge
from sitecam.boxes import height
from sitecam.config import CUT_PX, CUT_SIDE, HELMET, MIN_HEAD_PX, MIN_PERSON_PX, NO_HELMET, NO_VEST, PERSON, VEST
from sitecam.detector import Detector
from sitecam.finder import heads, sure_people
from sitecam.headcheck import cut, head_size, to_input
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, PPE
from sitecam.run import load_thresholds
from tools.common import imread, manifest

OUT = DATA / "heads"
SEED, SMALLEST, LARGEST, MOVE = 20261227, 20, 120, 0.10
ROUNDS = (1, 2)                          # films 09, 16, 20 and 11, 12, 19; the new tests are not listed here
USED_UP = (*ROUNDS, "3a", "3b")          # plus Malta and film 35, which are training material since the fourth version


def moved(box, rng) -> list[float]:
    """The box shifted by up to 10% of the head size in both directions and scaled by up to 10%."""
    s = head_size(box)
    dx, dy, z = rng.uniform(-MOVE, MOVE) * s, rng.uniform(-MOVE, MOVE) * s, 1 + rng.uniform(-MOVE, MOVE)
    cx, w, h = (box[0] + box[2]) / 2 + dx, (box[2] - box[0]) * z, (box[3] - box[1]) * z
    return [cx - w / 2, box[1] + dy, cx + w / 2, box[1] + dy + h]


def shrunk(img: np.ndarray, box, rng) -> np.ndarray:
    """A head from a public photo at the size of a head on site: 20 to 120 px, never enlarged, then scaled up again."""
    size = np.exp(rng.uniform(np.log(SMALLEST), np.log(max(min(head_size(box), LARGEST), SMALLEST))))
    small = cut(img, box, max(round(CUT_SIDE * size), 1))
    return cv2.resize(small, (CUT_PX, CUT_PX), interpolation=cv2.INTER_CUBIC)


def three(img: np.ndarray, box, rng, public: bool) -> list[np.ndarray]:
    """The head as cut, mirrored, and moved."""
    take = (lambda b: shrunk(img, b, rng)) if public else (lambda b: cut(img, b))
    return [take(box), take(box)[:, ::-1], take(moved(box, rng))]


class Numbers:
    """DINOv2-small in PyTorch, in batches; the same numbers as the exported file."""

    def __init__(self):
        import torch

        from tools.export_features import network
        torch.set_num_threads(2)
        self.torch, self.device = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.net = network().to(self.device)

    def __call__(self, cuts: list[np.ndarray], batch: int = 32) -> np.ndarray:
        out = [np.zeros((0, 768), np.float32)]
        with self.torch.no_grad():
            for k in range(0, len(cuts), batch):
                out.append(self.net(self.torch.from_numpy(to_input(cuts[k:k + batch])).to(self.device)).cpu().numpy())
        return np.concatenate(out)


def collect(items, numbers: Numbers, public: bool, block: int = 100) -> dict[str, np.ndarray]:
    """items: (picture, box, True for no hard hat, name). Three rows per head; works through blocks to save memory."""
    rng, xs, ys, names, cuts = np.random.default_rng(SEED), [], [], [], []
    for img, box, bare, name in items:
        cuts += three(img, box, rng, public)
        ys += [bare] * 3
        names += [name] * 3
        if len(cuts) >= 3 * block:
            xs.append(numbers(cuts))
            cuts = []
    xs.append(numbers(cuts))
    return {"x": np.concatenate(xs), "bare": np.array(ys, bool), "name": np.array(names)}


def film_heads(frames):
    """Labelled heads of people who are tall enough to be judged."""
    for row, label in frames:
        tall = {b["id"] for b in label["boxes"] if b["cls"] == "person" and height(b["box"]) >= MIN_PERSON_PX}
        img = imread(FRAMES / f"{row['name']}.jpg")
        for b in label["boxes"]:
            if b["cls"] in ("helmet", "no_helmet") and (b["person"] is None or b["person"] in tall):
                yield img, b["box"], b["cls"] == "no_helmet", row["film"]


def found_heads(frames, numbers: Numbers) -> dict[str, np.ndarray]:
    """For every person the finder (version 2) sees: where, its score, and the cut-out of the strongest head box, if any."""
    limits, detect = load_thresholds(DATA / "thresholds_2.json"), Detector(MODELS / "ppe2.onnx", threads=3)
    frame, people, scores, said, has, cuts = [], [], [], [], [], []
    for row, _ in frames:
        img = imread(FRAMES / f"{row['name']}.jpg")
        sure = detect(img).above(limits)
        p, parts = sure.of(PERSON), sure.of(HELMET, NO_HELMET, VEST, NO_VEST)
        for box, score, state in zip(p.boxes, p.scores, judge(p.boxes, parts.boxes, parts.cls, parts.scores)):
            frame.append(row["name"]), people.append(box), scores.append(score), said.append(state["helmet"].status)
            has.append(state["helmet"].box is not None)
            if has[-1]:
                cuts.append(cut(img, state["helmet"].box))
    return {"found_frame": np.array(frame), "found_person": np.array(people), "found_score": np.array(scores), "found_said": np.array(said),
            "found_has_head": np.array(has), "found_x": numbers(cuts)}


def found_by_the_new_finder(frames, numbers: Numbers) -> dict[str, np.ndarray]:
    """The same for the finder of the fourth version, in the number format of the program. "found_has_head": the head is judged, so it was
    placed and is at least 12 px wide."""
    from tools.eval_fourth import Methods
    m, frame, film, people, scores, has, cuts = Methods.load(new=False), [], [], [], [], [], []
    for row, _ in frames:
        img = imread(FRAMES / f"{row['name']}.jpg")
        det, pose = m.detect(img), m.pose(img)
        p = sure_people(det, pose, m.limits[PERSON])
        for box, score, part in zip(p.boxes, p.scores, heads(p.boxes, det, pose)):
            frame.append(row["name"]), film.append(row["film"]), people.append(box), scores.append(score)
            has.append(part.box is not None and head_size(part.box) >= MIN_HEAD_PX)
            if has[-1]:
                cuts.append(cut(img, part.box))
    return {"found_frame": np.array(frame), "found_film": np.array(film), "found_person": np.array(people), "found_score": np.array(scores),
            "found_has_head": np.array(has), "found_x": numbers(cuts)}


def ppe_heads(split: str):
    from sitecam.boxes import from_yolo
    from tools.found_heads import MIN_PUBLIC_PX
    for p in sorted((PPE / "images" / split).glob("*")):
        lines = [x for x in (PPE / "labels" / split / f"{p.stem}.txt").read_text().splitlines() if x[:2] in (f"{HELMET} ", f"{NO_HELMET} ")]
        if not lines:
            continue
        img = imread(p)
        for line in lines:
            c, box = from_yolo(line, img.shape[1], img.shape[0])
            if head_size(box) >= MIN_PUBLIC_PX:
                yield img, box, c == NO_HELMET, split


def openimages_heads():
    from tools.found_heads import FOLDER, reviewed
    last, img = None, None
    for h in reviewed():
        if h["picture"] != last:
            last, img = h["picture"], imread(FOLDER / f"{h['picture']}.jpg")
        yield img, h["box"], h["class"] == "no_helmet", h["picture"]


def main() -> None:
    what, numbers = sys.argv[1], Numbers()
    if what == "films":
        frames = [f for r in ROUNDS for f in LabelStore(LABELS / "ai_draft", manifest(r)).usable()]
        out = collect(film_heads(frames), numbers, public=False) | found_heads(frames, numbers)
    elif what == "films_4":
        frames = [f for r in USED_UP for f in LabelStore(LABELS / "ai_draft", manifest(r)).usable()]
        out = collect(film_heads(frames), numbers, public=False) | found_by_the_new_finder(frames, numbers)
    elif what == "ppe":
        out = {k: v for s in ("train", "val") for k, v in ((f"{s}_{a}", b) for a, b in collect(ppe_heads(s), numbers, public=True).items())}
    elif what == "openimages":
        out = collect(openimages_heads(), numbers, public=True)
    else:
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{what}.npz", **out)
    print({k: v.shape for k, v in out.items()}, json.dumps({k: int(v.sum()) for k, v in out.items() if k.endswith("bare")}))


if __name__ == "__main__":
    main()

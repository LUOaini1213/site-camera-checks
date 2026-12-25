"""Heads that detector version 2 finds in the Open Images pictures (docs/design.md, "Training pictures").

    python -m tools.found_heads         # data/heads/openimages.json (git-ignored): boxes and the class given by the label of the picture

After the sheets were looked at (tools/contact_sheet.py openimages), data/openimages_review.json says which numbers are removed
and which have another class than their picture. `reviewed()` applies it.
"""
from __future__ import annotations

import json

import numpy as np

from sitecam.boxes import iou_matrix
from sitecam.config import HELMET, LOW_CONF, NO_HELMET, PERSON, VEST
from sitecam.headcheck import cut, head_size
from sitecam.paths import DATA, RAW, RUNS, quiet_ultralytics
from tools.common import imread, sha

FOLDER = RAW / "openimages"
FOUND, REVIEW = DATA / "heads" / "openimages.json", DATA / "openimages_review.json"
MIN_PUBLIC_PX = 20                    # smaller heads in public photos are left out
SAME_HEAD = 0.45                      # two head boxes that overlap this much are one head


def one_box_per_head(boxes: np.ndarray, scores: np.ndarray) -> list[int]:
    """Strongest box first; a helmet box and a bare-head box on the same head count once."""
    keep: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        square = lambda b: [b[0], b[1], b[2], b[1] + 4 / 3 * head_size(b)]       # both kinds of box as whole heads
        if not keep or iou_matrix([square(boxes[i])], [square(boxes[k]) for k in keep]).max() < SAME_HEAD:
            keep.append(int(i))
    return keep


def find() -> None:
    quiet_ultralytics()
    from ultralytics import YOLO
    weights = RUNS / "ppe_y11n_640_site" / "weights" / "last.pt"
    model, label = YOLO(str(weights)), json.loads((DATA / "openimages_drawn.json").read_text(encoding="utf-8"))["pictures"]
    heads, others, n = [], {}, 0
    for p in sorted(FOLDER.glob("*.jpg")):
        b = model.predict(imread(p), imgsz=640, conf=LOW_CONF, iou=0.6, verbose=False, half=False)[0].boxes
        box, score, cls = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        k = np.isin(cls, (HELMET, NO_HELMET))
        for i in one_box_per_head(box[k], score[k]):
            if head_size(box[k][i]) >= MIN_PUBLIC_PX:
                n += 1
                heads.append({"number": n, "picture": p.stem, "box": [round(float(v), 1) for v in box[k][i]],
                              "box_is": "shell" if cls[k][i] == HELMET else "whole head",
                              "class": "helmet" if label[p.stem] == "hard hat" else "no_helmet"})
        others[p.stem] = [[int(c), round(float(s), 3), *(round(float(v), 1) for v in x)] for x, s, c in zip(box, score, cls) if c in (PERSON, VEST)]
    FOUND.parent.mkdir(parents=True, exist_ok=True)
    FOUND.write_text(json.dumps({"weights_sha256": sha(weights), "heads": heads, "people_and_vests": others}) + "\n", encoding="utf-8")
    print(len(heads), "heads in", len({h["picture"] for h in heads}), "of", len(others), "pictures;",
          sum(h["class"] == "helmet" for h in heads), "from hard-hat pictures")


def load() -> dict:
    return json.loads(FOUND.read_text(encoding="utf-8"))


def cut_outs():
    """(number, "h" for hard hat or "n" for no hard hat, picture of the head) for the sheets, in order."""
    last, img = None, None
    for h in load()["heads"]:
        if h["picture"] != last:
            last, img = h["picture"], imread(FOLDER / f"{h['picture']}.jpg")
        yield h["number"], h["class"][0], cut(img, h["box"], 128)


def reviewed() -> list[dict]:
    """The heads after the sheets were looked at. Stops if the review belongs to another run of the finder."""
    found, review = load(), json.loads(REVIEW.read_text(encoding="utf-8"))
    if review["heads"] != len(found["heads"]) or review["weights_sha256"] != found["weights_sha256"]:
        raise SystemExit("the review does not belong to these heads")
    gone, other = set(review["removed"]), set(review["other_class"])
    swap = {"helmet": "no_helmet", "no_helmet": "helmet"}
    return [h | {"class": swap[h["class"]] if h["number"] in other else h["class"]} for h in found["heads"] if h["number"] not in gone]


if __name__ == "__main__":
    find()

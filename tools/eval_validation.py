"""Accuracy on the 200 validation pictures, for every class, and the score limits used afterwards.

    python -m tools.eval_validation --run ppe_y11n_640

Writes results/validation.json and data/thresholds.json. Run it once, before the labelled video frames
are scored: the limits come from here and only from here. It also fits the colour rule (the simple
method) on the training pictures.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from sitecam.baseline import best_limit, helmet_colour_share
from sitecam.boxes import from_yolo
from sitecam.config import HELMET, NAMES, NO_HELMET, PERSON
from sitecam.associate import OK, judge
from sitecam.metrics import average_precision, best_f1_limit, join, match, precision_recall, ratio
from sitecam.paths import DATA, PPE, RUNS, VAR, quiet_ultralytics
from tools.common import imread, refuse_probe, sha, tag, write_result


def labels(split: str, stem: str, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [from_yolo(l, w, h) for l in (PPE / "labels" / split / f"{stem}.txt").read_text().splitlines() if l.strip()]
    return np.array([c for c, _ in rows], int), np.array([b for _, b in rows], float).reshape(-1, 4)


def class_rows(matched: dict[int, list]) -> dict[str, dict]:
    out = {}
    for c, parts in matched.items():
        m = join(parts)
        limit = best_f1_limit(m)
        tp, fp, fn = precision_recall(m, limit)
        out[NAMES[c]] = {"labelled": m.n_gt, "ap50": round(average_precision(m), 4), "limit": round(limit, 4),
                         "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}
    return out


def fit_colour_rule(n: int = 400) -> dict:
    """Limit of the simple method from the people in the first n training pictures (by file name)."""
    shares, truth = [], []
    for p in sorted((PPE / "images" / "train").glob("*"))[:n]:
        img = imread(p)
        cls, boxes = labels("train", p.stem, img.shape[1], img.shape[0])
        people = boxes[cls == PERSON]
        k = np.isin(cls, (HELMET, NO_HELMET))
        for person, s in zip(people, judge(people, boxes[k], cls[k], np.ones(k.sum()))):
            if s["helmet"].score:
                shares.append(helmet_colour_share(img, person))
                truth.append(s["helmet"].status == OK)
    limit, acc = best_limit(shares, truth)
    return {"limit": round(limit, 4), "people": len(truth), "balanced_accuracy_on_training_pictures": round(acc, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ppe_y11n_640")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--version", type=int, default=1, help="2 writes validation_2.json and thresholds_2.json")
    ap.add_argument("--plumbing", action="store_true", help="write to var/plumbing instead of results/")
    a = ap.parse_args()
    if not a.plumbing:
        refuse_probe(a.run)
    quiet_ultralytics()
    from ultralytics import YOLO
    weights = RUNS / a.run / "weights" / a.weights
    model = YOLO(str(weights))
    matched = {c: [] for c in range(len(NAMES))}
    pics = sorted((PPE / "images" / "val").glob("*"))
    for p in pics:
        img = imread(p)
        b = model.predict(img, imgsz=640, conf=0.001, iou=0.6, max_det=300, verbose=False, half=False)[0].boxes
        box, score, cls = b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
        gc, gb = labels("val", p.stem, img.shape[1], img.shape[0])
        for c in matched:
            matched[c].append(match(box[cls == c], score[cls == c], gb[gc == c], 0.5))
    rows = class_rows(matched)
    limits = {str(NAMES.index(n)): r["limit"] for n, r in rows.items()}
    out = {"run": a.run, "weights_sha256": sha(weights), "pictures": len(pics), "input": 640,
           "mean_ap50": round(float(np.mean([r["ap50"] for r in rows.values()])), 4), "classes": rows,
           "simple_method": fit_colour_rule()}
    folder = VAR / "plumbing" if a.plumbing else None
    write_result(f"validation{tag(a.version)}.json", out, **({"folder": folder} if folder else {}))
    lim = (folder or DATA) / f"thresholds{tag(a.version)}.json"
    lim.write_text(json.dumps({"from": "best F1 on the 200 validation pictures", "weights_sha256": out["weights_sha256"],
                               "by_class_id": limits, "colour_rule": out["simple_method"]["limit"]}, indent=1) + "\n",
                   encoding="utf-8")


if __name__ == "__main__":
    main()

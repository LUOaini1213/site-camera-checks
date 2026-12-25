"""Precision and recall on the hand-labelled frames of real site video.

    python -m tools.eval_hand_labels

Needs the finished labels (data/labels/hand/), models/ppe.onnx and data/thresholds.json. Writes
results/hand_labels.json. Stops if fewer than 100 frames are finished, so half a result cannot slip in.
"""
from __future__ import annotations

import argparse
import json
import statistics

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.baseline import helmet_colour_share
from sitecam.config import PERSON
from sitecam.detector import Detector
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, VAR
from sitecam.run import load_thresholds
from sitecam.scoring import add, block_ranges, box_matches, box_rows, person_states, person_table, rates
from tools.common import imread, refuse_probe, sha, write_result

NEEDED = 100


def score(frames: list[tuple[dict, dict]], predictions: list, limits: dict[int, float], colour_states: list) -> dict:
    """frames: (manifest row, label); predictions: Detections per frame; colour_states: per frame, the
    simple method's helmet state for every predicted person above the limit."""
    tables = {"helmet": [], "vest": [], "colour_rule": [], "never_alerts": []}
    boxes = []
    for (_row, lab), det, simple in zip(frames, predictions, colour_states):
        people, states = person_states(det, limits)
        tables["helmet"].append(person_table(lab, people, states, "helmet"))
        tables["vest"].append(person_table(lab, people, states, "vest"))
        tables["colour_rule"].append(person_table(lab, people, [{"helmet": s} for s in simple], "helmet"))
        tables["never_alerts"].append(person_table(lab, people, [{"helmet": UNKNOWN} for _ in simple], "helmet"))
        boxes.append(box_matches(lab, det, limits[PERSON]))
    blocks = [(r["film"], int(r["second"] // 30)) for r, _ in frames]
    groups = {"all": range(len(frames)),
              "drawn_with_person_detector": [i for i, (r, _) in enumerate(frames) if r["drawn_from"] == "person"],
              "drawn_from_all_seconds": [i for i, (r, _) in enumerate(frames) if r["drawn_from"] == "any"]}
    out = {}
    for name, idx in groups.items():
        out[name] = {"frames": len(idx),
                     "missing_helmet_per_person": rates(add([tables["helmet"][i] for i in idx])),
                     "missing_vest_per_person": rates(add([tables["vest"][i] for i in idx])),
                     "simple_colour_rule": rates(add([tables["colour_rule"][i] for i in idx])),
                     "simple_never_alert": rates(add([tables["never_alerts"][i] for i in idx])),
                     "boxes": box_rows([boxes[i] for i in idx], limits)}
    if out["all"]["missing_helmet_per_person"]["enough_cases"]:
        out["all"]["missing_helmet_per_person"]["range95"] = block_ranges(tables["helmet"], blocks)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "ppe.onnx"))
    ap.add_argument("--labels", default=str(LABELS / "hand"))
    ap.add_argument("--plumbing", action="store_true", help="any number of frames; write to var/plumbing")
    a = ap.parse_args()
    folder = VAR / "plumbing" if a.plumbing else None
    if not a.plumbing:
        refuse_probe(a.model)
    rows = json.loads((DATA / "frames_manifest.json").read_text(encoding="utf-8"))["frames"]
    frames = LabelStore(a.labels, rows).finished()
    if len(frames) < NEEDED and not a.plumbing:
        raise SystemExit(f"{len(frames)} of {NEEDED} frames are labelled; finish them first: python -m tools.label")
    lim_file = (folder or DATA) / "thresholds.json"
    limits, colour = load_thresholds(lim_file), json.loads(lim_file.read_text(encoding="utf-8"))["colour_rule"]
    detect = Detector(a.model)
    preds, simple = [], []
    for r, _ in frames:
        img = imread(FRAMES / f"{r['name']}.jpg")
        det = detect(img, conf=0.01)
        preds.append(det)
        people = det.above(limits).of(PERSON)
        simple.append([OK if helmet_colour_share(img, b) >= colour else MISSING for b in people.boxes])
    secs = [lab["seconds"] for _, lab in frames]
    out = {"model_sha256": sha(a.model), "thresholds_sha256": sha(lim_file),
           "labelling": {"frames": len(frames), "total_minutes": round(sum(secs) / 60, 1),
                         "median_seconds_per_frame": round(statistics.median(secs), 1) if secs else None},
           "scores": score(frames, preds, limits, simple)}
    write_result("hand_labels.json", out, **({"folder": folder} if folder else {}))


if __name__ == "__main__":
    main()

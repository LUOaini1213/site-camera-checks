"""Precision and recall on 100 labelled frames of real site video.

    python -m tools.eval_site_frames

Needs the labels drafted by an AI assistant (data/labels/ai_draft/), the author's check of the "no helmet" cases
(data/labels/author_check.json), models/ppe.onnx and data/thresholds.json. Writes results/site_frames.json. Stops if
there are fewer than 100 frames, or if a case that the author called wrong is still in the labels.

The second test (docs/design.md) scores both versions of the detector on the same new frames:
    python -m tools.eval_site_frames --round 2                                           # version 1 -> site_frames_2_v1.json
    python -m tools.eval_site_frames --round 2 --model models/ppe2.onnx --version 2      # version 2 -> site_frames_2_v2.json
"""
from __future__ import annotations

import argparse
import json

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.baseline import helmet_colour_share
from sitecam.config import PERSON
from sitecam.detector import Detector
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, VAR
from sitecam.run import load_thresholds
from sitecam.scoring import add, block_ranges, box_matches, box_rows, person_states, person_table, rates
from tools.common import imread, manifest, refuse_probe, sha, tag, write_result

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


def still_wrong(check: dict, frames: list[tuple[dict, dict]], round_: int = 1) -> None:
    """The sheet shows the "no helmet" heads of the labels that are scored, and none that the author rejected is left."""
    sheet = json.loads((LABELS / f"check_sheet{tag(round_)}.json").read_text(encoding="utf-8"))
    now = {(r["name"], b["id"]) for r, lab in frames for b in lab["boxes"] if b["cls"] == "no_helmet"}
    shown = {n: (h["frame"], h["id"]) for n, h in sheet.items()}
    rejected = {shown[str(n)] for n in check["named_wrong"]}
    if now != set(shown.values()) - rejected:
        raise SystemExit("the labels and the sheet that the author checked do not agree")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "ppe.onnx"))
    ap.add_argument("--labels", default=str(LABELS / "ai_draft"))
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--version", type=int, default=1, help="of the detector; picks its score limits")
    ap.add_argument("--plumbing", action="store_true", help="any number of frames; write to var/plumbing")
    a = ap.parse_args()
    folder = VAR / "plumbing" if a.plumbing else None
    if not a.plumbing:
        refuse_probe(a.model)
    frames = LabelStore(a.labels, manifest(a.round)).usable()
    if len(frames) < NEEDED and not a.plumbing:
        raise SystemExit(f"{len(frames)} of {NEEDED} frames are labelled")
    check = json.loads((LABELS / f"author_check{tag(a.round)}.json").read_text(encoding="utf-8"))
    if not a.plumbing:
        still_wrong(check, frames, a.round)
    lim_file = (folder or DATA) / f"thresholds{tag(a.version)}.json"
    limits, colour = load_thresholds(lim_file), json.loads(lim_file.read_text(encoding="utf-8"))["colour_rule"]
    detect = Detector(a.model)
    preds, simple = [], []
    for r, _ in frames:
        img = imread(FRAMES / f"{r['name']}.jpg")
        det = detect(img, conf=0.01)
        preds.append(det)
        people = det.above(limits).of(PERSON)
        simple.append([OK if helmet_colour_share(img, b) >= colour else MISSING for b in people.boxes])
    out = {"model_sha256": sha(a.model), "thresholds_sha256": sha(lim_file),
           "labelling": {"frames": len(frames), "drafted_by": "AI assistant", "checked_by": "a second AI pass",
                         "author_looked_at": check["heads"], "author_named_wrong": len(check["named_wrong"])},
           "scores": score(frames, preds, limits, simple)}
    name = "site_frames.json" if a.round == 1 else f"site_frames_{a.round}_v{a.version}.json"
    write_result(name, out, **({"folder": folder} if folder else {}))


if __name__ == "__main__":
    main()

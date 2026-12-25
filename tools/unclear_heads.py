"""How often does each version say "no helmet" about people whose head the labels call unclear?

    python -m tools.unclear_heads

Such people are left out of the scores of both tests, so these calls are counted neither right nor wrong. This program
counts them, so that the README can say so. It also repeats the main count of both tests and stops if it differs from
the stored one. Writes results/unclear_heads.json; the results of the two tests are only read.
"""
from __future__ import annotations

import json

from sitecam.config import MIN_PERSON_PX
from sitecam.associate import MISSING
from sitecam.boxes import height
from sitecam.detector import Detector
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, RESULTS
from sitecam.run import load_thresholds
from sitecam.scoring import add, person_states, person_table
from tools.common import imread, manifest, tag, write_result

# (key, test round, version of the detector, model file, stored result of the test)
RUNS = [("first_test_first_version", 1, 1, "ppe.onnx", "site_frames.json"),
        ("second_test_first_version", 2, 1, "ppe.onnx", "site_frames_2_v1.json"),
        ("second_test_second_version", 2, 2, "ppe2.onnx", "site_frames_2_v2.json")]


def unclear_as_missing(label: dict) -> dict:
    """The same label, but every person without a judgement about the head counts as "no helmet"."""
    judged = {b["person"] for b in label["boxes"] if b["cls"] in ("helmet", "no_helmet")}
    people = [b for b in label["boxes"] if b["cls"] == "person" and b["id"] not in judged]
    extra = [{"id": -1 - i, "cls": "no_helmet", "box": p["box"], "person": p["id"]} for i, p in enumerate(people)]
    return label | {"boxes": label["boxes"] + extra}


def count(frames: list[tuple[dict, dict]], predictions: list, limits: dict[int, float]) -> dict:
    scored, all_missing, said = [], [], 0
    for (_row, label), det in zip(frames, predictions):
        people, states = person_states(det, limits)
        scored.append(person_table(label, people, states, "helmet"))
        all_missing.append(person_table(unclear_as_missing(label), people, states, "helmet"))
        said += sum(bool(s["helmet"] == MISSING and height(b) >= MIN_PERSON_PX) for s, b in zip(states, people.boxes))
    a, b = add(scored), add(all_missing)
    return {"right": a["right"], "wrong": a["wrong"], "missed": a["missed"], "people_judged": a["people"],
            "people_with_unclear_head": b["people"] - a["people"], "called_no_helmet_in_total": int(said),
            "called_no_helmet_with_unclear_head": b["right"] - a["right"]}


def main() -> None:
    out = {}
    for key, round_, version, model, stored in RUNS:
        limits, detect = load_thresholds(DATA / f"thresholds{tag(version)}.json"), Detector(MODELS / model, threads=3)
        frames = LabelStore(LABELS / "ai_draft", manifest(round_)).usable()
        out[key] = count(frames, [detect(imread(FRAMES / f"{r['name']}.jpg"), conf=0.01) for r, _ in frames], limits)
        want = json.loads((RESULTS / stored).read_text(encoding="utf-8"))["scores"]["all"]["missing_helmet_per_person"]
        if any(out[key][k] != want[k] for k in ("right", "wrong", "missed")):
            raise SystemExit(f"{key}: {out[key]} differs from {stored}")
        print(key, out[key], flush=True)
    write_result("unclear_heads.json", out)


if __name__ == "__main__":
    main()

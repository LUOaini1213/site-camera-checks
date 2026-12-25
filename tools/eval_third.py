"""Score the three tests of the third version (docs/design.md, "Three tests" and "Pass marks").

    python -m tools.eval_third --check      # what is still missing; scores nothing
    python -m tools.eval_third              # results/third_version.json

Needs the committed labels of the three frame lists, the author's checks (data/labels/author_check_3a.json, _3b, _3c), the locked second
step (models/headcheck.json, whose SHA-256 is in results/headcheck_dev.json) and detector version 3 (models/ppe3.onnx,
data/thresholds_3.json). It stops if one of them is missing or changed, and it does not score twice.
An author's check is {"date": ..., "who": ..., "heads": heads on the sheet, "named_wrong": [numbers on the sheet]}; the sheet comes from
`python -m tools.check_sheet 3a` (3b, 3c). A head named wrong must be corrected in the labels before scoring.
"""
from __future__ import annotations

import json
import subprocess
import sys

import cv2
import numpy as np

from sitecam.associate import MISSING, OK, UNKNOWN, Part, judge
from sitecam.baseline import helmet_colour_share
from sitecam.boxes import iou_matrix
from sitecam.config import FRAME_H, FRAME_W, HELMET, IOU_SMALL, MIN_CASES, NO_HELMET, NO_VEST, PERSON, VEST
from sitecam.detector import Detections, Detector
from sitecam.headcheck import HeadCheck, head_size
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, RAW, RESULTS, ROOT
from sitecam.run import load_thresholds
from sitecam.scoring import person_calls, person_states
from tools.common import imread, manifest, sha, write_result

SEED, PHOTO_HEAD = 20261227, (30, 60)
A_FOUND, A_AHEAD, A_CASES, A_PEOPLE = .60, .15, 30, 12
B_WRONG, B_BOTH, B_WEARERS = .05, .50, 60
C_CALLED, C_PHOTOS = .70, 40
METHODS = ("second_step", "detector_version_3", "detector_version_2", "colour_rule", "always_alert", "never_alert")


# ---- what each method says about one frame
def second_step(img: np.ndarray, det: Detections, limits: dict[int, float], check: HeadCheck) -> tuple[Detections, list[dict[str, str]]]:
    """The finder's people with the judgement of the second step about each cut-out head; no head box stays "unknown"."""
    sure = det.above(limits)
    people, parts = sure.of(PERSON), sure.of(HELMET, NO_HELMET, VEST, NO_VEST)
    heads = [s["helmet"] for s in judge(people.boxes, parts.boxes, parts.cls, parts.scores)]
    return people, [{"helmet": p.status} for p in check.judge(img, heads)]


def everybody(people: Detections, status: str) -> list[dict[str, str]]:
    return [{"helmet": status} for _ in people.boxes]


# ---- counting
def tally(frames: list[tuple[list[dict], int]]) -> dict[str, int]:
    calls = [c for f, _ in frames for c in f]
    bare, worn = [c for c in calls if c["missing"]], [c for c in calls if not c["missing"]]
    return {"cases": len(bare), "found": sum(c["flagged"] for c in bare), "people_without": len({c["who"] for c in bare if c["who"] is not None}),
            "helmet_wearers": len(worn), "wearers_called": sum(c["flagged"] for c in worn), "called_elsewhere": sum(e for _, e in frames),
            "cases_whose_person_was_found": sum(c["found"] for c in bare)}


def share(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def ranges(groups: list[tuple[int, int]], n: int = 2000, seed: int = 0) -> list[float] | None:
    """95% range of a share, drawing whole groups (people, or 30 seconds of film) with replacement. groups: (hits, all)."""
    g = np.array([x for x in groups if x[1]])
    if not len(g):
        return None
    s = g[np.random.default_rng(seed).integers(0, len(g), (n, len(g)))].sum(1)
    return [round(float(q), 3) for q in np.quantile(s[:, 0] / s[:, 1], [.025, .975])]


def by_person(frames: list[tuple[list[dict], int]]) -> dict[object, tuple[int, int]]:
    """For every numbered person without a hard hat: (frames in which the person was called, frames)."""
    out: dict[object, list[int]] = {}
    for calls, _ in frames:
        for c in calls:
            if c["missing"]:
                k = out.setdefault(c["who"], [0, 0])
                k[0] += c["flagged"]
                k[1] += 1
    return {k: tuple(v) for k, v in out.items()}


def by_block(rows: list[dict], frames: list[tuple[list[dict], int]], missing: bool) -> list[tuple[int, int]]:
    out: dict[tuple, list[int]] = {}
    for r, (calls, _) in zip(rows, frames):
        k = out.setdefault((r["film"], int(r["second"] // 30)), [0, 0])
        for c in calls:
            if c["missing"] == missing:
                k[0] += c["flagged"]
                k[1] += 1
    return [tuple(v) for v in out.values()]


# ---- pass marks
def marks(a: dict[str, dict], b: dict[str, dict], c: dict) -> dict:
    """True, False, or None when there are too few cases. a and b: counts per method; c: counts of the photo test."""
    two, three, bb = a["second_step"], a["detector_version_3"], b["second_step"]
    enough_a = two["cases"] >= A_CASES and two["people_without"] >= A_PEOPLE
    said = bb["found"] + bb["wearers_called"] + bb["called_elsewhere"]
    balance = {m: (share(a[m]["found"], a[m]["cases"]), share(b[m]["wearers_called"], b[m]["helmet_wearers"])) for m in METHODS}
    balance = {m: round((f + 1 - w) / 2, 4) if None not in (f, w) else None for m, (f, w) in balance.items()}
    comparable = enough_a and bb["helmet_wearers"] >= B_WEARERS
    return {"A_finds_60_percent": two["found"] / two["cases"] >= A_FOUND if enough_a else None,
            "A_15_points_more_than_version_3": (two["found"] - three["found"]) / two["cases"] >= A_AHEAD - 1e-9 if enough_a else None,
            "B_at_most_5_percent_of_wearers": bb["wearers_called"] / bb["helmet_wearers"] <= B_WRONG if bb["helmet_wearers"] >= B_WEARERS else None,
            "B_precision_and_recall_50_percent": (bb["found"] >= B_BOTH * bb["cases"] and bb["found"] >= B_BOTH * max(said, 1))
            if bb["cases"] >= MIN_CASES else None,
            "C_calls_70_percent": c["second_step_on_labelled_heads"] / c["photos"] >= C_CALLED if c["photos"] >= C_PHOTOS else None,
            "beats_every_other_method": all(balance["second_step"] > v for m, v in balance.items() if m != "second_step") if comparable else None,
            "balance": balance}


def moved_limit(b_by_limit: dict[float, int], target: int) -> float:
    """The lowest "no helmet" limit of version 3 at which it calls no more helmet wearers wrongly than `target`."""
    fits = [g for g, n in sorted(b_by_limit.items()) if n <= target]
    return fits[0] if fits else max(b_by_limit)


# ---- test C
def shrink(photo: np.ndarray, box, size: float) -> tuple[np.ndarray, list[float]]:
    """The photo scaled so that the head is `size` pixels wide."""
    s = min(size / head_size(box), 1.0)
    return cv2.resize(photo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [v * s for v in box]


def on_grey(photo: np.ndarray, box) -> tuple[np.ndarray, list[float]]:
    """In the middle of a grey 1920 x 1080 picture, the size the finder expects."""
    out = np.full((FRAME_H, FRAME_W, 3), 114, np.uint8)
    y, x = (FRAME_H - photo.shape[0]) // 2, (FRAME_W - photo.shape[1]) // 2
    out[y:y + photo.shape[0], x:x + photo.shape[1]] = photo
    return out, [box[0] + x, box[1] + y, box[2] + x, box[3] + y]


def head_there(det: Detections, limits: dict[int, float], box) -> tuple[str, list[float] | None]:
    """What a detector says about the labelled head: the strongest head box above its limit that overlaps it by 30%."""
    d = det.above(limits).of(HELMET, NO_HELMET)
    hit = np.where(iou_matrix(d.boxes, [box])[:, 0] >= IOU_SMALL)[0] if len(d.boxes) else []
    if not len(hit):
        return UNKNOWN, None
    i = hit[np.argmax(d.scores[hit])]
    return (OK if d.cls[i] == HELMET else MISSING), d.boxes[i].tolist()


def photo_test(frames, check: HeadCheck, detectors: dict) -> dict:
    """detectors: name -> (detector, limits); the finder is version 2."""
    rng = np.random.default_rng(SEED)
    out = dict.fromkeys(("photos", "second_step_on_labelled_heads", "heads_the_finder_sees", "second_step_on_heads_of_the_finder",
                         "detector_version_2", "detector_version_3"), 0)
    for row, label in frames:
        heads = [b["box"] for b in label["boxes"] if b["cls"] == "no_helmet"]
        size = rng.uniform(*PHOTO_HEAD)
        if not heads:
            continue
        photo, box = shrink(imread(FRAMES / f"{row['name']}.jpg"), max(heads, key=head_size), size)
        out["photos"] += 1
        out["second_step_on_labelled_heads"] += check.scores(photo, [box])[0] >= check.limit
        full, box = on_grey(photo, box)
        for name, (detect, limits) in detectors.items():
            said, seen = head_there(detect(full), limits, box)
            out[name] += said == MISSING
            if name == "detector_version_2" and seen is not None:
                out["heads_the_finder_sees"] += 1
                out["second_step_on_heads_of_the_finder"] += check.judge(full, [Part(said, 1.0, seen)])[0].status == MISSING
    return {k: int(v) for k, v in out.items()}


# ---- all together
def still_missing() -> list[str]:
    out = []
    for t in "abc":
        frames = LabelStore(LABELS / "ai_draft", manifest(f"3{t}")).active()         # a reserve joins for every unusable frame of B
        todo = sum(not (LABELS / "ai_draft" / f"{r['name']}.json").exists() for r in frames)
        if todo:
            out.append(f"labels of test {t.upper()}: {todo} of {len(frames)} frames")
        if not (LABELS / f"author_check_3{t}.json").exists():
            out.append(f"data/labels/author_check_3{t}.json")
    out += [f for f in ("models/headcheck.json", "models/dinov2_small.onnx", "models/ppe2.onnx", "models/ppe3.onnx", "data/thresholds_3.json") if not (ROOT / f).exists()]
    if (MODELS / "headcheck.json").exists():
        want = json.loads((RESULTS / "headcheck_dev.json").read_text(encoding="utf-8"))["model_sha256"]
        if sha(MODELS / "headcheck.json") != want:
            out.append("models/headcheck.json is not the file that was locked in results/headcheck_dev.json")
    dirty = subprocess.run(["git", "status", "--porcelain", "data/labels", "data/thresholds_3.json", "results/headcheck_dev.json"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        out.append("labels, limits or the locked result are not committed")
    return out


def checked_by_author(test: str, frames) -> dict:
    """Stop if a head that the author named wrong is still in the labels."""
    c = json.loads((LABELS / f"author_check_{test}.json").read_text(encoding="utf-8"))
    sheet = json.loads((LABELS / f"check_sheet_{test}.json").read_text(encoding="utf-8"))
    now = {(r["name"], b["id"]) for r, lab in frames for b in lab["boxes"] if b["cls"] == "no_helmet"}
    if any((sheet[str(n)]["frame"], sheet[str(n)]["id"]) in now for n in c["named_wrong"]):
        raise SystemExit(f"test {test}: a head that the author called wrong is still in the labels")
    return {"author_looked_at": c["heads"], "author_named_wrong": len(c["named_wrong"])}


def main() -> None:
    missing = still_missing()
    if "--check" in sys.argv or missing:
        print("\n".join(["still missing:", *missing]) if missing else "everything is there")
        raise SystemExit(1 if missing else 0)
    if (RESULTS / "third_version.json").exists():
        raise SystemExit("results/third_version.json exists; the tests are scored once")
    limits = {v: load_thresholds(DATA / f"thresholds_{v}.json") for v in (2, 3)}
    colour = json.loads((DATA / "thresholds.json").read_text(encoding="utf-8"))["colour_rule"]
    detect = {v: Detector(MODELS / f"ppe{v}.onnx", threads=3) for v in (2, 3)}
    check = HeadCheck.load(MODELS / "headcheck.json", MODELS / "dinov2_small.onnx", threads=3)
    grid = [round(k / 100, 2) for k in range(1, 100)]
    tests, rows, by_limit, person, author = {}, {}, {}, {}, {}
    for t in ("3a", "3b"):
        frames = LabelStore(LABELS / "ai_draft", manifest(t)).usable()
        author[t] = checked_by_author(t, frames)
        rows[t], calls, by_limit[t] = [r for r, _ in frames], {m: [] for m in METHODS}, {g: [] for g in grid}
        for r, label in frames:
            img = imread(FRAMES / f"{r['name']}.jpg")
            two, three = detect[2](img, conf=0.01), detect[3](img, conf=0.01)
            people, states = second_step(img, two, limits[2], check)
            by_colour = [{"helmet": OK if helmet_colour_share(img, b) >= colour else MISSING} for b in people.boxes]
            for m, (p, s) in {"second_step": (people, states), "detector_version_3": person_states(three, limits[3]),
                              "detector_version_2": person_states(two, limits[2]), "colour_rule": (people, by_colour),
                              "always_alert": (people, everybody(people, MISSING)), "never_alert": (people, everybody(people, UNKNOWN))}.items():
                calls[m].append(person_calls(label, p, s, "helmet"))
            for g in grid:
                by_limit[t][g].append(person_calls(label, *person_states(three, limits[3] | {NO_HELMET: g}), "helmet"))
        tests[t] = {m: tally(v) for m, v in calls.items()}
        person[t] = calls
    c_frames = LabelStore(LABELS / "ai_draft", manifest("3c")).usable()
    author["3c"] = checked_by_author("3c", c_frames)
    photos = photo_test(c_frames, check, {"detector_version_2": (detect[2], limits[2]), "detector_version_3": (detect[3], limits[3])})
    moved = moved_limit({g: tally(v)["wearers_called"] for g, v in by_limit["3b"].items()}, tests["3b"]["second_step"]["wearers_called"])
    a_people = by_person(person["3a"]["second_step"])
    out = {"models_sha256": {n: sha(MODELS / n) for n in ("ppe2.onnx", "ppe3.onnx", "headcheck.json", "dinov2_small.onnx")}, "limit_of_the_second_step": check.limit,
           "labelling": {"drafted_by": "AI assistants that had seen no model output", "checked_by": "a second AI pass",
                         "frames": {"A": len(rows["3a"]), "B": len(rows["3b"]), "C": len(c_frames)}, "author": {k[-1].upper(): v for k, v in author.items()}},
           "A": tests["3a"], "B": tests["3b"], "C": photos,
           "A_found_range95_drawing_people": ranges(list(a_people.values())),
           "A_people_called_in_more_than_half_of_their_frames": [sum(2 * h > n for h, n in a_people.values()), len(a_people)],
           "B_wearers_called_range95_drawing_30_s": ranges(by_block(rows["3b"], person["3b"]["second_step"], missing=False)),
           "version_3_with_its_limit_moved": {"limit": moved, "A": tally(by_limit["3a"][moved]), "B": tally(by_limit["3b"][moved])},
           "marks": marks(tests["3a"], tests["3b"], photos)}
    write_result("third_version.json", out)
    print(json.dumps(out["marks"], indent=1))


if __name__ == "__main__":
    main()

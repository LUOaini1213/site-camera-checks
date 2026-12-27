"""Score the system against the labels, as laid down in docs/design.md."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .associate import MISSING, OK, PARTS, UNKNOWN, in_zone, judge, owner
from .boxes import centre, height, inside, iou_matrix
from .config import (HELMET, IOU_BIG, IOU_SMALL, MIN_CASES, MIN_PERSON_PX, NO_HELMET, NO_VEST, PERSON,
                     SITE_CLASSES, VEST)
from .detector import Detections
from .metrics import Matched, average_precision, join, match, precision_recall, ratio

LABEL_ID = {"person": PERSON, "helmet": HELMET, "no_helmet": NO_HELMET, "vest": VEST, "no_vest": NO_VEST}
STATE = {"helmet": OK, "no_helmet": MISSING, "vest": OK, "no_vest": MISSING}


def people_of(label: dict) -> list[dict]:
    """Labelled people with the state of helmet and vest; no box for a part means "unknown"."""
    out = []
    for p in (b for b in label["boxes"] if b["cls"] == "person"):
        mine = [b["cls"] for b in label["boxes"] if b["person"] == p["id"]]
        out.append({"box": p["box"], "who": p.get("who"), "scored": height(p["box"]) >= MIN_PERSON_PX,
                    "helmet": next((STATE[c] for c in mine if c in ("helmet", "no_helmet")), UNKNOWN),
                    "vest": next((STATE[c] for c in mine if c in ("vest", "no_vest")), UNKNOWN)})
    return out


def ignore_areas(label: dict) -> list[list[float]]:
    return [b["box"] for b in label["boxes"] if b["cls"] == "ignore"]


def person_calls(label: dict, people: Detections, states: list[dict[str, str]], part: str) -> tuple[list[dict], int]:
    """What the system says about every labelled person whose head (or chest) could be judged, and the number of "missing"
    calls about things that are not labelled people.

    people: predicted person boxes (already above the score limit); states: what the system says about each.
    """
    gt, areas = people_of(label), ignore_areas(label)
    big = [i for i, b in enumerate(people.boxes) if height(b) >= MIN_PERSON_PX]
    ious = iou_matrix(people.boxes, [g["box"] for g in gt])
    said, taken, elsewhere, out = {}, set(), 0, []
    for i in sorted(big, key=lambda i: -people.scores[i]):
        free = [j for j in range(len(gt)) if j not in taken and ious[i, j] >= IOU_BIG]
        if free:
            j = max(free, key=lambda j: ious[i, j])
            taken.add(j)
            said[j] = states[i][part]
        elif states[i][part] == MISSING and not any(inside(centre(people.boxes[i]), a) for a in areas):
            elsewhere += 1
    for j, g in enumerate(gt):
        if not g["scored"] or g[part] == UNKNOWN:
            continue
        out.append({"who": g["who"], "missing": g[part] == MISSING, "flagged": said.get(j) == MISSING, "found": j in said, "said": said.get(j)})
    return out, elsewhere


def person_table(label: dict, people: Detections, states: list[dict[str, str]], part: str) -> dict[str, int]:
    """Right, wrong and missed "missing <part>" calls in one frame; wearers_called is the part of the wrong calls that is
    about a labelled person who wears the item (the rest is about things that are not people)."""
    calls, elsewhere = person_calls(label, people, states, part)
    missing, worn = [c for c in calls if c["missing"]], [c for c in calls if not c["missing"]]
    right, called = sum(c["flagged"] for c in missing), sum(c["flagged"] for c in worn)
    return {"right": right, "wrong": called + elsewhere, "missed": len(missing) - right, "people": len(calls), "missing": len(missing),
            "wearers_called": called}


def box_matches(label: dict, det: Detections, person_limit: float = 0.0) -> dict[str, Matched]:
    """Per class: predictions against labelled boxes, leaving out what cannot be judged.

    A helmet or vest on a person who is too small is left out, but only if that person was found with a
    score of at least person_limit; otherwise weak noise could hide real mistakes.
    """
    gt, areas = people_of(label), ignore_areas(label)
    small = [b for b in det.of(PERSON).above({PERSON: person_limit}).boxes if height(b) < MIN_PERSON_PX]
    out = {}
    for name, c in SITE_CLASSES.items():
        d = det.of(c)
        want = [b["box"] for b in label["boxes"] if LABEL_ID.get(b["cls"]) == c]
        part = next((p for p, v in PARTS.items() if c in v[:2]), None)
        skip = [any(inside(centre(b), a) for a in areas) for b in d.boxes]
        if part is None:
            skip = [s or height(b) < MIN_PERSON_PX for s, b in zip(skip, d.boxes)]
            gt_skip = [height(b) < MIN_PERSON_PX for b in want]
        else:
            top, bottom = PARTS[part][2:4]
            blind = [g["box"] for g in gt if g[part] == UNKNOWN or not g["scored"]]
            known = [g["box"] for g in gt if g[part] != UNKNOWN and g["scored"]]
            skip = [s or (owner(b, known, part) is None and
                          any(in_zone(centre(b), p, top, bottom) for p in blind + small)) for s, b in zip(skip, d.boxes)]
            gt_skip = None
        out[name] = match(d.boxes, d.scores, want, IOU_SMALL if part == "helmet" else IOU_BIG, skip, gt_skip)
    return out


def person_states(det: Detections, limits: dict[int, float]) -> tuple[Detections, list[dict[str, str]]]:
    """The system's own view of one frame without tracking: people above the limit and their states."""
    sure = det.above(limits)
    people = sure.of(PERSON)
    parts = sure.of(HELMET, NO_HELMET, VEST, NO_VEST)
    return people, [{k: v.status for k, v in s.items()} for s in judge(people.boxes, parts.boxes, parts.cls, parts.scores)]


def add(tables: list[dict[str, int]]) -> dict[str, int]:
    return {k: int(sum(t[k] for t in tables)) for k in ("right", "wrong", "missed", "people", "missing")}


def rates(t: dict[str, int]) -> dict:
    """Precision and recall, withheld when there are too few real cases to mean anything."""
    out = dict(t, enough_cases=t["missing"] >= MIN_CASES)
    if out["enough_cases"]:
        out |= {"precision": ratio(t["right"], t["right"] + t["wrong"]), "recall": ratio(t["right"], t["right"] + t["missed"])}
    return out


def block_ranges(tables: list[dict[str, int]], blocks: list, n: int = 2000, seed: int = 0) -> dict[str, list[float]]:
    """95% ranges of precision and recall from drawing whole 30-second blocks with replacement."""
    groups = defaultdict(list)
    for t, b in zip(tables, blocks):
        groups[b].append(t)
    g = np.array([[add(v)[k] for k in ("right", "wrong", "missed")] for v in groups.values()])
    rng = np.random.default_rng(seed)
    s = g[rng.integers(0, len(g), (n, len(g)))].sum(1)
    out = {}
    for name, other in (("precision", 1), ("recall", 2)):
        total = s[:, 0] + s[:, other]
        v = s[total > 0, 0] / total[total > 0]
        out[name] = [round(float(q), 3) for q in np.quantile(v, [.025, .975])] if len(v) else None
    return out


def box_rows(frames: list[dict[str, Matched]], limits: dict[int, float]) -> dict[str, dict]:
    out = {}
    for name, c in SITE_CLASSES.items():
        m = join([f[name] for f in frames])
        tp, fp, fn = precision_recall(m, limits[c])
        out[name] = {"labelled": m.n_gt, "right": tp, "wrong": fp, "missed": fn, "enough_cases": m.n_gt >= MIN_CASES}
        if out[name]["enough_cases"]:
            out[name] |= {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                          "ap50" if name in ("Person", "vest", "no_vest") else "ap30": round(average_precision(m), 4)}
    return out

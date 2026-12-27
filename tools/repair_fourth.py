"""Three repairs against calls that fit nobody, on the used films, one film group left out at a time (docs/design.md, "Change after development results").

    python -m tools.repair_fourth          # results/repairs_dev_4.json

None of them met the rule written down before, so the program does not use them; they live only here. Development, not a test. Needs data/heads/films_4.npz, ppe.npz and openimages.npz. What both networks see is kept in data/heads/looks_4.pkl (git-ignored).
"""
from __future__ import annotations

import json
import pickle

import numpy as np

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.config import MIN_HEAD_PX, PERSON, POSE_PERSON
from sitecam.detector import Detections
from sitecam.finder import Pose, heads, is_there, sure_people
from sitecam.headcheck import cut, head_size
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS
from sitecam.run import load_thresholds
from sitecam.scoring import person_calls
from tools.common import imread, manifest, write_result
from tools.eval_fourth import Methods, tally
from tools.head_features import USED_UP, Numbers, collect
from tools.train_headcheck import fit
from tools.train_headcheck_4 import group

A_HEAD = 0.5                                        # below this score for "head" nothing is judged
POSE_ALONE = 0.50                                   # score a person needs whom only the pose network sees
FEWER, MOST, WRONG, LOST = .25, 10, .05, .03        # the rule for adopting a repair
REPAIRS = {"as_it_is": (), "not_a_head": ("third",), "seen_by_the_pose_network_alone": ("alone",), "one_box_per_person": ("one",)}


# ---- what the networks see
def looks(frames) -> dict[str, tuple]:
    """frame -> (boxes of the detector, people of the pose network)"""
    path = DATA / "heads" / "looks_4.pkl"
    if not path.exists():
        m = Methods.load(new=False)
        path.write_bytes(pickle.dumps({r["name"]: (m.detect(img), m.pose(img)) for r, _ in frames for img in [imread(FRAMES / f"{r['name']}.jpg")]}))
    return pickle.loads(path.read_bytes())


def confirmed(det: Detections, pose: Pose) -> Pose:
    """People whom only the pose network sees, without even a weak person or head of the detector, need a higher score. The others are moved
    below its limit."""
    people, seen = pose.people, det.of(PERSON).boxes
    has_head = [h.box is not None for h in heads(people.boxes, det, Pose(det.of(), np.zeros((0, 17, 3))))]
    alone = np.array([not h and not is_there(b, seen) for b, h in zip(people.boxes, has_head)], bool)
    scores = np.where(alone & (people.scores < POSE_ALONE), np.minimum(people.scores, POSE_PERSON - 1e-3), people.scores)
    return Pose(Detections(people.boxes, scores, people.cls), pose.points)


def one_per_person(pose: Pose) -> Pose:
    """The rule for "already there" among the boxes of the pose network itself, best score first."""
    k: list[int] = []
    for i in np.argsort(-pose.people.scores, kind="stable"):
        if not is_there(pose.people.boxes[i], pose.people.boxes[k]):
            k.append(int(i))
    return Pose(Detections(pose.people.boxes[k], pose.people.scores[k], pose.people.cls[k]), pose.points[k])


def find(det, pose, limit: float, how: tuple):
    """People and heads with the chosen repairs of the finder."""
    pose = one_per_person(pose) if "one" in how else pose
    pose = confirmed(det, pose) if "alone" in how else pose
    people = sure_people(det, pose, limit)
    return people, [h.box if h.box is not None and head_size(h.box) >= MIN_HEAD_PX else None for h in heads(people.boxes, det, pose)]


class HeadNumbers:
    """The numbers of the picture network per (frame, head box), each computed once."""

    def __init__(self, numbers):
        self.numbers, self.known = numbers, {}

    def __call__(self, wanted: list[tuple]) -> np.ndarray:
        new = sorted({w for w in wanted if w not in self.known})
        if new:
            cuts, last = [], None
            for frame, box in new:
                if frame != last:
                    last, img = frame, imread(FRAMES / f"{frame}.jpg")
                cuts.append(cut(img, box))
            self.known |= dict(zip(new, self.numbers(cuts)))
        return np.stack([self.known[w] for w in wanted]) if wanted else np.zeros((0, 768), np.float32)


# ---- classifiers that have not seen the group they judge
def things(numbers: Numbers) -> dict[str, np.ndarray]:
    """Three rows for every place in data/not_a_head.json."""
    boxes = json.loads((DATA / "not_a_head.json").read_text(encoding="utf-8"))["boxes"]
    return collect(((imread(FRAMES / f"{b['frame']}.jpg"), b["head"], True, b["film"]) for b in boxes), numbers, public=False)


def third_answer(films: dict, others: list, no: dict, without: str | None = None):
    """Head or not a head. Films and things count three times, as in the second step; without: the film group that is left out."""
    a, b = (np.array([group(f) != without for f in d["name"]]) for d in (films, no))
    x = np.concatenate([films["x"][a], no["x"][b], *(o[0] for o in others)])
    is_head = np.concatenate([np.ones(a.sum(), bool), np.zeros(b.sum(), bool), *(np.ones(len(o[0]), bool) for o in others)])
    return fit(x, is_head, np.arange(len(x)) < a.sum() + b.sum())


def second_step(films: dict, others: list, without: str):
    k = np.array([group(f) != without for f in films["name"]])
    x, y = np.concatenate([films["x"][k], *(o[0] for o in others)]), np.concatenate([films["bare"][k], *(o[1] for o in others)])
    return fit(x, y, np.arange(len(x)) < k.sum())


def states(rows: np.ndarray, no_hat, a_head, limit: float) -> list[str]:
    """a_head: None without the third answer."""
    if not len(rows):
        return []
    said = np.where(no_hat.predict_proba(rows)[:, 1] >= limit, MISSING, OK).astype(object)
    if a_head is not None:
        said[a_head.predict_proba(rows)[:, 1] < A_HEAD] = UNKNOWN
    return said.tolist()


# ---- the rule for adopting
def add(tables: list[dict]) -> dict[str, int]:
    return {k: int(sum(t[k] for t in tables)) for k in ("frames", "heads_without", "found", "helmet_wearers", "wearers_judged", "wearers_called", "calls_that_fit_nobody")}


def adopted(now: dict[str, dict], before: dict[str, dict]) -> dict:
    """now, before: tables per film group."""
    a, b, m, n = add(list(now.values())), add(list(before.values())), now["malta"], before["malta"]
    lost = lambda x, y: (y["found"] - x["found"]) / y["heads_without"]
    out = {"calls_per_100_frames": 100 * a["calls_that_fit_nobody"] / a["frames"], "calls_per_100_frames_malta": 100 * m["calls_that_fit_nobody"] / m["frames"],
           "wearers_called": a["wearers_called"] / a["wearers_judged"], "points_lost": 100 * lost(a, b), "points_lost_malta": 100 * lost(m, n)}
    ok = (out["calls_per_100_frames"] <= MOST and a["calls_that_fit_nobody"] <= (1 - FEWER) * b["calls_that_fit_nobody"] and out["wearers_called"] <= WRONG
          and lost(a, b) <= LOST and lost(m, n) <= LOST)
    return {k: round(v, 4) for k, v in out.items()} | {"meets_the_rule": bool(ok)}


def main() -> None:
    films, ppe, oi = (dict(np.load(DATA / "heads" / f"{n}.npz")) for n in ("films_4", "ppe", "openimages"))
    others = [(ppe["train_x"], ppe["train_bare"]), (oi["x"], oi["bare"])]
    frames = [f for r in USED_UP for f in LabelStore(LABELS / "ai_draft", manifest(r)).usable()]
    seen, numbers = looks(frames), HeadNumbers(Numbers())
    limit, person = json.loads((MODELS / "headcheck_4.json").read_text(encoding="utf-8"))["limit"], load_thresholds(DATA / "thresholds_2.json")[PERSON]
    no, groups = things(numbers.numbers), sorted({group(r["film"]) for r, _ in frames})
    judges = {g: (second_step(films, others, g), third_answer(films, others, no, g)) for g in groups}

    def table(how: tuple) -> dict[str, dict]:
        found = {r["name"]: find(*seen[r["name"]], person, how) for r, _ in frames}
        numbers([(n, tuple(b)) for n, (_, hs) in found.items() for b in hs if b is not None])                # all at once
        rows, calls, judged = {g: [] for g in groups}, {g: [] for g in groups}, dict.fromkeys(groups, 0)
        for r, label in frames:
            g, (people, hs) = group(r["film"]), found[r["name"]]
            has = [i for i, b in enumerate(hs) if b is not None]
            said = [UNKNOWN] * len(hs)
            for i, s in zip(has, states(numbers([(r["name"], tuple(hs[i])) for i in has]), judges[g][0], judges[g][1] if "third" in how else None, limit)):
                said[i] = s
            rows[g].append(r), calls[g].append(person_calls(label, people, [{"helmet": s} for s in said], "helmet"))
            judged[g] += sum(not c["missing"] and c["said"] in (OK, MISSING) for c in calls[g][-1][0])
        return {g: tally(rows[g], calls[g]) | {"wearers_judged": judged[g]} for g in groups}

    tables = {name: table(how) for name, how in REPAIRS.items()}
    rule = {name: adopted(t, tables["as_it_is"]) for name, t in tables.items()}
    good = [n for n in REPAIRS if n != "as_it_is" and rule[n]["meets_the_rule"]]
    if len(good) > 1:
        name = "together"
        tables[name] = table(tuple(h for n in good for h in REPAIRS[n]))
        rule[name] = adopted(tables[name], tables["as_it_is"])
        if rule[name]["meets_the_rule"]:
            good.append(name)
    calls = lambda n: add(list(tables[n].values()))["calls_that_fit_nobody"]
    choice = min(good, key=lambda n: (calls(n), rule[n]["points_lost"])) if good else "as_it_is"
    write_result("repairs_dev_4.json", {"what": "development, not a test: one film group left out at a time; the calls had been looked at before the repairs were chosen",
                                        "examples_of_not_a_head": len(no["x"]) // 3, "limit_of_the_second_step": limit, "tables": tables,
                                        "all_groups": {n: add(list(t.values())) for n, t in tables.items()}, "rule": rule, "adopted": choice})
    for n, t in tables.items():
        print(n, {g: f"{x['found']}/{x['heads_without']} w{x['wearers_called']}/{x['wearers_judged']} n{x['calls_that_fit_nobody']}/{x['frames']}" for g, x in t.items()}, add(list(t.values())), rule[n], "\n")
    print("adopted:", choice)


if __name__ == "__main__":
    main()

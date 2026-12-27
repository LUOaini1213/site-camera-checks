"""Fifth version on development material: 16 used films, every change judged by classifiers that have not seen the film, or the place, they judge
(docs/design.md, "Fifth version").

    python -m tools.develop_fifth heads      # numbers of the heads of the six newer films and of the additional copies (graphics card if there is one)
    python -m tools.develop_fifth            # results/fifth_dev.json and models/headcheck_5.json

Development, not a test. Needs data/heads/films_4.npz, ppe.npz and openimages.npz.
"""
from __future__ import annotations

import json
import pickle
import sys

import cv2
import numpy as np

from sitecam.associate import MISSING, UNKNOWN
from sitecam.boxes import centre, height, inside, iou_matrix
from sitecam.config import CUT_PX, FRAME_H, IOU_BIG, MIN_HEAD_PX, MIN_PERSON_PX, PERSON, POSE_PERSON, TOO_TALL
from sitecam.finder import heads, join, one_per_head, split
from sitecam.headcheck import cut, head_size, whole_height
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS
from sitecam.run import load_thresholds
from sitecam.scoring import ignore_areas, people_of
from tools.common import imread, manifest, sha, write_result
from tools.eval_fourth import Methods
from tools.head_features import USED_UP, Numbers, collect, film_heads, openimages_heads, ppe_heads, shrunk
from tools.repair_fourth import HeadNumbers
from tools.train_headcheck import C, FILM_WEIGHT, GRID, MOST_WRONG
from tools.train_headcheck_4 import group

HEADS, SEED = DATA / "heads", 20261228
LONDON = {"09", "11", "12", "16", "19", "20", "35", "35a", "35b"}
NEWER = ("barn", "shijiazhuang", "shibuya", "philippines", "bam", "netherlands")
DARK, GREY, TINY, MOST_WEIGHT = (.25, .60), .5, (12, 25), 3          # additional copies; how much more than usual a head may count
MORE_PEOPLE, A_HEAD = .25, .5                                        # changes 4 and 5; 2 and 3 are in sitecam/config.py
ONE_POINT, FEWER, LOST = .01, .10, .03


def place(film: str) -> str:
    return "london" if group(film) in LONDON else group(film)


def tall(box) -> bool:
    return whole_height(box) > TOO_TALL * FRAME_H


# ---- numbers of heads for training
def two_more(img: np.ndarray, box, rng, public: bool) -> list[np.ndarray]:
    """The head in poor light (dark, half of them also grey), and very small."""
    take = shrunk(img, box, rng) if public else cut(img, box)
    dark = take.astype(np.float32) * rng.uniform(*DARK)
    if rng.random() < GREY:
        dark = np.repeat(dark.mean(2, keepdims=True), 3, 2)
    tiny = cv2.resize(take, (n := round(1.8 * rng.uniform(*TINY)), n), interpolation=cv2.INTER_AREA)
    return [np.clip(dark, 0, 255).astype(np.uint8), cv2.resize(tiny, (CUT_PX, CUT_PX), interpolation=cv2.INTER_CUBIC)]


def frames_of(rounds) -> list[tuple[dict, dict]]:
    out = []
    for r in rounds:
        rows = manifest(r)
        out += LabelStore(LABELS / "ai_draft", [x for x in rows if not x["reserve"]] if r == 4 else rows).usable()
    return out


def make_heads() -> None:
    numbers = Numbers()
    six = collect(film_heads(frames_of([4])), numbers, public=False)
    np.savez(HEADS / "films_5.npz", **six)
    for name, items, public in (("films", film_heads(frames_of([*USED_UP, 4])), False), ("ppe", ppe_heads("train"), True), ("openimages", openimages_heads(), True)):
        rng, xs, bare, films, cuts = np.random.default_rng(SEED), [], [], [], []
        for img, box, b, film in items:
            cuts += two_more(img, box, rng, public)
            bare += [b] * 2
            films += [film] * 2
            if len(cuts) >= 256:
                xs.append(numbers(cuts))
                cuts = []
        xs.append(numbers(cuts))
        np.savez(HEADS / f"extra_5_{name}.npz", x=np.concatenate(xs), bare=np.array(bare, bool), name=np.array(films))
        print(name, len(bare), "additional copies", flush=True)


# ---- classifiers
def fit(x, y, w):
    from sklearn.linear_model import LogisticRegression
    w = w.astype(float).copy()
    for c in (True, False):
        w[y == c] *= len(w) / 2 / w[y == c].sum()
    return LogisticRegression(C=C, max_iter=5000).fit(x, y, sample_weight=w)


def even_weights(places: np.ndarray, bare: np.ndarray) -> np.ndarray:
    """Every place the same weight within a class, but no head more than MOST_WEIGHT times the usual."""
    w = np.empty(len(places))
    for c in (True, False):
        k = bare == c
        names, n = np.unique(places[k], return_counts=True)
        share = dict(zip(names, k.sum() / len(names) / n))
        w[k] = [min(share[p], MOST_WEIGHT) for p in places[k]]
    return FILM_WEIGHT * w


class Material:
    """All heads for training; public ones have no film."""

    def __init__(self):
        read = lambda n: dict(np.load(HEADS / f"{n}.npz"))
        a, b, ppe, oi, more = read("films_4"), read("films_5"), read("ppe"), read("openimages"), {n: read(f"extra_5_{n}") for n in ("films", "ppe", "openimages")}
        self.film = {"x": np.concatenate([a["x"], b["x"]]), "bare": np.concatenate([a["bare"], b["bare"]]), "film": np.concatenate([a["name"], b["name"]])}
        self.public = {"x": np.concatenate([ppe["train_x"], oi["x"]]), "bare": np.concatenate([ppe["train_bare"], oi["bare"]])}
        self.film_more = {"x": more["films"]["x"], "bare": more["films"]["bare"], "film": more["films"]["name"]}
        self.public_more = {k: np.concatenate([more["ppe"][k], more["openimages"][k]]) for k in ("x", "bare")}
        self.val = ppe["val_x"][::3], ppe["val_bare"][::3]

    def train(self, how: str, allowed):
        """how: "a", "b" or "c" of the plan, or "4": the ten older films only. allowed: function that says whether a film may be used."""
        f = self.film
        k = np.array([allowed(x) and (how != "4" or x not in NEWER) for x in f["film"]])
        places = np.array([place(x) for x in f["film"][k]])
        w = even_weights(places, f["bare"][k]) if how == "b" else np.full(k.sum(), FILM_WEIGHT)
        x, y, w = [f["x"][k], self.public["x"]], [f["bare"][k], self.public["bare"]], [w, np.ones(len(self.public["x"]))]
        if how == "c":
            j = np.array([allowed(n) for n in self.film_more["film"]])
            x, y = [*x, self.film_more["x"][j], self.public_more["x"]], [*y, self.film_more["bare"][j], self.public_more["bare"]]
            w = [*w, np.full(j.sum(), FILM_WEIGHT), np.ones(len(self.public_more["x"]))]
        return fit(np.concatenate(x), np.concatenate(y), np.concatenate(w))


def left_out(train) -> dict[tuple[str, str], object]:
    """(way, group) -> classifier. The newer films and Malta are a place of their own, so only London differs between the two ways."""
    out = {("film", g): train(lambda f, g=g: group(f) != g) for g in GROUPS}
    london = train(lambda f: place(f) != "london")
    return out | {("place", g): london if g in LONDON else out["film", g] for g in GROUPS}


GROUPS = ("09", "11", "12", "16", "19", "20", "35", "malta", *NEWER)


# ---- one frame after another: who is found, and which label belongs to whom. None of this depends on a judgement.
def look(frames, seen: dict, person_limit: float, one: bool = False, close: bool = False, more: bool = False) -> list[dict]:
    """One row per found person, plus one per labelled person nobody found."""
    rows = []
    for r, label in frames:
        det, pose = seen[r["name"]]
        people = join(split(pose.people, MORE_PEOPLE if more else POSE_PERSON)[0], split(det.of(PERSON), person_limit)[0])
        boxes = [h.box for h in heads(people.boxes, det, pose)]
        if one:
            people = one_per_head(people, boxes)
            boxes = [h.box for h in heads(people.boxes, det, pose)]
        gt, areas = people_of(label), ignore_areas(label)
        head = {b["person"]: b["box"] for b in label["boxes"] if b["cls"] in ("helmet", "no_helmet")}
        ids = [b["id"] for b in label["boxes"] if b["cls"] == "person"]
        kind = [None if not g["scored"] or g["helmet"] == UNKNOWN else "bare" if g["helmet"] == MISSING else "worn" for g in gt]
        base = {"frame": r["name"], "film": r["film"], "group": group(r["film"])}
        whose, ious = {}, iou_matrix(people.boxes, [g["box"] for g in gt])
        for i in sorted((i for i, b in enumerate(people.boxes) if height(b) >= MIN_PERSON_PX), key=lambda i: -people.scores[i]):          # as in person_calls()
            free = [j for j in range(len(gt)) if j not in whose.values() and ious[i, j] >= IOU_BIG]
            whose[i] = max(free, key=lambda j: ious[i, j]) if free else None
        for i, j in whose.items():
            ok = boxes[i] is not None and head_size(boxes[i]) >= MIN_HEAD_PX and not (close and tall(boxes[i]))
            what = kind[j] if j is not None else None if any(inside(centre(people.boxes[i]), a) for a in areas) else "nobody"
            if what:
                rows.append(base | {"kind": what, "who": gt[j]["who"] if j is not None else None, "head": tuple(boxes[i]) if ok else None, "found": True,
                                    "tall": j is not None and tall(head[ids[j]]), "place_of_call": [round(float(v), 1) for v in people.boxes[i]]})
        rows += [base | {"kind": kind[j], "who": gt[j]["who"], "head": None, "found": False, "tall": tall(head[ids[j]])} for j in range(len(gt)) if kind[j] and j not in whose.values()]
    return rows


# ---- counting
def score(rows: list[dict], numbers: HeadNumbers, models: dict, way: str) -> np.ndarray:
    """Score per row from the classifier that has not seen this film or place; NaN where no head is judged."""
    out, groups = np.full(len(rows), np.nan), np.array([r["group"] for r in rows])
    has = np.array([r["head"] is not None for r in rows])
    for g in GROUPS:
        k = np.flatnonzero(has & (groups == g))
        if len(k):
            out[k] = models[way, g].predict_proba(numbers([(rows[i]["frame"], rows[i]["head"]) for i in k]))[:, 1]
    return out


def count(rows: list[dict], said: np.ndarray, limit: float, frames: dict[str, int], scope: bool = False) -> dict[str, dict[str, int]]:
    """Per film group. scope: labelled heads taller than the limit of change 3 are left out of the count, like people under 80 px."""
    out = {g: dict.fromkeys(("heads_without", "found", "helmet_wearers", "wearers_judged", "wearers_called", "calls_that_fit_nobody"), 0) | {"frames": frames[g]} for g in GROUPS}
    called = said >= limit
    for r, s, c in zip(rows, said, called):
        t = out[r["group"]]
        if r["kind"] == "nobody":
            t["calls_that_fit_nobody"] += int(c)
        elif not (scope and r["tall"]):
            bare = r["kind"] == "bare"
            t["heads_without" if bare else "helmet_wearers"] += 1
            t["found" if bare else "wearers_called"] += int(c)
            t["wearers_judged"] += int(not bare and s == s)
    return out


def total(t: dict[str, dict], groups=GROUPS) -> dict[str, int]:
    return {k: sum(t[g][k] for g in groups) for k in next(iter(t.values()))}


def lowest(rows: list[dict], both: dict[str, np.ndarray], groups=GROUPS, most: float = MOST_WRONG) -> float:
    """The lowest limit at which at most 5% (or `most`) of the judged helmet wearers are called, by film and by place."""
    worn = np.array([r["kind"] == "worn" and r["group"] in groups for r in rows])
    for limit in GRID:
        if all((s[worn] >= limit).sum() <= most * np.isfinite(s[worn]).sum() + 1e-9 for s in both.values()):
            return limit
    return GRID[-1]


def helps(now: dict[str, dict], before: dict[str, dict], change: str) -> dict:
    """The rule of the plan for changes 2 to 5; now and before: way -> totals."""
    out, ok = {}, True
    for way, a in now.items():
        b = before[way]
        fewer, points = 1 - a["calls_that_fit_nobody"] / b["calls_that_fit_nobody"], (a["found"] - b["found"]) / b["heads_without"]
        more_per_100 = 100 * (a["calls_that_fit_nobody"] - b["calls_that_fit_nobody"]) / b["frames"]
        if change == "more_people":
            ok &= points >= ONE_POINT - 1e-9 and more_per_100 < 1 and a["wearers_called"] <= MOST_WRONG * a["wearers_judged"]
        else:
            ok &= fewer >= FEWER - 1e-9 and a["wearers_called"] <= b["wearers_called"] and -points <= ONE_POINT + 1e-9
        out[way] = {"fewer_calls_that_fit_nobody": round(fewer, 4), "points_of_heads": round(100 * points, 2), "more_calls_per_100_frames": round(more_per_100, 2)}
    return out | {"adopted": bool(ok)}


def main() -> None:
    if sys.argv[1:] == ["heads"]:
        return make_heads()
    frames, numbers = frames_of([*USED_UP, 4]), HeadNumbers(Numbers())
    n = {g: sum(group(r["film"]) == g for r, _ in frames) for g in GROUPS}
    cache = HEADS / "looks_5.pkl"
    if not cache.exists():
        m = Methods.load(new=False)
        cache.write_bytes(pickle.dumps({r["name"]: (m.detect(img), m.pose(img)) for r, _ in frames for img in [imread(FRAMES / f"{r['name']}.jpg")]}))
    seen, person = pickle.loads(cache.read_bytes()), load_thresholds(DATA / "thresholds_2.json")[PERSON]
    see = lambda **k: look(frames, seen, person, **k)
    plain, material, ways = see(), Material(), ("film", "place")

    # before: version 4. On the newer films its locked classifier, which has not seen them.
    d = json.loads((MODELS / "headcheck_4.json").read_text(encoding="utf-8"))
    older = left_out(lambda ok: material.train("4", ok))
    locked = type("Locked", (), {"predict_proba": lambda self, x: np.stack([1 - (p := 1 / (1 + np.exp(-(x @ np.array(d["weights"]) + d["offset"])))), p], 1)})()
    older |= {(w, g): locked for w in ways for g in NEWER}
    four = {w: score(plain, numbers, older, w) for w in ways}
    out = {"what": "development, not a test: 16 used films", "groups": n, "before": {w: count(plain, four[w], d["limit"], n) for w in ways}}
    same = lowest(plain, four)
    out["before_at_the_new_rule_for_the_limit"] = {"limit": same, "tables": {w: count(plain, four[w], same, n) for w in ways}}

    # change 1
    steps = {}
    for how in "abc":
        models = left_out(lambda ok, how=how: material.train(how, ok))
        s = {w: score(plain, numbers, models, w) for w in ways}
        limit = lowest(plain, s)
        t = {w: count(plain, s[w], limit, n) for w in ways}
        nested = {g: lowest(plain, s, [x for x in GROUPS if place(x) != place(g)]) for g in GROUPS}
        fair = {g: count(plain, s["place"], nested[g], n)[g] for g in GROUPS}
        steps[how] = {"limit": limit, "tables": t, "limit_from_the_other_places": nested, "with_the_limit_from_the_other_places": fair,
                      "by_limit": {str(v): {w: [(q := total(count(plain, s[w], v, n)))["found"], q["wearers_called"], q["calls_that_fit_nobody"]] for w in ways} for v in GRID if round(v * 100) % 10 == 0}}
        fewer = total(t["place"], NEWER)["wearers_called"] < total(out["before"]["place"], NEWER)["wearers_called"]
        lost = (total(out["before"]["place"])["found"] - total(t["place"])["found"]) / total(t["place"])["heads_without"]
        steps[how]["allowed_by_the_first_rule"] = bool(fewer and lost <= LOST)
        steps[how]["allowed"] = bool(fewer and total(t["place"])["found"] > total(out["before_at_the_new_rule_for_the_limit"]["tables"]["place"])["found"])      # as amended
        steps[how]["models"], steps[how]["scores"] = models, s
        print("step", how, "limit", limit, {w: total(t[w]) for w in ways}, "newer", total(t["place"], NEWER), "allowed", steps[how]["allowed"], flush=True)
    good = [h for h in "abc" if steps[h]["allowed"]]
    how = max(good, key=lambda h: (total(steps[h]["tables"]["place"])["found"], -ord(h))) if good else None
    out["second_steps"] = {h: {k: v for k, v in s.items() if k not in ("models", "scores")} for h, s in steps.items()} | {"chosen": how}
    pickle.dump({"plain": plain, "steps": {h: s["scores"] for h, s in steps.items()}, "four": four}, (HEADS / "fifth_scores.pkl").open("wb"))
    if how is None:
        write_result("fifth_dev.json", out)
        return print("no second step may be taken")
    models, limit, s = steps[how]["models"], steps[how]["limit"], steps[how]["scores"]

    # changes 2 to 5, one by one
    no = [b for f in ("not_a_head", "not_a_head_5") for b in json.loads((DATA / f"{f}.json").read_text(encoding="utf-8"))["boxes"]]
    things = collect(((imread(FRAMES / f"{b['frame']}.jpg"), b["head"], True, b["film"]) for b in no), numbers.numbers, public=False)

    def third(ok):
        k, j = np.array([ok(f) for f in material.film["film"]]), np.array([ok(f) for f in things["name"]])
        x = np.concatenate([material.film["x"][k], things["x"][j], material.public["x"]])
        y = np.concatenate([np.ones(k.sum(), bool), np.zeros(j.sum(), bool), np.ones(len(material.public["x"]), bool)])
        return fit(x, y, np.concatenate([np.full(k.sum() + j.sum(), FILM_WEIGHT), np.ones(len(material.public["x"]))]))
    a_head = left_out(third)

    def run(one=False, close=False, more=False, no_head=False, limit=limit):
        rows = see(one=one, close=close, more=more)
        said = {w: score(rows, numbers, models, w) for w in ways}
        if no_head:
            for w in ways:
                said[w][score(rows, numbers, a_head, w) < A_HEAD] = np.nan
        return rows, said
    changes, tables = {"one_call_per_person": {"one": True}, "too_close": {"close": True}, "more_people": {"more": True}, "not_a_head": {"no_head": True}}, {}
    for name, what in changes.items():
        rows, said = run(**what)
        scope = name == "too_close"
        t = {w: count(rows, said[w], limit, n, scope) for w in ways}
        b = {w: count(plain, s[w], limit, n, scope) for w in ways}
        tables[name] = {"tables": t, "rule": helps({w: total(x) for w, x in t.items()}, {w: total(x) for w, x in b.items()}, name)}
        if scope:
            tables[name] |= {"before_in_scope": b, "over_all_heads": {w: count(rows, said[w], limit, n) for w in ways}}
        print(name, {w: total(x) for w, x in t.items()}, "before", {w: total(x) for w, x in b.items()} if scope else "", tables[name]["rule"], flush=True)
    out["changes"] = tables

    # all that is adopted, together, with the limit chosen once more
    taken = {k: v for name, what in changes.items() if tables[name]["rule"]["adopted"] for k, v in what.items()}
    rows, said = run(**taken)
    limit = lowest(rows, said)
    nested = {g: lowest(rows, said, [x for x in GROUPS if place(x) != place(g)]) for g in GROUPS}
    both = {w: {"all_heads": count(rows, said[w], limit, n), "heads_up_to_15_percent": count(rows, said[w], limit, n, True)} for w in ways}
    out["version_5"] = {"second_step": how, "changes": [c for c in changes if tables[c]["rule"]["adopted"]], "limit": limit, "tables": both, "limit_from_the_other_places": nested,
                        "with_the_limit_from_the_other_places": {k: {g: count(rows, said["place"], nested[g], n, k != "all_heads")[g] for g in GROUPS} for k in ("all_heads", "heads_up_to_15_percent")}}
    pickle.dump({"rows": rows, "said": said}, (HEADS / "fifth_final.pkl").open("wb"))
    model = material.train(how, lambda f: True)
    path = MODELS / "headcheck_5.json"
    head = third(lambda f: True)
    path.write_text(json.dumps({"weights": model.coef_[0].tolist(), "offset": float(model.intercept_[0]), "limit": limit, "features_sha256": sha(MODELS / "dinov2_small.onnx"), "class": "no hard hat"}
                               | ({"head_weights": head.coef_[0].tolist(), "head_offset": float(head.intercept_[0]), "head_limit": A_HEAD} if "no_head" in taken else {})
                               | ({"too_tall": TOO_TALL} if "close" in taken else {}) | ({"one_per_person": True} if "one" in taken else {})) + "\n", encoding="utf-8", newline="\n")
    x, y = material.val
    v = model.predict_proba(x)[:, 1] >= limit
    out |= {"public_validation_pictures": {"hard_hats": int((~y).sum()), "hard_hats_called": int((v & ~y).sum()), "without": int(y.sum()), "without_found": int((v & y).sum())}, "model_sha256": sha(path)}
    write_result("fifth_dev.json", out)
    print("version 5:", out["version_5"]["changes"], "limit", limit, {w: {k: total(x) for k, x in both[w].items()} for w in ways})
    print("with the limit from the other places:", {k: total(x) for k, x in out["version_5"]["with_the_limit_from_the_other_places"].items()})


if __name__ == "__main__":
    main()

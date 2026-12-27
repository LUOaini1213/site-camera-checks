"""One more round on the second step of the fifth version (docs/design.md, "One more round on the second step"): changed cut-outs, a larger picture
network, the average with the old recipe. Development on the 16 used films, not a test.

    python -m tools.second_step_round numbers small_changed      # also base_plain and base_changed; goes on where it stopped
    python -m tools.second_step_round                            # results/fifth_round_2.json
    python -m tools.second_step_round fix                        # the final limit; models/headcheck_5.json, headcheck_5a.json and results/version_5.json

The numbers are computed on the built-in graphics; that takes 20 to 40 minutes each. Needs tools/develop_fifth.py to have run.
"""
from __future__ import annotations

import json
import pickle
import sys

import cv2
import numpy as np

from sitecam.config import CUT_PX, PERSON, TOO_TALL
from sitecam.headcheck import cut, to_input
from sitecam.paths import DATA, FRAMES, MODELS, RESULTS, VAR
from sitecam.run import load_thresholds
from tools import head_features as hf
from tools.common import gentle, imread, sha, write_result
from tools.develop_fifth import A_HEAD, GROUPS, HEADS, Material, count, fit, frames_of, look, lowest, place, score, total
from tools.repair_fourth import HeadNumbers
from tools.train_headcheck import FILM_WEIGHT, MOST_WRONG
from tools.train_headcheck_4 import group

SEED, COPIES, BLOCK = 20261229, 4, 512
OLD_FILMS = ("09", "11", "12", "16", "19", "20")
PLACES = tuple(dict.fromkeys(place(g) for g in GROUPS))
STEPS = np.round(np.arange(.005, 1, .005), 3)
SIXTH, ENOUGH_WEARERS, ONE_POINT = 1 / 6, 15, .01
HALF_THE_MARK, FOUND_AT_LEAST = .025, .65


# ---- changed cut-outs
def changed(img: np.ndarray, box, rng, public: bool) -> np.ndarray:
    """One more copy of a head, changed at random in the ways that made the fourth version fail."""
    b = hf.moved(box, rng)
    c = (hf.shrunk(img, b, rng) if public else cut(img, b)).astype(np.float32)
    if rng.random() < .5:
        c = c[:, ::-1].copy()
    if rng.random() < .5:
        m = cv2.getRotationMatrix2D((CUT_PX / 2, CUT_PX / 2), rng.uniform(-25, 25), 1)
        c = cv2.warpAffine(c, m, (CUT_PX, CUT_PX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < .8:
        kind = rng.integers(4)
        if kind == 0:
            c *= rng.uniform(.25, .7)
        elif kind == 1:
            c *= rng.uniform(1.2, 1.8)
        elif kind == 2:
            c = c.mean() + (c - c.mean()) * rng.uniform(.3, .7)
        else:                                            # against the light: the head is dark, what is around it is bright
            y, x = np.mgrid[:CUT_PX, :CUT_PX] / CUT_PX - .5
            head = np.clip(1.6 - 4 * np.hypot(x, y), 0, 1)[..., None]       # 1 in the middle, 0 from 0.4 on
            c *= head * rng.uniform(.2, .5) + (1 - head) * rng.uniform(1.2, 1.6)
    if rng.random() < .25:
        c = np.repeat(c.mean(2, keepdims=True), 3, 2)
    c, small, jpeg = np.clip(c, 0, 255).astype(np.uint8), rng.random() < .5, rng.random() < .5
    if small and rng.random() < .5:
        n = round(1.8 * rng.uniform(12, 30))
        c = cv2.resize(c, (n, n), interpolation=cv2.INTER_AREA)
    elif small:
        c = cv2.GaussianBlur(c, (0, 0), rng.uniform(1, 4))
    if jpeg:
        c = cv2.imdecode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 51))])[1], cv2.IMREAD_COLOR)
    return c if len(c) == CUT_PX else cv2.resize(c, (CUT_PX, CUT_PX), interpolation=cv2.INTER_CUBIC)


# ---- numbers from the built-in graphics
class Graphics:
    """The exported network in OpenVINO with 32-bit numbers; several cut-outs at a time."""

    def __init__(self, size: str):
        import openvino as ov
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(VAR / "openvino_cache")})
        self.queue = ov.AsyncInferQueue(core.compile_model(str(MODELS / f"dinov2_{size}.onnx"), "GPU.0", {"PERFORMANCE_HINT": "THROUGHPUT", "INFERENCE_PRECISION_HINT": "f32"}), 4)
        self.wide = {"small": 768, "base": 1536}[size]

    def __call__(self, cuts: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(cuts), self.wide), np.float32)
        self.queue.set_callback(lambda r, i: out.__setitem__(i, r.get_output_tensor(0).data[0]))
        for i, c in enumerate(cuts):
            self.queue.start_async(to_input([c]), i)
        self.queue.wait_all()
        return out


class Card:
    """The same network in PyTorch on the graphics card, in batches."""

    def __init__(self, size: str):
        import torch

        from tools.export_features import network
        torch.set_num_threads(1)
        self.torch, self.net, self.wide = torch, network(size).to("cuda"), {"small": 768, "base": 1536}[size]

    def __call__(self, cuts: list[np.ndarray], batch: int = 16) -> np.ndarray:
        out = [np.zeros((0, self.wide), np.float32)]
        with self.torch.no_grad():
            for k in range(0, len(cuts), batch):
                out.append(self.net(self.torch.from_numpy(to_input(cuts[k:k + batch])).to("cuda")).cpu().numpy())
        return np.concatenate(out)


def sources():
    """(name, heads, public) in the order of tools/head_features.py and tools/develop_fifth.py."""
    yield "older films", hf.film_heads(frames_of(hf.USED_UP)), False
    yield "newer films", hf.film_heads(frames_of([4])), False
    yield "ppe", hf.ppe_heads("train"), True
    yield "openimages", hf.openimages_heads(), True


def make_numbers(what: str) -> None:
    """data/heads/round_<what>.npz; the finished blocks lie beside it until the end."""
    size, how = what.split("_")
    gentle()
    net, folder, k, known = (Card if "--card" in sys.argv else Graphics)(size), HEADS / f"round_{what}", 0, {"bare": [], "film": []}
    folder.mkdir(exist_ok=True)

    def flush(cuts: list) -> None:
        nonlocal k
        p = folder / f"{k:04d}.npy"
        if not p.exists():
            np.save(p, net(cuts))
            print(what, "block", k, flush=True)
        k += 1
    cuts: list = []
    for _name, heads, public in sources():
        rng = np.random.default_rng(hf.SEED if how == "plain" else SEED)
        for img, box, bare, film in heads:
            new = hf.three(img, box, rng, public) if how == "plain" else [changed(img, box, rng, public) for _ in range(COPIES)]
            cuts += new
            known["bare"] += [bare] * len(new)
            known["film"] += ["" if public else film] * len(new)
            while len(cuts) >= BLOCK:
                flush(cuts[:BLOCK])
                cuts = cuts[BLOCK:]
    if cuts:
        flush(cuts)
    x = np.concatenate([np.load(folder / f"{i:04d}.npy") for i in range(k)])
    np.savez(HEADS / f"round_{what}.npz", x=x, bare=np.array(known["bare"], bool), film=np.array(known["film"]))
    print(what, x.shape)


# ---- classifiers
def rows_for(parts: list[dict], allowed) -> tuple:
    """Heads whose film may be used, all public ones; film heads count three times."""
    xs, ys, ws = [], [], []
    for p in parts:
        k = np.array([f == "" or allowed(f) for f in p["film"]])
        xs.append(p["x"][k]), ys.append(p["bare"][k]), ws.append(np.where(p["film"][k] == "", 1.0, FILM_WEIGHT))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)


class Mean:
    """The average of the scores of several second steps."""

    def __init__(self, *models):
        self.models = models

    def predict_proba(self, x):
        return np.mean([m.predict_proba(x) for m in self.models], 0)


def by_place(train) -> dict[tuple[str, str], object]:
    """(way, group) -> classifier that has seen nothing from the place of the group."""
    made = {p: train(lambda f, p=p: place(f) != p) for p in PLACES}
    return {("place", g): made[place(g)] for g in GROUPS}


def by_film(train, places: dict) -> dict[tuple[str, str], object]:
    """The same for one film left out; only the London films differ from by_place()."""
    return {("film", g): train(lambda f, g=g: group(f) != g) if place(g) == "london" else places["place", g] for g in GROUPS}


# ---- comparing at the same number of heads found
def at_equal_heads(rows: list[dict], said: np.ndarray, reference: np.ndarray, n: dict[str, int], limits: dict[str, float]) -> dict[str, dict]:
    """Per place: the limit chosen on the other places so that as many heads are found there as the reference finds at its limit; then the count."""
    where = np.array([place(r["group"]) for r in rows])
    bare = np.array([r["kind"] == "bare" and not r["tall"] for r in rows])
    out = {}
    for p in PLACES:
        others = bare & (where != p)
        want = (reference[others] >= limits[p]).sum()
        limit = max((t for t in STEPS if (said[others] >= t).sum() >= want), default=STEPS[0])
        t = count(rows, said, limit, n, scope=True)
        out[p] = total(t, [g for g in GROUPS if place(g) == p]) | {"limit": float(limit)}
    return out


def summary(t: dict[str, dict]) -> dict:
    keys = ("heads_without", "found", "helmet_wearers", "wearers_called", "calls_that_fit_nobody", "frames")
    share = {p: x["wearers_called"] / x["helmet_wearers"] for p, x in t.items() if x["helmet_wearers"] >= ENOUGH_WEARERS}
    worst = max(share, key=share.get)
    return {k: sum(x[k] for x in t.values()) for k in keys} | {"mean_share_of_wearers_called_per_place": round(float(np.mean(list(share.values()))), 4),
                                                               "worst_place": worst, "worst_share": round(share[worst], 4)}


def helps(now: dict, before: dict) -> bool:
    """The rule of the plan, without the speed, which is measured apart."""
    return bool(now["wearers_called"] <= (1 - SIXTH) * before["wearers_called"] + 1e-9
                and now["mean_share_of_wearers_called_per_place"] <= before["mean_share_of_wearers_called_per_place"] and now["worst_share"] <= before["worst_share"]
                and before["found"] - now["found"] <= ONE_POINT * before["heads_without"] + 1e-9)


class Round:
    """Everything that is needed to train and judge a variant."""

    def __init__(self, net=Graphics):
        read = lambda name: dict(np.load(HEADS / f"round_{name}.npz")) if (HEADS / f"round_{name}.npz").exists() else None
        material, frames = Material(), frames_of([*hf.USED_UP, 4])
        self.val = material.val
        self.n = {g: sum(group(r["film"]) == g for r, _ in frames) for g in GROUPS}
        seen, person = pickle.loads((HEADS / "looks_5.pkl").read_bytes()), load_thresholds(DATA / "thresholds_2.json")[PERSON]
        self.rows = look(frames, seen, person, one=True, close=True)
        small = {"x": np.concatenate([material.film["x"], material.public["x"]]), "bare": np.concatenate([material.film["bare"], material.public["bare"]]),
                 "film": np.concatenate([material.film["film"], np.full(len(material.public["x"]), "", object)])}
        self.parts = {"small": small, "small_changed": read("small_changed"), "base": read("base_plain"), "base_changed": read("base_changed")}
        places = [b for f in ("not_a_head", "not_a_head_5") for b in json.loads((DATA / f"{f}.json").read_text(encoding="utf-8"))["boxes"]]
        self.numbers = {size: HeadNumbers(net(size)) for size in ("small", "base") if self.parts[size] is not None}
        self.no = {size: hf.collect(((imread(FRAMES / f"{b['frame']}.jpg"), b["head"], True, b["film"]) for b in places), h.numbers, public=False) for size, h in self.numbers.items()}
        self.a_head = {}

    def third(self, size: str):
        """Trainer for "head or not a head"."""
        def train(ok):
            x, _, w = rows_for([self.parts[size]], ok)
            k = np.array([ok(f) for f in self.no[size]["name"]])
            return fit(np.concatenate([x, self.no[size]["x"][k]]), np.concatenate([np.ones(len(x), bool), np.zeros(k.sum(), bool)]), np.concatenate([w, np.full(k.sum(), FILM_WEIGHT)]))
        return train

    def ways(self) -> dict[str, tuple]:
        """variant -> (picture network, trainer)"""
        new = lambda *names: lambda ok: fit(*rows_for([self.parts[x] for x in names], ok))
        old = lambda *names: lambda ok: fit(*rows_for([self.parts[x] for x in names], lambda f: ok(f) and f in OLD_FILMS))
        both = lambda a, b: lambda ok: Mean(a(ok), b(ok))
        plain, more = ("small",), ("small", "small_changed")
        out = {"version_5": ("small", new(*plain)), "A_changed_cut_outs": ("small", new(*more)), "B_larger_network": ("base", new("base")), "C_average_with_the_old_recipe": ("small", both(new(*plain), old(*plain))),
               "A+B": ("base", new("base", "base_changed")), "A+C": ("small", both(new(*more), old(*more))), "B+C": ("base", both(new("base"), old("base"))),
               "A+B+C": ("base", both(new("base", "base_changed"), old("base", "base_changed")))}
        there = lambda name: ("A" not in name or self.parts["small_changed"] is not None) and ("B" not in name or self.parts["base"] is not None) and (
            not {"A", "B"} <= set(name.split("+")) or self.parts["base_changed"] is not None)
        return {k: v for k, v in out.items() if there(k)}

    def judge(self, size: str, models: dict, way: str = "place") -> np.ndarray:
        """Scores of the found heads; NaN where the third answer is "not a head"."""
        if (size, way) not in self.a_head:
            places = by_place(self.third(size))
            self.a_head[size, "place"], self.a_head[size, "film"] = places, None
            if way == "film":
                self.a_head[size, "film"] = by_film(self.third(size), places)
        elif self.a_head[size, way] is None:
            self.a_head[size, way] = by_film(self.third(size), self.a_head[size, "place"])
        s = score(self.rows, self.numbers[size], models, way)
        s[score(self.rows, self.numbers[size], self.a_head[size, way], way) < A_HEAD] = np.nan
        return s


def compare() -> None:
    r = Round()
    limits = json.loads((RESULTS / "fifth_dev.json").read_text(encoding="utf-8"))["version_5"]["limit_from_the_other_places"]
    limits = {place(g): v for g, v in limits.items()}
    ways, said, tables, sums = r.ways(), {}, {}, {}

    def add(name):
        size, train = ways[name]
        said[name] = r.judge(size, by_place(train))
        tables[name] = at_equal_heads(r.rows, said[name], said["version_5"], r.n, limits)
        sums[name] = summary(tables[name])
        print(name, sums[name], {p: f"{t['wearers_called']}/{t['helmet_wearers']} {t['found']}/{t['heads_without']} {t['calls_that_fit_nobody']} at {t['limit']}" for p, t in tables[name].items()}, flush=True)
    for name in [w for w in ways if "+" not in w]:
        add(name)
    before = sums["version_5"]
    good = [name for name in sums if name != "version_5" and helps(sums[name], before)]
    letters = {name[0] for name in good}
    for name in [w for w in ways if "+" in w and set(w.split("+")) <= letters]:
        add(name)
        if helps(sums[name], before) and sums[name]["wearers_called"] < min(sums[g]["wearers_called"] for g in good if g[0] in name and "+" not in g):
            good.append(name)
    fewest = min((sums[g]["wearers_called"] for g in good), default=None)
    close = [g for g in good if sums[g]["wearers_called"] <= fewest + 2]
    choice = min(close, key=lambda g: (sums[g]["mean_share_of_wearers_called_per_place"], len(g))) if close else "version_5"
    write_result("fifth_round_2.json", {
        "what": "development, not a test: 16 used films, every place judged by classifiers that have seen nothing from it; limits chosen on the other places so that equally many heads are found there",
        "tables": tables, "sums": sums, "helps_before_the_speed_is_measured": good, "choice_before_the_speed_is_measured": choice})
    pickle.dump({"rows": r.rows, "said": said}, (HEADS / "round_scores.pkl").open("wb"))
    print("helps:", good, "choice:", choice)


def aim(rows: list[dict], said: dict[str, np.ndarray], n: dict[str, int], places=PLACES) -> tuple[float, float]:
    """(limit, share it aims at): half of the mark, or the mark itself if too few heads would be found by place. places: whose heads may be used."""
    groups = [g for g in GROUPS if place(g) in places]
    limit = lowest(rows, said, groups, HALF_THE_MARK)
    t = count(rows, said["place"], limit, n, scope=True)
    each = [x for p in places if (x := total(t, [g for g in GROUPS if place(g) == p]))["heads_without"]]
    found = [sum(x["found"] for x in each) / sum(x["heads_without"] for x in each), float(np.mean([x["found"] / x["heads_without"] for x in each]))]
    return (limit, HALF_THE_MARK) if min(found) >= FOUND_AT_LEAST else (lowest(rows, said, groups), MOST_WRONG)


def fix() -> None:
    """Version 5 for its test, and beside it the variant with changed cut-outs, which only just missed the rule and is scored for information."""
    r, choice = Round(), json.loads((RESULTS / "fifth_round_2.json").read_text(encoding="utf-8"))["choice_before_the_speed_is_measured"]
    out = {"what": "version 5 as it goes into its test; all numbers are development on 16 used films, heads that are too close left out"}
    for key, name, file in (("version_5", choice, "headcheck_5.json"), ("for_information", "A_changed_cut_outs", "headcheck_5a.json")):
        size, train = r.ways()[name]
        places = by_place(train)
        said = {"place": r.judge(size, places, "place"), "film": r.judge(size, by_film(train, places), "film")}
        limit, share = aim(r.rows, said, r.n)
        others = {p: aim(r.rows, said, r.n, [q for q in PLACES if q != p])[0] for p in PLACES}
        fair = {p: total(count(r.rows, said["place"], v, r.n, True), [g for g in GROUPS if place(g) == p]) for p, v in others.items()}
        model, head = train(lambda f: True), r.third(size)(lambda f: True)
        path = MODELS / file
        path.write_text(json.dumps({"weights": model.coef_[0].tolist(), "offset": float(model.intercept_[0]), "limit": limit, "features_sha256": sha(MODELS / f"dinov2_{size}.onnx"), "class": "no hard hat",
                                    "head_weights": head.coef_[0].tolist(), "head_offset": float(head.intercept_[0]), "head_limit": A_HEAD, "too_tall": TOO_TALL, "one_per_person": True}) + "\n",
                        encoding="utf-8", newline="\n")
        x, y = r.val
        v = model.predict_proba(x)[:, 1] >= limit
        out[key] = {"second_step": name, "aim": share, "limit": limit, "model": file, "model_sha256": sha(path), "tables": {w: count(r.rows, s, limit, r.n, True) for w, s in said.items()},
                    "limit_from_the_other_places": others, "with_the_limit_from_the_other_places": fair,
                    "public_validation_pictures": {"hard_hats": int((~y).sum()), "hard_hats_called": int((v & ~y).sum()), "without": int(y.sum()), "without_found": int((v & y).sum())}}
        pickle.dump({"rows": r.rows, "said": said}, (HEADS / f"{key}_scores.pkl").open("wb"))
        print(key, name, "aim", share, "limit", limit, {w: total(t) for w, t in out[key]["tables"].items()}, "\n  limits from the other places:", others, summary({p: t | {"limit": 0} for p, t in fair.items()}),
              {p: f"{t['wearers_called']}/{t['helmet_wearers']} {t['found']}/{t['heads_without']} {t['calls_that_fit_nobody']}" for p, t in fair.items()}, flush=True)
    write_result("version_5.json", out)


def main() -> None:
    what = sys.argv[1:2]
    if what == ["fix"]:
        return fix()
    if what == ["numbers"]:
        return make_numbers(sys.argv[2])
    return compare()


if __name__ == "__main__":
    main()

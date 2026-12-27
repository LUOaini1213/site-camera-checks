"""Development of the fifth version, last round (docs/design.md, "several frames per person"): three looks at a person, alone and together with the changed cut-outs (A)
and the larger network (B); and a learning curve over places. Not a test.

    python -m tools.three_looks                                      # the pictures around every labelled frame
    python -m tools.second_step_round numbers base_changed --card    # needed for A + B
    python -m tools.looks_round                                      # results/fifth_round_3.json
    python -m tools.looks_round curve                                # results/learning_curve.json
"""
from __future__ import annotations

import json
import pickle
import sys

import cv2
import numpy as np

from sitecam.paths import RESULTS
from tools.common import gentle, write_result
from tools.develop_fifth import A_HEAD, GROUPS, HEADS, place
from tools.second_step_round import PLACES, Card, Round, at_equal_heads, by_place, fit, helps, rows_for, summary
from tools.three_looks import together
from tools.train_headcheck_4 import group

VARIANTS = {"version_5+D": "version_5", "A+D": "A_changed_cut_outs", "B+D": "B_larger_network", "A+B+D": "A+B"}      # from the simplest to the largest
SEED, DRAWS, SIZES, FALLING = 20261230, 6, (0, 2, 4, 6, 7), .10


def stored_looks() -> list[tuple[int, str, int, bytes]]:
    """(row, side, place, picture) of all other looks."""
    out = []
    for p in sorted((HEADS / "three_looks").glob("*.pkl")):
        out += [(i, side, k, png) for (i, side), (k, _box, png) in pickle.loads(p.read_bytes())["looks"].items()]
    return out


def numbers_of_looks(size: str, looks: list) -> np.ndarray:
    path = HEADS / f"three_looks_{size}.npy"
    if not path.exists():
        net, x = Card(size), []
        for k in range(0, len(looks), 256):
            x.append(net([cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) for *_, png in looks[k:k + 256]]))
        np.save(path, np.concatenate(x))
    x = np.load(path)
    assert len(x) == len(looks)
    return x


def with_other_looks(rows: list[dict], now: np.ndarray, looks: list, x: np.ndarray, models: dict, a_head: dict, way: str) -> tuple[np.ndarray, np.ndarray]:
    """-> (one score per person for all looks, number of judgements). now: scores on the labelled frame. "Not a head" is no judgement."""
    each: list[list[float]] = [[s] if s == s else [] for s in now]
    groups = np.array([rows[i]["group"] for i, *_ in looks])
    for g in GROUPS:
        k = np.flatnonzero(groups == g)
        if len(k):
            s, ok = models[way, g].predict_proba(x[k])[:, 1], a_head[way, g].predict_proba(x[k])[:, 1] >= A_HEAD
            for j, v, head in zip(k, s, ok):
                if head:
                    each[looks[j][0]].append(float(v))
    return np.array([together(v) for v in each]), np.array([len(v) for v in each])


def how_many(rows: list[dict], n: np.ndarray) -> dict[str, dict[str, int]]:
    """How many found people have three, two, one or no judgement."""
    return {kind: {str(k): int(sum(r["kind"] == kind and r["found"] and m == k for r, m in zip(rows, n))) for k in (3, 2, 1, 0)} for kind in ("bare", "worn", "nobody")}


def compare() -> None:
    r, looks = Round(Card), stored_looks()
    limits = json.loads((RESULTS / "fifth_dev.json").read_text(encoding="utf-8"))["version_5"]["limit_from_the_other_places"]
    limits = {place(g): v for g, v in limits.items()}
    ways, x, said, tables, sums, judged = r.ways(), {}, {}, {}, {}, None
    size, train = ways["version_5"]
    said["version_5"] = r.judge(size, by_place(train))
    for name, base in VARIANTS.items():
        size, train = ways[base]
        models = by_place(train)
        x.setdefault(size, numbers_of_looks(size, looks))
        now = r.judge(size, models)
        said[f"{name}, single frame"] = now
        said[name], n = with_other_looks(r.rows, now, looks, x[size], models, r.a_head[size, "place"], "place")
        judged = judged or how_many(r.rows, n)
        print(name, "judged", flush=True)
    for name, s in said.items():
        tables[name] = at_equal_heads(r.rows, s, said["version_5"], r.n, limits)
        sums[name] = summary(tables[name])
        print(name, sums[name], {p: f"{t['wearers_called']}/{t['helmet_wearers']} {t['found']}/{t['heads_without']} {t['calls_that_fit_nobody']} at {t['limit']}" for p, t in tables[name].items()}, flush=True)
    good = [n for n in VARIANTS if helps(sums[n], sums["version_5"])]
    write_result("fifth_round_3.json", {
        "what": "development, not a test: 16 used films, every place judged by classifiers that have seen nothing from it; the fourth choice on the same films",
        "tables": tables, "sums": sums, "people_by_number_of_judgements": judged, "qualifies_before_the_speed_is_measured": good, "choice_before_the_speed_is_measured": pick(good, sums)})
    pickle.dump({"rows": r.rows, "said": said}, (HEADS / "looks_scores.pkl").open("wb"))
    print("qualifies:", good, "choice:", pick(good, sums), "judgements:", judged)


def pick(good: list[str], sums: dict[str, dict]) -> str:
    """Fewest wrong calls in sum; within 2 calls the lower mean over the places; then the simpler one, which comes first in VARIANTS."""
    if not good:
        return "version_5"
    fewest = min(sums[g]["wearers_called"] for g in good)
    close = [g for g in VARIANTS if g in good and sums[g]["wearers_called"] <= fewest + 2]
    return min(close, key=lambda g: sums[g]["mean_share_of_wearers_called_per_place"])


# ---- learning curve
def in_order(rows: list[dict], s: np.ndarray) -> float:
    """Share of pairs (a bare head, a helmet) within the same place that the scores put in the right order; every place with both counts the same."""
    out = []
    for p in PLACES:
        a, b = (np.array([v for r, v in zip(rows, s) if place(r["group"]) == p and r["kind"] == kind and v == v]) for kind in ("bare", "worn"))
        if len(a) and len(b):
            out.append(float(((a[:, None] > b[None]) + .5 * (a[:, None] == b[None])).mean()))
    return float(np.mean(out))


def curve() -> None:
    r, rng = Round(Card), np.random.default_rng(SEED)
    limits = json.loads((RESULTS / "fifth_dev.json").read_text(encoding="utf-8"))["version_5"]["limit_from_the_other_places"]
    limits = {place(g): v for g, v in limits.items()}
    small, out, reference = r.parts["small"], {}, None
    reference = r.judge("small", by_place(r.ways()["version_5"][1]))
    for k in SIZES:
        out[str(k)] = []
        for _ in range(1 if k in (0, 7) else DRAWS):
            models, heads = {}, []
            for p in PLACES:
                others = [q for q in PLACES if q != p]
                use = set(rng.choice(others, k, replace=False)) if k < 7 else set(others)
                x, y, w = rows_for([small], lambda f, use=use: place(f) in use)
                heads.append(int(sum(place(f) in use for f in small["film"] if f) / 3))
                m = fit(x, y, w)
                models |= {("place", g): m for g in GROUPS if place(g) == p}
            s = r.judge("small", models)
            t = at_equal_heads(r.rows, s, reference, r.n, limits)
            out[str(k)].append(summary(t) | {"pairs_in_order": in_order(r.rows, s), "film_heads_on_average": round(float(np.mean(heads)))})
            print(k, {a: out[str(k)][-1][a] for a in ("wearers_called", "found", "mean_share_of_wearers_called_per_place", "pairs_in_order", "film_heads_on_average")}, flush=True)
    mean = lambda k, a: float(np.mean([d[a] for d in out[k]]))
    line = {k: {a: round(mean(k, a), 4) for a in ("wearers_called", "found", "mean_share_of_wearers_called_per_place", "pairs_in_order", "film_heads_on_average")} | {
        "lowest_and_highest_wearers_called": [min(d["wearers_called"] for d in v), max(d["wearers_called"] for d in v)]} for k, v in out.items()}
    write_result("learning_curve.json", {"what": "development: version 5's recipe trained on fewer places, one single frame per person, limits at equal heads", "seed": SEED, "draws": out, "mean": line,
                                         "still_falling": bool(line["7"]["wearers_called"] <= (1 - FALLING) * line["4"]["wearers_called"])})
    print(json.dumps(line, indent=1), "still falling:", line["7"]["wearers_called"] <= (1 - FALLING) * line["4"]["wearers_called"])


def main() -> None:
    gentle()
    assert group("35a") == "35"
    curve() if sys.argv[1:] == ["curve"] else compare()


if __name__ == "__main__":
    main()

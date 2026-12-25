"""Train the second step and choose its limit by leaving out one film at a time (docs/design.md, "The limit").

    python -m tools.train_headcheck --stage first     # only the six films and Construction-PPE -> results/headcheck_dev_first.json
    python -m tools.train_headcheck                   # with the Open Images pictures -> results/headcheck_dev.json and models/headcheck.json

Needs data/heads/*.npz from tools/head_features.py. The table it writes is development, not a test: the films show one site, workers
appear in several films, and the limit is chosen on the same scores.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.baseline import helmet_colour_share
from sitecam.config import PERSON
from sitecam.detector import Detections, Detector
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS
from sitecam.run import load_thresholds
from sitecam.scoring import person_states, person_table
from tools.common import imread, manifest, sha, write_result

C, FILM_WEIGHT, MOST_WRONG = 10.0, 3.0, 0.05
GRID = [round(k / 100, 2) for k in range(1, 100)]
KEYS = ("right", "wrong", "missed", "people", "missing", "wearers_called")


def fit(x: np.ndarray, bare: np.ndarray, films: np.ndarray):
    """Logistic regression. Heads from the films count three times, then both classes get the same total weight."""
    from sklearn.linear_model import LogisticRegression
    w = np.where(films, FILM_WEIGHT, 1.0)
    for c in (True, False):
        w[bare == c] *= len(w) / 2 / w[bare == c].sum()
    return LogisticRegression(C=C, max_iter=5000).fit(x, bare, sample_weight=w)


def add_up(rows: list[dict]) -> dict[str, int]:
    return {k: int(sum(r[k] for r in rows)) for k in KEYS}


def count(frames, found: dict, states: np.ndarray) -> dict[str, dict[str, int]]:
    """Per film: calls on the people the finder saw, compared with the labels. states: one per found person."""
    out: dict[str, list] = {}
    for row, label in frames:
        k = found["found_frame"] == row["name"]
        people = Detections(found["found_person"][k].reshape(-1, 4), found["found_score"][k], np.full(k.sum(), PERSON))
        out.setdefault(row["film"], []).append(person_table(label, people, [{"helmet": s} for s in states[k]], "helmet"))
    return {f: add_up(v) for f, v in sorted(out.items())}


def said(found: dict, scores: np.ndarray, limit: float) -> np.ndarray:
    """State per found person: judged when a head was cut out, "unknown" otherwise."""
    out = np.full(len(found["found_frame"]), UNKNOWN, object)
    out[found["found_has_head"]] = np.where(scores >= limit, MISSING, OK)
    return out


def lowest_limit(tables: list[dict[str, int]], wearers: int) -> float:
    """tables: counts for every value of GRID. The lowest limit that calls at most 5% of these helmet wearers "no hard hat"."""
    for limit, t in zip(GRID, tables):
        if t["wearers_called"] <= MOST_WRONG * wearers + 1e-9:
            return limit
    return GRID[-1]


def left_out(films: dict, others: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Score of every cut-out of the finder, from a classifier that has not seen the film it comes from."""
    film_of = np.array([n[1:3] for n in films["found_frame"]])[films["found_has_head"]]
    out = np.zeros(len(film_of))
    for f in sorted(set(films["name"])):
        k = films["name"] != f
        x = np.concatenate([films["x"][k], *(o[0] for o in others)])
        y = np.concatenate([films["bare"][k], *(o[1] for o in others)])
        m = fit(x, y, np.arange(len(x)) < k.sum())
        out[film_of == f] = m.predict_proba(films["found_x"][film_of == f])[:, 1]
    return out


def simple_and_old(frames, found: dict) -> dict[str, dict]:
    """The methods beside it, on the same frames: version 1 and 2 of the detector, colour rule, always alert."""
    colour = json.loads((DATA / "thresholds.json").read_text(encoding="utf-8"))["colour_rule"]
    limits, detect, one, by_colour = load_thresholds(DATA / "thresholds.json"), Detector(MODELS / "ppe.onnx", threads=3), {}, []
    for row, label in frames:
        img = imread(FRAMES / f"{row['name']}.jpg")
        one.setdefault(row["film"], []).append(person_table(label, *person_states(detect(img, conf=0.01), limits), "helmet"))
        by_colour += [OK if helmet_colour_share(img, b) >= colour else MISSING for b in found["found_person"][found["found_frame"] == row["name"]]]
    return {"detector_version_1": {f: add_up(v) for f, v in sorted(one.items())},
            "detector_version_2": count(frames, found, found["found_said"].astype(object)),
            "colour_rule": count(frames, found, np.array(by_colour, object)),
            "always_alert": count(frames, found, np.full(len(by_colour), MISSING, object))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["first", "final"], default="final")
    a = ap.parse_args()
    films, ppe = (dict(np.load(DATA / "heads" / f"{n}.npz")) for n in ("films", "ppe"))
    others, public = [(ppe["train_x"], ppe["train_bare"])], {"Construction-PPE": ppe["train_bare"]}
    if a.stage == "final":
        oi = dict(np.load(DATA / "heads" / "openimages.npz"))
        others.append((oi["x"], oi["bare"]))
        public["Open Images"] = oi["bare"]
    frames = [f for r in (1, 2) for f in LabelStore(LABELS / "ai_draft", manifest(r)).usable()]
    scores = left_out(films, others)
    per_limit = [count(frames, films, said(films, scores, g)) for g in GRID]
    cut_out = {f: t["wearers_called"] for f, t in count(frames, films, said(films, scores, -1)).items()}      # helmet wearers with a cut-out head
    limit = lowest_limit([add_up(list(t.values())) for t in per_limit], sum(cut_out.values()))
    chosen = per_limit[GRID.index(limit)]
    others_limit = {f: lowest_limit([add_up([v for g, v in t.items() if g != f]) for t in per_limit], sum(n for g, n in cut_out.items() if g != f))
                    for f in cut_out}
    fair = {f: per_limit[GRID.index(v)][f] for f, v in others_limit.items()}

    heads = lambda bare: {"hard_hat": int((~bare).sum()) // 3, "no_hard_hat": int(bare.sum()) // 3}
    x = np.concatenate([films["x"], *(o[0] for o in others)])
    y = np.concatenate([films["bare"], *(o[1] for o in others)])
    model = fit(x, y, np.arange(len(x)) < len(films["x"]))
    plain = slice(None, None, 3)                                     # each head as cut, without its mirrored and moved copies
    val = model.predict_proba(ppe["val_x"][plain])[:, 1] >= limit
    truth = ppe["val_bare"][plain]
    out = {"what": "development, not a test: one film left out at a time; the limit is chosen on the same scores",
           "training_heads": {"films": heads(films["bare"])} | {n: heads(b) for n, b in public.items()},
           "copies_per_head": 3, "C": C, "film_weight": FILM_WEIGHT, "limit": limit, "most_wrong_allowed": MOST_WRONG,
           "helmet_wearers_with_a_cut_out_head": cut_out, "second_step": chosen,
           "second_step_with_the_limit_from_the_other_five_films": {"limits": others_limit, "counts": fair},
           "found_and_wrong_by_limit": {str(g): [(s := add_up(list(t.values())))["right"], s["wearers_called"]] for g, t in zip(GRID, per_limit) if round(g * 100) % 10 == 0},
           **simple_and_old(frames, films),
           "public_validation_pictures": {"note": "heads of the 200 Construction-PPE validation pictures, not used for training, shrunk like the training heads",
                                          "hard_hats": int((~truth).sum()), "hard_hats_called": int((val & ~truth).sum()),
                                          "without": int(truth.sum()), "without_found": int((val & truth).sum())}}
    if a.stage == "final":
        net, path = MODELS / "dinov2_small.onnx", MODELS / "headcheck.json"
        path.write_text(json.dumps({"weights": [float(v) for v in model.coef_[0]], "offset": float(model.intercept_[0]), "limit": limit,
                                    "features_sha256": sha(net), "class": "no hard hat"}) + "\n", encoding="utf-8", newline="\n")
        out["model_sha256"] = sha(path)
    write_result("headcheck_dev.json" if a.stage == "final" else "headcheck_dev_first.json", out)
    for name in ("detector_version_1", "detector_version_2", "colour_rule", "always_alert", "second_step"):
        print(f"{name:20}", *(f"{f}: {t['right']}/{t['missing']} found, {t['wearers_called']}/{t['people'] - t['missing']} wearers called;" for f, t in out[name].items()))
    print("limit", limit, "| limit from the other films", add_up(list(fair.values())), others_limit, "|", out["public_validation_pictures"], out["found_and_wrong_by_limit"])


if __name__ == "__main__":
    main()

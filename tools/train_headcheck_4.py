"""Train the second step again for the fourth version (docs/design.md, "Fourth version", change 3).

    python -m tools.head_features films_4
    python -m tools.train_headcheck_4         # results/headcheck_dev_4.json and models/headcheck_4.json

The recipe of the third version (tools/train_headcheck.py) with two changes: the labelled heads of the Malta films and of film 35 are added, and
the heads that are judged while a film is left out come from the new finder. The table it writes is development, not a test.
"""
from __future__ import annotations

import json

import numpy as np

from sitecam.associate import MISSING, UNKNOWN
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, LABELS, MODELS
from tools.common import manifest, sha, write_result
from tools.head_features import USED_UP
from tools.train_headcheck import C, FILM_WEIGHT, GRID, MOST_WRONG, add_up, count, fit, lowest_limit, said

TOGETHER = {"malta1": "malta", "malta2": "malta", "35a": "35", "35b": "35"}       # these are left out together


def group(film: str) -> str:
    return TOGETHER.get(film, film)


def left_out(films: dict, others: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Score of every head the finder cut out, from a classifier that has seen no film of the same group."""
    trained_on, judged = (np.array([group(f) for f in films[k]]) for k in ("name", "found_film"))
    judged = judged[films["found_has_head"]]
    out = np.full(len(judged), np.nan)
    for g in sorted(set(judged)):
        k = trained_on != g
        x = np.concatenate([films["x"][k], *(o[0] for o in others)])
        y = np.concatenate([films["bare"][k], *(o[1] for o in others)])
        out[judged == g] = fit(x, y, np.arange(len(x)) < k.sum()).predict_proba(films["found_x"][judged == g])[:, 1]
    return out


def by_group(table: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    return {g: add_up([t for f, t in table.items() if group(f) == g]) for g in sorted({group(f) for f in table})}


def why_missed(frames, found: dict, states: np.ndarray, t: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    """For the heads without a hard hat that were missed: the finder saw no person, placed no head, or the second step said hard hat."""
    every = by_group(count(frames, found, np.full(len(states), MISSING, object)))
    placed = by_group(count(frames, found, np.where(states == UNKNOWN, UNKNOWN, MISSING).astype(object)))
    return {g: {"person_not_found": every[g]["missed"], "head_not_judged": every[g]["right"] - placed[g]["right"],
                "judged_a_hard_hat": placed[g]["right"] - t[g]["right"]} for g in t}


def main() -> None:
    films, ppe, oi = (dict(np.load(DATA / "heads" / f"{n}.npz")) for n in ("films_4", "ppe", "openimages"))
    others = [(ppe["train_x"], ppe["train_bare"]), (oi["x"], oi["bare"])]
    frames = [f for r in USED_UP for f in LabelStore(LABELS / "ai_draft", manifest(r)).usable()]
    tables = lambda states: by_group(count(frames, films, states))
    scores = left_out(films, others)
    per_limit = [tables(said(films, scores, g)) for g in GRID]
    cut_out = {g: t["wearers_called"] for g, t in tables(said(films, scores, -1)).items()}              # helmet wearers with a judged head
    limit = lowest_limit([add_up(list(t.values())) for t in per_limit], sum(cut_out.values()))
    chosen = per_limit[GRID.index(limit)]
    others_limit = {g: lowest_limit([add_up([v for h, v in t.items() if h != g]) for t in per_limit], sum(n for h, n in cut_out.items() if h != g)) for g in cut_out}
    old = json.loads((MODELS / "headcheck.json").read_text(encoding="utf-8"))
    old_scores = 1 / (1 + np.exp(-(films["found_x"] @ np.array(old["weights"]) + old["offset"])))

    number = lambda bare: {"hard_hat": int((~bare).sum()) // 3, "no_hard_hat": int(bare.sum()) // 3}
    x, y = np.concatenate([films["x"], *(o[0] for o in others)]), np.concatenate([films["bare"], *(o[1] for o in others)])
    model = fit(x, y, np.arange(len(x)) < len(films["x"]))
    plain = slice(None, None, 3)
    val, truth = model.predict_proba(ppe["val_x"][plain])[:, 1] >= limit, ppe["val_bare"][plain]
    path, net = MODELS / "headcheck_4.json", MODELS / "dinov2_small.onnx"
    path.write_text(json.dumps({"weights": [float(v) for v in model.coef_[0]], "offset": float(model.intercept_[0]), "limit": limit,
                                "features_sha256": sha(net), "class": "no hard hat"}) + "\n", encoding="utf-8", newline="\n")
    sums = lambda t: add_up(list(t.values()))
    write_result("headcheck_dev_4.json", {
        "what": "development, not a test: one film left out at a time (both Malta films together, both parts of film 35 together); the limit is chosen on the same scores",
        "training_heads": {"films": number(films["bare"]), "Construction-PPE": number(ppe["train_bare"]), "Open Images": number(oi["bare"])},
        "copies_per_head": 3, "C": C, "film_weight": FILM_WEIGHT, "limit": limit, "most_wrong_allowed": MOST_WRONG,
        "helmet_wearers_with_a_judged_head": cut_out, "new_second_step": chosen, "all_films": sums(chosen),
        "why_missed": why_missed(frames, films, said(films, scores, limit), chosen),
        "with_the_limit_from_the_other_films": {"limits": others_limit, "counts": {g: per_limit[GRID.index(v)][g] for g, v in others_limit.items()}},
        "found_and_wrong_by_limit": {str(g): [(s := sums(t))["right"], s["wearers_called"]] for g, t in zip(GRID, per_limit) if round(g * 100) % 5 == 0},
        "old_second_step": {"note": "trained on films 09, 11, 12, 16, 19 and 20, so its figures there say little", "limit": old["limit"],
                            "counts": tables(said(films, old_scores, old["limit"]))},
        "public_validation_pictures": {"hard_hats": int((~truth).sum()), "hard_hats_called": int((val & ~truth).sum()), "without": int(truth.sum()), "without_found": int((val & truth).sum())},
        "model_sha256": sha(path)})
    for name, t in (("old", tables(said(films, old_scores, old["limit"]))), ("new", chosen)):
        print(name, *(f"{g}: {v['right']}/{v['missing']} found, {v['wearers_called']}/{v['people'] - v['missing']} wearers called;" for g, v in t.items()), sums(t))
    print("limit", limit, "| limit from the other films", others_limit, add_up([per_limit[GRID.index(v)][g] for g, v in others_limit.items()]))


if __name__ == "__main__":
    main()

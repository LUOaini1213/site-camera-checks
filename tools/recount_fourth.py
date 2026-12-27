"""How much easier is the way of counting in the fifth version's test? The fourth version on the frames of its own test, counted step by step in the new way.

    python -m tools.recount_fourth          # results/fourth_recounted.json

Nothing is scored again: the first row must repeat the stored result, otherwise the program stops. Needs the six films, for the pictures around the frames.
"""
from __future__ import annotations

import json
from collections import defaultdict


from sitecam.config import PERSON, TOO_TALL
from sitecam.paths import DATA, FRAMES, RAW, RESULTS
from sitecam.scoring import person_calls
from tools import eval_fourth as four
from tools.common import gentle, imread, manifest, write_result
from tools.develop_fifth import tall
from tools.draw_frames_5 import tallest_head
from tools.eval_fifth import SINGLE, Methods, counted_wearers, fit
from tools.three_looks import film_pictures

VERSION = "version_4"
STEPS = {"as_tested": "a call fits by the body box; all 120 frames; one single frame",
         "by_the_head_first": "a call fits by the head as well, and then by the body box",
         "without_frames_with_a_tall_head": "and no frame in which a head is taller than 15% of the picture, by the label or by the finder of version 5",
         "at_most_100_wearers_per_film": "and at most 100 helmet wearers per film",
         "three_looks": "and three looks at a person instead of the single frame"}


def count(frames, answers: dict, step: str) -> dict:
    """answers: (frame, entry) -> what the version said."""
    order = list(STEPS)
    at = order.index(step)
    entry = VERSION if step == "three_looks" else VERSION + SINGLE
    frames = [(r, lab) for r, lab in frames if at < 2 or not (answers[r["name"], "tall"])]
    keep, t = counted_wearers(frames), dict.fromkeys(("frames", "heads_without", "found", "helmet_wearers", "wearers_called", "calls_that_fit_nobody"), 0)
    for r, lab in frames:
        people, boxes, states, _ = answers[r["name"], entry]
        if at == 0:
            calls, extra = person_calls(lab, people, [{"helmet": s} for s in states], "helmet")
        else:
            calls, nobody = fit(lab, people, boxes, states)
            extra = len(nobody)
        t["frames"] += 1
        t["calls_that_fit_nobody"] += extra
        for c in calls:
            if c["missing"]:
                t["heads_without"] += 1
                t["found"] += c["flagged"]
            elif at < 3 or (r["name"], c["id"]) in keep:
                t["helmet_wearers"] += 1
                t["wearers_called"] += c["flagged"]
    return t | {"calls_that_fit_nobody_per_100_frames": round(100 * t["calls_that_fit_nobody"] / t["frames"], 1)}


def main() -> None:
    gentle()
    whole = Methods.load()
    m = Methods(whole.detect, whole.pose, whole.limits, {VERSION: whole.checks[VERSION]})
    frames, _, missing = four.frames_to_score(manifest(4), four.label_or_none)
    assert not missing
    files = {v["film"]: RAW / "video" / v["file"] for v in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"]}
    by_film, answers = defaultdict(dict), {}
    for r, lab in frames:
        by_film[r["film"]][r["second"]] = r["name"], lab
    for film, todo in by_film.items():
        for second, pics in film_pictures(files[film], list(todo)):
            name, lab = todo[second]
            img = imread(FRAMES / f"{name}.jpg")
            for entry, said in m(img, {k: p for k, p in pics.items() if k}).items():
                answers[name, entry] = said
            answers[name, "tall"] = any(tall(b["box"]) for b in lab["boxes"] if b["cls"] in ("helmet", "no_helmet")) or tallest_head(img, m.detect, m.pose, m.limits[PERSON]) > TOO_TALL
        print(film, "done", flush=True)
    steps = {s: count(frames, answers, s) for s in STEPS}
    stored = json.loads((RESULTS / "fourth_version.json").read_text(encoding="utf-8"))["entries"][VERSION]
    if any(steps["as_tested"][k] != stored[k] for k in ("found", "wearers_called", "calls_that_fit_nobody")):
        raise SystemExit(f"the first row does not repeat the stored result: {steps['as_tested']}")
    by_label = sum(any(tall(b["box"]) for b in lab["boxes"] if b["cls"] in ("helmet", "no_helmet")) for _, lab in frames)
    write_result("fourth_recounted.json", {"what": "the fourth version on the frames of its test, counted in the way of the fifth version's test, one change after the other", "steps": STEPS,
                                           "frames_with_a_tall_head": {"by_the_label": by_label, "by_the_label_or_the_finder": sum(bool(answers[r["name"], "tall"]) for r, _ in frames)}, "counts": steps})
    print(json.dumps(steps, indent=1))


if __name__ == "__main__":
    main()

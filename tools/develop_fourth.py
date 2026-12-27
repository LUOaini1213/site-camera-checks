"""The new finder with the old second step on the used films Malta and 35: development, not a test.

    python -m tools.develop_fourth          # results/finder_dev_4.json

The limits of the new finder were chosen on these same frames before (docs/design.md, "Fourth version"). This program shows that the code of
the repository gives the same counts, once with 32-bit numbers, as in the trial, and once in the number format of the program.
"""
from __future__ import annotations

import sys

import numpy as np

from sitecam.config import PERSON, POSE_POINT
from sitecam.finder import FACE, SHOULDERS, Pose, heads, sure_people
from sitecam.label_store import LabelStore
from sitecam.paths import FRAMES, LABELS
from sitecam.scoring import person_calls
from tools.common import imread, manifest, write_result
from tools.eval_fourth import RUNTIME, Methods, run, tables, tally

SETS = {"Malta": "3a", "film 35": "3b"}


def without_shoulders(pose: Pose) -> Pose:
    """The same points, but shoulders of people without a sure face point do not count."""
    p = pose.points.copy()
    p[(p[:, FACE, 2] < POSE_POINT).all(1), SHOULDERS, 2] = 0
    return Pose(pose.people, p)


def where_the_heads_come_from(frames, m: Methods) -> dict:
    """Heads per source, and the counts if nobody were judged from behind."""
    n, calls = {"detector": 0, "points": 0, "of_these_from_the_shoulders": 0, "no_head": 0}, []
    for row, label in frames:
        img = imread(FRAMES / f"{row['name']}.jpg")
        det, pose = m.detect(img, conf=.05), m.pose(img)
        people = sure_people(det, pose, m.limits[PERSON])
        both, front = heads(people.boxes, det, pose), heads(people.boxes, det, without_shoulders(pose))
        n["detector"] += sum(p.box is not None and p.score > 0 for p in both)
        n["points"] += sum(p.box is not None and p.score == 0 for p in both)
        n["of_these_from_the_shoulders"] += sum(a.box is not None and b.box is None for a, b in zip(both, front))
        n["no_head"] += sum(p.box is None for p in both)
        calls.append(person_calls(label, people, [{"helmet": p.status} for p in m.old.judge(img, front)], "helmet"))
    return n | {"without_the_shoulders": tally([r for r, _ in frames], calls)}


def main() -> None:
    out = {"what": "development, not a test: the limits of the new finder were chosen on these frames", "second_step": "of the third version, unchanged"}
    for name, exact in (("32_bit", True), ("number_format_of_the_program", False)):
        m = Methods.load(sys.argv[1] if len(sys.argv) > 1 else RUNTIME, exact, new=False)
        out[name] = {}
        for title, test in SETS.items():
            frames = LabelStore(LABELS / "ai_draft", manifest(test)).usable()
            rows, calls, _ = run(frames, m)
            out[name][title] = tables(rows, calls) | {"heads": where_the_heads_come_from(frames, m)}
            for e, t in out[name][title].items():
                print(name, title, e, t, flush=True)
    write_result("finder_dev_4.json", out)


if __name__ == "__main__":
    np.seterr(all="raise")
    main()

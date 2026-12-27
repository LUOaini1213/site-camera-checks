"""Tools on small made-up inputs."""
import json

import numpy as np
import pytest

from sitecam.associate import MISSING, OK
from sitecam.baseline import best_limit, helmet_colour_share
from sitecam.config import HELMET, NO_HELMET, NO_VEST, PERSON, VEST
from sitecam.detector import Detections
from sitecam.metrics import Matched
from sitecam.paths import DATA
from tools.bench_speed import summary
from tools.check_split import fingerprint, nearest
from tools.common import refuse_probe
from tools.eval_site_frames import score
from tools.eval_validation import class_rows
from tools.fetch_data import items
from tools.pick_frames import choose, far_enough
from tools.survey_person_height import summarise


def rows(films=("01", "02", "03"), n=400, tall=lambda s: s % 2 == 0):
    return [{"film": f, "second": f"{s}.000", "tallest_px": 200 if tall(s) else 0} for f in films for s in range(n)]


def test_choose_frames():
    a = choose(rows())
    assert a == choose(rows()) and a != choose(rows(), seed=1)
    assert len(a) == 115 and [r["reserve"] for r in a] == [False] * 100 + [True] * 15
    assert len({r["name"] for r in a}) == 115
    main = a[:100]
    by_person = [r for r in main if r["drawn_from"] == "person"]
    assert len(by_person) == 80 and all(r["second"] % 2 == 0 for r in by_person + a[100:])
    per_film = sorted(sum(r["film"] == f for r in by_person) for f in ("01", "02", "03"))
    assert per_film == [26, 27, 27]
    for f in ("01", "02", "03"):
        s = sorted(r["second"] for r in a if r["film"] == f)
        assert min(b - x for x, b in zip(s, s[1:])) >= 3


def test_unfiltered_frames_come_from_all_seconds():
    # nobody tall in 9 of 10 seconds: about 18 of the 20 unfiltered frames must be such seconds
    a = choose(rows(n=2000, tall=lambda s: s % 10 == 0))
    assert sum(r["second"] % 10 != 0 for r in a if r["drawn_from"] == "any") >= 14
    with pytest.raises(ValueError):
        choose(rows(n=20))


def test_order_is_mixed():
    a = choose(rows())[:50]
    assert 3 <= sum(r["drawn_from"] == "any" for r in a) <= 17 and len({r["film"] for r in a[:10]}) > 1


def test_far_enough():
    assert not far_enough([("01", 10)], "01", 12.9) and far_enough([("01", 10)], "01", 13) and far_enough([("01", 10)], "02", 10)


def test_real_frame_list_follows_the_design():
    m = json.loads((DATA / "frames_manifest.json").read_text(encoding="utf-8"))["frames"]
    main = [r for r in m if not r["reserve"]]
    assert len(main) == 100 and len(m) == 115 and sum(r["drawn_from"] == "any" for r in main) == 20


def test_survey_summary():
    s = summarise("7", [[100, 130], [], [119.9]])
    assert (s["sampled_frames"], s["frames_with_person"], s["persons"]) == (3, 2, 3)
    assert (s["frames_with_person_ge_120px"], s["persons_ge_120px"], s["median_height_px"]) == (1, 1, 120)


def test_colour_rule():
    img = np.full((200, 100, 3), 60, np.uint8)
    person = [0, 0, 100, 200]                                  # head area: rows 0-20, columns 25-75
    assert helmet_colour_share(img, person) == 0
    img[:10, 25:75] = 255                                      # white in the upper half of it
    assert helmet_colour_share(img, person) == pytest.approx(.5)
    img[:, :] = (0, 200, 60)                                   # leaf green is not a helmet colour
    assert helmet_colour_share(img, person) == 0
    img[:, :] = (0, 140, 255)                                  # orange
    assert helmet_colour_share(img, person) == 1


def test_best_limit():
    # helmets .8 .6 .3, bare .4 .1: at .6 -> 2/3 and 2/2 -> .8333; at .3 -> 3/3 and 1/2 -> .75
    assert best_limit([.8, .6, .3, .4, .1], [1, 1, 1, 0, 0]) == (.6, pytest.approx(5 / 6))


def test_class_rows():
    m = Matched(np.array([.9, .8, .6]), np.array([True, True, False]), 4)
    r = class_rows({0: [m]})["helmet"]
    # 2 right, 0 wrong, 2 missed at the limit .8; AP: recall 0-.50 at precision 1 -> 51/101
    assert (r["labelled"], r["limit"], r["precision"], r["recall"]) == (4, .8, 1.0, .5)
    assert r["ap50"] == pytest.approx(51 / 101, abs=1e-4)


def test_score_puts_the_pieces_together():
    p, head = [100, 0, 140, 200], [110, 0, 130, 20]
    lab = {"boxes": [{"id": 1, "cls": "person", "box": p, "person": None},
                     {"id": 2, "cls": "no_helmet", "box": head, "person": 1}]}
    det = Detections(np.array([p, head], float), np.array([.9, .8]), np.array([PERSON, NO_HELMET]))
    limits = dict.fromkeys([PERSON, HELMET, NO_HELMET, VEST, NO_VEST], .5)
    frames = [({"film": "16", "second": i * 10.0, "drawn_from": "any" if i < 5 else "person"}, lab) for i in range(25)]
    out = score(frames, [det] * 25, limits, [[OK]] * 25)
    main = out["all"]["missing_helmet_per_person"]
    assert (main["right"], main["wrong"], main["missed"], main["precision"], main["recall"]) == (25, 0, 0, 1, 1)
    assert main["range95"] == {"precision": [1, 1], "recall": [1, 1]}
    assert out["all"]["simple_colour_rule"]["missed"] == 25 and out["all"]["simple_never_alert"]["recall"] == 0
    assert out["drawn_from_all_seconds"]["frames"] == 5
    assert "precision" not in out["drawn_from_all_seconds"]["missing_helmet_per_person"]
    assert out["all"]["boxes"]["Person"]["recall"] == 1
    worse = score(frames, [det] * 25, limits, [[MISSING]] * 25)
    assert worse["all"]["simple_colour_rule"]["right"] == 25


def test_speed_summary():
    # 4 pictures in 400 ms -> 10 per second, although the median is 50 ms
    assert summary([50, 50, 50, 250]) == {"frames": 4, "median_ms": 50, "p95_ms": 220, "frames_per_second": 10}


def test_probe_models_cannot_reach_the_results():
    for name in ("probe8", "models/plumbing.onnx"):
        with pytest.raises(SystemExit):
            refuse_probe(name)
    refuse_probe("ppe_y11n_640")


def test_sources_are_complete():
    src = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    for _dest, s in items(src):
        assert s["url"].startswith("https://") and len(s["sha256"]) == 64 and s["bytes"] > 0 and s["licence"]
    assert all(v["author"] and v["page"].startswith("https://commons.wikimedia.org/wiki/File:") and v["licence"].startswith(("CC BY", "Public domain"))
               and " NC" not in v["licence"] and " ND" not in v["licence"] for v in src["videos"])
    assert {v["test"] for v in src["videos"] if v.get("round") == 3} == {"A", "B"}
    assert len([v for v in src["videos"] if v.get("round") == 4]) == 6 and len({v["film"] for v in src["videos"]}) == len(src["videos"])


def test_near_repeats_are_found():
    rng = np.random.default_rng(0)
    a, b = (np.kron(rng.integers(0, 255, (16, 17)), np.ones((8, 8))).astype(np.uint8) for _ in range(2))
    changed = a.copy()
    changed[40:48, 40:48] = 255 - changed[40:48, 40:48]        # one patch differs: at most 2 answers change
    d = nearest(np.array([fingerprint(changed), fingerprint(b)]), np.array([fingerprint(a)]))
    assert d[0] <= 2 and d[1] > 80

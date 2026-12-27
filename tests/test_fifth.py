"""The fifth version on made-up input: one person per head, too close, not a head, and how the changes were judged."""
import json

import numpy as np
import pytest

from sitecam import finder as f
from sitecam.associate import MISSING, OK, UNKNOWN, Part
from sitecam.config import NO_HELMET, PERSON, POSE_PERSON
from sitecam.detector import Detections
from sitecam.headcheck import NOT_A_HEAD, TOO_CLOSE, HeadCheck, whole_height
from sitecam.paths import RESULTS
from sitecam.pipeline import Pipeline
from sitecam.tracker import PersonTracker
from tools import develop_fifth as d


def people(*rows):
    return Detections(np.array([b for b, _ in rows], float).reshape(-1, 4), np.array([s for _, s in rows], float), np.full(len(rows), PERSON))


# ---- one person per head
def test_people_with_the_same_head_are_one():
    p = people(([0, 0, 900, 900], .6), ([100, 0, 1000, 900], .8), ([0, 0, 900, 900], .7), ([2000, 0, 2100, 300], .5))
    face, beside, elsewhere = [400, 100, 600, 350], [500, 100, 700, 350], [2010, 0, 2050, 50]              # the first two overlap by a third
    out = f.one_per_head(p, [face, beside, None, elsewhere])
    assert out.scores.tolist() == [.8, .7, .5] and out.boxes[0, 0] == 100                                   # nobody is dropped for having no head
    apart = [540, 100, 740, 350]                                                                            # overlap 0.18
    assert len(f.one_per_head(p, [face, apart, None, elsewhere]).boxes) == 4


def test_the_finder_does_it_before_tracking_only_when_asked():
    points = np.zeros((2, 17, 3))
    points[0, :5], points[1, :5] = (500, 300, .9), (520, 300, .9)
    pose = f.Pose(people(([0, 0, 900, 900], .8), ([400, 0, 1300, 900], .6)), points)
    nothing = people()
    assert len(f.WideFinder(lambda frame: pose, .5).people(None, nothing).boxes) == 2
    out = f.WideFinder(lambda frame: pose, .5, one=True).people(None, nothing)
    assert out.scores.tolist() == [.8]


# ---- the second step
def bright(**k):
    """Two numbers per cut-out: brightness for the hat, share of white for "head"."""
    return HeadCheck(lambda cuts: np.array([[c.mean() / 255, float((c > 250).mean())] for c in cuts]), [20., 0.], -10., .5, **k)


FRAME = np.full((1080, 1920, 3), 200, np.uint8)
FRAME[:, 1000:] = 255


def test_a_head_that_fills_the_picture_is_too_close():
    c = bright(too_tall=.15)
    tall, small = [100, 100, 220, 263], [100, 100, 220, 261]                                                # 163 and 161 px of 1080
    assert c.look(FRAME, [tall, small]) == [(None, TOO_CLOSE), (pytest.approx(1, abs=.01), "")]
    assert whole_height([0, 0, 120, 60]) == 160                                                             # the shell of a helmet counts as a whole head
    assert c.look(FRAME[:540, :960], [[100, 100, 160, 182]])[0][1] == TOO_CLOSE                             # half the picture, half the size
    assert bright().look(FRAME, [tall])[0][1] == ""                                                         # version 4 judges every head


def test_not_a_head_is_no_judgement():
    c = bright(head=([0., 20.], -10., .5))                                                                  # only pure white is a head here
    assert [w for _, w in c.look(FRAME, [[100, 100, 140, 150], [1500, 100, 1540, 150]])] == [NOT_A_HEAD, ""]
    out = c.judge(FRAME, [Part(OK, .9, [100, 100, 140, 150]), Part(OK, .9, [1500, 100, 1540, 150]), Part()])
    assert [(p.status, p.why) for p in out] == [(UNKNOWN, NOT_A_HEAD), (MISSING, ""), (UNKNOWN, "")]


def test_the_file_of_the_second_step_switches_the_changes_on(tmp_path, monkeypatch):
    import sitecam.headcheck as h
    monkeypatch.setattr(h, "Features", lambda *a: None)
    old = {"weights": [1], "offset": 0, "limit": .3}
    (tmp_path / "4.json").write_text(json.dumps(old))
    (tmp_path / "5.json").write_text(json.dumps(old | {"head_weights": [2], "head_offset": 1, "head_limit": .5, "too_tall": .15, "one_per_person": True}))
    four, five = HeadCheck.load(tmp_path / "4.json", "x"), HeadCheck.load(tmp_path / "5.json", "x")
    assert (four.head, four.too_tall, four.one_per_person) == (None, None, False)
    assert five.head[0].tolist() == [2] and five.head[1:] == (1, .5) and five.too_tall == .15 and five.one_per_person


# ---- in the running program
def play(box, check, n=25):
    det = Detections(np.array([[box[0] - 60, box[1], box[2] + 60, 1000], box], float), np.array([.9, .9]), np.array([PERSON, NO_HELMET]))
    empty = f.Pose(people(), np.zeros((0, 17, 3)))
    calls = []
    real = check.features
    check.features = lambda cuts: calls.append(len(cuts)) or real(cuts)
    p = Pipeline(lambda frame: det, PersonTracker(high=POSE_PERSON), {PERSON: .5}, "t", "t", headcheck=check, finder=f.WideFinder(lambda frame: empty, .5, check.one_per_person))
    return p, [a for i in range(n) for a in p.process(i / 5, FRAME)], sum(calls)


def test_too_close_raises_nothing_and_is_shown():
    p, alerts, calls = play([1400, 100, 1600, 350], bright(too_tall=.15))
    assert alerts == [] and p.too_close == 1 and calls == 0
    p, alerts, _ = play([1400, 100, 1500, 220], bright(too_tall=.15))
    assert len(alerts) == 1 and p.too_close == 0


def test_a_thing_is_looked_at_once_per_second_and_never_reported():
    p, alerts, calls = play([300, 100, 340, 150], bright(head=([0., 20.], -10., .5)))
    assert alerts == [] and calls == 5                                                                      # 25 pictures, 5 seconds
    p.process(5.0, FRAME, session=1)
    assert len(p.looked) == 1                                                                               # the old tracks are forgotten after a break


# ---- how the changes were judged
def test_places():
    assert [d.place(x) for x in ("09", "35a", "malta2", "bam")] == ["london", "london", "malta", "bam"] and len(d.GROUPS) == 14


def test_every_place_weighs_the_same_up_to_three_times():
    places, bare = np.array(["a"] * 6 + ["b"] * 2 + ["a"] * 9 + ["c"]), np.array([True] * 8 + [False] * 10)
    w = d.even_weights(places, bare) / 3
    assert w[:8].tolist() == pytest.approx([4 / 6] * 6 + [2] * 2) and w[8:].tolist() == pytest.approx([5 / 9] * 9 + [3])         # 5 would be even; 3 is the most


def test_nobody_is_judged_by_a_classifier_that_has_seen_the_film_or_the_place():
    seen = d.left_out(lambda ok: {x for x in ("09", "11", "35a", "malta1", "malta2", "bam") if ok(x)})
    assert seen["film", "09"] == {"11", "35a", "malta1", "malta2", "bam"} and seen["place", "09"] == {"malta1", "malta2", "bam"} == seen["place", "35"]
    assert seen["film", "malta"] == seen["place", "malta"] == {"09", "11", "35a", "bam"} and len(seen) == 28


def row(kind, group="bam", tall=False):
    return {"kind": kind, "group": group, "tall": tall}


def test_counts_with_and_without_heads_that_are_too_tall():
    rows = [row("bare"), row("bare", tall=True), row("worn"), row("worn"), row("nobody"), row("nobody", "35")]
    t = d.count(rows, np.array([.9, .9, .9, np.nan, .9, .1]), .5, dict.fromkeys(d.GROUPS, 10))
    assert t["bam"] == {"heads_without": 2, "found": 2, "helmet_wearers": 2, "wearers_judged": 1, "wearers_called": 1, "calls_that_fit_nobody": 1, "frames": 10}
    assert d.count(rows, np.array([.9] * 6), .5, dict.fromkeys(d.GROUPS, 10), scope=True)["bam"]["heads_without"] == 1
    assert d.total(t)["frames"] == 140 and d.total(t, ("bam",))["found"] == 2


def test_the_limit_must_hold_by_film_and_by_place():
    rows = [row("worn")] * 20 + [row("bare")]
    film, place = np.array([.3] + [.1] * 19 + [.9]), np.array([.7, .6] + [.1] * 18 + [.9])
    assert d.lowest(rows, {"film": film, "place": film}) == .11 and d.lowest(rows, {"film": film, "place": place}) == .61      # one of 20 may be called


def test_rule_for_the_changes():
    now = lambda **k: {"heads_without": 500, "found": 400, "wearers_called": 40, "wearers_judged": 1000, "calls_that_fit_nobody": 50, "frames": 500} | k
    ok = lambda change, a, b=None: d.helps({"film": a, "place": b or a}, {"film": now(), "place": now()}, change)["adopted"]
    assert ok("x", now(calls_that_fit_nobody=45)) and not ok("x", now(calls_that_fit_nobody=46)) and not ok("x", now(calls_that_fit_nobody=10, wearers_called=41))
    assert ok("x", now(calls_that_fit_nobody=45, found=395)) and not ok("x", now(calls_that_fit_nobody=45, found=394))
    assert not ok("x", now(calls_that_fit_nobody=45), now(calls_that_fit_nobody=50))                        # both ways must hold
    assert ok("more_people", now(found=405, calls_that_fit_nobody=54)) and not ok("more_people", now(found=405, calls_that_fit_nobody=55))
    assert not ok("more_people", now(found=404)) and not ok("more_people", now(found=420, wearers_called=51))


def test_additional_copies_are_dark_and_tiny():
    img = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)
    dark, tiny = d.two_more(img, [100, 100, 160, 180], np.random.default_rng(1), public=False)
    plain = d.cut(img, [100, 100, 160, 180])
    assert dark.shape == tiny.shape == (224, 224, 3) and .2 < dark.mean() / plain.mean() < .65
    assert np.abs(np.diff(tiny.astype(int), axis=1)).mean() < .5 * np.abs(np.diff(plain.astype(int), axis=1)).mean()
    grey = [np.ptp(d.two_more(img, [100, 100, 160, 180], np.random.default_rng(i), False)[0].astype(int), axis=2).max() for i in range(20)]
    assert 4 <= sum(g == 0 for g in grey) <= 16


# ---- the stored development result
def test_stored_result_of_the_fifth_version_fits_the_fourth():
    r, four = (json.loads((RESULTS / n).read_text(encoding="utf-8")) for n in ("fifth_dev.json", "fourth_version.json"))
    assert "not a test" in r["what"] and sum(r["groups"].values()) == 494
    for g in d.NEWER:                                                                                       # "before" on the newer films is what was scored
        a, b = r["before"]["film"][g], four["per_film"]["version_4"][g]
        assert (a["found"], a["heads_without"], a["wearers_called"], a["helmet_wearers"], a["calls_that_fit_nobody"]) == (
            b["found"], b["heads_without"], b["wearers_called"], b["helmet_wearers"], b["calls_that_fit_nobody"])
    dev = json.loads((RESULTS / "headcheck_dev_4.json").read_text(encoding="utf-8"))["new_second_step"]
    for g in set(d.GROUPS) - set(d.NEWER):
        assert (r["before"]["film"][g]["found"], r["before"]["film"][g]["wearers_called"]) == (dev[g]["right"], dev[g]["wearers_called"])
    assert not any(r["second_steps"][h]["allowed_by_the_first_rule"] for h in "abc")                        # said openly in docs/design.md
    v = r["version_5"]
    for way in ("film", "place"):
        t = d.total(v["tables"][way]["all_heads"])
        assert t["wearers_called"] <= .05 * t["wearers_judged"]
    assert v["changes"] == [c for c, x in r["changes"].items() if x["rule"]["adopted"]]

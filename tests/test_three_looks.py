"""Three looks at a person and the drawing of the fifth test's frames, with made-up pictures and networks. No film is opened."""
import json
import re

import cv2
import numpy as np
import pytest

from sitecam.associate import MISSING, OK
from sitecam.config import HOLD_S, JUDGE_EVERY_S, MIN_VOTES, NO_HELMET, PERSON, POSE_PERSON, PROCESS_FPS
from sitecam.detector import Detections
from sitecam.finder import Pose, WideFinder
from sitecam.rules import VoteRule
from sitecam.tracker import PersonTracker
from tools import draw_frames_5 as draw
from tools import looks_round as lr
from tools import three_looks as t

NAN = float("nan")


# ---- which pictures
def test_the_looks_fit_the_program():
    assert t.BEFORE[0] / PROCESS_FPS == -JUDGE_EVERY_S and t.AFTER[0] / PROCESS_FPS == JUDGE_EVERY_S and 2 * t.SPAN / PROCESS_FPS <= HOLD_S and MIN_VOTES == 3


def test_places_at_the_start_of_a_film():
    assert t.places(27.027) == t.places(1) == list(range(-5, 6))
    assert t.places(0) == [0, 1, 2, 3, 4, 5] and t.places(.4) == [-2, -1, 0, 1, 2, 3, 4, 5]


def chosen(seconds, fps, length=60.0):
    """What the select expression of ffmpeg picks, worked out in Python."""
    text = re.search(r"select='(.*?)'", " ".join(t.command("x", seconds, False, t.on_canvas(1920, 1080))))[1]
    names = {"floor": np.floor, "between": lambda x, a, b: float(a <= x <= b), "gt": lambda a, b: float(a > b), "isnan": lambda x: float(np.isnan(x))}
    prev, out = NAN, []
    for i in range(int(length * fps)):
        now = i / fps
        if eval(text, {"__builtins__": {}}, names | {"t": now, "prev_selected_t": prev}) > 0:
            out.append(now)
            prev = now
    return out


@pytest.mark.parametrize("fps", [24, 25, 29.97, 60])
def test_every_place_gives_one_picture_and_the_middle_one_is_the_labelled_frame(fps):
    seconds = [0, 5, 27.027]
    times, at = chosen(seconds, fps), 0
    assert len(times) == sum(len(t.places(s)) for s in seconds)
    for s in seconds:
        mine = dict(zip(t.places(s), times[at:]))
        at += len(t.places(s))
        first = next(i / fps for i in range(10**6) if i / fps >= s - .01)     # what the drawing tools take
        assert mine[0] == pytest.approx(first, abs=1e-9)
        assert all(0 <= x - (s - .01 + k / 5) < 1 / fps + .001 for k, x in mine.items() if s - .01 + k / 5 >= 0)


def test_narrow_pixels_are_stretched_and_other_shapes_padded():
    assert t.on_canvas(720 * 64 / 45, 576).startswith("scale=1920:1080:") and t.on_canvas(1440, 1080).startswith("scale=1440:1080:") and t.on_canvas(1280, 720).startswith("scale=1920:1080:")


def test_labelled_frames_must_not_share_pictures():
    with pytest.raises(ValueError):
        next(t.film_pictures("x", [10, 12]))


def grey(v):
    return np.full((t.FRAME_H, t.FRAME_W, 3), v, np.uint8)


def test_everything_behind_a_cut_is_dropped():
    pics = {-3: grey(100), -2: grey(150), -1: grey(150), 0: grey(155), 1: grey(160), 2: grey(181), 3: grey(181)}
    assert list(t.without_cuts(pics)) == [-2, -1, 0, 1]                        # 50 and 21 grey levels are cuts, 5 is not; nothing comes back behind a cut
    assert list(t.without_cuts({0: grey(1), 1: grey(21)})) == [0, 1]


# ---- who is who
def scene(x_of, head=True):
    """One person 100 px wide who stands at x_of(k), with a head box of the detector; k counts the pictures."""
    state = {"k": -1}

    def detect(img):
        state["k"] += 1
        x = x_of(state["k"])
        if x is None:
            return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
        rows = [(PERSON, [x, 100, x + 100, 500])] + ([(NO_HELMET, [x + 30, 100, x + 70, 150])] if head is True or head(state["k"]) else [])
        return Detections(np.array([b for _, b in rows], float), np.full(len(rows), .9), np.array([c for c, _ in rows]))
    return detect


NOBODY = Pose(Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)), np.zeros((0, 17, 3)))


def tracks(detect, places=range(-5, 6)):
    return t.follow({k: grey(0) for k in places}, detect, WideFinder(lambda img: NOBODY, .5, one=True), PersonTracker(high=POSE_PERSON))


def test_the_other_looks_follow_the_person():
    got = t.other_looks([350, 100, 450, 500], tracks(scene(lambda k: 300 + 10 * k)))                        # the person walks 10 px per picture and is at 350 in the middle
    assert got["before"][0] == -5 and got["after"][0] == 5
    assert got["before"][1][0] == pytest.approx(330, abs=3) and got["after"][1][0] == pytest.approx(430, abs=6)
    assert t.other_looks([600, 100, 700, 500], tracks(scene(lambda k: 300 + 10 * k))) == {}                 # somebody else


def test_a_nearer_picture_is_taken_when_the_head_is_missing_and_none_when_it_is_missing_everywhere():
    got = t.other_looks([350, 100, 450, 500], tracks(scene(lambda k: 350, head=lambda k: k not in (0, 1, 8, 9, 10))))
    assert got["before"][0] == -3 and "after" not in got
    assert t.other_looks([350, 100, 450, 500], tracks(scene(lambda k: 350), places=[0])) == {}              # a cut on both sides


def test_heads_that_are_too_small_or_too_tall_are_not_judged():
    assert not t.can_be_judged(None) and not t.can_be_judged([0, 0, 11, 11]) and t.can_be_judged([0, 0, 12, 12])
    assert t.can_be_judged([0, 0, 120, 161]) and not t.can_be_judged([0, 0, 120, 163])
    body, good = [300, 100, 400, 500], [330, 100, 370, 150]
    tracks = {-5: {"a": (body, [330, 100, 340, 112])}, -4: {"a": (body, good)}, 0: {"a": (body, good)}, 5: {"a": (body, [200, 0, 400, 300])}, 4: {"a": (body, None)}}
    assert t.other_looks(body, tracks) == {"before": (-4, good)}               # too small at -5, too tall at 5, no head at 4


# ---- decision
@pytest.mark.parametrize("scores, called", [([.9, .9, .1], True), ([.9, .1, .1], False), ([.9, .1], False), ([.9, .6], True), ([.9], True), ([.1], False), ([.9, NAN, .7], True),
                                            ([.9, .9, .1, .1], False), ([.9, .9, .9, .1], True), ([], False), ([NAN], False)])
def test_more_than_half_of_the_judgements_decide_as_in_the_program(scores, called):
    assert (t.together(scores) >= .5) == called
    if len(scores) >= 3 and NAN not in scores:                                                              # the same looks, one second apart, in the rule of the program
        rule = VoteRule(hold_s=len(scores) - 1)
        said = [rule.update(float(i), "p", "helmet", MISSING if s >= .5 else OK) for i, s in enumerate(scores)]
        assert bool(said[-1]) == called


def judge(limit_of):
    return type("M", (), {"predict_proba": lambda self, x: np.stack([1 - limit_of(x), limit_of(x)], 1)})()


def test_other_looks_are_judged_by_the_classifier_of_the_place_and_things_do_not_count():
    rows = [{"group": "bam"}, {"group": "malta"}, {"group": "bam"}]
    looks = [(0, "before", -5, b""), (0, "after", 5, b""), (1, "after", 5, b"")]
    x = np.array([[.9, 1.], [.8, 0.], [.7, 1.]])                                                            # score, "is a head"
    models = {("place", g): judge(lambda x, g=g: x[:, 0] if g == "bam" else x[:, 0] / 10) for g in lr.GROUPS}
    a_head = {("place", g): judge(lambda x: x[:, 1]) for g in lr.GROUPS}
    s, n = lr.with_other_looks(rows, np.array([.2, .6, NAN]), looks, x, models, a_head, "place")
    assert n.tolist() == [2, 2, 0] and s[:2] == pytest.approx([.2, .07]) and np.isnan(s[2])


def test_the_winner_is_picked_as_written_down():
    s = lambda c, m: {"wearers_called": c, "mean_share_of_wearers_called_per_place": m}
    sums = {"version_5+D": s(30, .05), "A+D": s(29, .06), "B+D": s(28, .07), "A+B+D": s(27, .05)}
    assert lr.pick([], sums) == "version_5" and lr.pick(["version_5+D", "B+D"], sums) == "version_5+D"      # two calls apart: the lower mean
    assert lr.pick(list(sums), sums) == "A+B+D" and lr.pick(["A+D", "B+D"], sums) == "A+D"
    assert lr.pick(["version_5+D", "A+D"], sums | {"A+D": s(29, .05)}) == "version_5+D"                    # all equal: the simpler one


def test_pairs_in_order():
    rows = [{"group": g, "kind": k} for g, k in (("bam", "bare"), ("bam", "worn"), ("malta", "bare"), ("malta", "worn"), ("malta", "worn"), ("barn", "bare"))]
    assert lr.in_order(rows, np.array([.9, .1, .5, .7, .2, .9])) == pytest.approx((1 + .5) / 2)


# ---- drawing without looking
def test_a_second_is_passed_over_for_what_a_program_can_see():
    asked = []
    tall = lambda s: asked.append(s) or s in (7, 8)
    rows = draw.choose(400, {105, 106}, tall)
    first = [r for r in rows if not r["reserve"]]
    assert len(first) == 20 and len(rows) == 40 and all(b["second"] - a["second"] >= 3 for a, b in zip(first, first[1:]))
    assert first[0] | {"second": 5} == {"second": 5, "slot": 5, "moved_by": 0, "moved_because": [], "reserve": False} and 7 not in [r["second"] for r in rows]
    moved = next(r for r in rows if r["slot"] == 105)
    assert moved["second"] == 107 and moved["moved_because"] == ["fade"] and 105 not in asked
    rows = draw.choose(400, set(), lambda s: s in (5, 6))
    assert rows[0]["second"] == 7 and rows[0]["moved_because"] == [draw.TALL]
    assert min(r["second"] for r in draw.choose(80, set(), lambda s: False)) >= 2                          # the looks need a second on both sides


def test_a_film_that_gives_too_few_frames_stops_and_a_short_one_has_fewer_reserves():
    with pytest.raises(ValueError):
        draw.choose(400, set(range(200, 400)) | set(range(0, 160)), lambda s: False)
    rows = draw.choose(100, set(), lambda s: False)
    assert sum(not r["reserve"] for r in rows) == 20 and sum(r["reserve"] for r in rows) < 20


def test_the_finder_only_says_how_tall_the_tallest_head_is():
    det = lambda h: Detections(np.array([[100, 100, 400, 1000], [150, 100, 150 + h * .75, 100 + h]], float), np.full(2, .9), np.array([PERSON, NO_HELMET]))
    img = grey(0)
    assert draw.tallest_head(img, lambda i: det(200), lambda i: NOBODY, .5) == pytest.approx(200 / 1080)
    assert draw.tallest_head(img, lambda i: Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)), lambda i: NOBODY, .5) == 0


def test_a_film_is_drawn_with_its_neighbours(tmp_path, monkeypatch):
    monkeypatch.setattr(draw, "grey_copy", lambda f: np.zeros((400 * 5, 54, 96), np.uint8))

    def picture(file, second, out):
        out.write_bytes(cv2.imencode(".jpg", np.full((108, 192, 3), min(second, 250), np.uint8))[1].tobytes())
        return out
    monkeypatch.setattr(draw, "picture", picture)
    monkeypatch.setattr(draw, "tallest_head", lambda img, *a: .2 if abs(int(img[0, 0, 0]) - 25) < 1 else .1)
    monkeypatch.setattr(draw, "film_pictures", lambda file, seconds: ((s, {k: np.zeros((8, 8, 3), np.uint8) for k in range(-5, 6)}) for s in seconds))
    rows, notes = draw.draw_film({"film": "new", "file": "new.webm", "seconds": 400.0, "width": 1280, "height": 720}, None, None, .5, tmp_path)
    assert len(rows) == 40 and rows[1]["second"] == 26 and rows[1]["moved_because"] == [draw.TALL] and notes[draw.TALL] == 1 and notes["moved"] == 1
    assert set(rows[0]["looks"]) == {str(k) for k in range(-5, 6) if k} and rows[0]["looks"]["-5"] == draw.sha(tmp_path / "looks" / f"{rows[0]['name']}_-5.jpg")
    assert not list((tmp_path / "tried").glob("*")) and len(list(tmp_path.glob("*.jpg"))) == 40 and len(list((tmp_path / "looks").glob("*.jpg"))) == 400


def test_nothing_is_drawn_without_the_list_of_films(tmp_path, monkeypatch):
    monkeypatch.setattr(draw, "DATA", tmp_path)
    monkeypatch.setattr(draw, "gentle", lambda: None)
    (tmp_path / "sources.json").write_text(json.dumps({"videos": [{"film": "a", "file": "a.webm", "test": "5"}, {"film": "b", "file": "b.webm", "test": "4"}]}))
    assert [f["film"] for f in draw.films()] == ["a"]
    with pytest.raises(SystemExit, match="1 films"):
        draw.main()


# ---- the stored development results
def test_stored_results_of_the_last_round_fit_the_rule():
    from sitecam.paths import RESULTS
    r, v, s = (json.loads((RESULTS / n).read_text(encoding="utf-8")) for n in ("fifth_round_3.json", "version_5.json", "speed_condition.json"))
    good = [n for n in lr.VARIANTS if lr.helps(r["sums"][n], r["sums"]["version_5"])]
    assert good == r["qualifies_before_the_speed_is_measured"] and lr.pick(good, r["sums"]) == r["choice_before_the_speed_is_measured"] == "A+B+D"
    assert s["passed"] == (s["pictures_per_second"] >= 5) and s["version_5"] == ("with_the_larger_network" if s["passed"] else "with_the_small_network")
    assert s["model_sha256"] == v["with_the_larger_network"]["model_sha256"] and v["with_the_larger_network"]["training"] == "A+B"
    for c in (v["with_the_larger_network"], v["with_the_small_network"]):
        for way in ("place", "film"):
            t = lr.total(c["three_looks"][way])
            assert t["wearers_called"] <= c["aim"] * t["wearers_judged"]
    assert "not a test" in r["what"]


def test_stored_learning_curve():
    from sitecam.paths import RESULTS
    r = json.loads((RESULTS / "learning_curve.json").read_text(encoding="utf-8"))
    assert [len(r["draws"][str(k)]) for k in lr.SIZES] == [1, 6, 6, 6, 1] and r["mean"]["7"]["wearers_called"] == json.loads((RESULTS / "fifth_round_3.json").read_text(encoding="utf-8"))["sums"]["version_5"]["wearers_called"]

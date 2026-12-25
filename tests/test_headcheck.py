"""Second look at heads: cutting, scoring, voting and its place in the pipeline."""
import json

import numpy as np
import pytest

from sitecam.associate import MISSING, OK, UNKNOWN, Part
from sitecam.config import HELMET, NO_HELMET, PERSON
from sitecam.detector import Detections
from sitecam.events import FIELDS, EventStore
from sitecam.headcheck import HeadCheck, cut, head_size, head_square, to_input
from sitecam.pipeline import Pipeline
from sitecam.rules import VoteRule
from sitecam.tracker import PersonTracker


# ---- cutting
def test_shell_box_and_whole_head_box_of_the_same_head_give_nearly_the_same_square():
    shell, whole = [100, 50, 140, 74], [100, 50, 140, 103]             # 40 wide; 24 and 53 high
    assert head_size(shell) == 40 and head_size(whole) == pytest.approx(39.75, abs=.3)
    a, b = head_square(shell), head_square(whole)
    assert a == pytest.approx((84, 40, 72)) and b == pytest.approx(a, abs=.6)
    assert head_size([0, 0, 10, 40]) == 30                             # half hidden from the side: the height decides


def test_cut_shows_the_right_part_of_the_picture():
    img = np.zeros((200, 200, 3), np.uint8)
    img[50:103, 100:140] = 200                                         # the head
    c = cut(img, [100, 50, 140, 103], out=72)                          # square 84..156, 40..112 at its own size
    assert c.shape == (72, 72, 3)
    assert (c[10:63, 16:56] == 200).all() and (c[:9] == 0).all() and (c[:, :15] == 0).all() and (c[65:] == 0).all()


def test_cut_at_the_edge_repeats_the_edge_and_never_fails():
    img = np.full((100, 100, 3), 77, np.uint8)
    for box in ([0, 0, 20, 20], [90, 90, 130, 130], [98, 98, 99, 99], [-30, -30, 5, 5], [0, 95, 100, 100]):
        c = cut(img, box)
        assert c.shape == (224, 224, 3) and (c == 77).all()


def test_input_has_red_first_and_the_expected_scale():
    x = to_input([np.full((4, 4, 3), (0, 0, 255), np.uint8)])           # pure red in blue-green-red order
    assert x.shape == (1, 3, 4, 4) and x.dtype == np.float32
    assert x[0, :, 0, 0] == pytest.approx([(1 - .485) / .229, -.456 / .224, -.406 / .225])


# ---- scoring
class Bright:
    """Stands in for the network: one number, the brightness of the cut-out."""

    def __init__(self):
        self.calls = 0

    def __call__(self, cuts):
        self.calls += len(cuts)
        return np.array([[c.mean() / 255] for c in cuts])


def check(limit=.5):
    return HeadCheck(Bright(), [20.], -10., limit)                     # bright -> 1, dark -> 0


def test_scores_and_heads_too_small_to_judge():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:, 900:] = 255
    s = check().scores(img, [[1000, 300, 1040, 340], [100, 300, 140, 340], [1000, 300, 1011, 311], [1000, 300, 1012, 312]])
    assert s[0] > .99 and s[1] < .01 and s[2] is None and s[3] > .99    # 11 px is too small, 12 px is enough
    half = check().scores(img[:540, :960], [[930, 200, 936, 206], [930, 200, 935, 205]])
    assert half[0] is not None and half[1] is None                     # 6 px in a picture of half the height


def test_the_second_step_overrules_the_detector_but_does_not_invent_heads():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:, 900:] = 255
    bright, dark, tiny = [1000, 300, 1040, 340], [100, 300, 140, 340], [1000, 300, 1008, 308]
    out = check().judge(img, [Part(OK, .9, bright), Part(MISSING, .9, dark), Part(), Part(OK, .9, tiny)])
    assert [p.status for p in out] == [MISSING, OK, UNKNOWN, UNKNOWN]
    assert out[0].box == bright and out[0].score > .99 and out[1].score > .99 and out[2].box is None


def test_the_limit_itself_means_no_hard_hat():
    c = HeadCheck(lambda cuts: np.zeros((len(cuts), 1)), [1.], 0., .5)  # score exactly 0.5
    assert c.judge(np.zeros((1080, 1920, 3), np.uint8), [Part(OK, 1, [10, 10, 60, 60])])[0].status == MISSING


def test_nothing_to_judge_does_not_call_the_network():
    c = check()
    assert c.judge(np.zeros((1080, 1920, 3), np.uint8), []) == [] and c.features.calls == 0
    assert c.judge(np.zeros((1080, 1920, 3), np.uint8), [Part()])[0].status == UNKNOWN and c.features.calls == 0


def test_file_with_the_weights(tmp_path, monkeypatch):
    import sitecam.headcheck as h
    monkeypatch.setattr(h, "Features", lambda path, runtime, threads: (path, runtime))
    (tmp_path / "w.json").write_text(json.dumps({"weights": [1, 2], "offset": 3, "limit": .25}))
    c = HeadCheck.load(tmp_path / "w.json", "net.onnx", "openvino-CPU")
    assert c.weights.tolist() == [1, 2] and (c.offset, c.limit, c.features) == (3, .25, ("net.onnx", "openvino-CPU"))


# ---- voting
def votes(text, step=1.0, rule=None):
    """x = no hard hat, o = hard hat, ? = not judged; one judgement every `step` seconds -> times of the alerts"""
    r = rule or VoteRule()
    return [i * step for i, c in enumerate(text) if r.update(i * step, "p", "helmet", {"x": MISSING, "o": OK, "?": UNKNOWN}[c])]


def test_majority_of_the_last_three_seconds():
    assert votes("xxxx") == [3]                                        # not before 3 seconds have passed
    assert votes("xoxx") == [3] and votes("oxxx") == [3]               # 3 of 4
    assert votes("xoxo") == [] and votes("ooxx") == []                 # 2 of 4 is no majority
    assert votes("oooooxxx") == [7]                                    # old judgements are forgotten: o x x x at second 7


def test_unknown_is_no_judgement_and_three_are_needed():
    assert votes("x??x") == [] and votes("xx?x") == [3] and votes("????") == []


def test_alert_carries_start_and_number_of_votes():
    r = VoteRule()
    got = [r.update(t, "p", "helmet", s) for t, s in enumerate([MISSING, OK, MISSING, MISSING])][-1]
    assert (got.start, got.ts, got.frames, got.track, got.kind) == (0, 3, 3, "p", "helmet")


def test_again_only_after_ten_seconds_without_a_majority():
    assert votes("x" * 40) == [3]
    # the majority ends at second 5 (o o x x is none); 10 seconds later a new one may speak again
    assert votes("xxxx" + "o" * 5 + "xxxxxx") == [3]
    assert votes("xxxx" + "o" * 12 + "xxxx") == [3, 18]


def test_people_are_kept_apart_and_reset_forgets_them():
    r = VoteRule()
    for t in range(3):
        r.update(t, "a", "helmet", MISSING)
    assert r.update(3, "b", "helmet", MISSING) is None
    r.reset()
    assert r.update(3, "a", "helmet", MISSING) is None


def test_one_judgement_per_second():
    r = VoteRule()
    assert r.due(0, "a", "helmet")
    r.update(0, "a", "helmet", OK)
    assert not r.due(.8, "a", "helmet") and r.due(1.0, "a", "helmet") and r.due(.2, "b", "helmet")


# ---- in the pipeline
LIMITS = {PERSON: .5, HELMET: .5, NO_HELMET: .5}


class Scene:
    """One person who stands still; the detector always calls the head a helmet, except in the frames in `lost`."""

    def __init__(self, lost=()):
        self.i, self.lost = -1, lost

    def __call__(self, frame):
        self.i += 1
        rows = [(PERSON, .9, [500, 100, 660, 500])] + [(HELMET, .9, [560, 100, 600, 152])] * (self.i not in self.lost)
        return Detections(np.array([r[2] for r in rows], float), np.array([r[1] for r in rows]), np.array([r[0] for r in rows]))


def play(scene, value, n, store=None, headcheck=True, session=lambda i: 0):
    h = check() if headcheck else None
    p = Pipeline(scene, PersonTracker(high=.5), LIMITS, "test", "test", store, headcheck=h)
    frame = np.full((1080, 1920, 3), value, np.uint8)
    return p, h, [a for i in range(n) for a in p.process(i / 5, frame, session(i))]


def test_a_covering_that_the_detector_calls_a_helmet_is_reported_once(tmp_path):
    store = EventStore(tmp_path)
    p, h, alerts = play(Scene(), 255, 40, store)
    assert [a["ts"] for a in alerts] == [pytest.approx(3.0)] and alerts[0]["missing"] == "helmet" and alerts[0]["frames"] == 4
    assert h.features.calls == 8                                        # 8 seconds, one judgement each
    assert p.counts.every_frame["helmet"] == 8 and p.counts.tracked["helmet"] == 1
    assert play(Scene(), 255, 40, headcheck=False)[2] == []             # the detector alone says nothing


def test_events_never_say_what_covers_the_head(tmp_path):
    store = EventStore(tmp_path)
    play(Scene(), 255, 20, store)
    e = store.list()[0]
    assert set(e) == set(FIELDS) == {"id", "time_utc", "source", "stream_seconds", "missing", "missing_since_seconds", "person",
                                     "frames_seen_missing", "score", "picture", "verdict", "reviewed_utc", "note", "run"}
    assert e["missing"] == "helmet" and e["note"] == ""


def test_hard_hats_and_heads_that_were_not_found_raise_nothing():
    assert play(Scene(), 0, 40)[2] == []
    assert play(Scene(lost=range(100)), 255, 40)[2] == []


def test_a_break_in_the_stream_forgets_the_votes():
    assert play(Scene(), 255, 25, session=lambda i: int(i >= 12))[2] == []
    alerts = play(Scene(), 255, 30, session=lambda i: int(i >= 12))[2]
    assert [a["ts"] for a in alerts] == [pytest.approx(5.4)]


def test_a_break_forgets_the_votes_even_if_a_tracker_uses_the_same_name_again():
    class SameName:
        def reset(self):
            pass

        def update(self, boxes, scores, shape):
            return [("1", list(boxes[0]), .9)]
    p = Pipeline(Scene(), SameName(), LIMITS, "test", "test", headcheck=check())
    frame = np.full((1080, 1920, 3), 255, np.uint8)
    alerts = [a for i in range(30) for a in p.process(i / 5, frame, int(i >= 12))]
    assert [a["ts"] for a in alerts] == [pytest.approx(5.4)]

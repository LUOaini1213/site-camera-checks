"""Training and scoring of the fourth version on made-up input: no model file, no label and no picture of the new test is opened."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.config import HELMET, NO_HELMET, PERSON
from sitecam.detector import Detections
from sitecam.finder import Pose
from sitecam.headcheck import HeadCheck
from sitecam.paths import RESULTS
from tools import bench_program, check_sheet, develop_fourth
from tools import eval_fourth as e
from tools import export_pose as x
from tools import repair_fourth as fix
from tools import train_headcheck_4 as t
from tools.check_sheet import people_of_round_4


def person(i, x, head=None, who=1, tall=200):
    out = [{"id": i, "cls": "person", "box": [x, 0, x + 40, tall], "person": None, "who": who}]
    return out + ([{"id": i + 1, "cls": head, "box": [x + 10, 0, x + 30, 27], "person": i}] if head else [])


def label(*people, unusable=False):
    return {"boxes": [b for p in people for b in p], "unusable": unusable}


def row(film, second, reserve=False):
    return {"name": f"{film}_{second:04d}", "film": film, "second": second, "reserve": reserve}


# ---- cases and frames, from the labels alone
def test_cases_count_heads_and_people_per_film():
    frames = [(row("a", 0), label(person(1, 0, "no_helmet", 1), person(3, 100, "helmet", 2), person(5, 200, None, 3), person(7, 300, "no_helmet", 4, tall=79))),
              (row("a", 9), label(person(1, 0, "no_helmet", 1))), (row("b", 0), label(person(1, 0, "no_helmet", 1)))]
    assert e.cases(frames) == {"heads_without": 3, "people_without": 2, "helmet_wearers": 1, "people_with_helmet": 1}      # number 1 of film b is somebody else
    assert [p["head"] for p in e.judged(frames)] == [2, 4, 2, 2]


def test_enough_is_one_condition_with_four_numbers():
    good = {"heads_without": 30, "people_without": 12, "helmet_wearers": 60, "people_with_helmet": 15}
    assert e.enough(good) and not any(e.enough(good | {k: v - 1}) for k, v in good.items())


def many(film, n, start=1):
    """A frame with n bare and 2 n covered heads, everybody a different person"""
    return label(*(person(10 * i, 50 * i, "no_helmet" if i < n else "helmet", start + i) for i in range(3 * n)))


def test_additional_frames_count_only_when_the_first_give_too_few_cases():
    rows = [row("a", 0), row("a", 60), row("a", 30, True), row("a", 90, True)]
    rich = {"a_0000": many("a", 15), "a_0060": many("a", 15, 100), "a_0030": many("a", 1)}
    frames, more, missing = e.frames_to_score(rows, rich.get)
    assert [r["name"] for r, _ in frames] == ["a_0000", "a_0060"] and not more and missing == []
    poor = rich | {"a_0060": label(unusable=True)}
    frames, more, missing = e.frames_to_score(rows, poor.get)
    assert more and "1 of 2" in missing[0] and "too few cases" in missing[0]
    frames, more, missing = e.frames_to_score(rows, (poor | {"a_0090": many("a", 1, 200)}).get)
    assert more and missing == [] and [r["name"] for r, _ in frames] == ["a_0000", "a_0030", "a_0090"]        # the unusable one is left out


def test_nothing_is_counted_while_labels_are_missing():
    frames, more, missing = e.frames_to_score([row("a", 0), row("a", 60)], {"a_0000": many("a", 40)}.get)
    assert missing == ["labels of the first frames: 1 of 2"]
    assert e.frames_to_score([], {}.get)[2]


def test_a_call_about_a_boxed_person_who_is_too_small_to_score_is_no_false_call():
    lab = label(person(1, 0, "no_helmet", 1, tall=79), person(3, 100, "helmet", 2))
    lab["boxes"].append({"id": 9, "cls": "ignore", "box": [280, 0, 360, 200], "person": None})
    found = Detections(np.array([[0, 0, 40, 81], [100, 0, 140, 200], [300, 0, 340, 200], [500, 0, 540, 200]], float), np.full(4, .9), np.full(4, PERSON))
    calls, nobody = e.person_calls(lab, found, [{"helmet": MISSING}] * 4, "helmet")
    assert nobody == 1 and [(c["who"], c["flagged"]) for c in calls] == [(2, True)]            # only the one at 500 fits nobody


# ---- shares
def call(missing, flagged, who=1, found=True, said=None):
    return {"who": who, "missing": missing, "flagged": flagged, "found": found, "said": said or (MISSING if flagged else OK)}


def test_every_person_counts_once_and_decides_when_one_dominates():
    rows = [row("a", i) for i in range(4)]
    frames = [([call(True, True, 1), call(True, False, 2 + i)], 0) for i in range(4)]
    s = e.shares(rows, frames, True)
    assert (s["called"], s["of"], s["people"]) == (4, 8, 5) and s["all_heads"] == .5 and s["every_person_once"] == pytest.approx(.2)
    assert s["largest_part_of_one_person"] == .5 and s["decides"] == "every_person_once"
    even = [([call(True, i < 2, w) for w in range(5)], 0) for i in range(4)]                # five people, 20% each: not more than 20%
    assert e.shares(rows, even, True)["decides"] == "all_heads"
    assert e.shares(rows, frames, False) == {"called": 0, "of": 0, "people": 0, "all_heads": None, "largest_part_of_one_person": 0,
                                            "every_person_once": None, "decides": "all_heads"}


def test_the_same_number_in_two_films_is_two_people():
    rows = [row("a", 0), row("b", 0)]
    assert e.people(rows, [([call(True, True)], 0), ([call(True, False)], 0)], True) == {("a", 1): (1, 1), ("b", 1): (0, 1)}


# ---- ranges
def film_of(name, hits, n=10, apart=40):
    """n frames, each in its own stretch of 30 seconds, one person each; the first `hits` are called"""
    return [row(name, apart * i) for i in range(n)], [([call(True, i < hits, i)], 0) for i in range(n)]


def test_range_draws_films_first():
    (ra, fa), (rb, fb) = film_of("a", 10), film_of("b", 0)
    lo, hi = e.draws(ra + rb, [fa + fb], True, False)
    assert (lo, hi) == (0, 1)                                          # two films that differ: a new site may be like either
    lo, hi = e.draws(ra + rb, [fa + fb], True, False, by_film=False)
    assert .2 < lo < .4 and .6 < hi < .8
    assert e.draws(ra + rb, [fa + fb], True, True) == [0, 1]


def test_range_of_a_lead_uses_the_same_draw_for_both():
    r, f = film_of("a", 5)
    assert e.draws(r, [f, f], True, False) == [0, 0]
    better = [([call(True, True, i)], 0) if i in (0, 5) else frame for i, frame in enumerate(f)]
    lo, hi = e.draws(r, [better, f], True, False)
    assert lo == 0 and hi == pytest.approx(.3, abs=.1)
    assert e.draws(r, [f], False, False) is None


def test_a_draw_without_any_bare_head_counts_as_no_lead():
    (ra, fa), rb = film_of("a", 10), [row("b", 40 * i) for i in range(10)]
    fb, none = [([call(False, False, i)], 0) for i in range(10)], [([dict(c, flagged=False) for c in f], n) for f, n in fa]
    assert e.draws(ra + rb, [fa + fb, none + fb], True, False) == [0, 1]                        # a quarter of the draws holds film b twice
    assert e.draws(ra + rb, [fa + fb], True, False) == [1, 1]                                   # a share cannot be given for such a draw


def test_frames_close_together_are_drawn_together():
    r, f = film_of("a", 5, apart=2)                                    # all ten within 20 seconds
    assert e.draws(r, [f], True, False) == [.5, .5]
    r, f = film_of("a", 5, apart=10)                                   # 0-20 s, 30-50 s, 60-80 s, 90 s: called 3 of 3, 2 of 3, 0 of 3, 0 of 1
    lo, hi = e.draws(r, [f], True, False, by_film=False)
    assert lo == 0 and hi > .85                                        # drawn one by one the ten frames would give 20% to 80%


def test_every_person_once_in_a_draw():
    rows = [row("a", 0), row("a", 1)]
    frames = [([call(True, True, 1), call(True, False, 2)], 0), ([call(True, True, 1)], 0)]
    assert e.draws(rows, [frames], True, True) == [.5, .5] and e.draws(rows, [frames], True, False) == [pytest.approx(2 / 3)] * 2


# ---- marks
def world(found, before, called=0, nobody=0, bare=100, worn=100, films=5):
    """`bare` and `worn` heads, each a person of its own, spread evenly over films and time; the first ones are called"""
    rows, new, old = [], [], []
    for i in range(100):
        rows.append(row(f"f{i % films}", 40 * i))
        b, w = range(i, bare, 100), range(i, worn, 100)
        order = [(37 * k) % bare for k in b]
        new.append(([call(True, k < found, 1000 + i) for k in order] + [call(False, k < called, 5000 + i) for k in w], int(i < nobody)))
        old.append(([call(True, k < before, 1000 + i) for k in order] + [call(False, False, 5000 + i) for k in w], 0))
    return rows, {"version_4": new, "version_4_plain_reading": new, "version_3": old}


def test_marks_at_their_borders():
    good = e.marks(*world(60, 50, 5, 10), True)
    assert [good[k] for k in sorted(good) if k[0] in "1234"] == [True] * 4 and good["lead"] == pytest.approx(.10) and good["lead_range95"][0] > 0
    bad = e.marks(*world(59, 50, 6, 11), True)
    assert [bad[k] for k in sorted(bad) if k[0] in "1234"] == [False] * 4 and bad["calls_per_100_frames_that_fit_nobody"] == 11


def test_a_lead_from_one_film_alone_is_no_lead():
    rows, calls = world(50, 50)
    calls["version_4"] = [([dict(c, flagged=c["flagged"] or r["film"] == "f0") for c in f], n) for r, (f, n) in zip(rows, calls["version_4"])]
    m = e.marks(rows, calls, True)
    assert m["lead"] == pytest.approx(.10) and m["lead_range95"][0] <= 0 and m["3_ten_points_more_than_version_3"] is False
    assert m["lead_range95_drawing_stretches_only"][0] > 0                                      # the milder way of drawing is only shown


def test_the_plain_reading_is_shown_beside_the_marks():
    rows, calls = world(62, 50)
    calls["version_4_plain_reading"] = world(58, 50)[1]["version_4"]
    m = e.marks(rows, calls, True)
    assert m["1_finds_60_percent"] and m["3_ten_points_more_than_version_3"] and m["found"] == .62 and m["lead"] == pytest.approx(.12)
    p = m["plain_reading"]
    assert not p["1_finds_60_percent"] and not p["3_ten_points_more_than_version_3"] and p["found"] == .58 and p["lead"] == pytest.approx(.08)


def test_the_share_per_person_is_held_against_the_marks_when_one_person_dominates():
    rows, calls = world(60, 40, films=1)
    first = {(i, k) for i, (f, _) in enumerate(calls["version_4"]) for k, c in enumerate(f) if c["missing"] and c["flagged"]}
    for frames in (calls["version_4"], calls["version_3"]):            # the 60 heads that version 4 finds all belong to one person
        for i, k in first:
            frames[i][0][k]["who"] = 1
    m = e.marks(rows, calls, True)
    assert m["found_counts"] == "every_person_once" and m["found"] == pytest.approx(1 / 41) and m["1_finds_60_percent"] is False
    assert m["lead"] == pytest.approx((1 - 40 / 60) / 41) and m["wearers_count"] == "all_heads"


def test_too_few_cases_give_no_verdict_but_calls_about_things_still_count():
    m = e.marks(*world(60, 50, 5, 11), False)
    assert [m[k] for k in sorted(m) if k[0] in "1234"] == [None, None, None, False] and "found" not in m


def test_speed_mark_needs_the_full_run(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "RESULTS", tmp_path)
    assert e.speed_mark() is None
    for minutes, fps, want in ((1, 9, None), (10, 5, True), (10.01, 4.99, False)):
        (tmp_path / "program_speed.json").write_text(json.dumps({"minutes": minutes, "pictures_per_second": fps}))
        assert e.speed_mark() is want


# ---- tables
def test_tally_says_why_a_head_was_missed():
    frames = [([call(True, True), call(True, False, found=False) | {"said": None}, call(True, False) | {"said": UNKNOWN}, call(True, False), call(False, True)], 2)]
    a = e.tally([row("a", 0)], frames)
    assert a == {"frames": 1, "heads_without": 4, "found": 1, "helmet_wearers": 1, "wearers_called": 1, "calls_that_fit_nobody": 2,
                 "missed_because": {"person_not_found": 1, "head_not_judged": 1, "judged_a_hard_hat": 1}}
    both = e.tables([row("a", 0)], {"version_4": frames, "always_alert": frames})
    assert "missed_because" in both["version_4"] and "missed_because" not in both["always_alert"]


def test_table_per_film():
    rows = [row("b", 0), row("a", 0), row("b", 9)]
    out = e.per_film(rows, [([call(True, True)], 1), ([call(False, True)], 0), ([call(True, False)], 0)])
    assert list(out) == ["b", "a"] and (out["b"]["found"], out["b"]["heads_without"], out["b"]["people_without"], out["b"]["calls_that_fit_nobody"]) == (1, 2, 1, 1)
    assert (out["a"]["wearers_called"], out["a"]["people_with_helmet"], out["a"]["frames"]) == (1, 1, 1)


# ---- the entries, with made-up networks
def scene(img, conf=.1):
    """Two people for the detector; one is under its limit but over the lowered one. A head at 0.06 and one at 0.6."""
    rows = [(PERSON, .9, [100, 100, 200, 500]), (NO_HELMET, .06, [130, 100, 170, 150]), (PERSON, .3, [400, 100, 500, 500]), (HELMET, .6, [430, 100, 470, 130])]
    return Detections(np.array([r[2] for r in rows], float), np.array([r[1] for r in rows]), np.array([r[0] for r in rows]))


def body(img):
    points = np.zeros((2, 17, 3))
    points[0, :5] = 150, 120, .9
    points[1, :5] = 850, 120, .9
    return Pose(Detections(np.array([[100, 100, 200, 500], [800, 100, 900, 500]], float), np.array([.8, .7]), np.array([PERSON] * 2)), points)


def step(limit):
    return HeadCheck(lambda cuts: np.array([[c.mean() / 255] for c in cuts]), [1.], 0., limit)       # white: 0.73


def fake_methods(new=True):
    return e.Methods(scene, body, {PERSON: .5, HELMET: .5, NO_HELMET: .5}, step(.99), step(.5) if new else None)


def test_every_entry_uses_its_own_finder_limits_and_second_step():
    out = fake_methods()(np.full((1080, 1920, 3), 255, np.uint8))
    assert set(out) == set(e.ENTRIES)
    x = {k: (p.boxes[:, 0].tolist(), [s["helmet"] for s in states]) for k, (p, states) in out.items()}
    assert x["version_3"] == ([100], [UNKNOWN])                                                 # no head over 0.5
    assert x["version_3_lower_limits"] == ([100, 400], [OK, OK])
    assert x["new_finder_old_step"] == ([100, 800], [OK, OK]) and x["version_4"] == ([100, 800], [MISSING, MISSING])
    assert x["version_4_plain_reading"] == x["version_4"]                                       # both heads come from the detector or a sure face
    assert x["never_alert"][1] == [UNKNOWN] * 2 and x["always_alert"] == ([100, 800], [MISSING] * 2)
    assert "version_4" not in fake_methods(new=False)(np.zeros((1080, 1920, 3), np.uint8))


def test_the_plain_reading_places_no_head_from_the_shoulders_or_from_weak_people():
    points = np.zeros((3, 17, 3))
    points[0, 5], points[0, 6] = (120, 220, .9), (180, 220, .9)                                 # from behind
    points[1, :7] = 850, 120, .9                                                                # a sure face
    points[2, :5] = 1150, 120, .9                                                               # a face, but a weak person
    pose = Pose(Detections(np.array([[100, 100, 200, 500], [800, 100, 900, 500], [1100, 100, 1200, 500]], float), np.array([.8, .7, .2]), np.array([PERSON] * 3)), points)
    people = np.array(pose.people.boxes)
    nothing = Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    assert [h.box is not None for h in e.heads(people, nothing, pose)] == [True, True, True]
    assert [h.box is not None for h in e.heads(people, nothing, e.plain_reading(pose))] == [False, True, False]
    assert (e.plain_reading(pose).points[1] == points[1]).all() and points[0, 5, 2] == .9       # shoulders still give the size of a sure face; nothing is changed in place
    m = fake_methods()
    m.detect, m.pose = lambda img, conf=.1: nothing, lambda img: pose
    out = m(np.full((1080, 1920, 3), 255, np.uint8))
    assert [s["helmet"] for s in out["version_4"][1]] == [MISSING, MISSING] and [s["helmet"] for s in out["version_4_plain_reading"][1]] == [UNKNOWN, MISSING]


# ---- calls that fit nobody
def test_calls_that_fit_nobody_with_and_without_exceptions():
    lab = label(person(1, 0, "no_helmet", 1, tall=79), person(3, 100, "no_helmet", 2))
    lab["boxes"].append({"id": 9, "cls": "ignore", "box": [280, 0, 360, 200], "person": None})
    boxes = np.array([[0, 0, 40, 81], [100, 0, 140, 200], [102, 0, 142, 200], [300, 0, 340, 200], [500, 0, 540, 200], [700, 0, 740, 200]], float)
    people, said = Detections(boxes, np.array([.9, .9, .8, .7, .6, .5]), np.full(6, PERSON)), [{"helmet": MISSING}] * 5 + [{"helmet": OK}]
    assert e.person_calls(lab, people, said, "helmet")[1] == 2                                  # the second box on person 2, and the one at 500
    assert e.where_nobody_is(lab, people, said) == [[102, 0, 142, 200], [500, 0, 540, 200]]
    assert e.person_calls(e.without_exceptions(lab), people, said, "helmet")[1] == 4 and len(lab["boxes"]) == 5


# ---- the author's check and the lock
def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_the_sheet_shows_every_person_once_with_all_heads():
    frames = [(row("a", 0), label(person(1, 0, "no_helmet", 7), person(3, 100, "helmet", 8))), (row("a", 9), label(person(1, 0, "no_helmet", 7))),
              (row("b", 0), label(person(1, 0, "no_helmet", 7), person(3, 100, "no_helmet", 9, tall=79)))]
    frames[1][1]["boxes"][1]["box"][3] = 40                            # the larger head
    out = people_of_round_4(frames)
    assert [(p["film"], p["who"], p["frame"], len(p["heads"])) for p in out] == [("a", 7, "a_0009", 2), ("b", 7, "b_0000", 1)]


def test_a_head_that_the_author_called_wrong_must_go_and_no_other_may_appear(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "LABELS", tmp_path)
    frames = [(row("a", 0), label(person(1, 0, "no_helmet", 7), person(3, 100, "no_helmet", 8))), (row("a", 9), label(person(1, 0, "no_helmet", 7)))]
    assert e.author(frames)[1]
    write(tmp_path / "check_sheet_4.json", {str(i + 1): p for i, p in enumerate(people_of_round_4(frames))})
    write(tmp_path / "author_check_4.json", {"named_wrong": [], "named_unclear": []})
    assert e.author(frames) == ({"people_looked_at": 2, "named_wrong": 0, "named_unclear": 0}, [])
    for key in ("named_wrong", "named_unclear"):
        write(tmp_path / "author_check_4.json", {"named_wrong": [], key: [1]})
        assert "[1]" in e.author(frames[1:])[1][0]                     # the picture showed frame 0; the head in frame 9 counts as well
        assert e.author([(row("a", 0), label(person(3, 100, "no_helmet", 8)))])[1] == []
    added = [(row("a", 20), label(person(1, 0, "no_helmet", 7)))]
    write(tmp_path / "author_check_4.json", {"named_wrong": []})
    assert "not on the sheet" in e.author(frames + added)[1][0]


def test_the_sheet_cannot_change_under_the_answer_of_the_author(tmp_path, monkeypatch):
    monkeypatch.setattr(check_sheet, "LABELS", tmp_path)
    seen = people_of_round_4([(row("a", 0), label(person(1, 0, "no_helmet", 7)))])
    more = people_of_round_4([(row("a", 0), label(person(1, 0, "no_helmet", 7), person(3, 100, "no_helmet", 8)))])
    check_sheet.unchanged(more)                                        # no answer yet: a sheet may be made as often as needed
    check_sheet.write_list(4, seen)
    write(tmp_path / "author_check_4.json", {"named_wrong": []})
    check_sheet.unchanged(seen)                                        # the same list again, for example for new pictures
    with pytest.raises(SystemExit, match="new answer"):
        check_sheet.unchanged(more)
    monkeypatch.setattr(check_sheet, "manifest", lambda k: [row("a", 0)])
    monkeypatch.setattr(e, "label_or_none", lambda name: label(person(1, 0, "no_helmet", 7), person(3, 100, "no_helmet", 8)))
    monkeypatch.setattr(e, "enough", lambda c: True)
    with pytest.raises(SystemExit, match="new answer"):
        check_sheet.round_4()
    assert json.loads((tmp_path / "check_sheet_4.json").read_text(encoding="utf-8")) == check_sheet.numbered(seen)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A small repository with made-up frames, labels, limits and model files, everything committed."""
    paths = {"ROOT": tmp_path, "DATA": tmp_path / "data", "RESULTS": tmp_path / "results", "LABELS": tmp_path / "data" / "labels", "MODELS": tmp_path / "models",
             "FRAMES": tmp_path / "frames"}
    for name, p in paths.items():
        monkeypatch.setattr(e, name, p)
        p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(e, "write_result", lambda name, data: write(paths["RESULTS"] / name, data))
    monkeypatch.setattr(e.Methods, "load", classmethod(lambda cls: fake_methods()))
    rows, everybody = [], []
    for i in range(20):
        r = row("ab"[i % 2], 40 * i)
        (paths["FRAMES"] / f"{r['name']}.jpg").write_bytes(cv2.imencode(".jpg", np.full((1080, 1920, 3), 255, np.uint8))[1].tobytes())
        rows.append(r | {"sha256": e.sha(paths["FRAMES"] / f"{r['name']}.jpg")})
        people = [[{"id": 1, "cls": "person", "box": [100, 100, 200, 500], "person": None, "who": i}, {"id": 2, "cls": "no_helmet", "box": [130, 100, 170, 150], "person": 1}],
                  [{"id": 3, "cls": "person", "box": [300, 100, 400, 500], "person": None, "who": i + 50}, {"id": 4, "cls": "no_helmet", "box": [330, 100, 370, 150], "person": 3}]]
        people += [person(10 + 2 * k, 1000 + 60 * k, "helmet", 100 + i * 3 + k) for k in range(3)]
        everybody.append((rows[-1], label(*people)))
        write(paths["LABELS"] / "ai_draft" / f"{r['name']}.json", everybody[-1][1])
    monkeypatch.setattr(e, "manifest", lambda k: rows if k == 4 else [])
    write(paths["DATA"] / "frames_manifest_4.json", {"frames": rows})
    write(paths["LABELS"] / "check_sheet_4.json", {str(i + 1): p for i, p in enumerate(people_of_round_4(everybody))})
    write(paths["LABELS"] / "author_check_4.json", {"named_wrong": []})
    for n in ("ppe2.onnx", "headcheck.json", "dinov2_small.onnx", "yolo11n_pose.onnx", "headcheck_4.json"):
        write(paths["MODELS"] / n, n)
    h = {n: e.sha(p) for n, p in ((p.name, p) for p in paths["MODELS"].iterdir())}
    write(paths["RESULTS"] / "third_version.json", {"models_sha256": h})
    write(paths["RESULTS"] / "pose_export.json", {"file_sha256": h["yolo11n_pose.onnx"]})
    write(paths["RESULTS"] / "headcheck_dev_4.json", {"model_sha256": h["headcheck_4.json"]})
    for d in ("sitecam", "tools", "docs"):
        write(tmp_path / d / "x.py", 1)
    write(tmp_path / ".gitignore", 1)
    (tmp_path / ".gitignore").write_text("models/\nframes/\n")
    commit(tmp_path, "init", "-q")
    return tmp_path


def commit(where, *first):
    for args in (first, ("add", "."), ("-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-m", "x")):
        if args:
            subprocess.run(["git", *args], cwd=where, check=True, capture_output=True)


def score(monkeypatch, *args):
    monkeypatch.setattr(e.sys, "argv", ["eval_fourth", *args])
    e.main()


def test_it_scores_once_and_never_again(folder, monkeypatch, capsys):
    with pytest.raises(SystemExit) as ok:
        score(monkeypatch, "--check")
    assert ok.value.code == 0 and "everything is there" in capsys.readouterr().out and not (folder / "results" / e.RESULT).exists()
    score(monkeypatch)
    r = json.loads((folder / "results" / e.RESULT).read_text(encoding="utf-8"))
    # the person at 100 is found and called in every frame, the one at 300 never; somebody at 800 fits nobody
    assert (r["entries"]["version_4"]["found"], r["entries"]["version_4"]["heads_without"], r["entries"]["version_3"]["found"]) == (20, 40, 0)
    assert r["entries"]["version_4"]["calls_that_fit_nobody"] == 20 and r["enough_cases"] and r["frames"] == 20 and not r["additional_frames_were_needed"]
    m = r["marks"]
    assert (m["1_finds_60_percent"], m["2_at_most_5_percent_of_wearers"], m["3_ten_points_more_than_version_3"], m["4_at_most_10_calls_per_100_frames_that_fit_nobody"]) == (False, True, True, False)
    assert r["calls_that_fit_nobody"]["places"] == {row["name"]: [[800, 100, 900, 500]] for row in e.manifest(4)}
    assert m["calls_per_100_frames_that_fit_nobody"] == m["calls_per_100_frames_without_exceptions"] == 100 and m["plain_reading"]["found"] == .5
    assert m["found"] == .5 and set(r["entries"]) == set(e.ENTRIES) and set(r["per_film"]["version_4"]) == {"a", "b"} and r["photos_of_cloth_head_coverings"]["photos"] == 0
    with pytest.raises(SystemExit, match="scored once"):
        score(monkeypatch)
    commit(folder)
    (folder / "results" / e.RESULT).unlink()
    with pytest.raises(SystemExit, match="scored once"):               # deleting the file does not open the lock
        score(monkeypatch)


def test_too_few_cases_even_with_all_frames_give_counts_only(folder, monkeypatch):
    for p in (folder / "data" / "labels" / "ai_draft").glob("*.json"):
        d = json.loads(p.read_text())
        write(p, d | {"boxes": [b for b in d["boxes"] if b["id"] < 10]})                        # nobody with a hard hat is left
    rows = e.manifest(4)
    monkeypatch.setattr(e, "manifest", lambda k: [r | {"reserve": i % 4 > 1} for i, r in enumerate(rows)] if k == 4 else [])
    commit(folder)
    score(monkeypatch)
    r = json.loads((folder / "results" / e.RESULT).read_text(encoding="utf-8"))
    assert r["additional_frames_were_needed"] and r["frames"] == 20 and not r["enough_cases"]
    assert r["entries"]["version_4"]["without_a_hard_hat"] == {"called": 20, "of": 40, "people": 40} and r["marks"]["1_finds_60_percent"] is None


@pytest.mark.parametrize("damage, message", [
    (lambda f: next((f / "data/labels/ai_draft").glob("*.json")).unlink(), "labels of the first frames: 1 of 20"),
    (lambda f: (f / "data/labels/author_check_4.json").unlink(), "the author's check"),
    (lambda f: (f / "models/headcheck_4.json").write_text("other"), "models/headcheck_4.json is missing or not the locked file"),
    (lambda f: (f / "models/yolo11n_pose.onnx").unlink(), "models/yolo11n_pose.onnx is missing"),
    (lambda f: (f / "tools/x.py").write_text("2"), "not committed"),
    (lambda f: next((f / "frames").glob("*.jpg")).write_bytes(b"x"), "1 pictures are missing or not the drawn ones"),
    (lambda f: (f / "data/frames_manifest_4.json").unlink(), "the frames are not drawn")])
def test_it_refuses_while_something_is_missing_or_changed(folder, monkeypatch, capsys, damage, message):
    damage(folder)
    with pytest.raises(SystemExit) as stop:
        score(monkeypatch)
    assert stop.value.code == 1 and message in capsys.readouterr().out and not (folder / "results" / e.RESULT).exists()


def test_it_refuses_people_without_a_number(folder, monkeypatch, capsys):
    p = next((folder / "data/labels/ai_draft").glob("*.json"))
    d = json.loads(p.read_text())
    d["boxes"][2].pop("who")
    write(p, d)
    commit(folder)
    with pytest.raises(SystemExit):
        score(monkeypatch)
    assert "1 judged people without a number" in capsys.readouterr().out


@pytest.mark.parametrize("damage, message", [
    (lambda b: b[1].update(person=None), "belong to nobody"),
    (lambda b: b[1].update(person=77), "linked to a person that is not there"),
    (lambda b: b.append(b[1] | {"id": 90}), "one person has two boxes"),
    (lambda b: b[2].update(id=1), "same id"),
    (lambda b: b[1].update(cls="no helmet"), "unknown class"),
    (lambda b: b[0].update(box=[200, 500, 100, 100]), "outside the picture or empty"),
    (lambda b: b[0].pop("box"), "KeyError")])
def test_it_refuses_labels_that_would_be_counted_wrongly_without_a_word(folder, monkeypatch, damage, message):
    p = next((folder / "data/labels/ai_draft").glob("*.json"))
    d = json.loads(p.read_text())
    damage(d["boxes"])
    write(p, d)
    commit(folder)
    with pytest.raises(SystemExit, match=f"{p.stem}.*{message}"):
        score(monkeypatch)
    assert not (folder / "results" / e.RESULT).exists()


def test_a_person_number_written_as_text_is_the_same_number(folder):
    p = next((folder / "data/labels/ai_draft").glob("*.json"))
    d = json.loads(p.read_text())
    d["boxes"][0]["who"] = str(d["boxes"][0]["who"])
    write(p, d)
    assert isinstance(e.label_or_none(p.stem)["boxes"][0]["who"], int)


def test_photos_are_judged_at_the_given_place_and_by_the_whole_program(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "FRAMES", tmp_path)
    (tmp_path / "c.jpg").write_bytes(cv2.imencode(".jpg", np.full((400, 400, 3), 255, np.uint8))[1].tobytes())
    head = {"id": 1, "cls": "no_helmet", "box": [180, 100, 220, 153], "person": None}
    frames = [({"name": "c"}, {"boxes": [head]}), ({"name": "c"}, {"boxes": []})]
    monkeypatch.setattr(e, "PHOTO_HEAD", (40, 40))                     # the photo stays as it is and lies at 760, 340 of the grey picture
    m = fake_methods()
    m.pose = lambda img: Pose(Detections(np.array([[900, 430, 1020, 740]], float), np.array([.9]), np.array([PERSON])), np.array([[[960, 472, .9]] * 17]))
    assert e.photo_check(frames, m) == {"photos": 1, "old_second_step": 0, "new_second_step": 1, "heads_the_new_finder_places": 1, "of_these_called_by_the_new_second_step": 1}
    m.pose = lambda img: Pose(Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)), np.zeros((0, 17, 3)))
    assert e.photo_check(frames, m)["heads_the_new_finder_places"] == 0


# ---- training
def test_parts_of_one_site_are_left_out_together(monkeypatch):
    names = ["09", "malta1", "malta2", "35a", "35b"]
    code = {n: i + 1. for i, n in enumerate(names)}
    used = []

    class Fake:
        def __init__(self, x):
            self.seen = set(x[:, 0])

        def predict_proba(self, x):
            used.append((self.seen, set(x[:, 0])))
            return np.stack([0 * x[:, 0], x[:, 0] / 10], 1)
    monkeypatch.setattr(t, "fit", lambda x, y, films: Fake(x[films]))
    films = {"name": np.array(names), "x": np.array([[code[n]] for n in names]), "bare": np.ones(5, bool),
             "found_film": np.array([*names, "09"]), "found_has_head": np.array([True] * 5 + [False]), "found_x": np.array([[code[n]] for n in names])}
    s = t.left_out(films, [(np.array([[0.]]), np.array([True]))])
    assert s.tolist() == [.1, .2, .3, .4, .5] and len(used) == 3 and all(not seen & judged for seen, judged in used)
    assert ({1., 4., 5.}, {2., 3.}) in used and ({1., 2., 3.}, {4., 5.}) in used


def test_groups_are_added_up_and_misses_explained():
    frames = [({"name": "x", "film": "malta1"}, label(person(1, 100, "no_helmet"), person(3, 300, "no_helmet"), person(5, 500, "no_helmet"), person(7, 700, "no_helmet"))),
              ({"name": "y", "film": "malta2"}, label(person(1, 100, "helmet")))]
    found = {"found_frame": np.array(["x"] * 3 + ["y"]), "found_person": np.array([[100, 0, 140, 200], [300, 0, 340, 200], [500, 0, 540, 200], [100, 0, 140, 200]], float),
             "found_score": np.array([.9, .8, .7, .9])}
    states = np.array([MISSING, UNKNOWN, OK, MISSING], object)
    table = t.by_group(t.count(frames, found, states))
    assert table == {"malta": {"right": 1, "wrong": 1, "missed": 3, "people": 5, "missing": 4, "wearers_called": 1}}
    assert t.why_missed(frames, found, states, table) == {"malta": {"person_not_found": 1, "head_not_judged": 1, "judged_a_hard_hat": 1}}


# ---- the repairs that were tried
def test_people_seen_by_the_pose_network_alone_need_a_higher_score():
    det = Detections(np.array([[100, 100, 200, 500], [330, 100, 370, 150]], float), np.array([.1, .2]), np.array([PERSON, HELMET]))
    boxes = np.array([[100, 100, 200, 500], [300, 100, 400, 500], [600, 100, 700, 500], [800, 100, 900, 500]], float)
    pose = Pose(Detections(boxes, np.array([.4, .4, .5, .49]), np.full(4, PERSON)), np.zeros((4, 17, 3)))
    assert fix.confirmed(det, pose).people.scores.tolist() == [.4, .4, .5, pytest.approx(.349)]              # a weak person, a weak head, enough, too little


def test_one_box_per_person_keeps_the_best():
    boxes = np.array([[100, 100, 200, 500], [100, 200, 200, 600], [300, 100, 400, 500]], float)              # the first two overlap by 60%
    pose = Pose(Detections(boxes, np.array([.4, .8, .5]), np.full(3, PERSON)), np.arange(3 * 51, dtype=float).reshape(3, 17, 3))
    out = fix.one_per_person(pose)
    assert out.people.scores.tolist() == [.8, .5] and out.points[0, 0, 0] == 51


def test_the_third_answer_is_learned_without_the_left_out_film(monkeypatch):
    seen = {}
    monkeypatch.setattr(fix, "fit", lambda x, y, films: seen.update(x=x[:, 0].tolist(), y=y.tolist(), films=films.tolist()))
    films, no = {"name": np.array(["09", "malta1"]), "x": np.array([[1.], [2.]])}, {"name": np.array(["malta2", "35a"]), "x": np.array([[3.], [4.]])}
    fix.third_answer(films, [(np.array([[5.]]), np.array([True]))], no, "malta")
    assert seen == {"x": [1, 4, 5], "y": [True, False, True], "films": [True, True, False]}


def test_not_a_head_is_no_judgement():
    judge = lambda scores: type("J", (), {"predict_proba": lambda self, x: np.stack([1 - np.array(scores), np.array(scores)], 1)})()
    rows = np.zeros((3, 768))
    assert fix.states(rows, judge([.36, .35, .9]), None, .36) == [MISSING, OK, MISSING]
    assert fix.states(rows, judge([.36, .35, .9]), judge([.5, .9, .49]), .36) == [MISSING, OK, UNKNOWN]


def test_rule_for_adopting_a_repair():
    def world4(nobody, called=5, found=80, malta=80):
        t = lambda f, n: {"frames": 100, "heads_without": 100, "found": f, "helmet_wearers": 60, "wearers_judged": 50, "wearers_called": called, "calls_that_fit_nobody": n}
        return {"malta": t(malta, nobody), "35": t(found, 0) | {"wearers_called": 0}}
    before, ok = world4(26), lambda **k: fix.adopted(world4(**k), before)["meets_the_rule"]
    assert ok(nobody=19) and not ok(nobody=20)                         # 26 less a quarter is 19.5
    assert not fix.adopted(world4(21), world4(40))["meets_the_rule"] and fix.adopted(world4(20), world4(40))["meets_the_rule"]       # 10 per 100 frames
    assert not ok(nobody=10, called=6) and ok(nobody=10, malta=77) and not ok(nobody=10, malta=76) and not ok(nobody=10, found=74, malta=79)


# ---- development check, export, speed
def test_without_shoulders_only_people_seen_from_behind_change():
    p = np.full((2, 17, 3), .9)
    p[1, :5, 2] = .1
    out = develop_fourth.without_shoulders(Pose(None, p)).points
    assert (out[0] == .9).all() and (out[1, 5:7, 2] == 0).all() and (out[1, 7:] == .9).all() and (p[1, 5:7, 2] == .9).all()


def test_only_the_published_weights_are_exported(tmp_path):
    (tmp_path / "yolo11n-pose.pt").write_bytes(b"something else")
    with pytest.raises(SystemExit, match="expected 869e83fc"):
        x.official(tmp_path / "yolo11n-pose.pt")


def test_the_time_of_the_export_leaves_the_file(tmp_path):
    from onnx import TensorProto, helper
    v = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    made = []
    for day in ("Monday", "Tuesday"):
        m = helper.make_model(helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [v], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])]))
        helper.set_model_props(m, {"date": day, "stride": "32"})
        p = tmp_path / f"{day}.onnx"
        p.write_bytes(m.SerializeToString())
        x.without_date(p)
        made.append(p.read_bytes())
    assert made[0] == made[1] and b"Monday" not in made[0] and b"stride" in made[0]


def test_speed_summary():
    r = bench_program.summary([(t, 100 + 8 * t) for t in range(61)] + [(t, 580 + 4 * (t - 60)) for t in range(61, 121)])
    assert r == {"minutes": 2.0, "pictures": 720, "pictures_per_second": 6.0, "by_minute": [8.0, 4.0]}
    just_missed = bench_program.summary([(0, 0), (600.5, 3000)])              # 4.996 per second is not five
    assert just_missed["pictures_per_second"] < e.FPS and just_missed["minutes"] >= e.MINUTES


# ---- the stored development results
def test_stored_development_results_fit_together():
    r, f = (json.loads((RESULTS / n).read_text(encoding="utf-8")) for n in ("headcheck_dev_4.json", "finder_dev_4.json"))
    assert "not a test" in r["what"] and "not a test" in f["what"] and set(r["new_second_step"]) == {"09", "11", "12", "16", "19", "20", "35", "malta"}
    assert r["all_films"]["wearers_called"] <= .05 * sum(r["helmet_wearers_with_a_judged_head"].values())
    for g, c in r["new_second_step"].items():
        assert c["right"] + c["missed"] == c["missing"] == r["old_second_step"]["counts"][g]["missing"] and sum(r["why_missed"][g].values()) == c["missed"]
    # the old second step on the heads for training gives what the scoring program gives in the same number format
    for g, name in (("malta", "Malta"), ("35", "film 35")):
        a, b = r["old_second_step"]["counts"][g], f["number_format_of_the_program"][name]["new_finder_old_step"]
        assert (a["right"], a["wearers_called"], a["wrong"] - a["wearers_called"]) == (b["found"], b["wearers_called"], b["calls_that_fit_nobody"])


def test_stored_trial_of_the_repairs_fits_the_stored_training():
    r, dev = (json.loads((RESULTS / n).read_text(encoding="utf-8")) for n in ("repairs_dev_4.json", "headcheck_dev_4.json"))
    for g, a in r["tables"]["as_it_is"].items():
        b = dev["new_second_step"][g]
        assert (a["found"], a["wearers_called"], a["calls_that_fit_nobody"]) == (b["right"], b["wearers_called"], b["wrong"] - b["wearers_called"])
        assert a["wearers_judged"] == dev["helmet_wearers_with_a_judged_head"][g]
    for n, t4 in r["tables"].items():
        assert {k: v for k, v in fix.adopted(t4, r["tables"]["as_it_is"]).items()} == r["rule"][n]
    assert "not a test" in r["what"] and r["adopted"] == "as_it_is" and not any(x["meets_the_rule"] for x in r["rule"].values())

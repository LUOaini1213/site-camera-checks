"""One standing person P = [100, 0, 140, 200] (40 wide, 200 tall): head zone y -20..70, vest zone y 20..160."""
import pytest

from sitecam.associate import MISSING, OK, UNKNOWN, judge, owner
from sitecam.config import HELMET, NO_HELMET, NO_VEST, PERSON, VEST
from sitecam.detector import Detections
from sitecam.scoring import (add, block_ranges, box_matches, box_rows, ignore_areas, people_of, person_states,
                             person_table, rates)
import numpy as np

P = [100, 0, 140, 200]
Q = [300, 0, 340, 200]
HEAD_P, HEAD_Q = [110, 0, 130, 20], [310, 0, 330, 20]
CHEST_P = [102, 40, 138, 110]


def det(*rows):
    """rows: (class, score, box)"""
    return Detections(np.array([r[2] for r in rows], float).reshape(-1, 4), np.array([r[1] for r in rows], float),
                      np.array([r[0] for r in rows], int))


def label(*rows):
    """rows: (class name, box, person id or None); ids are 1, 2, 3, ..."""
    return {"boxes": [{"id": i, "cls": c, "box": b, "person": p} for i, (c, b, p) in enumerate(rows, 1)]}


# ---- which part belongs to whom
def test_state_from_boxes():
    s = judge([P, Q], [HEAD_P, HEAD_Q, CHEST_P], [HELMET, NO_HELMET, VEST], [.8, .7, .6])
    assert [x["helmet"].status for x in s] == [OK, MISSING]
    assert [x["vest"].status for x in s] == [OK, UNKNOWN]


def test_stronger_box_decides():
    s = judge([P], [HEAD_P, HEAD_P], [HELMET, NO_HELMET], [.4, .6])[0]["helmet"]
    assert s.status == MISSING and s.score == .6
    assert judge([P], [HEAD_P, HEAD_P], [HELMET, NO_HELMET], [.6, .4])[0]["helmet"].status == OK


def test_helmet_at_the_feet_or_beside_belongs_to_nobody():
    assert owner([110, 150, 130, 170], [P], "helmet") is None          # centre y 160 > 70
    assert owner([150, 0, 170, 20], [P], "helmet") is None             # centre x 160 > 144
    assert owner([133, 0, 153, 20], [P], "helmet") == 0                # centre x 143 <= 144
    assert owner([110, 170, 130, 190], [P], "vest") is None            # below the hips


def test_bent_over_person_can_have_the_head_low():
    bent = [100, 100, 200, 200]                                        # as wide as tall
    assert owner([180, 170, 200, 190], [bent], "helmet") == 0


def test_overlapping_people_nearest_head_wins():
    behind = [110, 10, 150, 210]
    # centre (130, 14): expected heads (120, 14) and (130, 24); both 10 px away -> move it to make it clear
    assert owner([116, 4, 126, 24], [P, behind], "helmet") == 0        # centre 121,14: 1 px vs 13.5 px
    assert owner([124, 14, 136, 34], [P, behind], "helmet") == 1       # centre 130,24: 14 px vs 0 px


# ---- per-person score
LAB = label(("person", P, None), ("no_helmet", HEAD_P, 1), ("person", Q, None), ("helmet", HEAD_Q, 3))


def table(people, states, lab=LAB, part="helmet"):
    return person_table(lab, people, [{"helmet": s, "vest": UNKNOWN} for s in states], part)


def test_people_of_label():
    a, b = people_of(LAB)
    assert (a["helmet"], b["helmet"], a["vest"]) == (MISSING, OK, UNKNOWN)
    assert a["scored"] and not people_of(label(("person", [0, 0, 20, 79.9], None)))[0]["scored"]


@pytest.mark.parametrize("states, right, wrong, missed", [
    ([MISSING, OK], 1, 0, 0), ([MISSING, MISSING], 1, 1, 0), ([OK, MISSING], 0, 1, 1),
    ([UNKNOWN, UNKNOWN], 0, 0, 1)])
def test_person_table(states, right, wrong, missed):
    t = table(det((PERSON, .9, P), (PERSON, .8, Q)), states)
    assert (t["right"], t["wrong"], t["missed"], t["people"], t["missing"]) == (right, wrong, missed, 2, 1)


def test_person_not_found_is_a_miss_and_flag_on_nothing_is_wrong():
    t = table(det((PERSON, .9, [600, 0, 640, 200])), [MISSING])
    assert (t["right"], t["wrong"], t["missed"]) == (0, 1, 1)


def test_left_out_cases():
    tiny = det((PERSON, .9, [600, 0, 620, 79]))
    assert table(tiny, [MISSING])["wrong"] == 0                        # too small to judge
    area = label(("ignore", [590, 0, 700, 300], None))
    assert table(det((PERSON, .9, [600, 0, 640, 200])), [MISSING], area)["wrong"] == 0
    unclear = label(("person", P, None))                               # head not judgeable
    t = table(det((PERSON, .9, P)), [MISSING], unclear)
    assert (t["right"], t["wrong"], t["missed"], t["people"]) == (0, 0, 0, 0)
    assert len(ignore_areas(area)) == 1


def test_one_labelled_person_is_matched_once():
    t = table(det((PERSON, .9, P), (PERSON, .5, [101, 0, 141, 200])), [MISSING, MISSING])
    assert (t["right"], t["wrong"]) == (1, 1)


# ---- per-box score
def test_box_matches():
    d = det((PERSON, .9, P), (HELMET, .8, HEAD_P), (NO_HELMET, .7, HEAD_P), (HELMET, .6, [600, 600, 620, 620]))
    m = box_matches(LAB, d)
    assert m["Person"].tp.tolist() == [True] and m["Person"].n_gt == 2
    assert m["no_helmet"].tp.tolist() == [True]
    assert m["helmet"].tp.tolist() == [False, False] and m["helmet"].n_gt == 1


def test_boxes_on_unclear_or_small_people_are_left_out():
    unclear = label(("person", P, None))
    m = box_matches(unclear, det((HELMET, .8, HEAD_P), (NO_VEST, .8, CHEST_P)))
    assert len(m["helmet"].tp) == 0 and len(m["no_vest"].tp) == 0
    small = [600, 0, 620, 70]
    m = box_matches(LAB, det((PERSON, .9, small), (HELMET, .9, [605, 0, 615, 8])))
    assert len(m["Person"].tp) == 0 and len(m["helmet"].tp) == 0
    weak = det((PERSON, .2, small), (HELMET, .9, [605, 0, 615, 8]))     # a weak person box excuses nothing
    assert box_matches(LAB, weak, person_limit=.3)["helmet"].tp.tolist() == [False]
    area = label(("ignore", [590, 0, 700, 300], None))
    assert len(box_matches(area, det((HELMET, .9, [600, 0, 620, 20])))["helmet"].tp) == 0


def test_helmet_boxes_need_30_percent_and_people_50():
    # head box moved right by half its width: overlap 1/3
    m = box_matches(LAB, det((NO_HELMET, .9, [120, 0, 140, 20]), (PERSON, .9, [120, 0, 160, 200])))
    assert m["no_helmet"].tp.tolist() == [True] and m["Person"].tp.tolist() == [False]


def test_system_view_uses_the_limits():
    d = det((PERSON, .5, P), (NO_HELMET, .3, HEAD_P))
    people, s = person_states(d, {PERSON: .5, NO_HELMET: .3})
    assert len(people.boxes) == 1 and s == [{"helmet": MISSING, "vest": UNKNOWN}]
    assert person_states(d, {PERSON: .5, NO_HELMET: .31})[1] == [{"helmet": UNKNOWN, "vest": UNKNOWN}]
    assert len(person_states(d, {PERSON: .51, NO_HELMET: .3})[0].boxes) == 0


# ---- totals
def test_no_percentages_below_twenty_cases():
    t = {"right": 9, "wrong": 3, "missed": 10, "people": 50, "missing": 19}
    assert rates(t)["enough_cases"] is False and "precision" not in rates(t)
    t = {"right": 15, "wrong": 5, "missed": 5, "people": 50, "missing": 20}
    assert rates(t)["precision"] == .75 and rates(t)["recall"] == .75
    assert add([t, t])["right"] == 30


def test_block_ranges():
    good = {"right": 2, "wrong": 0, "missed": 2, "people": 4, "missing": 4}
    assert block_ranges([good] * 6, [0, 0, 1, 1, 2, 2]) == {"precision": [1, 1], "recall": [.5, .5]}
    bad = {"right": 0, "wrong": 2, "missed": 0, "people": 2, "missing": 0}
    # two blocks: a draw is all good (1/4), mixed (1/2) or all bad (1/4) -> range 0 to 1
    assert block_ranges([good, bad], [0, 1])["precision"] == [0, 1]
    # the same frames in one block cannot vary: 2 right, 2 wrong
    assert block_ranges([good, bad], [0, 0])["precision"] == [.5, .5]


def test_box_rows_hide_rates_when_few():
    rows = box_rows([box_matches(LAB, det((PERSON, .9, P)))], dict.fromkeys([HELMET, VEST, PERSON, NO_HELMET, NO_VEST], .5))
    assert rows["Person"] == {"labelled": 2, "right": 1, "wrong": 0, "missed": 1, "enough_cases": False}


def test_calls_about_unclear_heads_are_counted_apart():
    from tools.unclear_heads import count
    # P is a labelled bare head, Q has no judgement about the head; both are called "no helmet"
    lab = label(("person", P, None), ("no_helmet", HEAD_P, 1), ("person", Q, None))
    d = det((PERSON, .9, P), (NO_HELMET, .9, HEAD_P), (PERSON, .9, Q), (NO_HELMET, .9, HEAD_Q))
    c = count([({}, lab)], [d], {PERSON: .5, NO_HELMET: .5})
    assert (c["right"], c["wrong"], c["people_judged"]) == (1, 0, 1)
    assert (c["people_with_unclear_head"], c["called_no_helmet_in_total"], c["called_no_helmet_with_unclear_head"]) == (1, 2, 1)

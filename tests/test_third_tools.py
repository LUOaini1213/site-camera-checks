"""Training, limit and scoring of the third version on made-up input. No model file and no picture of a person is needed."""
import json

import numpy as np
import pytest

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.config import HELMET, NO_HELMET, PERSON, VEST
from sitecam.detector import Detections
from sitecam.headcheck import HeadCheck, head_size
from sitecam.label_store import check as check_label
from sitecam.paths import DATA, RESULTS
from tools import eval_third as e
from tools import train_headcheck as t
from tools.check_copies import near_pairs
from tools.check_sheet import largest_per_person
from tools.contact_sheet import sheets, tile
from tools.draft_labels import to_label
from tools.found_heads import one_box_per_head
from tools.head_features import collect, moved, shrunk, three
from tools.rival_pictures import class_box, picture, yolo


# ---- cut-outs for training
def test_moved_boxes_stay_within_ten_percent():
    rng, box = np.random.default_rng(0), [100, 100, 140, 153]
    for _ in range(200):
        b = moved(box, rng)
        assert abs((b[0] + b[2]) / 2 - 120) <= 4 + 1e-9 and abs(b[1] - 100) <= 4 + 1e-9 and .9 <= (b[2] - b[0]) / 40 <= 1.1


def test_public_heads_are_shrunk_to_site_size_but_never_enlarged(monkeypatch):
    import tools.head_features as h
    sizes = []
    real = h.cut
    monkeypatch.setattr(h, "cut", lambda img, box, out=224: sizes.append(out) or real(img, box, out))
    rng, img = np.random.default_rng(0), np.zeros((900, 900, 3), np.uint8)
    for _ in range(300):
        assert shrunk(img, [100, 100, 500, 600], rng).shape == (224, 224, 3)
    assert 36 <= min(sizes) < 45 and 190 < max(sizes) <= 216            # heads of 20 to 120 px, cut-outs 1.8 times that
    sizes.clear()
    for _ in range(100):
        shrunk(img, [100, 100, 130, 130], rng)
    assert max(sizes) <= 54                                             # a head of 30 px is never made larger


def test_every_head_is_used_three_times():
    img = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)
    a, b, c = three(img, [100, 100, 140, 150], np.random.default_rng(1), public=False)
    assert (b == a[:, ::-1]).all() and not (c == a).all()
    d = collect([(img, [100, 100, 140, 150], True, "09"), (img, [50, 50, 90, 90], False, "16")], lambda cuts: np.array([[x.mean()] for x in cuts]), False)
    assert d["x"].shape == (6, 1) and d["bare"].tolist() == [True] * 3 + [False] * 3 and d["name"].tolist() == ["09"] * 3 + ["16"] * 3


# ---- finder
def test_a_helmet_box_and_a_bare_box_on_one_head_count_once():
    shell, whole, other = [100, 100, 140, 128], [102, 101, 140, 152], [200, 100, 240, 128]
    assert one_box_per_head(np.array([shell, whole, other]), np.array([.5, .8, .3])) == [1, 2]


# ---- limit and counts
def test_lowest_limit_with_at_most_five_percent():
    called = [{"wearers_called": n} for n in [40, 9, 6, 5, 5, 0]] + [{"wearers_called": 0}] * 93
    assert t.lowest_limit(called, 100) == t.GRID[3] == .04              # exactly 5 of 100 is allowed
    assert t.lowest_limit(called, 99) == .06                            # 5 of 99 is more than 5%


def test_classes_get_the_same_total_weight_and_films_count_three_times(monkeypatch):
    import sklearn.linear_model as m
    seen = {}

    class Fake:
        def __init__(self, **k):
            seen.update(k)

        def fit(self, x, y, sample_weight):
            seen["w"] = sample_weight
            return self
    monkeypatch.setattr(m, "LogisticRegression", Fake)
    bare, films = np.array([1, 1, 0, 0, 0, 0], bool), np.array([1, 0, 1, 0, 0, 0], bool)
    t.fit(np.zeros((6, 2)), bare, films)
    w = seen["w"]
    assert w[bare].sum() == pytest.approx(w[~bare].sum()) == 3 and w[0] == pytest.approx(3 * w[1]) and w[2] == pytest.approx(3 * w[3])
    assert seen["C"] == 10


def person(i, x, head=None, who=None):
    out = [{"id": i, "cls": "person", "box": [x, 0, x + 40, 200], "person": None} | ({"who": who} if who else {})]
    return out + ([{"id": i + 1, "cls": head, "box": [x + 10, 0, x + 30, 27], "person": i}] if head else [])


def test_count_per_film_and_unknown_without_a_cut_out():
    frames = [({"name": "m09_0001", "film": "09"}, {"boxes": person(1, 100, "no_helmet") + person(3, 300, "helmet") + person(5, 500, "no_helmet")})]
    found = {"found_frame": np.array(["m09_0001"] * 3), "found_person": np.array([[100, 0, 140, 200], [300, 0, 340, 200], [500, 0, 540, 200]], float),
             "found_score": np.array([.9, .8, .7]), "found_has_head": np.array([True, True, False])}
    states = t.said(found, np.array([.9, .2]), .5)
    assert states.tolist() == [MISSING, OK, UNKNOWN]
    assert t.count(frames, found, states)["09"] == {"right": 1, "wrong": 0, "missed": 1, "people": 3, "missing": 2, "wearers_called": 0}
    assert t.count(frames, found, t.said(found, np.array([.9, .2]), .1))["09"]["wearers_called"] == 1


def test_no_film_is_judged_by_a_classifier_that_has_seen_it(monkeypatch):
    used = []

    class Fake:
        def __init__(self, names):
            self.names = names

        def predict_proba(self, x):
            used.append((set(self.names), set(x[:, 0].astype(int))))
            return np.stack([1 - x[:, 0] / 100, x[:, 0] / 100], 1)
    # the only number of a head is its film, so the fake classifier can tell which films it was given
    monkeypatch.setattr(t, "fit", lambda x, y, films: Fake(x[:, 0][films].astype(int)))
    films = {"name": np.array(["09", "11", "16", "11"]), "x": np.array([[9.], [11.], [16.], [11.]]), "bare": np.array([1, 0, 0, 1], bool),
             "found_frame": np.array(["m11_0001", "m09_0002", "m16_0003", "m09_0004"]), "found_has_head": np.array([True, True, True, False]),
             "found_x": np.array([[11.], [9.], [16.]])}
    s = t.left_out(films, [(np.array([[0.]]), np.array([True]))])
    assert s.tolist() == [.11, .09, .16] and len(used) == 3
    assert all(not (seen & judged) for seen, judged in used)


# ---- pictures for the rival
def test_boxes_follow_the_labelling_rules_after_the_class_was_changed():
    shell = {"box": [0, 0, 40, 30], "box_is": "shell"}
    assert class_box(shell | {"class": "helmet"}) == [0, 0, 40, 30]
    assert class_box(shell | {"class": "no_helmet"}) == pytest.approx([0, 0, 40, 53.33], abs=.01)
    assert class_box({"box": [0, 0, 36, 48], "box_is": "whole head", "class": "helmet"}) == pytest.approx([0, 0, 36, 30])


def test_removed_heads_are_grey_and_weak_people_get_no_label():
    img = np.zeros((100, 200, 3), np.uint8)
    kept = {"box": [10, 10, 30, 30], "box_is": "shell", "class": "helmet"}
    pic, text = picture(img, [kept], [{"box": [100, 10, 120, 25]}], [[PERSON, .9, 0, 0, 50, 100], [PERSON, .2, 90, 0, 150, 100], [VEST, .5, 0, 40, 50, 80]],
                        {PERSON: .4, VEST: .3})
    assert (pic[10:36, 100:120] == 114).all() and (pic[:, :99] == 0).all() and (img == 0).all()
    assert text == ["0 0.100000 0.200000 0.100000 0.200000", "5 0.125000 0.500000 0.250000 1.000000", "2 0.125000 0.600000 0.250000 0.400000"]
    assert yolo(6, [-10, 0, 100, 50], 200, 100) == "6 0.250000 0.250000 0.500000 0.500000"


# ---- near-copies, sheets, person numbers
def test_near_pairs():
    a = np.zeros((2, 256), bool)
    a[1, :50] = True
    train = a[[1, 0]].copy()
    train[0, 50:89] = True                                              # 39 answers differ from the second test picture
    assert near_pairs(a, train) == [(0, 0, 1), (39, 1, 0)]
    train[0, 89] = True
    assert near_pairs(a, train) == [(0, 0, 1)]


def test_sheet_pages():
    tiles = [tile(np.zeros((50, 100, 3), np.uint8), str(i), 60) for i in range(7)]
    pages = sheets(tiles, 3, 2)
    assert [p.shape for p in pages] == [(120, 180, 3), (60, 180, 3)] and (pages[1][:, 60:] == 255).all()


def test_person_numbers_survive_saving_and_the_sheet_shows_each_person_once():
    label = check_label(to_label({"people": [{"box": [0, 0, 100, 300], "who": 7, "head": "no_helmet", "head_box": [30, 0, 60, 40]},
                                             {"box": [200, 0, 300, 300], "head": None}]}))
    assert [b.get("who") for b in label["boxes"]] == [7, None, None] and "who" not in label["boxes"][2]
    heads = [{"who": 1, "box": [0, 0, 9, 30], "id": 2}, {"who": 1, "box": [0, 0, 9, 10], "id": 1}, {"who": 2, "box": [0, 0, 9, 5], "id": 3}, {"box": [0, 0, 1, 1], "id": 4}]
    assert sorted(h["id"] for h in largest_per_person(heads)) == [2, 3, 4]


# ---- scoring
LIMITS = {PERSON: .5, HELMET: .5, NO_HELMET: .5}


def test_second_step_uses_the_finder_only_for_the_place():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:, 1000:] = 255
    hc = HeadCheck(lambda cuts: np.array([[c.mean() / 255] for c in cuts]), [20.], -10., .5)
    det = Detections(np.array([[1100, 0, 1200, 400], [1130, 0, 1170, 50], [100, 0, 200, 400], [130, 0, 170, 50], [500, 0, 600, 400]], float),
                     np.array([.9] * 5), np.array([PERSON, HELMET, PERSON, NO_HELMET, PERSON]))
    people, s = e.second_step(img, det, LIMITS, hc)
    assert len(people.boxes) == 3 and [x["helmet"] for x in s] == [MISSING, OK, UNKNOWN]


def call(missing, flagged, who=None, found=True):
    return {"who": who, "missing": missing, "flagged": flagged, "found": found}


def test_tally_and_people():
    frames = [([call(True, True, 1), call(True, False, 2, found=False), call(False, True)], 2), ([call(True, True, 1), call(False, False)], 0)]
    a = e.tally(frames)
    assert a == {"cases": 3, "found": 2, "people_without": 2, "helmet_wearers": 2, "wearers_called": 1, "called_elsewhere": 2, "cases_whose_person_was_found": 2}
    assert e.by_person(frames) == {1: (2, 2), 2: (0, 1)}
    rows = [{"film": "x", "second": 10}, {"film": "x", "second": 31}]
    assert e.by_block(rows, frames, missing=False) == [(1, 1), (0, 1)]
    assert e.ranges([(2, 2), (0, 0)]) == [1, 1] and e.ranges([]) is None
    lo, hi = e.ranges([(1, 1)] * 5 + [(0, 1)] * 5)
    assert lo < .3 and hi > .7


def counts(cases=100, found=0, wearers=100, called=0, people=20, elsewhere=0):
    return {"cases": cases, "found": found, "helmet_wearers": wearers, "wearers_called": called, "people_without": people, "called_elsewhere": elsewhere}


def every(second, three, two=None, b=False):
    rest = {"detector_version_2": two or counts(), "colour_rule": counts(found=50, called=40), "always_alert": counts(found=95, called=95), "never_alert": counts()}
    return {"second_step": second, "detector_version_3": three} | rest


PHOTOS = {"photos": 60, "second_step_on_labelled_heads": 42}


def test_marks_at_their_borders():
    good = e.marks(every(counts(found=60), counts(found=45)), every(counts(cases=20, found=10, called=5, elsewhere=5), counts(called=3)), PHOTOS)
    assert [good[k] for k in good if k != "balance"] == [True] * 6
    bad = e.marks(every(counts(found=59), counts(found=45)), every(counts(cases=20, found=9, called=6, elsewhere=4), counts(called=3)),
                  PHOTOS | {"second_step_on_labelled_heads": 41})
    assert [bad[k] for k in bad if k != "balance"] == [False] * 5 + [True]


def test_calls_on_things_that_are_not_people_count_against_precision():
    marks = lambda n: e.marks(every(counts(), counts()), every(counts(cases=20, found=10, called=5, elsewhere=n), counts()), PHOTOS)["B_precision_and_recall_50_percent"]
    assert marks(5) is True and marks(6) is False                       # 10 right of 20, then of 21


def test_too_few_cases_give_no_verdict():
    a, b = every(counts(cases=29, found=29), counts()), every(counts(cases=19, wearers=59), counts(wearers=59))
    m = e.marks(a, b, {"photos": 39, "second_step_on_labelled_heads": 39})
    assert [m[k] for k in m if k != "balance"] == [None] * 6
    assert e.marks(every(counts(found=90, people=11), counts()), b, PHOTOS)["A_finds_60_percent"] is None


def test_always_alert_wins_nothing_and_a_better_rival_counts():
    a, b = every(counts(found=70), counts(found=90)), every(counts(called=4), counts(called=10))
    m = e.marks(a, b, PHOTOS)
    assert m["balance"]["always_alert"] == .5 and m["balance"]["never_alert"] == .5 and m["balance"]["second_step"] == .83
    assert m["balance"]["detector_version_3"] == .9 and m["beats_every_other_method"] is False


def test_moved_limit_of_the_rival():
    assert e.moved_limit({.1: 9, .2: 5, .3: 4, .4: 0}, 5) == .2 and e.moved_limit({.1: 9, .2: 5}, 1) == .2


def test_photo_is_shrunk_and_put_on_grey():
    photo, box = e.shrink(np.zeros((1000, 800, 3), np.uint8), [300, 100, 500, 366], 40)
    assert head_size(box) == pytest.approx(40) and photo.shape == (200, 160, 3)
    full, moved_box = e.on_grey(photo, box)
    assert full.shape == (1080, 1920, 3) and (full[440:640, 880:1040] == 0).all() and full[0, 0, 0] == 114
    assert moved_box == pytest.approx([940, 460, 980, 513.2])
    assert e.shrink(np.zeros((100, 100, 3), np.uint8), [0, 0, 20, 20], 40)[0].shape == (100, 100, 3)      # never enlarged


def test_what_a_detector_says_about_the_labelled_head():
    d = Detections(np.array([[0, 0, 40, 30], [2, 0, 42, 50], [300, 0, 340, 50]], float), np.array([.6, .7, .9]), np.array([HELMET, NO_HELMET, NO_HELMET]))
    assert e.head_there(d, LIMITS, [0, 0, 40, 53])[0] == MISSING
    assert e.head_there(d, LIMITS | {NO_HELMET: .95}, [0, 0, 40, 53]) == (OK, [0, 0, 40, 30])
    assert e.head_there(d, LIMITS, [600, 0, 640, 53]) == (UNKNOWN, None)


def test_nothing_is_scored_before_labels_and_checks_are_there(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "LABELS", tmp_path)
    missing = "\n".join(e.still_missing())
    for t3 in ("a", "b", "c"):
        assert f"labels of test {t3.upper()}" in missing and f"author_check_3{t3}.json" in missing


# ---- the stored development result
@pytest.mark.skipif(not (RESULTS / "headcheck_dev.json").exists(), reason="not trained")
def test_development_result_is_consistent():
    r = json.loads((RESULTS / "headcheck_dev.json").read_text(encoding="utf-8"))
    assert "not a test" in r["what"] and set(r["second_step"]) == {"09", "11", "12", "16", "19", "20"}
    called = sum(f["wearers_called"] for f in r["second_step"].values())
    assert called <= .05 * sum(r["helmet_wearers_with_a_cut_out_head"].values())
    for m in ("second_step", "detector_version_1", "detector_version_2", "colour_rule"):
        assert all(f["right"] + f["missed"] == f["missing"] == r["second_step"][k]["missing"] for k, f in r[m].items())


def test_the_review_belongs_to_the_drawn_pictures():
    r = json.loads((DATA / "openimages_review.json").read_text(encoding="utf-8"))
    assert not set(r["removed"]) & set(r["other_class"]) and max(r["removed"] + r["other_class"]) <= r["heads"]

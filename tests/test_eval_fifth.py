"""Scoring of the fifth version's test on made-up labels and networks. No film of that test exists yet."""
import json
import re
import subprocess

import cv2
import numpy as np
import pytest

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.config import HELMET, NO_HELMET, PERSON
from sitecam.detector import Detections
from sitecam.finder import Pose
from sitecam.headcheck import HeadCheck
from sitecam.label_store import check as by_the_rules
from sitecam.paths import ROOT
from tools import eval_fifth as e
from tools import eval_fourth as four
from tools import second_step_round as rnd
from tools.check_sheet import people_of_round_4
from tools.draft_labels import to_label


def person(i, x, head=None, who=1, tall=200, y=0):
    out = [{"id": i, "cls": "person", "box": [x, y, x + 60, y + tall], "person": None, "who": who}]
    shell = 22 if head == "helmet" else 40
    return out + ([{"id": i + 1, "cls": head, "box": [x + 15, y, x + 45, y + shell], "person": i}] if head else [])


def label(*people, unusable=False, ignore=None):
    more = [{"id": 999, "cls": "ignore", "box": ignore, "person": None}] if ignore else []
    return {"boxes": [b for p in people for b in p] + more, "unusable": unusable}


def found(*rows):
    """rows: (box, score, head box or None, state)"""
    d = Detections(np.array([r[0] for r in rows], float).reshape(-1, 4), np.array([r[1] for r in rows], float), np.full(len(rows), PERSON))
    return d, [r[2] for r in rows], [r[3] for r in rows]


# ---- whom a call fits
def test_a_call_fits_by_the_head_even_if_the_body_box_has_another_shape():
    lab = label(person(1, 100, "no_helmet", 1, tall=900))                     # labelled down to hidden feet
    short = ([95, 0, 165, 150], .9, [112, 2, 146, 44], MISSING)
    calls, nobody = e.fit(lab, *found(short))
    assert nobody == [] and calls[0]["flagged"] and calls[0]["found"]
    assert e.as_in_the_fourth_test(lab, found(short)[0], [MISSING]) == {"heads_without": 1, "found": 0, "helmet_wearers": 0, "wearers_called": 0, "calls_that_fit_nobody": 1}      # missed, and a call that fits nobody
    aside = ([95, 0, 165, 150], .9, [150, 2, 184, 44], MISSING)               # head 45 px to the side
    calls, nobody = e.fit(lab, *found(aside))
    assert len(nobody) == 1 and not calls[0]["found"]


def test_the_head_of_a_helmet_reaches_down_to_the_chin():
    lab = label(person(1, 100, "helmet", 1, tall=900))
    low = ([95, 0, 165, 150], .9, [112, 8, 148, 53], MISSING)                 # centre at 30, under the shell, in the face
    calls, nobody = e.fit(lab, *found(low))
    assert nobody == [] and calls[0]["flagged"] and not calls[0]["missing"]
    assert e.head_area([115, 0, 145, 22]) == [115, 0, 145, 40]


def test_the_head_decides_before_the_body_and_one_person_takes_one_box():
    lab = label(person(1, 100, "no_helmet", 1), person(3, 130, "helmet", 2))                                 # two people side by side, boxes overlap by a third
    first = ([128, 0, 192, 200], .9, [116, 0, 146, 40], MISSING)              # the body of the second person, the head of the first
    second = ([130, 0, 190, 200], .5, [146, 0, 176, 40], OK)
    calls, nobody = e.fit(lab, *found(first, second))
    assert [(c["who"], c["said"]) for c in calls] == [(1, MISSING), (2, OK)] and nobody == []
    twice = ([100, 0, 160, 200], .8, [115, 0, 145, 40], MISSING)
    calls, nobody = e.fit(lab, *found(first, second, twice))
    assert nobody == [[100, 0, 160, 200]] and calls[0]["said"] == MISSING     # a second call about the same person fits nobody


def test_without_a_head_the_body_decides_and_ignored_areas_and_small_people_are_exceptions():
    lab = label(person(1, 100, None, 1), person(3, 300, "no_helmet", 2, tall=79), ignore=[480, 0, 600, 200])
    calls, nobody = e.fit(lab, *found(([100, 0, 160, 200], .9, None, UNKNOWN), ([300, 0, 360, 85], .9, [315, 0, 345, 40], MISSING), ([500, 0, 560, 200], .9, [515, 0, 545, 40], MISSING),
                                     ([700, 0, 760, 200], .9, [715, 0, 745, 40], MISSING), ([900, 0, 960, 79], .9, [915, 0, 945, 40], MISSING)))
    assert calls == [] and nobody == [[700, 0, 760, 200]]


# ---- frames and wearers
def row(film, second, reserve=False):
    return {"name": f"{film}_{second:04d}", "film": film, "second": second, "reserve": reserve}


def test_at_most_100_wearers_count_per_film_in_a_drawn_order():
    frames = [(row(f, i), label(*(person(2 * k + 1, 70 * k, "helmet", 1000 * i + k) for k in range(12)), person(99, 1000, "no_helmet", 7))) for f in "ab" for i in range(10)]
    keep = e.counted_wearers(frames)
    assert len(keep) == 200 and keep == e.counted_wearers(frames[::-1]) and sum(n.startswith("a_") for n, _ in keep) == 100
    assert len({n for n, _ in keep}) == 20 and keep != {(r["name"], 2 * k + 1) for r, _ in frames for k in range(10)}      # drawn from all frames, not the first in the file
    c = e.cases(frames)
    assert (c["helmet_wearers"], c["films_with_helmet"], c["heads_without"], c["people_without"], c["films_without"]) == (200, 2, 20, 2, 2)


def test_enough_needs_every_number():
    assert e.enough(e.LEAST) and not any(e.enough(e.LEAST | {k: v - 1}) for k, v in e.LEAST.items())


def test_a_gap_in_the_film_takes_away_looks_and_nothing_moves():
    m = networks()
    around = {k: WHITE.copy() for k in range(-5, 6) if k and k != 2}                                        # nothing at 0.4 s after the frame
    assert m(WHITE, around)["version_5"][3] == [2, 0, 2] and m(WHITE, around | {2: WHITE.copy()})["version_5"][3] == [3, 0, 3]


def test_an_unusable_frame_is_replaced_by_the_next_reserve_of_its_film(monkeypatch):
    monkeypatch.setattr(e, "LEAST", {k: 0 for k in e.LEAST})
    rows = [row("a", 0), row("a", 10), row("b", 0), row("a", 5, True), row("a", 15, True), row("b", 5, True)]
    labels = {r["name"]: label(person(1, 0, "helmet")) for r in rows}
    names = lambda x: [r["name"] for r, _ in x[0]]
    assert names(e.frames_to_score(rows, labels.get)) == ["a_0000", "a_0010", "b_0000"]
    labels["a_0000"] = label(unusable=True)
    assert names(e.frames_to_score(rows, labels.get)) == ["a_0010", "a_0005", "b_0000"]
    del labels["a_0005"]
    frames, more, todo = e.frames_to_score(rows, labels.get)
    assert not more and "a_0005" in todo[0]
    monkeypatch.setattr(e, "LEAST", {k: 5 for k in e.LEAST})                  # too few: everything that is left joins
    frames, more, todo = e.frames_to_score(rows, (labels | {"a_0005": label(person(1, 0, "helmet"))}).get)
    assert more and todo == [] and len(frames) == 5


# ---- the versions
def white(limit, **k):
    return HeadCheck(lambda cuts: np.array([[c.mean() / 255] for c in cuts]), [1.], 0., limit, **k)           # white: 0.73


def networks():
    det = Detections(np.array([[100, 100, 200, 500], [135, 100, 165, 140]], float), np.array([.9, .9]), np.array([PERSON, HELMET]))
    p = np.zeros((3, 17, 3))
    p[0, :5], p[1, :5], p[2, :5] = (850, 120, .9), (860, 120, .9), (1500, 300, .9)
    pose = Pose(Detections(np.array([[800, 100, 900, 500], [840, 100, 960, 500], [1200, 0, 1900, 1080]], float), np.array([.8, .7, .6]), np.full(3, PERSON)), p)
    return e.Methods(lambda img, conf=.1: det, lambda img: pose, {PERSON: .5, HELMET: .5, NO_HELMET: .5}, {"version_3": white(.9), "version_4": white(.5), "version_5": white(.5, too_tall=.15, one_per_person=True), e.OTHER: white(.9, too_tall=.15, one_per_person=True)})


WHITE, DARK = np.full((1080, 1920, 3), 255, np.uint8), np.full((1080, 1920, 3), 240, np.uint8)


def test_every_version_has_its_own_finder_and_judgement():
    out = networks()(WHITE)
    x = {k: (p.boxes[:, 0].tolist(), s) for k, (p, _, s, _) in out.items()}
    assert set(out) == set(e.ENTRIES) and x["version_3"] == ([100], [OK])
    assert x["version_4"] == ([800, 840, 1200, 100], [MISSING] * 4)
    assert x["version_5"] == ([800, 1200, 100], [MISSING, UNKNOWN, MISSING])                               # one person per head; the large one is too close
    assert x[e.OTHER] == ([800, 1200, 100], [OK, UNKNOWN, OK])                                             # the same people, its own judgement
    assert x["always_alert"] == ([800, 1200, 100], [MISSING] * 3) and x["never_alert"][1] == [UNKNOWN] * 3
    assert out["version_5"][1][2] == [135, 100, 165, 140]
    for v in e.VERSIONS:                                                                                    # without pictures around the frame both ways are the same
        assert x[v] == x[v + e.SINGLE] and out[v][3] == out[v + e.SINGLE][3]


def test_three_looks_decide_and_the_single_frame_stands_beside_it():
    m = networks()
    for v, c in m.checks.items():                                                                           # bright 0.73 is above the limit, dark 0.27 below
        c.features, c.weights, c.offset, c.limit = (lambda cuts: np.array([[float(x.mean() > 250)] for x in cuts])), np.array([2.]), -1., .5
    around = lambda **k: {i: (WHITE if i in k["bright"] else DARK).copy() for i in range(-5, 6) if i}
    out = m(WHITE, around(bright=()))
    assert out["version_5" + e.SINGLE][2][0] == MISSING and out["version_5"][2][0] == OK and out["version_5"][3] == [3, 0, 3]
    assert out["version_3" + e.SINGLE][2] == [MISSING] and out["version_3"][2] == [OK]                      # the old versions get three looks as well
    out = m(DARK, around(bright=(-5, 5)))
    assert out["version_5" + e.SINGLE][2][0] == OK and out["version_5"][2][0] == MISSING
    out = m(WHITE, {k: np.zeros_like(WHITE) if k > 0 else DARK.copy() for k in range(-5, 6) if k})          # a cut behind the frame: only the look before it counts
    assert out["version_5"][3][0] == 2 and out["version_5"][2][0] == OK


def test_the_marks_of_the_single_frame_come_from_the_single_frame():
    calls = {v + s: v + s for v in e.VERSIONS for s in ("", e.SINGLE)}
    assert e.single_frame(calls) == {v: v + "_single_frame" for v in e.VERSIONS}


def test_which_network_version_5_uses_follows_from_the_speed_condition(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "RESULTS", tmp_path)
    write(tmp_path / "version_5.json", {"what": "x", "with_the_larger_network": {"model": "a.json"}, "with_the_small_network": {"model": "b.json"}})
    for chosen, files in (("with_the_larger_network", ("a.json", "b.json")), ("with_the_small_network", ("b.json", "a.json"))):
        write(tmp_path / "speed_condition.json", {"version_5": chosen})
        assert e.chosen_files() == files


# ---- the whole run and its lock
def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def folder(tmp_path, monkeypatch):
    paths = {"ROOT": tmp_path, "DATA": tmp_path / "data", "RESULTS": tmp_path / "results", "LABELS": tmp_path / "data" / "labels", "MODELS": tmp_path / "models", "FRAMES": tmp_path / "frames"}
    for name, p in paths.items():
        p.mkdir(parents=True, exist_ok=True)
        for m in (e, four):
            if hasattr(m, name):
                monkeypatch.setattr(m, name, p)
    monkeypatch.setattr(e, "write_result", lambda name, data: write(paths["RESULTS"] / name, data))
    monkeypatch.setattr(e.Methods, "load", classmethod(lambda cls: networks()))
    monkeypatch.setattr(e, "FILMS", 4)                                                                      # 4 films with 2 frames each: enough to try everything, and quick
    monkeypatch.setattr(e, "LEAST", {"heads_without": 8, "people_without": 4, "films_without": 4, "helmet_wearers": 8, "people_with_helmet": 4, "films_with_helmet": 4})
    rows, all_ = [], []
    picture = cv2.imencode(".jpg", np.full((1080, 1920, 3), 255, np.uint8))[1].tobytes()
    for f in range(4):
        for i in range(2):
            r = row(f"film{f}", 40 * i)
            (paths["FRAMES"] / f"{r['name']}.jpg").write_bytes(picture)
            for k in range(-5, 6):
                if k:
                    (paths["FRAMES"] / "looks").mkdir(exist_ok=True)
                    (paths["FRAMES"] / "looks" / f"{r['name']}_{k:+d}.jpg").write_bytes(picture)
            rows.append(r | {"middle_picture_differs_by": 1.0, "no_picture_at": [], "sha256": e.sha(paths["FRAMES"] / f"{r['name']}.jpg"), "looks": {str(k): e.sha(paths["FRAMES"] / "looks" / f"{r['name']}_{k:+d}.jpg") for k in range(-5, 6) if k}})
            bare = [{"id": 1, "cls": "person", "box": [800, 100, 900, 500], "person": None, "who": 1}, {"id": 2, "cls": "no_helmet", "box": [830, 100, 870, 150], "person": 1}]
            all_.append((rows[-1], label(bare, person(5, 100, "helmet", 2, tall=400, y=100))))
            write(paths["LABELS"] / "ai_draft" / f"{r['name']}.json", all_[-1][1] | {"done": True, "seconds": 0})
    photo = np.full((900, 600, 3), 255, np.uint8)                              # a close-up: the head is a third of the photo
    (paths["FRAMES"] / "photo_1.jpg").write_bytes(cv2.imencode(".jpg", photo)[1].tobytes())
    write(paths["LABELS"] / "ai_draft" / "photo_1.json", {"boxes": [{"id": 1, "cls": "person", "box": [100, 50, 500, 900], "person": None}, {"id": 2, "cls": "no_helmet", "box": [200, 60, 420, 360], "person": 1}],
                                                          "done": True, "unusable": False, "seconds": 0})
    monkeypatch.setattr(e, "manifest", lambda k: rows if k == 5 else [{"name": "photo_1", "reserve": False}])
    write(paths["DATA"] / "frames_manifest_5.json", {"frames": rows, "per_film": {f"film{f}": {"frames_planned": 2, "frames_drawn": 2} for f in range(4)}})
    write(paths["DATA"] / "thresholds_2.json", {})
    write(paths["LABELS"] / "check_sheet_5.json", {str(i + 1): p for i, p in enumerate(people_of_round_4(all_))})
    write(paths["LABELS"] / "author_check_5.json", {"named_wrong": []})
    for n in ("ppe2.onnx", "headcheck.json", "dinov2_small.onnx", "yolo11n_pose.onnx", "headcheck_4.json", "headcheck_5.json", "headcheck_5a.json", "dinov2_base.onnx"):
        write(paths["MODELS"] / n, n)
    h = {p.name: e.sha(p) for p in paths["MODELS"].iterdir()}
    for name, d in (("third_version", {"models_sha256": h}), ("pose_export", {"file_sha256": h["yolo11n_pose.onnx"]}), ("headcheck_dev_4", {"model_sha256": h["headcheck_4.json"]}),
                    ("speed_condition", {"version_5": "with_the_larger_network"}), ("program_speed_5", {"minutes": 10, "pictures_per_second": 8, "models_sha256": {"headcheck_5.json": "x"}}),
                    ("version_5", {k: {"model": f, "model_sha256": h[f], "features_file": n, "features_sha256": h[n]} for k, f, n in (
                        ("with_the_larger_network", "headcheck_5.json", "dinov2_base.onnx"), ("with_the_small_network", "headcheck_5a.json", "dinov2_small.onnx"))})):
        write(paths["RESULTS"] / f"{name}.json", d)
    for d in ("sitecam", "tools", "docs"):
        write(tmp_path / d / "x.py", 1)
    (tmp_path / ".gitignore").write_text("models/\nframes/\n")
    commit(tmp_path, "init", "-q")
    return tmp_path


def commit(where, *first):
    for args in (first, ("add", "."), ("-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-m", "x")):
        if args:
            subprocess.run(["git", *args], cwd=where, check=True, capture_output=True)


def score(monkeypatch, *args):
    monkeypatch.setattr(e.sys, "argv", ["eval_fifth", *args])
    e.main()


def test_it_scores_three_versions_once(folder, monkeypatch, capsys):
    with pytest.raises(SystemExit) as ok:
        score(monkeypatch, "--check")
    assert ok.value.code == 0 and "everything is there" in capsys.readouterr().out
    score(monkeypatch)
    r = json.loads((folder / "results" / e.RESULT).read_text(encoding="utf-8"))
    assert set(r["entries"]) == set(e.ENTRIES) and r["frames"] == 8 and r["enough_cases"] and not r["additional_frames_were_needed"]
    three, v4, v5 = (r["entries"][f"version_{k}"] for k in (3, 4, 5))
    assert [x["found"] for x in (three, v4, v5)] == [0, 8, 8] and [x["wearers_called"] for x in (three, v4, v5)] == [0, 8, 8]
    assert [x["calls_that_fit_nobody"] for x in (three, v4, v5)] == [0, 16, 0]                              # version 4: a second box and somebody too close, per frame
    m = r["marks"]
    assert (m["1_finds_60_percent"], m["2_at_most_5_percent_of_wearers"], m["3_ten_points_more_than_version_3"], m["4_at_most_10_calls_per_100_frames_that_fit_nobody"]) == (True, False, True, True)
    assert r["marks_from_the_single_frame"]["found"] == m["found"] == 1 and r["calls_that_fit_nobody"]["found_people_by_number_of_judgements"] == {"3": 16, "0": 8}
    assert r["every_film_once"]["version_5"] == {"found": 1, "wearers_called": 1} and len(r["per_film"]["version_4"]) == 4
    assert r["counted_as_in_the_fourth_test"]["version_4"] == {"heads_without": 8, "found": 8, "helmet_wearers": 8, "wearers_called": 8, "calls_that_fit_nobody": 16} and "counted" not in str(r["calls_that_fit_nobody"])
    assert len(r["starts"]) == 1 and "why_again" not in r["starts"][0] and r["films_with_fewer_frames_than_planned"] == [] and r["frames_per_film"]["film3"]["scored"] == 2
    p = json.loads((folder / "results" / e.PHOTOS).read_text(encoding="utf-8"))                             # white: "no hard hat" for both; on its own the photo would be too close
    assert p["photos"] == 1 and p["version_5"] == p["version_4"] == {"called": 1, "not_judged": 0}
    for args in ((), ("--again", "x"), ("--photos",)):
        with pytest.raises(SystemExit, match="scored once"):
            score(monkeypatch, *args)
    commit(folder)
    (folder / "results" / e.RESULT).unlink()
    with pytest.raises(SystemExit, match="scored once"):
        score(monkeypatch)


def stops(*_):
    raise RuntimeError("the computer went off")


def test_after_a_crash_the_scoring_goes_on_only_with_the_same_labels_and_says_so(folder, monkeypatch):
    whole = e.run
    monkeypatch.setattr(e, "run", stops)
    with pytest.raises(RuntimeError):
        score(monkeypatch)
    assert (folder / "results" / e.STARTED).exists() and not (folder / "results" / e.RESULT).exists()
    monkeypatch.setattr(e, "run", whole)
    with pytest.raises(SystemExit) as stop:                                                                 # the note is not committed yet
        score(monkeypatch, "--again", "power cut")
    assert stop.value.code == 1
    commit(folder)
    with pytest.raises(SystemExit, match="did not finish"):
        score(monkeypatch)
    relabel(folder, lambda d: d["boxes"][0].update(box=[801, 100, 900, 500]))
    commit(folder)
    with pytest.raises(SystemExit, match="not the same as at the first start: film0_0000.json"):
        score(monkeypatch, "--again", "power cut")
    relabel(folder, lambda d: d["boxes"][0].update(box=[800, 100, 900, 500]))
    commit(folder)
    score(monkeypatch, "--again", "power cut")
    starts = json.loads((folder / "results" / e.RESULT).read_text(encoding="utf-8"))["starts"]
    assert len(starts) == 2 and starts[1]["why_again"] == "power cut" and starts[0]["commit"] != starts[1]["commit"]
    commit(folder)
    (folder / "results" / e.STARTED).unlink()
    (folder / "results" / e.RESULT).rename(folder / "elsewhere.json")
    monkeypatch.setattr(four, "scored_before", lambda name: name == e.STARTED)
    commit(folder)
    with pytest.raises(SystemExit, match="has to be restored"):
        score(monkeypatch)


def test_a_crash_with_the_photos_leaves_the_main_result_alone(folder, monkeypatch):
    whole = e.photo_check
    monkeypatch.setattr(e, "photo_check", stops)
    with pytest.raises(RuntimeError):
        score(monkeypatch)
    main = (folder / "results" / e.RESULT).read_bytes()
    monkeypatch.setattr(e, "photo_check", whole)
    with pytest.raises(SystemExit, match="scored once"):
        score(monkeypatch, "--again", "x")
    score(monkeypatch, "--photos")
    assert json.loads((folder / "results" / e.PHOTOS).read_text(encoding="utf-8"))["photos"] == 1 and (folder / "results" / e.RESULT).read_bytes() == main


def test_a_photo_without_a_judgement_is_counted_and_does_not_stop_the_check(folder, monkeypatch):
    m = networks()
    monkeypatch.setattr(m.checks["version_5"], "scores", lambda img, boxes: [None] * len(boxes))
    got = e.photo_check(e.LabelStore(folder / "data/labels/ai_draft", e.manifest("3c")).usable(), m)
    assert got["photos"] == 1 and got["version_5"] == {"called": 0, "not_judged": 1} and got["version_4"] == {"called": 1, "not_judged": 0}


def test_the_photos_come_last(folder, monkeypatch):
    with pytest.raises(SystemExit, match="after the main result"):
        score(monkeypatch, "--photos")


def test_a_film_that_loses_frames_is_named(folder, monkeypatch, capsys):
    relabel(folder, lambda d: d.update(boxes=[], unusable=True, why="child"))
    monkeypatch.setattr(e, "author", lambda *a: ({}, []))
    commit(folder)
    with pytest.raises(SystemExit) as ok:
        score(monkeypatch, "--check")
    assert ok.value.code == 0 and "fewer frames than planned: film0, 1 of 2; 2 drawn; unusable: 1 child" in capsys.readouterr().out
    score(monkeypatch)
    r = json.loads((folder / "results" / e.RESULT).read_text(encoding="utf-8"))
    assert r["films_with_fewer_frames_than_planned"] == ["film0"] and r["frames_per_film"]["film0"] == {"planned": 2, "drawn": 2, "scored": 1, "unusable": {"child": 1}, "with_a_gap": 0}
    assert r["marks"]["1_finds_60_percent"] is None and "share" not in str(r["entries"]["version_5"]["with_a_hard_hat"])      # 7 of the 8 cases asked for


def test_the_labeller_sees_what_is_left_and_nothing_else(folder, monkeypatch, capsys):
    score(monkeypatch, "--labels")
    assert capsys.readouterr().out == "nothing is left\n"
    relabel(folder, lambda d: d.update(done=False))
    score(monkeypatch, "--labels")
    assert capsys.readouterr().out == "finished labels of 1 frames, for example film0_0000\n"


def test_the_labelling_rules_fit_the_program():
    text = (ROOT / "docs" / "labelling_rules_5.md").read_text(encoding="utf-8")
    assert re.findall(r"^\| `(\w+)` \|", text, re.M) == list(e.REASONS)
    example = by_the_rules(to_label(json.loads(re.search(r"```json\n(.*?)```", text, re.S)[1])))
    assert example["done"] and [b.get("who") for b in example["boxes"] if b["cls"] == "person"] == [101, 102, 103] and sum(b["cls"] == "ignore" for b in example["boxes"]) == 1
    title = by_the_rules(to_label(json.loads(re.search(r"For an unusable picture: `(.*?)`", text)[1])))
    assert title["unusable"] and title["done"] and title["why"] in e.REASONS
    assert e.whole_height([0, 0, 121, 162]) <= .15 * 1080 < min(e.whole_height([0, 0, 122, 162]), e.whole_height([0, 0, 121, 163])) and "more than 162 px tall or more than 121 px wide" in text


def relabel(folder, change):
    p = sorted((folder / "data/labels/ai_draft").glob("*.json"))[0]
    d = json.loads(p.read_text())
    change(d)
    write(p, d)


def renamed(folder, monkeypatch, change):
    rows = [change(dict(r)) for r in e.manifest(5)]
    monkeypatch.setattr(e, "manifest", lambda k: [r for r in rows if r] if k == 5 else [])


@pytest.mark.parametrize("damage, message", [
    (lambda f, m: (f / "data/frames_manifest_5.json").unlink(), "the frames are not drawn"),
    (lambda f, m: sorted((f / "data/labels/ai_draft").glob("*.json"))[0].unlink(), "finished labels of 1 frames"),
    (lambda f, m: relabel(f, lambda d: d["boxes"][1].update(box=[780, 100, 910, 270])), "film0_0000: a head is taller than 15% of the picture"),
    (lambda f, m: relabel(f, lambda d: d.update(boxes=[], done=False)), "finished labels of 1 frames"),
    (lambda f, m: relabel(f, lambda d: d.update(boxes=[])), "film0_0000: nobody of 80 px"),
    (lambda f, m: relabel(f, lambda d: d.update(boxes=[], unusable=True)), "film0_0000: unusable without a reason"),
    (lambda f, m: relabel(f, lambda d: d["boxes"][0].update(who=2)), "film0_0000: two people with the same number"),
    (lambda f, m: relabel(f, lambda d: d["boxes"][0].pop("who")), "film0_0000: a person without a number"),
    (lambda f, m: (f / "models/headcheck_5.json").write_text("other"), "models/headcheck_5.json is missing or not the locked file"),
    (lambda f, m: (f / "data/labels/author_check_5.json").unlink(), "author_check_5.json"),
    (lambda f, m: (f / "tools/x.py").write_text("2"), "not committed"),
    (lambda f, m: next((f / "frames/looks").glob("*.jpg")).unlink(), "1 frames without the ten pictures around them"),
    (lambda f, m: renamed(f, m, lambda r: r | {"looks": {k: v for k, v in r["looks"].items() if k != "4"}} if r["name"] == "film3_0040" else r), "1 frames without the ten pictures around them"),
    (lambda f, m: renamed(f, m, lambda r: r | {"middle_picture_differs_by": 6.1} if r["name"] == "film3_0040" else r), "1 frames whose middle picture"),
    (lambda f, m: renamed(f, m, lambda r: r | {"second": 2} if r["name"] == "film3_0040" else r), "film3: frames less than 3 seconds apart"),
    (lambda f, m: (f / "results/program_speed_5.json").unlink(), "ten minutes of the whole program"),
    (lambda f, m: write(f / "results/program_speed_5.json", {"minutes": 10, "pictures_per_second": 4.9, "models_sha256": {"headcheck_5.json": "x"}}), "the program with the larger network is below 5"),
    (lambda f, m: (f / "results/speed_condition.json").unlink(), "which network version 5 uses is not decided"),
    (lambda f, m: (f / "models/dinov2_base.onnx").write_text("other"), "models/dinov2_base.onnx is missing or not the locked file"),
    (lambda f, m: renamed(f, m, lambda r: r | {"film": "bam"} if r["film"] == "film3" else r), "the film bam was used before"),
    (lambda f, m: renamed(f, m, lambda r: None if r["film"] == "film3" else r), "only 3 films with usable frames"),
    (lambda f, m: [write(p, json.loads(p.read_text()) | {"boxes": [], "unusable": True, "why": "nobody"}) for p in (f / "data/labels/ai_draft").glob("film3_*.json")], "only 3 films with usable frames"),
    (lambda f, m: renamed(f, m, lambda r: None if r["name"] == "film3_0040" else r), "film3: 1 frames in the list, but 2 drawn")])
def test_it_refuses_while_something_is_missing_or_against_the_plan(folder, monkeypatch, capsys, damage, message):
    damage(folder, monkeypatch)
    with pytest.raises(SystemExit) as stop:
        score(monkeypatch)
    assert stop.value.code == 1 and message in capsys.readouterr().out and not (folder / "results" / e.RESULT).exists()


def test_speed_of_version_5_has_its_own_file_and_must_be_measured_with_the_chosen_network(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "RESULTS", tmp_path)
    monkeypatch.setattr(e, "chosen_files", lambda: ("a.json", "b.json"))
    assert e.speed_mark() is None
    for minutes, fps, model, want in ((9, 9, "a.json", None), (10, 5, "a.json", True), (10, 4.9996, "a.json", False), (10, 9, "b.json", None)):
        write(tmp_path / "program_speed_5.json", {"minutes": minutes, "pictures_per_second": fps, "models_sha256": {model: "x"}})
        assert e.speed_mark() is want


# ---- the round before the plan was fixed
def test_the_limit_aims_at_half_of_the_mark_if_enough_heads_are_found():
    rows = [{"kind": k, "group": g, "tall": False} for g in ("bam", "malta") for k in ["worn"] * 40 + ["bare"] * 10]
    worn = [.9, .8, .7, .6] + [.1] * 36
    n = dict.fromkeys(rnd.GROUPS, 10)
    high, low = np.array((worn + [.95] * 10) * 2), np.array((worn + [.95] * 6 + [.75] * 4) * 2)
    assert rnd.aim(rows, {"film": high, "place": high}, n) == (.81, .025)      # 2 of 80 wearers
    assert rnd.aim(rows, {"film": low, "place": low}, n) == (.71, .05)         # only 6 of 10 heads at the stricter limit: 4 of 80 wearers
    one = np.array(worn + [.95] * 10 + worn + [.95] * 4 + [.75] * 6)
    assert rnd.aim(rows, {"film": one, "place": one}, n, ["bam"])[1] == .025   # Malta is not looked at


def test_changed_cut_outs_keep_their_size_and_are_all_different():
    img = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)
    rng = np.random.default_rng(1)
    c = [rnd.changed(img, [100, 100, 160, 180], rng, False) for _ in range(60)]
    assert all(x.shape == (224, 224, 3) and x.dtype == np.uint8 for x in c) and len({x.tobytes() for x in c}) == 60
    assert min(x.mean() for x in c) < 60 and max(x.mean() for x in c) > 140 and 5 <= sum(np.ptp(x.astype(int), axis=2).max() == 0 for x in c) <= 27


def test_limits_come_from_the_other_places_at_equal_heads():
    rows = [{"kind": k, "group": g, "tall": False} for g in ("bam", "malta") for k in ("bare", "bare", "worn", "worn")]
    ref, new = np.array([.9, .6, .7, .1] * 2), np.array([.95, .8, .5, .1] * 2)
    n = dict.fromkeys(rnd.GROUPS, 10)
    limits = dict.fromkeys(rnd.PLACES, .55)
    a, b = (rnd.at_equal_heads(rows, s, ref, n, limits) for s in (ref, new))
    assert a["bam"] | {"limit": 0} == b["bam"] | {"limit": 0, "wearers_called": 1} and b["bam"]["wearers_called"] == 0 and b["bam"]["limit"] == .8 and a["bam"]["limit"] == .6
    changed = ref.copy()
    changed[:4] = 0                                                            # what happens in Bam does not move the limit for Bam
    assert rnd.at_equal_heads(rows, changed, ref, n, limits)["bam"]["limit"] == .6


def test_rule_of_the_round():
    now = lambda **k: {"wearers_called": 48, "mean_share_of_wearers_called_per_place": .08, "worst_share": .18, "found": 346, "heads_without": 521} | k
    assert rnd.helps(now(wearers_called=40), now()) and not rnd.helps(now(wearers_called=41), now())
    for worse in ({"mean_share_of_wearers_called_per_place": .081}, {"worst_share": .19}, {"found": 340}):
        assert not rnd.helps(now(wearers_called=30, **worse), now())
    assert rnd.helps(now(wearers_called=30, found=341), now())


def test_summary_leaves_out_places_with_few_wearers():
    t = lambda c, w: {"heads_without": 5, "found": 3, "helmet_wearers": w, "wearers_called": c, "calls_that_fit_nobody": 1, "frames": 20, "limit": .5}
    s = rnd.summary({"a": t(1, 100), "b": t(3, 15), "c": t(5, 14)})
    assert s["worst_place"] == "b" and s["worst_share"] == .2 and s["mean_share_of_wearers_called_per_place"] == pytest.approx(.105) and s["wearers_called"] == 9


def test_the_average():
    half = lambda v: type("M", (), {"predict_proba": lambda self, x: np.full((len(x), 2), v)})()
    assert rnd.Mean(half(.2), half(.6)).predict_proba(np.zeros((3, 1))).tolist() == [[pytest.approx(.4)] * 2] * 3

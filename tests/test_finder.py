"""The wider finder on made-up boxes and points: joining people, placing heads, and its place in the pipeline."""
from types import SimpleNamespace

import numpy as np
import pytest

from sitecam import finder as f
from sitecam import run
from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.config import HELMET, NO_HELMET, NO_VEST, PERSON, POSE_PERSON
from sitecam.detector import Detections
from sitecam.headcheck import HeadCheck, head_size
from sitecam.pipeline import Pipeline
from sitecam.tracker import PersonTracker


def det(*rows):
    """rows: (class, score, box)"""
    return Detections(np.array([r[2] for r in rows], float).reshape(-1, 4), np.array([r[1] for r in rows], float), np.array([r[0] for r in rows], int))


def points(face=None, left=None, right=None, score=.9):
    """17 points, all unsure except the given ones"""
    p = np.zeros((17, 3))
    if face:
        p[:5] = (*face, score)
    for i, s in ((5, left), (6, right)):
        if s:
            p[i] = (*s, score)
    return p


def pose(*people):
    """people: (score, box, points)"""
    return f.Pose(det(*((PERSON, s, b) for s, b, _ in people)), np.array([p for *_, p in people]).reshape(-1, 17, 3))


BOX = [100, 100, 200, 500]
NOTHING = points()


# ---- output of the network
def test_decode_pose_returns_picture_pixels_without_doubles():
    raw = np.zeros((1, 56, 3), np.float32)
    raw[0, :5, 0] = 640, 368, 80, 160, .9
    raw[0, 5:8, 0] = 650, 300, .7                                      # the nose
    raw[0, :5, 1] = 641, 368, 80, 160, .8                              # the same person again
    raw[0, :5, 2] = 100, 100, 20, 20, .09                              # too weak
    p = f.decode_pose(raw, 2 / 3, 0, 8, (1080, 1920))
    assert p.people.boxes.tolist() == [pytest.approx([900, 420, 1020, 660])] and p.people.scores[0] == pytest.approx(.9) and p.people.cls.tolist() == [PERSON]
    assert p.points.shape == (1, 17, 3) and p.points[0, 0] == pytest.approx([975, 438, .7])


def test_an_empty_picture_gives_nobody():
    p = f.decode_pose(np.zeros((1, 56, 10), np.float32), 1, 0, 0, (100, 100))
    d = det()
    assert len(p.people.boxes) == 0 and len(f.sure_people(d, p, .5).boxes) == 0 and f.heads(np.zeros((0, 4)), d, p) == []
    assert f.heads([BOX], d, p)[0].box is None


# ---- people
def test_people_of_both_networks_are_joined_and_nobody_counts_twice():
    d = det((PERSON, .9, [100, 100, 200, 480]), (PERSON, .6, [600, 100, 700, 500]), (PERSON, .37, [900, 100, 1000, 500]), (HELMET, .9, [120, 100, 160, 130]))
    p = pose((.8, BOX, NOTHING), (.35, [300, 100, 400, 500], NOTHING), (.34, [1200, 100, 1300, 500], NOTHING))
    s = f.sure_people(d, p, .38)
    assert s.boxes[:, 0].tolist() == [100, 300, 600] and s.boxes[0, 3] == 500           # the pose network's box stays, the detector's 0.37 is under its limit
    assert s.scores.tolist() == [.8, .35, .6] and set(s.cls) == {PERSON}


def test_two_boxes_show_one_person_when_they_overlap_or_one_lies_inside_the_other():
    there = np.array([[0, 0, 100, 400]], float)
    assert f.is_there([0, 0, 100, 180], there)                         # overlap 0.45
    assert f.is_there([20, 0, 60, 100], there)                         # overlap 0.1, but wholly inside
    assert not f.is_there([75, 0, 175, 160], there)                    # a neighbour: a quarter of the smaller box is shared
    assert f.is_there([20, 0, 120, 160], there) and not f.is_there([30, 0, 130, 160], there)      # 80% and 70% inside
    assert not f.is_there([0, 0, 9, 9], np.zeros((0, 4)))
    assert f.is_there([0, 150, 100, 550], there) and not f.is_there([0, 160, 100, 560], there)    # overlap 0.455 and 0.43, only 62% and 60% inside


def test_tracker_gets_weak_boxes_too_but_none_that_may_start_a_track():
    d = det((PERSON, .5, [600, 100, 700, 500]), (PERSON, .37, [900, 100, 1000, 500]), (PERSON, .2, [102, 100, 200, 500]))
    p = pose((.8, BOX, NOTHING), (.2, [1200, 100, 1300, 500], NOTHING))
    t = f.people_for_tracker(d, p, .38)
    assert dict(zip(t.boxes[:, 0], t.scores)) == {100: .8, 600: .5, 1200: .2, 900: pytest.approx(.349)}
    low = f.people_for_tracker(det((PERSON, .3, BOX)), pose(), .25)    # a detector with a lower limit than the tracker: still sure
    assert low.scores.tolist() == [POSE_PERSON]


# ---- heads
def test_size_and_place_from_face_and_shoulders():
    b = f.head_from_points(BOX, points((150, 160), (120, 220), (180, 220)))
    size = .5584192 * 60 + .0452958 * 400 + .0977226 * 100
    assert b == pytest.approx([150 - size / 2, 160 - .7889295 * size, 150 + size / 2, 160 - .7889295 * size + 1.25 * size])
    assert head_size(b) == pytest.approx(size)                         # the second step cuts out what was meant


def test_size_from_the_box_when_a_shoulder_is_missing():
    b = f.head_from_points(BOX, points((150, 160), (120, 220)))
    assert b[2] - b[0] == pytest.approx(.0865214 * 400 + .1599547 * 100) and (b[0] + b[2]) / 2 == 150


def test_from_behind_the_head_is_above_the_shoulders_but_not_above_the_person():
    size = .0865214 * 400 + .1599547 * 100
    b = f.head_from_points(BOX, points(None, (120, 220), (180, 220)))
    assert b[:2] == pytest.approx([150 - size / 2, 220 - 1.4181412 * size])
    assert f.head_from_points(BOX, points(None, (120, 130), (180, 130)))[1] == 100
    assert f.head_from_points(BOX, points(None, (120, 220))) is None and f.head_from_points(BOX, NOTHING) is None


def test_unsure_points_do_not_count():
    assert f.head_from_points(BOX, points((150, 160), (120, 220), (180, 220), score=.49)) is None
    assert f.head_from_points(BOX, points((150, 160), score=.5)) is not None
    mixed = points((150, 160))
    mixed[0] = (900, 900, .3)                                          # an unsure nose does not pull the head away
    assert (f.head_from_points(BOX, mixed)[0] + f.head_from_points(BOX, mixed)[2]) / 2 == 150


def test_the_detectors_head_comes_first_then_the_points_then_nothing():
    face = points((150, 160), (120, 220), (180, 220))
    p = pose((.8, BOX, face), (.8, [300, 100, 400, 500], face + [200, 0, 0]), (.8, [500, 100, 600, 500], NOTHING))
    d = det((NO_HELMET, .10, [130, 100, 170, 150]), (HELMET, .09, [330, 100, 370, 130]))
    out = f.heads(p.people.boxes, d, p)
    assert out[0].box == [130, 100, 170, 150]                          # the box of the detector, at exactly its limit
    assert out[1].box is not None and out[1].box != [330, 100, 370, 130] and (out[1].box[0] + out[1].box[2]) / 2 == 350
    assert out[2].box is None and all(x.status == UNKNOWN for x in out)


def test_points_are_only_used_for_a_person_they_fit():
    face = points((150, 160), (120, 220), (180, 220))
    p = pose((.2, BOX, face))                                          # a weak person of the pose network may still place the head
    assert f.heads([[100, 100, 200, 480]], det(), p)[0].box is not None
    assert f.heads([[170, 100, 270, 500]], det(), p)[0].box is None    # the neighbour: overlap 0.18


# ---- in the pipeline
def bright():
    return HeadCheck(lambda cuts: np.array([[c.mean() / 255] for c in cuts]), [20.], -10., .5)


LIMITS = {PERSON: .5, HELMET: .5, NO_HELMET: .5, NO_VEST: .5}
FRAME = np.full((1080, 1920, 3), 255, np.uint8)


def play(detector, network, n=25, tracker=None):
    p = Pipeline(detector, tracker or PersonTracker(high=POSE_PERSON), LIMITS, "test", "test", headcheck=bright(), finder=f.WideFinder(network, LIMITS[PERSON]))
    return p, [a for i in range(n) for a in p.process(i / 5, FRAME)]


def test_a_person_that_only_the_pose_network_sees_is_reported_once():
    person = (.6, [500, 100, 660, 500], points((580, 150), (540, 230), (620, 230)))
    p, alerts = play(lambda frame: det(), lambda frame: pose(person))
    assert [(a["missing"], a["ts"]) for a in alerts] == [("helmet", pytest.approx(3.0))] and p.counts.frames == 25
    assert play(lambda frame: det(), lambda frame: pose((.3, *person[1:])))[1] == []          # too weak to start a track


def test_vests_keep_their_own_rule_and_limit():
    person = (.6, [500, 100, 660, 500], NOTHING)
    vest = lambda score: lambda frame: det((NO_VEST, score, [520, 180, 640, 330]))
    assert [a["missing"] for a in play(vest(.6), lambda frame: pose(person))[1]] == ["vest"]
    assert play(vest(.4), lambda frame: pose(person))[1] == []


def test_what_the_detector_calls_the_head_does_not_matter():
    seen = lambda c: lambda frame: det((PERSON, .9, [500, 100, 660, 500]), (c, .2, [560, 100, 600, 152]))
    for c in (HELMET, NO_HELMET):
        assert len(play(seen(c), lambda frame: pose())[1]) == 1
    p = Pipeline(seen(HELMET), PersonTracker(high=.5), LIMITS, "test", "test", headcheck=bright())
    assert [a for i in range(25) for a in p.process(i / 5, FRAME)] == []                       # the old finder: 0.2 is under its limit


def test_the_wide_finder_needs_the_second_step():
    with pytest.raises(ValueError):
        Pipeline(None, None, LIMITS, "test", "test", finder=f.WideFinder(None, .5))


# ---- choosing the finder on the command line
@pytest.fixture
def built(monkeypatch, tmp_path):
    for name in ("Detector", "PoseNet"):
        monkeypatch.setattr(run, name, lambda path, runtime, name=name: (name, path.name, runtime))
    monkeypatch.setattr(run.HeadCheck, "load", classmethod(lambda cls, path, features, runtime: SimpleNamespace(file=path.name, one_per_person="5" in path.name)))
    for name in ("ppe2.onnx", "yolo11n_pose.onnx", "headcheck_4.json", "headcheck_5.json", "headcheck.json", "dinov2_small.onnx"):
        (tmp_path / name).write_text("x")
    files = [f"--{k}={tmp_path / v}" for k, v in (("model", "ppe2.onnx"), ("pose", "yolo11n_pose.onnx"), ("features", "dinov2_small.onnx"))]

    def make(*more, second="headcheck_4.json"):
        second = [] if second is None else [f"--headcheck={tmp_path / second}"]
        return run.build(run.arguments().parse_args(["--source=rtsp://x/site", *files, *second, *more]), None)
    return make


def test_the_new_finder_is_the_normal_one_and_the_old_one_a_setting(built):
    p = built("--runtime=openvino-GPU.0")
    limits = run.load_thresholds(run.DATA / "thresholds_2.json")
    assert p.finder.pose == ("PoseNet", "yolo11n_pose.onnx", "openvino-GPU.0") and p.finder.person_limit == limits[PERSON]
    assert p.headcheck.file == "headcheck_4.json" and not p.finder.one and p.tracker._new().args.track_high_thresh == POSE_PERSON
    old = built("--finder=old", second="headcheck.json")
    assert old.finder is None and old.headcheck.file == "headcheck.json" and old.tracker._new().args.track_high_thresh == limits[PERSON]
    assert built(second="headcheck_5.json").finder.one                 # the fifth version is switched on by the file of its second step
    alone = built("--finder=old", "--headcheck=none", second=None)
    assert alone.finder is None and alone.headcheck is None


def test_settings_that_cannot_work_are_refused(built, tmp_path):
    with pytest.raises(SystemExit, match="needs --finder old"):
        built("--headcheck=none", second=None)
    (tmp_path / "yolo11n_pose.onnx").unlink()
    with pytest.raises(SystemExit, match="not found: yolo11n_pose.onnx"):
        built()
    assert built("--finder=old").finder is None                        # the old finder does not need it

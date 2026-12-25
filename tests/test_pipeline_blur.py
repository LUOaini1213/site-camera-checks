"""A made-up scene: one person walks right by 10 px per frame, 5 frames per second."""
import cv2
import numpy as np
import pytest

from sitecam.blur import blur_areas, crop_around, face_areas
from sitecam.config import HELMET, NO_HELMET, PERSON
from sitecam.detector import Detections
from sitecam.events import EventStore
from sitecam.pipeline import Pipeline
from sitecam.tracker import PersonTracker

LIMITS = {PERSON: .5, HELMET: .5, NO_HELMET: .5}


class Scene:
    """head(i) gives the class of the head box in frame i, or None."""

    def __init__(self, head, score=.9, tall=400):
        self.head, self.score, self.tall, self.i = head, score, tall, -1

    def __call__(self, frame):
        self.i += 1
        x = 100 + 10 * self.i
        rows = [(PERSON, .9, [x, 100, x + self.tall * .4, 100 + self.tall])]
        c = self.head(self.i)
        if c is not None:
            rows.append((c, self.score, [x + self.tall * .15, 100, x + self.tall * .25, 100 + self.tall * .13]))
        return Detections(np.array([r[2] for r in rows], float), np.array([r[1] for r in rows], float),
                          np.array([r[0] for r in rows], int))


def run(scene, n, store=None, session=lambda i: 0):
    p = Pipeline(scene, PersonTracker(high=.5), LIMITS, "test", "test", store)
    frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
    alerts = [a for i in range(n) for a in p.process(i / 5, frame, session(i))]
    return p, alerts


def test_one_alert_per_person_and_the_other_rules_count_more(tmp_path):
    store = EventStore(tmp_path)
    p, alerts = run(Scene(lambda i: NO_HELMET), 30, store)
    assert len(alerts) == 1 and alerts[0]["ts"] == pytest.approx(3.0) and alerts[0]["missing"] == "helmet"
    # 30 frames of 0.2 s: every one counts frame by frame; the 10 s timer speaks once
    assert p.counts.every_frame["helmet"] == 30 and p.counts.timer["helmet"] == 1 and p.counts.tracked["helmet"] == 1
    e = store.list()[0]
    assert e["frames_seen_missing"] == 16 and e["missing_since_seconds"] == 0 and (store.pictures / e["picture"]).is_file()


def test_helmet_or_nothing_seen_gives_no_alert():
    assert run(Scene(lambda i: HELMET), 30)[1] == []
    assert run(Scene(lambda i: None), 30)[1] == []


def test_weak_boxes_and_small_people_do_not_count():
    assert run(Scene(lambda i: NO_HELMET, score=.4), 30)[1] == []
    assert run(Scene(lambda i: NO_HELMET, tall=79), 30)[1] == []
    assert len(run(Scene(lambda i: NO_HELMET, tall=90), 30)[1]) == 1


def test_a_break_in_the_stream_starts_people_from_zero():
    p, alerts = run(Scene(lambda i: NO_HELMET), 25, session=lambda i: int(i >= 12))
    # 12 frames before the break (2.2 s) are lost; new count from frame 12 reaches 3 s at frame 27
    assert alerts == []
    p, alerts = run(Scene(lambda i: NO_HELMET), 30, session=lambda i: int(i >= 12))
    assert [a["ts"] for a in alerts] == [pytest.approx(5.4)] and alerts[0]["track"].startswith("s1-")


def test_track_numbers_survive_a_short_gap():
    t = PersonTracker(high=.5, keep_s=2)
    box = [100, 100, 260, 500]
    a = t.update([box], [.9], (1080, 1920))[0][0]
    for _ in range(5):
        assert t.update([], [], (1080, 1920)) == []
    assert t.update([box], [.9], (1080, 1920))[0][0] == a


# ---- blur
def test_face_areas_leave_helmet_and_hair_visible():
    helmet, bare = [100, 100, 140, 120], [300, 100, 340, 150]
    areas = face_areas([], [helmet, bare], [HELMET, NO_HELMET])
    assert areas[0] == pytest.approx([94, 116, 146, 144])       # from just above the brim to below the chin
    assert areas[1] == pytest.approx([296, 115, 344, 155])      # hair (top 30%) stays


def test_whole_head_area_goes_when_no_head_was_found():
    assert face_areas([[100, 100, 180, 400]], [], [])[0] == pytest.approx([100, 91, 180, 166])
    assert face_areas([[100, 100, 400, 400]], [], [])[0][3] == 250     # bent over: upper half
    # a person whose head box was found is not covered a second time
    assert len(face_areas([[100, 100, 180, 400]], [[120, 100, 160, 130]], [HELMET])) == 1


def test_blur_destroys_detail_inside_and_changes_nothing_outside():
    img = np.random.default_rng(1).integers(0, 255, (100, 100, 3), np.uint8)
    out = blur_areas(img, [[20, 20, 60, 60], [90, 90, 300, 300], [500, 500, 600, 600]])
    assert len(np.unique(out[20:60, 20:60].reshape(-1, 3), axis=0)) <= 16
    mask = np.ones((100, 100), bool)
    mask[20:60, 20:60] = mask[90:, 90:] = False
    assert (out[mask] == img[mask]).all() and not (out == img).all()


def test_saved_picture_is_blurred(tmp_path):
    store = EventStore(tmp_path)
    run(Scene(lambda i: NO_HELMET), 20, store)
    pic = cv2.imdecode(np.fromfile(str(store.pictures / store.list()[0]["picture"]), np.uint8), 0).astype(float)
    # alert in frame 15: person x 250..410, y 100..500, head box 310..350, 100..152 -> face 306..354, 115..157.
    # the crop starts at (90, 0) and is scaled by 640/660
    k = 640 / 660
    rough = lambda a: np.median(np.abs(np.diff(a, axis=1)))
    face = pic[int(118 * k):int(154 * k), int(218 * k):int(262 * k)]
    assert pic.shape[0] == 640 and rough(face) < 5 < 20 < rough(pic[300:400, 100:300])


def test_crop():
    assert crop_around(np.zeros((1080, 1920, 3), np.uint8), [900, 400, 1000, 600]).shape == (360, 260, 3)
    assert max(crop_around(np.zeros((1080, 1920, 3), np.uint8), [800, 100, 1100, 1000]).shape) == 640

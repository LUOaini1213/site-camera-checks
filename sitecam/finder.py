"""The wider finder of the fourth version: two networks look for people, and one of them also for points on their bodies.

People: those of YOLO11n-pose, plus those that only the site detector finds. Head: the detector's head box at a low limit; if there is
none, a box placed from the face points (or, from behind, from the shoulders); if there is neither, no head and later no judgement.
Rules, limits and reasons: docs/design.md, "Fourth version".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .associate import Part, judge
from .boxes import iou_matrix, nms_per_class
from .config import (FACE_BELOW_TOP, HELMET, LOW_CONF, NMS_IOU, NO_HELMET, PERSON, POSE_FITS, POSE_PERSON, POSE_POINT, SAME_HEAD, SAME_INSIDE,
                     SAME_IOU, SHOULDERS_BELOW_TOP, SITE_INPUT, SIZE_FROM_BOX, SIZE_FROM_FACE, WIDE_HEAD)
from .detector import Detections, load_network, net_input

FACE, SHOULDERS = slice(0, 5), slice(5, 7)       # nose, eyes, ears; then both shoulders (order of the COCO points)


@dataclass
class Pose:
    people: Detections       # class PERSON, best score first
    points: np.ndarray       # (n, 17, 3): x, y, score


def decode_pose(raw: np.ndarray, scale: float, left: float, top: float, shape: tuple[int, int], conf: float = LOW_CONF) -> Pose:
    """Turn the raw output (1, 4 + 1 + 51, cells) into people and their points in the original picture."""
    p = raw[0].T
    p = p[p[:, 4] >= conf]
    b = np.stack([(p[:, 0] - p[:, 2] / 2 - left) / scale, (p[:, 1] - p[:, 3] / 2 - top) / scale,
                  (p[:, 0] + p[:, 2] / 2 - left) / scale, (p[:, 1] + p[:, 3] / 2 - top) / scale], 1)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, shape[1])
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, shape[0])
    k = nms_per_class(b, p[:, 4], np.zeros(len(p), int), NMS_IOU)
    points = p[k, 5:].reshape(-1, 17, 3).copy()
    points[..., 0] = (points[..., 0] - left) / scale
    points[..., 1] = (points[..., 1] - top) / scale
    return Pose(Detections(b[k], p[k, 4].astype(float), np.full(len(k), PERSON)), points)


class PoseNet:
    """The exported YOLO11n-pose. runtime and exact: see load_network."""

    def __init__(self, model_path, runtime: str = "onnxruntime-cpu", threads: int = 0, exact: bool = False):
        self._run = load_network(model_path, runtime, threads, exact)

    def __call__(self, bgr: np.ndarray) -> Pose:
        x, s, left, top = net_input(bgr, SITE_INPUT)
        return decode_pose(self._run(x), s, left, top, bgr.shape[:2])


# ---- people
def is_there(box, people: np.ndarray) -> bool:
    """Is this person already in the list? Either the boxes overlap a lot, or most of the smaller one lies in the other."""
    if not len(people):
        return False
    w = np.minimum(box[2], people[:, 2]) - np.maximum(box[0], people[:, 0])
    h = np.minimum(box[3], people[:, 3]) - np.maximum(box[1], people[:, 1])
    shared = np.clip(w, 0, None) * np.clip(h, 0, None)
    smaller = np.minimum((box[2] - box[0]) * (box[3] - box[1]), (people[:, 2] - people[:, 0]) * (people[:, 3] - people[:, 1]))
    return bool((iou_matrix([box], people)[0] >= SAME_IOU).any() or (shared / np.maximum(smaller, 1e-6) >= SAME_INSIDE).any())


def join(first: Detections, more: Detections) -> Detections:
    """All of `first`, then those of `more` that are not there yet."""
    k = np.array([i for i, b in enumerate(more.boxes) if not is_there(b, first.boxes)], int)
    return Detections(np.concatenate([first.boxes, more.boxes[k]]), np.concatenate([first.scores, more.scores[k]]),
                      np.concatenate([first.cls, more.cls[k]]))


def split(people: Detections, limit: float) -> tuple[Detections, Detections]:
    """(at or above the limit, below it)"""
    k = people.scores >= limit
    return tuple(Detections(people.boxes[m], people.scores[m], people.cls[m]) for m in (k, ~k))


def sure_people(det: Detections, pose: Pose, limit: float) -> Detections:
    """limit: the detector's own score limit for people."""
    return join(split(pose.people, POSE_PERSON)[0], split(det.of(PERSON), limit)[0])


def people_for_tracker(det: Detections, pose: Pose, limit: float) -> Detections:
    """The same people, followed by weaker boxes of both networks. The tracker has one limit, POSE_PERSON: a box from there up may start a
    track, a weaker one can only continue it. The detector's limit is another one, so its scores are moved to the right side."""
    sure = sure_people(det, pose, limit)
    out = join(join(sure, split(pose.people, POSE_PERSON)[1]), split(det.of(PERSON), limit)[1])
    n = len(sure.boxes)
    out.scores = np.concatenate([np.maximum(out.scores[:n], POSE_PERSON), np.minimum(out.scores[n:], POSE_PERSON - 1e-3)])
    return out


# ---- heads
def head_from_points(box, points: np.ndarray) -> list[float] | None:
    """Box of the whole head from the points of one person of the pose network; None when neither the face nor both shoulders are sure."""
    face, shoulders = (points[part][points[part][:, 2] >= POSE_POINT] for part in (FACE, SHOULDERS))
    h, w = box[3] - box[1], box[2] - box[0]
    size, both = SIZE_FROM_BOX[0] * h + SIZE_FROM_BOX[1] * w, len(shoulders) == 2
    if len(face):
        x, y = face[:, 0].mean(), face[:, 1].mean()
        if both:
            apart = np.hypot(shoulders[:, 0].mean() - x, shoulders[:, 1].mean() - y)
            size = SIZE_FROM_FACE[0] * apart + SIZE_FROM_FACE[1] * h + SIZE_FROM_FACE[2] * w
        top = y - FACE_BELOW_TOP * size
    elif both:                                       # from behind
        x, top = shoulders[:, 0].mean(), max(shoulders[:, 1].mean() - SHOULDERS_BELOW_TOP * size, box[1])
    else:
        return None
    return [float(v) for v in (x - size / 2, top, x + size / 2, top + 1.25 * size)]


def heads(people, det: Detections, pose: Pose) -> list[Part]:
    """Where the head of every person is. The state stays "unknown": what the detector calls the head is ignored, the second step decides."""
    d = det.of(HELMET, NO_HELMET).above({HELMET: WIDE_HEAD, NO_HELMET: WIDE_HEAD})
    out = [Part(box=s["helmet"].box, score=s["helmet"].score) for s in judge(people, d.boxes, d.cls, d.scores)]
    if len(pose.people.boxes):
        for i, fits in enumerate(iou_matrix(people, pose.people.boxes)):
            j = int(np.argmax(fits))
            if out[i].box is None and fits[j] >= POSE_FITS:
                out[i].box = head_from_points(pose.people.boxes[j], pose.points[j])
    return out


def one_per_head(people: Detections, boxes: list) -> Detections:
    """Two people whose heads lie on each other are one person: the box with the higher score stays. In a close-up the pose network draws several
    boxes around one face. boxes: the head of every person, or None."""
    keep: list[int] = []
    for i in np.argsort(-people.scores, kind="stable"):
        if boxes[i] is None or all(boxes[k] is None or iou_matrix([boxes[i]], [boxes[k]])[0, 0] < SAME_HEAD for k in keep):
            keep.append(int(i))
    k = np.array(sorted(keep), int)
    return Detections(people.boxes[k], people.scores[k], people.cls[k])


class WideFinder:
    """Used by the running program next to the detector; pose: function from a picture to a Pose; one: one person per head (fifth version)."""

    def __init__(self, pose, person_limit: float, one: bool = False):
        self.pose, self.person_limit, self.one, self.seen = pose, person_limit, one, None

    def people(self, frame: np.ndarray, det: Detections) -> Detections:
        self.seen = self.pose(frame)
        out = people_for_tracker(det, self.seen, self.person_limit)
        return one_per_head(out, [h.box for h in heads(out.boxes, det, self.seen)]) if self.one else out

    def heads(self, boxes, det: Detections) -> list[Part]:
        """For the boxes of the tracker, in the picture that people() saw last."""
        return heads(boxes, det, self.seen)

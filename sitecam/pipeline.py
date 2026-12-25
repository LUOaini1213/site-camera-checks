"""Frame in, events out: detector -> ByteTrack -> state of each person -> rule -> stored event."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .associate import MISSING, PARTS, judge
from .blur import blur_areas, crop_around, face_areas
from .boxes import height
from .config import FRAME_H, HELMET, MIN_PERSON_PX, NO_HELMET, NO_VEST, PERSON, VEST
from .events import EventStore
from .rules import HoldRule, TimerRule


@dataclass
class Counts:
    """How often each way of alerting would have spoken up, per item."""
    frames: int = 0
    every_frame: dict[str, int] = field(default_factory=lambda: dict.fromkeys(PARTS, 0))
    timer: dict[str, int] = field(default_factory=lambda: dict.fromkeys(PARTS, 0))
    tracked: dict[str, int] = field(default_factory=lambda: dict.fromkeys(PARTS, 0))


def to_jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("could not encode picture")
    return buf.tobytes()


class Pipeline:
    def __init__(self, detector, tracker, thresholds: dict[int, float], source: str, run: str,
                 store: EventStore | None = None, parts=("helmet", "vest")):
        self.detect, self.tracker, self.thresholds = detector, tracker, thresholds
        self.source, self.run, self.store, self.parts = source, run, store, parts
        self.rule = HoldRule()
        self.timers = {p: TimerRule() for p in parts}
        self.counts = Counts()
        self.session: int | None = None

    def process(self, ts: float, frame: np.ndarray, session: int = 0) -> list[dict]:
        """Handle one frame and return the new alerts."""
        if self.session is not None and session != self.session:
            self.tracker.reset()
            self.rule.reset()
        self.session = session
        self.counts.frames += 1
        weak = self.detect(frame)
        people = weak.of(PERSON)
        tracks = self.tracker.update(people.boxes, people.scores, frame.shape[:2])
        smallest = MIN_PERSON_PX * frame.shape[0] / FRAME_H
        tracks = [t for t in tracks if height(t[1]) >= smallest]
        sure = weak.of(HELMET, NO_HELMET, VEST, NO_VEST).above(self.thresholds)
        states = judge([b for _, b, _ in tracks], sure.boxes, sure.cls, sure.scores)
        alerts = []
        for part in self.parts:
            n = sum(s[part].status == MISSING for s in states)
            self.counts.every_frame[part] += n
            self.counts.timer[part] += self.timers[part].update(ts, n > 0)
            for (track, box, _), s in zip(tracks, states):
                a = self.rule.update(ts, track, part, s[part].status)
                if a:
                    self.counts.tracked[part] += 1
                    alerts.append({"track": track, "missing": part, "since": a.start, "ts": ts, "frames": a.frames,
                                   "score": s[part].score, "box": box})
        if alerts and self.store:
            safe = blur_areas(frame, face_areas(people.boxes, weak.boxes, weak.cls))
            for a in alerts:
                a["event_id"] = self.store.add(
                    source=self.source, stream_seconds=ts, missing=a["missing"], missing_since_seconds=a["since"],
                    person=a["track"], frames_seen_missing=a["frames"], score=a["score"],
                    jpeg=to_jpeg(crop_around(safe, a["box"])), run=self.run)
        return alerts


def video_frames(path, fps: float):
    """(seconds, frame) from a file at about the given rate, by reading every k-th frame."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    rate = cap.get(cv2.CAP_PROP_FPS) or 25.0
    k = max(round(rate / fps), 1)
    i = 0
    while cap.grab():
        if i % k == 0:
            ok, frame = cap.retrieve()
            if ok:
                yield i / rate, frame
        i += 1
    cap.release()

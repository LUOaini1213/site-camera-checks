"""ByteTrack for people (the implementation shipped with Ultralytics, AGPL-3.0)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .config import LOW_CONF, PROCESS_FPS
from .paths import quiet_ultralytics


class PersonTracker:
    """Gives every person box a number that stays the same while the person stays in view.

    high: boxes above this start or continue a track; boxes between LOW_CONF and high can only
    continue one. keep_s: how long a person may be out of sight before the number is retired.
    """

    def __init__(self, high: float = 0.25, keep_s: float = 2.0, fps: float = PROCESS_FPS):
        quiet_ultralytics()
        from ultralytics.trackers.byte_tracker import BYTETracker
        args = SimpleNamespace(track_high_thresh=high, track_low_thresh=LOW_CONF, new_track_thresh=high,
                               track_buffer=int(round(keep_s * 30)), match_thresh=0.8, fuse_score=True)
        self._new = lambda: BYTETracker(args, frame_rate=fps)
        self._t = self._new()
        self.session = 0

    def reset(self) -> None:
        """Start again after a break in the stream; the session number keeps old and new ids apart."""
        self.session += 1
        self._t = self._new()

    def update(self, boxes, scores, shape: tuple[int, int]) -> list[tuple[str, list[float], float]]:
        """-> [(track name, box, score)] for the people seen in this frame."""
        from ultralytics.engine.results import Boxes
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        scores = np.asarray(scores, np.float32).reshape(-1, 1)
        data = np.hstack([boxes, scores, np.zeros_like(scores)])
        out = self._t.update(Boxes(data, shape))
        return [(f"s{self.session}-{int(r[4])}", [float(v) for v in r[:4]], float(r[5])) for r in out]

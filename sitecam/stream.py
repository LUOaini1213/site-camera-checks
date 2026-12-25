"""Read a camera stream and keep going when it breaks."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass

from .config import PROCESS_FPS

OPEN_TIMEOUT_MS = READ_TIMEOUT_MS = 5000
WAITS = (0.5, 1.0, 2.0, 4.0)     # seconds between attempts; the last value repeats


def open_rtsp(url: str):
    """OpenCV capture over TCP that gives up after 5 s without data instead of hanging. None if it fails."""
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    import cv2
    cap = cv2.VideoCapture()
    ok = cap.open(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                                        cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS])
    if not ok:
        cap.release()
        return None
    return cap


@dataclass
class Outage:
    last_frame: float        # clock time of the last good frame
    noticed: float           # when the reader noticed
    back: float | None = None
    attempts: int = 0


class StreamReader:
    """Reads in a background thread and keeps only the newest frame, so a slow detector never falls
    behind the camera. Lost streams are reopened for ever, with a growing pause between attempts."""

    def __init__(self, url: str, fps: float = PROCESS_FPS, opener=open_rtsp, clock=time.monotonic, sleep=None):
        self.url, self.fps, self._open, self._clock = url, fps, opener, clock
        self._stop = threading.Event()
        self._sleep = sleep or self._stop.wait
        self._new = threading.Condition()
        self._slot = None                  # (time, frame, session)
        self.outages: list[Outage] = []
        self.session = 0                   # goes up by one after every reconnect
        self.connected = False
        self._thread: threading.Thread | None = None

    # -- background side ---------------------------------------------------------------------------
    def _connect(self, outage: Outage | None):
        n = 0
        while not self._stop.is_set():
            cap = self._open(self.url)
            n += 1
            if outage:
                outage.attempts += 1
            if cap is not None:
                return cap
            self._sleep(WAITS[min(n, len(WAITS)) - 1])
        return None

    def run(self) -> None:
        cap, outage, last = self._connect(None), None, self._clock()
        while cap is not None and not self._stop.is_set():
            ok, frame = cap.read()
            now = self._clock()
            if ok:
                if outage:
                    outage.back, outage = now, None
                    self.session += 1
                last, self.connected = now, True
                with self._new:
                    self._slot = (now, frame, self.session)
                    self._new.notify_all()
                continue
            self.connected = False
            cap.release()
            if outage is None:             # a reopened stream may fail again before its first frame
                outage = Outage(last_frame=last, noticed=now)
                self.outages.append(outage)
            else:
                self._sleep(WAITS[0])
            cap = self._connect(outage)
        if cap is not None:
            cap.release()

    # -- foreground side ---------------------------------------------------------------------------
    def start(self) -> "StreamReader":
        self._thread = threading.Thread(target=self.run, daemon=True, name="stream-reader")
        self._thread.start()
        return self

    def frames(self, wait_s: float = 1.0):
        """Yield (time, frame, session) at most fps times a second until stop() is called."""
        due, seen = 0.0, None
        while not self._stop.is_set():
            with self._new:
                if self._slot is None or self._slot[0] == seen:
                    self._new.wait(wait_s)
                item = self._slot
            if item is None or item[0] == seen:
                continue
            seen = item[0]
            if seen >= due:
                due = seen + 1 / self.fps - 0.005      # a little early, so 30 per second gives every 6th
                yield item

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2 * READ_TIMEOUT_MS / 1000)

    def report(self) -> list[dict]:
        return [asdict(o) | {"seconds_without_picture": round(o.back - o.last_frame, 2) if o.back else None}
                for o in self.outages]

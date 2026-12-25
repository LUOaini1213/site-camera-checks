"""Read a camera stream and keep going when it breaks."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass

from .config import PROCESS_FPS

OPEN_TIMEOUT_MS = READ_TIMEOUT_MS = 5000
STALL_S = 3.0                    # one read that takes this long means the stream broke, whatever it returned
LOST_AFTER_S = 2.0               # the page says "camera lost" when the last picture is older than this
WAITS = (0.5, 1.0, 2.0, 4.0)     # seconds between attempts; the last value repeats


def prefer_tcp() -> None:
    """Make OpenCV ask for the stream over TCP; over UDP lost packets smear the picture.

    OpenCV reads this setting from an environment variable. On Windows its FFmpeg library has its own copy
    of the environment, so setting os.environ alone does nothing; it has to be told as well.
    """
    name, value = "OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp"
    if name in os.environ:
        return
    os.environ[name] = value
    if os.name == "nt":
        import ctypes
        ctypes.cdll.msvcrt._putenv(f"{name}={value}".encode())


def open_rtsp(url: str):
    """OpenCV capture that gives up after 5 s without data instead of hanging. None if it fails."""
    prefer_tcp()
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
        self._last_ok: float | None = None
        self._thread: threading.Thread | None = None

    @property
    def connected(self) -> bool:
        """True while pictures arrive. Judged by the age of the last one, because a frozen stream can
        keep the connection open without sending anything."""
        return self._last_ok is not None and self._clock() - self._last_ok < LOST_AFTER_S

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
            asked = self._clock()
            ok, frame = cap.read()
            now = self._clock()
            # after a timeout OpenCV may hand out one old buffered picture and report success
            if ok and now - asked < STALL_S:
                if outage:
                    outage.back, outage = now, None
                    self.session += 1
                last = self._last_ok = now
                with self._new:
                    self._slot = (now, frame, self.session)
                    self._new.notify_all()
                continue
            self._last_ok = None
            cap.release()
            if outage is None:             # a reopened stream may fail again before its first frame
                outage = Outage(last_frame=last, noticed=now)
                self.outages.append(outage)
            else:
                self._sleep(WAITS[0])
            cap = self._connect(outage)
        if cap is not None:
            cap.release()
        self._last_ok = None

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

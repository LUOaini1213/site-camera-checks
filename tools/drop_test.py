"""Break the stream in three different ways and measure how long the reader needs to recover.

    python -m tools.drop_test

1. the camera stops sending for 5 s and starts again;
2. the camera and the RTSP server both go away for 5 s;
3. the picture freezes for 8 s: the connection stays open but nothing arrives. If the server gives up on the
   silent camera, the camera connects again by itself, as real ones do ("sender_restarts").

"Seconds to recover" counts from the moment the stream is switched on again to the first new picture.
No detector is involved, so this result does not depend on the model. Writes results/stream_drops.json.
"""
from __future__ import annotations

import argparse
import time

import cv2
import psutil

from sitecam.stream import READ_TIMEOUT_MS, WAITS, StreamReader
from tools.camera import URL, Camera
from tools.common import write_result

MARK_S = 15.0          # pass mark from docs/design.md


def wait_for(cond, limit_s: float) -> bool:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def break_and_measure(cam: Camera, reader: StreamReader, off, on, seconds_off: float) -> dict:
    n, restarts, last_try = len(reader.outages), 0, 0.0
    off()
    t_off = time.monotonic()
    time.sleep(seconds_off)
    on()
    t_on = time.monotonic()

    def back() -> bool:
        nonlocal restarts, last_try
        if time.monotonic() - last_try > 2:          # a camera that lost its server tries again by itself
            last_try = time.monotonic()
            restarts += cam.tend()
        return len(reader.outages) > n and reader.outages[-1].back is not None

    ok = wait_for(back, 60)
    if not ok:
        return {"recovered": False}
    o, session = reader.outages[-1], reader.session
    after = []
    for t, _frame, s in reader.frames():
        after.append(s)
        if len(after) == 10:
            break
    return {"recovered": after == [session] * 10, "seconds_off": round(t_on - t_off, 1),
            "seconds_to_recover": round(o.back - t_on, 1), "seconds_without_picture": round(o.back - o.last_frame, 1),
            "attempts": o.attempts, "sender_restarts": restarts, "breaks_counted": len(reader.outages) - n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="16")
    a = ap.parse_args()
    cam, busy = Camera(a.film), psutil.cpu_percent(3)
    cam.start()
    reader = StreamReader(URL).start()
    try:
        if not wait_for(lambda: reader.connected, 30):
            raise SystemExit("no picture from the stream")
        time.sleep(2)
        drops = {}

        def server_and_sender_off():
            cam.stop()

        def server_and_sender_on():
            cam.start_server()
            time.sleep(0.5)
            cam.start_sender()

        for name, off, on, secs in (
                ("camera stops sending", lambda: cam.kill(cam.sender), cam.start_sender, 5),
                ("camera and server go away", server_and_sender_off, server_and_sender_on, 5),
                ("picture freezes", lambda: psutil.Process(cam.sender.pid).suspend(),
                 lambda: psutil.Process(cam.sender.pid).resume(), 8)):
            drops[name] = break_and_measure(cam, reader, off, on, secs)
            print(name, drops[name], flush=True)
            time.sleep(3)
    finally:
        reader.stop()
        cam.stop()
    passed = all(d["recovered"] and d["seconds_to_recover"] <= MARK_S for d in drops.values())
    write_result("stream_drops.json", {
        "film": a.film, "processor_busy_before_percent": busy, "opencv": cv2.__version__, "read_timeout_s": READ_TIMEOUT_MS / 1000, "waits_s": list(WAITS),
        "pass_mark_s": MARK_S, "passed": passed, "drops": drops})


if __name__ == "__main__":
    main()

"""How many alerts does each rule give on the full films? Also fills the event record for the review page.

    python -m tools.count_alerts                       # all films, one after the other; continues where it stopped
    python -m tools.count_alerts --film 16

Writes results/alerts.json and the events to var/events/.
"""
from __future__ import annotations

import argparse
import json
import time

from sitecam.config import HOLD_S, PERSON, PROCESS_FPS, TIMER_S
from sitecam.detector import Detector
from sitecam.events import EventStore
from sitecam.paths import DATA, MODELS, RAW, RESULTS, VAR
from sitecam.pipeline import Pipeline, video_frames
from sitecam.run import load_thresholds
from sitecam.tracker import PersonTracker
from tools.common import refuse_probe, sha, write_result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--film")
    ap.add_argument("--model", default=str(MODELS / "ppe.onnx"))
    ap.add_argument("--runtime", default="openvino-GPU.0")
    ap.add_argument("--plumbing", action="store_true", help="write to var/plumbing")
    ap.add_argument("--seconds", type=float, default=0, help="only the first part of each film (plumbing)")
    a = ap.parse_args()
    if not a.plumbing:
        refuse_probe(a.model)
        if a.seconds:
            raise SystemExit("--seconds is only for --plumbing")
    folder = VAR / "plumbing" if a.plumbing else RESULTS
    path = folder / "alerts.json"
    digest = sha(a.model)
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if out.get("model_sha256") != digest:
        out = {"model_sha256": digest, "runtime": a.runtime, "frames_per_second_used": PROCESS_FPS,
               "hold_seconds": HOLD_S, "timer_seconds": TIMER_S, "films": {}}
    limits = load_thresholds((folder if a.plumbing else DATA) / "thresholds.json")
    detect = Detector(a.model, a.runtime)
    store = EventStore(VAR / "plumbing" / "events" if a.plumbing else VAR / "events")
    for f in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"]:
        if f.get("round", 1) != 1:          # the films of the second test
            continue
        if (a.film and f["film"] != a.film) or f["film"] in out["films"]:
            continue
        pipe = Pipeline(detect, PersonTracker(high=limits[PERSON]), limits, source=f"film {f['film']}",
                        run="plumbing test" if a.plumbing else "full film", store=store)
        t0, ts = time.time(), 0.0
        for ts, frame in video_frames(RAW / "video" / f["file"], PROCESS_FPS):
            if a.seconds and ts > a.seconds:
                break
            pipe.process(ts, frame)
        c = pipe.counts
        out["films"][f["film"]] = {"seconds": round(ts, 1), "frames": c.frames, "every_frame": c.every_frame,
                                   "timer": c.timer, "tracked": c.tracked, "run_seconds": round(time.time() - t0)}
        write_result("alerts.json", out, folder)


if __name__ == "__main__":
    main()

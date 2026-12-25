"""Watch one stream and serve the event page.

    python -m sitecam.run --source rtsp://127.0.0.1:8554/site --model models/ppe.onnx
    python -m sitecam.run --source ... --model models/ppe2.onnx --thresholds data/thresholds_2.json --headcheck models/headcheck.json
                                             # with the second look at every head (third version)
    python -m sitecam.run                    # no camera: only look through the events already recorded

Page: http://127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from .config import PERSON
from .detector import Detector
from .events import EventStore
from .paths import DATA, MODELS, VAR
from .headcheck import HeadCheck
from .pipeline import Pipeline
from .stream import StreamReader
from .tracker import PersonTracker


def load_thresholds(path: Path) -> dict[int, float]:
    return {int(k): float(v) for k, v in json.loads(path.read_text(encoding="utf-8"))["by_class_id"].items()}


def watch(reader: StreamReader, pipe: Pipeline) -> None:
    start = None
    for t, frame, session in reader.frames():
        start = t if start is None else start
        for a in pipe.process(t - start, frame, session):
            print(f"{a['ts']:8.1f} s  person {a['track']}: no {a['missing']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="rtsp:// address; leave out to open the record without a camera")
    ap.add_argument("--model", type=Path, default=MODELS / "ppe.onnx")
    ap.add_argument("--thresholds", type=Path, default=DATA / "thresholds.json")
    ap.add_argument("--runtime", default="onnxruntime-cpu", help="or openvino-GPU.0")
    ap.add_argument("--headcheck", type=Path, help="file of the second step, for example models/headcheck.json; without it the detector decides alone")
    ap.add_argument("--features", type=Path, default=MODELS / "dinov2_small.onnx", help="picture network of the second step")
    ap.add_argument("--store", type=Path, default=VAR / "events")
    ap.add_argument("--run", default="live", help="label written into every event")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    import uvicorn

    from .api import create_app
    store, status, reader = EventStore(a.store), dict, None
    if a.source:
        reader, status = start_camera(a, store)
    print(f"Event page: http://127.0.0.1:{a.port}")
    uvicorn.run(create_app(store, status), host="127.0.0.1", port=a.port, log_level="warning")
    if reader:
        reader.stop()


def start_camera(a, store: EventStore):
    """Start reading and checking the stream in the background -> (reader, function for the page header)."""
    limits = load_thresholds(a.thresholds)
    second = HeadCheck.load(a.headcheck, a.features, a.runtime) if a.headcheck else None
    pipe = Pipeline(Detector(a.model, a.runtime), PersonTracker(high=limits[PERSON]), limits,
                    source=a.source.rsplit("/", 1)[-1], run=a.run, store=store, headcheck=second)
    reader = StreamReader(a.source).start()
    threading.Thread(target=watch, args=(reader, pipe), daemon=True).start()
    status = lambda: {"connected": reader.connected, "drops": len(reader.outages), "frames": pipe.counts.frames}
    return reader, status


if __name__ == "__main__":
    main()

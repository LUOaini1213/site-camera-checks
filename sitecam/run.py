"""Watch one stream and serve the event page.

    python -m sitecam.run --source rtsp://127.0.0.1:8554/site --model models/ppe.onnx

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
    ap.add_argument("--source", required=True, help="rtsp:// address")
    ap.add_argument("--model", type=Path, default=MODELS / "ppe.onnx")
    ap.add_argument("--thresholds", type=Path, default=DATA / "thresholds.json")
    ap.add_argument("--runtime", default="onnxruntime-cpu", help="or openvino-GPU.0")
    ap.add_argument("--store", type=Path, default=VAR / "events")
    ap.add_argument("--run", default="live", help="label written into every event")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    import uvicorn

    from .api import create_app
    limits = load_thresholds(a.thresholds)
    store = EventStore(a.store)
    pipe = Pipeline(Detector(a.model, a.runtime), PersonTracker(high=limits[PERSON]), limits,
                    source=a.source.rsplit("/", 1)[-1], run=a.run, store=store)
    reader = StreamReader(a.source).start()
    threading.Thread(target=watch, args=(reader, pipe), daemon=True).start()
    status = lambda: {"connected": reader.connected, "drops": len(reader.outages), "frames": pipe.counts.frames}
    print(f"Event page: http://127.0.0.1:{a.port}")
    uvicorn.run(create_app(store, status), host="127.0.0.1", port=a.port, log_level="warning")
    reader.stop()


if __name__ == "__main__":
    main()

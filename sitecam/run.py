"""Watch one stream and serve the event page.

    python -m sitecam.run --source rtsp://127.0.0.1:8554/site --runtime openvino-GPU.0      # the fifth version
    python -m sitecam.run --source ... --headcheck models/headcheck_4.json                  # the fourth version
    python -m sitecam.run --source ... --finder old --headcheck models/headcheck.json       # the third version
    python -m sitecam.run --source ... --finder old --headcheck none                        # the second version: the detector decides alone
    python -m sitecam.run                    # no camera: only look through the events already recorded

Page: http://127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from .config import PERSON, POSE_PERSON, PROCESS_FPS
from .detector import Detector
from .events import EventStore
from .finder import PoseNet, WideFinder
from .headcheck import HeadCheck, network_of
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


def arguments() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="rtsp:// address; leave out to open the record without a camera")
    ap.add_argument("--model", type=Path, default=MODELS / "ppe2.onnx", help="the detector")
    ap.add_argument("--thresholds", type=Path, default=DATA / "thresholds_2.json", help="its score limits")
    ap.add_argument("--finder", choices=["wide", "old"], default="wide", help="wide: a second network adds people and heads; old: the detector alone finds them")
    ap.add_argument("--pose", type=Path, default=MODELS / "yolo11n_pose.onnx", help="the second network of the wide finder")
    ap.add_argument("--runtime", default="onnxruntime-cpu", help="or openvino-GPU.0")
    ap.add_argument("--headcheck", type=Path, default=MODELS / "headcheck_5.json", help="file of the second step, headcheck_4.json for the fourth version; none: the detector decides alone, only with --finder old")
    ap.add_argument("--features", type=Path, help="picture network of the second step; normally the one that its file names")
    ap.add_argument("--fps", type=float, default=PROCESS_FPS, help="pictures per second taken from the stream; other values are for measuring the speed")
    ap.add_argument("--store", type=Path, default=VAR / "events")
    ap.add_argument("--run", default="live", help="label written into every event")
    ap.add_argument("--port", type=int, default=8080)
    return ap


def main() -> None:
    a = arguments().parse_args()
    import uvicorn

    from .api import create_app
    store, status, reader = EventStore(a.store), dict, None
    if a.source:
        reader, status = start_camera(a, store)
    print(f"Event page: http://127.0.0.1:{a.port}")
    uvicorn.run(create_app(store, status), host="127.0.0.1", port=a.port, log_level="warning")
    if reader:
        reader.stop()


def build(a, store: EventStore | None) -> Pipeline:
    """Everything behind the stream, from the arguments of main()."""
    limits, wide, second = load_thresholds(a.thresholds), a.finder == "wide", str(a.headcheck) != "none"
    if wide and not second:
        raise SystemExit("--headcheck none needs --finder old: the wide finder does not say what is on a head")
    needed = [a.model, *([a.pose] if wide else []), *([a.headcheck] if second else [])]
    if second and Path(a.headcheck).exists():
        needed.append(a.features or network_of(a.headcheck))
    if missing := [Path(p).name for p in needed if not Path(p).exists()]:
        raise SystemExit(f"not found: {', '.join(missing)}. `python -m tools.get_models` fetches them for the fifth version; docs/reproduce.md says how the others are made.")
    check = HeadCheck.load(a.headcheck, a.features, a.runtime) if second else None
    return Pipeline(Detector(a.model, a.runtime), PersonTracker(high=POSE_PERSON if wide else limits[PERSON]), limits,
                    source=a.source.rsplit("/", 1)[-1], run=a.run, store=store, headcheck=check,
                    finder=WideFinder(PoseNet(a.pose, a.runtime), limits[PERSON], check.one_per_person) if wide else None)


def start_camera(a, store: EventStore):
    """Start reading and checking the stream in the background -> (reader, function for the page header)."""
    pipe = build(a, store)
    reader = StreamReader(a.source, a.fps).start()
    threading.Thread(target=watch, args=(reader, pipe), daemon=True).start()
    status = lambda: {"connected": reader.connected, "drops": len(reader.outages), "frames": pipe.counts.frames, "too_close": pipe.too_close}
    return reader, status


if __name__ == "__main__":
    main()

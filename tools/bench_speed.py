"""Frames per second of the detector on this computer, 1280 x 736, picture in and boxes out.

    python -m tools.bench_speed

Same ONNX file, same 40 pictures, two ways of running it: ONNX Runtime on the processor and OpenVINO on
the built-in graphics. Each runs for about 20 seconds after a warm-up. Writes results/speed.json. Stops if other
programs keep the processor more than 25% busy, because the figures would then be too low.
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import psutil

from sitecam.config import SITE_INPUT
from sitecam.detector import Detector
from sitecam.paths import MODELS, RAW, VAR
from sitecam.pipeline import video_frames
from tools.common import refuse_probe, sha, write_result


MAX_BUSY = 25.0      # percent


def summary(ms: list[float]) -> dict:
    return {"frames": len(ms), "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.quantile(ms, .95)), 1),
            "frames_per_second": round(1000 * len(ms) / sum(ms), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "ppe.onnx"))
    ap.add_argument("--film", default="16")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--plumbing", action="store_true")
    a = ap.parse_args()
    busy = psutil.cpu_percent(5)
    if not a.plumbing:
        refuse_probe(a.model)
        if busy > MAX_BUSY:
            raise SystemExit(f"the processor is {busy:.0f}% busy with other programs; try again when the computer is idle")
    import onnxruntime
    import openvino as ov
    core = ov.Core()
    pics = []
    for ts, frame in video_frames(RAW / "video" / f"moira_{a.film}.webm", fps=1):
        if ts >= 20:                      # skip the opening seconds
            pics.append(frame)
        if len(pics) == 40:
            break
    igpu = next(d for d in core.available_devices
                if d.startswith("GPU") and "Intel" in core.get_property(d, "FULL_DEVICE_NAME"))
    out = {"model_sha256": sha(a.model), "input": list(SITE_INPUT), "system": platform.platform(),
           "processor": core.get_property("CPU", "FULL_DEVICE_NAME"),
           "built_in_graphics": core.get_property(igpu, "FULL_DEVICE_NAME"),
           "busy_before_percent": busy, "onnxruntime": onnxruntime.__version__, "openvino": ov.__version__, "runs": {}}
    for name, runtime in (("onnxruntime on the processor", "onnxruntime-cpu"),
                          ("openvino on the built-in graphics", f"openvino-{igpu}")):
        detect, ms = Detector(a.model, runtime), []
        for p in pics[:5]:
            detect(p)
        end, i = time.perf_counter() + a.seconds, 0
        while time.perf_counter() < end:
            t = time.perf_counter()
            detect(pics[i % len(pics)])
            ms.append(1000 * (time.perf_counter() - t))
            i += 1
        out["runs"][name] = summary(ms)
        print(name, out["runs"][name], flush=True)
    write_result("speed.json", out, **({"folder": VAR / "plumbing"} if a.plumbing else {}))


if __name__ == "__main__":
    main()

"""Time per head of the second step on this computer: cut-out in, score out.

    python -m tools.bench_headcheck

The same 40 labelled heads of film 16 on every way of running it. Writes results/headcheck_speed.json, with the share of the
processor that other programs used just before, because a busy computer makes every figure worse.
"""
from __future__ import annotations

import platform
import time

import numpy as np
import psutil

from sitecam.headcheck import Features, HeadCheck
from sitecam.label_store import LabelStore
from sitecam.paths import FRAMES, LABELS, MODELS
from tools.common import imread, manifest, sha, write_result

HEADS, ROUNDS, THREADS = 40, 3, 3


def summary(ms: list[float]) -> dict:
    return {"heads": len(ms), "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.quantile(ms, .95)), 1)}


def main() -> None:
    import json

    import openvino as ov
    core, busy = ov.Core(), psutil.cpu_percent(5)
    heads = [(imread(FRAMES / f"{r['name']}.jpg"), b["box"]) for r, lab in LabelStore(LABELS / "ai_draft", manifest(1)).usable() if r["film"] == "16"
             for b in lab["boxes"] if b["cls"] in ("helmet", "no_helmet")][:HEADS]
    d = json.loads((MODELS / "headcheck.json").read_text(encoding="utf-8"))
    net = MODELS / "dinov2_small.onnx"
    ways = [("onnxruntime on the processor", "onnxruntime-cpu"), ("openvino on the processor", "openvino-CPU")]
    ways += [("openvino on the built-in graphics", f"openvino-{x}") for x in core.available_devices
             if x.startswith("GPU") and "Intel" in core.get_property(x, "FULL_DEVICE_NAME")][:1]
    out = {"features_sha256": sha(net), "system": platform.platform(), "processor": core.get_property("CPU", "FULL_DEVICE_NAME"),
           "processor_threads": THREADS, "busy_before_percent": busy, "runs": {}}
    for name, runtime in ways:
        check, ms = HeadCheck(Features(net, runtime, THREADS), d["weights"], d["offset"], d["limit"]), []
        for img, box in heads[:5]:
            check.scores(img, [box])
        for img, box in heads * ROUNDS:
            t = time.perf_counter()
            check.scores(img, [box])
            ms.append(1000 * (time.perf_counter() - t))
        out["runs"][name] = summary(ms)
        print(name, out["runs"][name], flush=True)
    write_result("headcheck_speed.json", out)


if __name__ == "__main__":
    main()

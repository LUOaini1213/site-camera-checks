"""Speed of the whole program: pictures per second over ten minutes on the built-in graphics (docs/design.md, mark 5).

    python -m tools.bench_program                        # version 4, 10 minutes, nothing else running -> results/program_speed.json
    python -m tools.bench_program --version 5            # the same for version 5 -> results/program_speed_5.json
    python -m tools.bench_program --minutes 1 --trial    # any length on a busy computer -> var/trial/program_speed.json

A used film is played in a loop as a camera stream, and `python -m sitecam.run` watches it as a program of its own: reading the stream, both
finders, tracking, second step, blurring, storing, and the event page. The only change is that it takes every picture it can get instead of five
per second. The number of pictures is read from the program's own page once a second. Sending the stream costs time on the same computer, too.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request

import psutil

from sitecam.paths import MODELS, ROOT, VAR
from tools.camera import URL, Camera
from tools.common import sha, write_result

FILM, PORT, MAX_BUSY = "malta1", 8091, 25.0
START_S, WARM_UP_S, NO_BRAKE = 420, 15, 1000        # building the networks for the graphics takes minutes the first time
MODEL_FILES = ("ppe2.onnx", "yolo11n_pose.onnx")


def version(name: str) -> tuple[str, str]:
    """(file of the second step, finder). Which network version 5 uses was decided by its speed condition."""
    if name == "5":
        from tools.eval_fifth import chosen_files
        return chosen_files()[0], "wide"
    return {"3": ("headcheck.json", "old"), "4": ("headcheck_4.json", "wide")}[name]


def summary(samples: list[tuple[float, int]]) -> dict:
    """samples: (seconds since the start, pictures handled so far), once a second."""
    (t0, n0), (t1, n1) = samples[0], samples[-1]
    parts, last = [], samples[0]
    for t, n in samples[1:]:
        if t - last[0] >= 60 - .5:
            parts.append(round((n - last[1]) / (t - last[0]), 2))
            last = (t, n)
    return {"minutes": round((t1 - t0) / 60, 2), "pictures": n1 - n0, "pictures_per_second": round((n1 - n0) / (t1 - t0), 4), "by_minute": parts}


def ask() -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=5) as r:
            return json.load(r)
    except OSError:
        return None


def end(p: subprocess.Popen) -> None:
    """The program and everything it started."""
    try:
        family = [*psutil.Process(p.pid).children(recursive=True), psutil.Process(p.pid)]
    except psutil.NoSuchProcess:
        return
    for q in family:
        try:
            q.kill()
        except psutil.NoSuchProcess:
            pass
    p.wait(10)


def processor_seconds(p: subprocess.Popen) -> float:
    family = [psutil.Process(p.pid), *psutil.Process(p.pid).children(recursive=True)]
    return sum(sum(q.cpu_times()[:2]) for q in family)


def measure(minutes: float, runtime: str, more: list[str]) -> dict:
    cam, samples = Camera(FILM), []
    with tempfile.TemporaryDirectory(prefix="sitecam_speed_", ignore_cleanup_errors=True) as store:
        program = None
        try:
            cam.start()
            program = subprocess.Popen([sys.executable, "-m", "sitecam.run", "--source", URL, "--runtime", runtime, "--fps", str(NO_BRAKE), "--store", store,
                                        "--port", str(PORT), *more], cwd=ROOT, stdout=subprocess.DEVNULL)
            begun = time.monotonic()
            while not ((s := ask()) and s["stream"].get("frames")):
                if program.poll() is not None or time.monotonic() - begun > START_S:
                    raise SystemExit("the program did not start or got no picture")
                time.sleep(1)
            time.sleep(WARM_UP_S)
            used, start = processor_seconds(program), time.monotonic()
            while not samples or samples[-1][0] < 60 * minutes:
                if s := ask():
                    samples.append((time.monotonic() - start, s["stream"]["frames"]))
                elif program.poll() is not None:
                    raise SystemExit("the program ended")
                cam.tend()
                time.sleep(max(1 - (time.monotonic() - start) % 1, .05))
            used = (processor_seconds(program) - used) / (time.monotonic() - start)
            s = ask() or s
            memory = max(q.memory_info().rss for q in [psutil.Process(program.pid), *psutil.Process(program.pid).children(recursive=True)])
            return summary(samples) | {"stream_drops": s["stream"]["drops"], "events_stored": sum(s["events"].values()),
                                       "processor_cores_used_by_the_program": round(used, 2), "memory_gb": round(memory / 1e9, 2)}
        finally:
            if program:
                end(program)
            cam.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--runtime", default="openvino-GPU.0")
    ap.add_argument("--version", choices=["3", "4", "5"], default="4")
    ap.add_argument("--trial", action="store_true", help="also on a busy computer; the result is not kept in results/")
    a = ap.parse_args()
    from tools.camera import stream_copy
    stream_copy(FILM)                                    # made once, before anything is timed
    busy = psutil.cpu_percent(5)
    if not a.trial and (busy > MAX_BUSY or a.minutes < 10 or a.version == "3"):
        raise SystemExit(f"the full run needs 10 minutes, version 4 or 5 and a quiet computer (the processor is {busy:.0f}% busy); use --trial for anything else")
    import openvino as ov
    from sitecam.headcheck import network_of
    step, finder = version(a.version)
    core, device = ov.Core(), a.runtime.split("-", 1)[1]
    out = {"film": FILM, "runtime": a.runtime, "version": a.version, "system": platform.platform(), "processor": core.get_property("CPU", "FULL_DEVICE_NAME"),
           "device": core.get_property(device, "FULL_DEVICE_NAME") if device != "cpu" else None, "openvino": ov.__version__, "busy_before_percent": busy,
           "models_sha256": {n: sha(MODELS / n) for n in (*MODEL_FILES, step, network_of(MODELS / step).name)}}
    del core
    out |= measure(a.minutes, a.runtime, ["--finder", finder, "--headcheck", str(MODELS / step)])
    print(json.dumps({k: v for k, v in out.items() if k != "models_sha256"}, indent=1))
    write_result("program_speed_5.json" if a.version == "5" else "program_speed.json", out, **({"folder": VAR / "trial"} if a.trial else {}))


if __name__ == "__main__":
    main()

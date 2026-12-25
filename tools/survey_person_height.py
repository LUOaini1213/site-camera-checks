"""How tall are the people in each candidate video? (decides which videos are usable)

    python -m tools.survey_person_height

Reads one frame every 5 seconds from small 480p copies (downloaded when missing, 0.7 GB), finds people with the stock
COCO-trained YOLO11n (not the safety-gear model) and scales heights to 1080p pixels.
Writes one row per video to results/video_choice.csv; videos already in the file are skipped.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import urllib.request

import numpy as np

from sitecam.paths import DATA, RAW, RESULTS, quiet_ultralytics
from tools.fetch_data import AGENT

STEP_S, CONF, W, H = 5, 0.35, 854, 480
FIELDS = ["video", "sampled_frames", "frames_with_person", "persons", "median_height_px",
          "p90_height_px", "frames_with_person_ge_120px", "persons_ge_120px"]


def small_copy(film: str, url: str):
    out = RAW / "video480" / f"moira_{film}_480p.webm"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r, part.open("wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        part.replace(out)
    return out


def frames(path):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf",
                          f"fps=1/{STEP_S},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         stdout=subprocess.PIPE)
    n = W * H * 3
    while len(b := p.stdout.read(n)) == n:
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.wait()


def summarise(video: str, heights_per_frame: list[list[float]]) -> dict:
    flat = [h for f in heights_per_frame for h in f]
    return dict(zip(FIELDS, [
        video, len(heights_per_frame), sum(bool(f) for f in heights_per_frame), len(flat),
        round(float(np.median(flat))) if flat else 0, round(float(np.quantile(flat, .9))) if flat else 0,
        sum(any(h >= 120 for h in f) for f in heights_per_frame), sum(h >= 120 for h in flat)]))


def main() -> None:
    quiet_ultralytics()
    from ultralytics import YOLO
    out = RESULTS / "video_choice.csv"
    done = {r["video"] for r in csv.DictReader(out.open())} if out.exists() else set()
    model = YOLO(str(RAW / "weights" / "yolo11n.pt"))
    for f in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["survey_copies"]["films"]:
        name = f["film"]
        if name in done or (len(sys.argv) > 1 and name not in sys.argv[1:]):
            continue
        path = small_copy(name, f["url"])
        rows = []
        for im in frames(path):
            r = model.predict(im, imgsz=960, conf=CONF, classes=[0], verbose=False, half=False)[0]
            b = r.boxes.xyxy.cpu().numpy()
            rows.append(list((b[:, 3] - b[:, 1]) * 1080 / H))
        row = summarise(name, rows)
        new = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(row)
        print(row, flush=True)


if __name__ == "__main__":
    main()

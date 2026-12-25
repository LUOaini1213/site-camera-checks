"""Choose the 100 test frames (and 15 reserves) as described in docs/design.md.

    python -m tools.pick_frames --scan      # find people with the stock detector, once per second (minutes)
    python -m tools.pick_frames --choose    # draw the frames; same seed, same result
    python -m tools.pick_frames --extract   # write the chosen pictures to data/frames/

With --round 2 the same for the second test: other films, another seed (docs/design.md, "Second version of the detector").

The safety-gear model is never loaded here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from sitecam.paths import DATA, FRAMES, RAW, quiet_ultralytics
from tools.common import tag

ROUND = int(sys.argv[sys.argv.index("--round") + 1]) if "--round" in sys.argv else 1
SEEDS = {1: 20261225, 2: 20261226}
SEED, CONF, MIN_PX, GAP_S = SEEDS[ROUND], 0.35, 120, 3
N_PERSON, N_ANY, N_RESERVE = 80, 20, 15
SECONDS = DATA / f"person_seconds{tag(ROUND)}.csv"
MANIFEST = DATA / f"frames_manifest{tag(ROUND)}.json"


def films() -> list[dict]:
    return [v for v in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"] if v.get("round", 1) == ROUND]


def scan() -> None:
    quiet_ultralytics()
    from ultralytics import YOLO

    from sitecam.pipeline import video_frames
    model = YOLO(str(RAW / "weights" / "yolo11n.pt"))
    done = {r["film"] for r in csv.DictReader(SECONDS.open())} if SECONDS.exists() else set()
    for f in films():
        if f["film"] in done:
            continue
        rows = []
        for t, frame in video_frames(RAW / "video" / f["file"], fps=1):
            b = model.predict(frame, imgsz=1280, conf=CONF, classes=[0], verbose=False, half=False)[0].boxes.xyxy
            h = (b[:, 3] - b[:, 1]).tolist()
            rows.append([f["film"], f"{t:.3f}", len(h), sum(v >= 80 for v in h), round(max(h, default=0))])
        new = not SECONDS.exists()
        with SECONDS.open("a", newline="") as out:
            w = csv.writer(out, lineterminator="\n")
            if new:
                w.writerow(["film", "second", "people_found", "people_80px_or_taller", "tallest_px"])
            w.writerows(rows)
        print(f["film"], len(rows), "seconds", flush=True)


def far_enough(picked: list[tuple[str, float]], film: str, second: float) -> bool:
    return all(f != film or abs(s - second) >= GAP_S for f, s in picked)


def choose(rows: list[dict], seed: int = SEED, n_person=N_PERSON, n_any=N_ANY, n_reserve=N_RESERVE) -> list[dict]:
    """rows: film, second, tallest_px. Returns the frames in display order, reserves last."""
    rng = random.Random(seed)
    everything = [(r["film"], float(r["second"])) for r in rows]
    tall = {(r["film"], float(r["second"])) for r in rows if float(r["tallest_px"]) >= MIN_PX}
    names = sorted({f for f, _ in everything})
    picked: list[tuple[str, float]] = []

    def draw(pool, n):
        pool, got = sorted(pool), []
        rng.shuffle(pool)
        for f, s in pool:
            if len(got) == n:
                break
            if far_enough(picked, f, s):
                picked.append((f, s))
                got.append((f, s))
        if len(got) < n:
            raise ValueError(f"only {len(got)} of {n} frames could be drawn")
        return got

    def per_film(n):
        out = []
        for i, name in enumerate(names):
            out += draw([c for c in tall if c[0] == name], n // len(names) + (i < n % len(names)))
        return out

    main = [(c, "any") for c in draw(everything, n_any)] + [(c, "person") for c in per_film(n_person)]
    spare = [(c, "person") for c in per_film(n_reserve)]
    rng.shuffle(main)
    rng.shuffle(spare)
    return [{"name": f"m{f}_{int(s):04d}", "film": f, "second": s, "drawn_from": how, "reserve": i >= len(main)}
            for i, ((f, s), how) in enumerate(main + spare)]


def extract(row: dict) -> dict:
    """The frame that was scanned at this time (seeking 0.01 s earlier so rounding cannot skip it)."""
    src = RAW / "video" / next(f["file"] for f in films() if f["film"] == row["film"])
    out = FRAMES / f"{row['name']}.jpg"
    if not out.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-ss", f"{max(row['second'] - 0.01, 0):.3f}", "-i", str(src),
                        "-frames:v", "1", "-q:v", "2", str(out)], check=True)
    return row | {"sha256": hashlib.sha256(out.read_bytes()).hexdigest()}


def main() -> None:
    if "--scan" in sys.argv:
        scan()
    if "--choose" in sys.argv:
        rows = choose(list(csv.DictReader(SECONDS.open())))
        if MANIFEST.exists():
            old = json.loads(MANIFEST.read_text(encoding="utf-8"))["frames"]
            if [r["name"] for r in old] != [r["name"] for r in rows]:
                raise SystemExit(f"the draw differs from data/{MANIFEST.name}; the frames are fixed, stopping")
        else:
            MANIFEST.write_text(json.dumps({"seed": SEED, "frames": rows}, indent=1) + "\n", encoding="utf-8")
        print(len(rows), "frames")
    if "--extract" in sys.argv:
        FRAMES.mkdir(parents=True, exist_ok=True)
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(extract, m["frames"]))
        changed = [r["name"] for r, old in zip(rows, m["frames"]) if old.get("sha256") not in (None, r["sha256"])]
        if changed:
            print(f"note: {len(changed)} pictures differ in their bytes from the listed ones (another ffmpeg version?)")
        if not all("sha256" in r for r in m["frames"]):
            MANIFEST.write_text(json.dumps(m | {"frames": rows}, indent=1) + "\n", encoding="utf-8")
        print(len(rows), "pictures in", FRAMES.name)


if __name__ == "__main__":
    main()

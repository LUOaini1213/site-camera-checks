"""Draw the frames of tests A and B of the third version (docs/design.md, "Three tests"). No detector is loaded here.

    python -m tools.draw_frames_3 a      # Malta films: one frame every 3 seconds, outside fades
    python -m tools.draw_frames_3 b      # Haringey film 35: 100 frames and 15 reserves at random, outside fades

Writes data/frames_manifest_3a.json or _3b.json and the pictures to data/frames/ (git-ignored). A second run must give the same
list, otherwise it stops. Films smaller than 1920 x 1080 are enlarged, so that all sizes keep their meaning.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys

import numpy as np

from sitecam.config import FRAME_H, FRAME_W
from sitecam.paths import DATA, FRAMES, RAW
from tools.common import sha

SEED, GAP_S, N_MAIN, N_RESERVE = 20261227, 3, 100, 15
FPS, W, H = 5, 96, 54                          # small grey copy of the film
APART, CHANGE, REST, MARGIN = 2, 15.0, 0.25, 3     # samples: 0.4 s apart; margin 0.6 s; change in grey levels


def grey_copy(film: str) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-threads", "3", "-i", film, "-vf", f"fps={FPS},scale={W}:{H}:flags=area,format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)


def in_fade(copy: np.ndarray) -> np.ndarray:
    """For every sample: is it in a fade between two scenes, or up to 0.6 s from one? In a fade the pictures before and after
    differ a lot, and the one in between is nearly their mean. Movement and hard cuts do not look like that."""
    a, n = copy.astype(float), len(copy)
    out = np.zeros(n, bool)
    for i in range(APART, n - APART):
        before, after = a[i - APART], a[i + APART]
        change = np.abs(after - before).mean()
        if change > CHANGE and np.abs(a[i] - (before + after) / 2).mean() < REST * change:
            out[max(i - MARGIN, 0):i + MARGIN + 1] = True
    return out


def usable_seconds(fade: np.ndarray, step: int) -> list[int]:
    """Full seconds 0, step, 2 x step ... that are not in a fade."""
    return [s for s in range(0, -(-len(fade) // FPS), step) if not fade[s * FPS]]


def draw_a(seconds: dict[str, list[int]]) -> list[dict]:
    return [{"name": f"{f}_{s:04d}", "film": f, "second": s, "drawn_from": "every 3 seconds", "reserve": False}
            for f in sorted(seconds) for s in seconds[f]]


def draw_b(seconds: dict[str, list[int]], seed: int = SEED, n_main: int = N_MAIN, n_reserve: int = N_RESERVE) -> list[dict]:
    pool = [(f, s) for f in sorted(seconds) for s in seconds[f]]
    random.Random(seed).shuffle(pool)
    got: list[tuple[str, int]] = []
    for f, s in pool:
        if len(got) < n_main + n_reserve and all(f != g or abs(s - t) >= GAP_S for g, t in got):
            got.append((f, s))
    if len(got) < n_main + n_reserve:
        raise ValueError(f"only {len(got)} frames could be drawn")
    return [{"name": f"m{f}_{s:04d}", "film": f, "second": s, "drawn_from": "any", "reserve": i >= n_main} for i, (f, s) in enumerate(got)]


def extract(row: dict, film: dict) -> dict:
    out = FRAMES / f"{row['name']}.jpg"
    if not out.exists():
        grow = [] if film["width"] == FRAME_W else ["-vf", f"scale={FRAME_W}:{FRAME_H}:flags=bicubic"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-ss", f"{max(row['second'] - 0.01, 0):.3f}", "-i",
                        str(RAW / "video" / film["file"]), "-frames:v", "1", *grow, "-q:v", "2", str(out)], check=True)
    return row | {"sha256": sha(out)}


def main() -> None:
    test = sys.argv[1].upper()
    films = {v["film"]: v for v in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"] if v.get("test") == test}
    path = DATA / f"frames_manifest_3{test.lower()}.json"
    fades = {f: in_fade(grey_copy(str(RAW / "video" / v["file"]))) for f, v in films.items()}
    seconds = {f: usable_seconds(x, GAP_S if test == "A" else 1) for f, x in fades.items()}
    rows = (draw_a if test == "A" else draw_b)(seconds)
    note = {"test": test, "seed": None if test == "A" else SEED, "seconds_in_fades": {f: int(x[::FPS].sum()) for f, x in fades.items()},
            "frames": rows}
    FRAMES.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if [r["name"] for r in old["frames"]] != [r["name"] for r in rows]:
            raise SystemExit(f"the draw differs from {path.name}; the frames are fixed, stopping")
        got = [extract(r, films[r["film"]]) for r in rows]
        changed = sum(a["sha256"] != b["sha256"] for a, b in zip(got, old["frames"]))
        print(len(got), "pictures;", changed, "differ in their bytes from the listed ones")
        return
    note["frames"] = [extract(r, films[r["film"]]) for r in rows]
    path.write_text(json.dumps(note, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(rows), "frames ->", path.name, note["seconds_in_fades"])


if __name__ == "__main__":
    main()

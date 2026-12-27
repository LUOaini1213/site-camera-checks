"""Draw the frames of the new test of the fourth version (docs/design.md, "Fourth version"). No detector is loaded here.

    python -m tools.draw_frames_4 look barn             # one small picture per full second and the fades -> var/draft/v4/barn/
    python -m tools.draw_frames_4 sheet barn            # numbered contact sheets of the 40 planned seconds of the film
    python -m tools.draw_frames_4 sheet barn 210-240    # the same for any seconds
    python -m tools.draw_frames_4 draw                  # the pictures in data/frames/ and the list data/frames_manifest_4.json

Every film gives 20 frames, evenly spaced over its length, and up to 20 reserves halfway between them. All are at least 3 seconds apart.
A second is refused if it shows a title, a child, or no person of whom at least 80 px can be seen (labelling rule 7 skips smaller ones; legs or
hands alone count as a person). That was decided by eye on the sheets and is written down in REFUSED. Fades are found by the program of the
third version. In place of a refused second the next later one is taken. Reserves that find no room are left out.
A second run must give the same list, otherwise it stops.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from sitecam.config import FRAME_H, FRAME_W
from sitecam.paths import DATA, FRAMES, RAW, VAR
from tools.common import imread, sha
from tools.contact_sheet import sheets
from tools.draw_frames_3 import FPS, H, W, in_fade

N, GAP_S, GREY = 20, 3, "0x727272"
OUT, LIST = VAR / "draft" / "v4", DATA / "frames_manifest_4.json"
FILMS = {"barn": "barn_1997", "shijiazhuang": "shijiazhuang_2021", "shibuya": "shibuya_2021", "philippines": "philippines_2025",
         "bam": "bam_2015", "netherlands": "netherlands_2018"}
# Judged by eye on the sheets, before anything was labelled. A caption at the lower edge is not a title; a title across the picture is.
REFUSED: dict[str, dict[str, str]] = {
    "barn": {"title": "13-16 66 1034-1067", "nobody": "93-103 147 334-337 654-656 735-736", "only people under 80 px": "338"},
    "shijiazhuang": {"title": "3 264-267", "only people under 80 px": "22-23 155-162 165-174"},
    "philippines": {"nobody": "0-21 23-25 27-55", "only people under 80 px": "128-148"},
    "bam": {"title": "3-9 13-15 20-22 34-37 272-281", "child": "196-197 222 249-250", "only people under 80 px": "61-64",
            "nobody": "16-19 23-33 42-47 51-60 65-67 119-121 124-125 144 164-167 169-170 178-195 201-211 215-221 224 240-241 248"},
    "netherlands": {"title": "16-19 34-37 66-68 112-114 116-118 211", "fade": "23",
                    "nobody": "5-8 12 14-15 20-22 24-30 43 51-54 57-61 64-65 71-72 88-90 98-101 115 119-133 138-139 141 143-146 148-150 203-208",
                    "only people under 80 px": "13 106-108 157-169"},
}


def source(film: str) -> str:
    return str(RAW / "video" / f"{FILMS[film]}.webm")


def seconds(text: str) -> list[int]:
    """"3-5 9" is 3, 4, 5, 9."""
    out = []
    for part in text.split():
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def probe(film: str) -> tuple[int, int, float]:
    """Width, height and length in seconds."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
                        "-of", "json", source(film)], capture_output=True, check=True)
    d = json.loads(r.stdout)
    return d["streams"][0]["width"], d["streams"][0]["height"], float(d["format"]["duration"])


def look(film: str) -> None:
    """The first picture of every full second, small, and a list of the seconds in a fade."""
    folder = OUT / film
    folder.mkdir(parents=True, exist_ok=True)
    first = "select='isnan(prev_selected_t)+gt(floor(t+0.01),floor(prev_selected_t+0.01))'"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-filter_complex_threads", "1", "-i", source(film), "-filter_complex",
                        f"[0:v]split[a][b];[a]{first},scale=480:270:force_original_aspect_ratio=decrease[s];"
                        f"[b]fps={FPS},scale={W}:{H}:flags=area,format=gray[g]",
                        "-map", "[s]", "-fps_mode", "passthrough", "-start_number", "0", "-q:v", "4", str(folder / "%04d.jpg"),
                        "-map", "[g]", "-f", "rawvideo", "-"], capture_output=True, check=True)
    fade = in_fade(np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W))
    (folder / "fades.json").write_text(json.dumps([int(s) for s in np.flatnonzero(fade[::FPS])]), encoding="utf-8")
    print(film, len(list(folder.glob("*.jpg"))), "seconds,", int(fade[::FPS].sum()), "in a fade")


def slots(length: float, n: int = N) -> tuple[list[int], list[int]]:
    """The planned seconds of the frames and of the reserves, which lie halfway between them."""
    step = length / n
    return [int((i + .25) * step) for i in range(n)], [int((i + .75) * step) for i in range(n)]


def refused(film: str) -> dict[int, str]:
    if not (OUT / film / "fades.json").exists():
        look(film)
    out = {s: "fade" for s in json.loads((OUT / film / "fades.json").read_text(encoding="utf-8"))}
    return out | {s: why for why, text in REFUSED.get(film, {}).items() for s in seconds(text)}


def choose(length: float, no: dict[int, str]) -> list[dict]:
    """For every planned second the first one from there on that is not refused and at least GAP_S from all frames before it.
    If the film ends first, the nearest earlier one. No room at all: the planned second is dropped."""
    rows: list[dict] = []
    for reserve, plan in enumerate(slots(length)):
        for slot in plan:
            for s in [*range(slot, int(length)), *range(slot - 1, -1, -1)]:
                if s not in no and all(abs(s - r["second"]) >= GAP_S for r in rows):
                    break
            else:
                continue
            passed = range(slot, s) if s >= slot else [*range(slot, int(length)), *range(s + 1, slot)]
            why = list(dict.fromkeys(no.get(p, f"less than {GAP_S} s from another frame") for p in passed))
            rows.append({"second": s, "slot": slot, "moved_by": s - slot, "moved_because": why, "reserve": bool(reserve)})
    return sorted(rows, key=lambda r: (r["reserve"], r["second"]))


def small(film: str, second: int, note: str, side: int = 384) -> np.ndarray:
    """One second of the film with its number below. A person of 80 px is 16 px tall here."""
    out = np.full((side * 9 // 16 + 18, side, 3), 255, np.uint8)
    img = imread(OUT / film / f"{second:04d}.jpg")
    k = min(side / img.shape[1], side * 9 / 16 / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    out[:img.shape[0], :img.shape[1]] = img
    cv2.putText(out, f"{second} {note}", (4, out.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 200), 1, cv2.LINE_AA)
    return out


def sheet(film: str, which: list[int]) -> list[Path]:
    no, made = refused(film), []
    for i, page in enumerate(sheets([small(film, s, no.get(s, "")) for s in which], 5, 6), 1):
        made.append(OUT / f"{film}_{which[0]:04d}_{i}.jpg")
        cv2.imencode(".jpg", page, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(made[-1]))
    return made


def area(width: int, height: int) -> list[int]:
    """Where the film lies in the 1920 x 1080 picture; the rest is grey."""
    k = min(FRAME_W / width, FRAME_H / height)
    w, h = round(width * k), round(height * k)
    x, y = (FRAME_W - w) // 2, (FRAME_H - h) // 2
    return [x, y, x + w, y + h]


def extract(name: str, film: str, second: int) -> Path:
    out = FRAMES / f"{name}.jpg"
    if not out.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-ss", f"{max(second - 0.01, 0):.3f}", "-i", source(film), "-frames:v", "1",
                        "-vf", f"scale={FRAME_W}:{FRAME_H}:force_original_aspect_ratio=decrease:flags=bicubic,"
                               f"pad={FRAME_W}:{FRAME_H}:(ow-iw)/2:(oh-ih)/2:color={GREY}", "-q:v", "2", str(out)], check=True)
    return out


def draw() -> None:
    rows = []
    for film in FILMS:
        width, height, length = probe(film)
        rows += [{"name": f"{film}_{r['second']:04d}", "film": film} | r | {"film_area": area(width, height)} for r in choose(length, refused(film))]
    rows.sort(key=lambda r: r["reserve"])                       # reserves last; the order of films and seconds stays
    old = json.loads(LIST.read_text(encoding="utf-8"))["frames"] if LIST.exists() else None
    if old and [r["name"] for r in old] != [r["name"] for r in rows]:
        raise SystemExit(f"the draw differs from {LIST.name}; the frames are fixed, stopping")
    FRAMES.mkdir(parents=True, exist_ok=True)
    for r in rows:
        p = extract(r["name"], r["film"], r["second"])
        r |= {"width": FRAME_W, "height": FRAME_H, "bytes": p.stat().st_size, "sha256": sha(p)}
    if old:
        print(len(rows), "pictures;", sum(a["sha256"] != b["sha256"] for a, b in zip(rows, old)), "differ in their bytes from the listed ones")
        return
    LIST.write_text(json.dumps({"test": "4", "seed": None, "frames": rows}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(sum(not r["reserve"] for r in rows), "frames and", sum(r["reserve"] for r in rows), "reserves ->", LIST.name)


def main() -> None:
    what, *rest = sys.argv[1:]
    if what == "look":
        look(rest[0])
    elif what == "sheet":
        print(*sheet(rest[0], seconds(" ".join(rest[1:])) or sorted(sum(slots(probe(rest[0])[2]), []))), sep="\n")
    elif what == "draw":
        draw()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

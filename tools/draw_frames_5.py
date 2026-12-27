"""Draw the frames of the fifth version's test (docs/design.md, "Test of the fifth version"). Nobody looks at a picture while this runs.

    python -m tools.draw_frames_5            # every film with "test": "5" in data/sources.json -> data/frames_manifest_5.json, data/frames/ and data/frames/looks/

The films are listed in data/sources.json with "film", "file", "test": "5". Every film gives 20 frames and 20 reserves, evenly spaced; each reserve lies halfway between two
frames. A second is passed over only for reasons a program can see: a fade, less than 3 seconds from another frame, less than 2 seconds from an end of the film, or a head taller
than 15% of the picture. That last check uses the finder of the program and nothing else of its output: the picture is not shown, and what else was found is neither stored
nor printed. Titles, pictures without people and children are for the labeller, who marks them as unusable; the next reserve of the film then takes their place.

Beside every frame the ten pictures around it are stored, one every 0.2 seconds from 1.0 second before to 1.0 second after, because the program judges a person several times.
A second run must give the same list, otherwise it stops.
"""
from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from sitecam.config import PERSON, TOO_TALL
from sitecam.finder import heads, one_per_head, sure_people
from sitecam.headcheck import whole_height
from sitecam.paths import DATA, FRAMES, RAW
from tools.common import gentle, imread, sha
from tools.draw_frames_3 import FPS, grey_copy, in_fade
from tools.draw_frames_4 import N, area, slots
from tools.three_looks import about, film_pictures, on_canvas

GAP_S, EDGE_S, FILMS = 3, 2, 12
LIST, LOOKS = DATA / "frames_manifest_5.json", FRAMES / "looks"
TALL = "a head taller than 15% of the picture (finder)"


def films() -> list[dict]:
    return [v for v in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"] if v.get("test") == "5"]


def tallest_head(img: np.ndarray, detect, pose, person_limit: float) -> float:
    """Height of the tallest head the finder of version 5 places, as a part of the picture height; 0 without any."""
    det, body = detect(img), pose(img)
    people = sure_people(det, body, person_limit)
    people = one_per_head(people, [h.box for h in heads(people.boxes, det, body)])
    return max((whole_height(h.box) / img.shape[0] for h in heads(people.boxes, det, body) if h.box is not None), default=0.0)


def choose(length: float, fades: set[int], too_tall) -> list[dict]:
    """For every planned second the first one from there on that is not passed over; if the film ends first, the nearest earlier one.
    too_tall: second -> True when the finder places such a head; asked only when nothing else speaks against the second."""
    rows, known = [], {}

    def why_not(s: int) -> str | None:
        if s < EDGE_S or s > length - EDGE_S:
            return "too near an end of the film"
        if s in fades:
            return "fade"
        if any(abs(s - r["second"]) < GAP_S for r in rows):
            return f"less than {GAP_S} s from another frame"
        if s not in known:
            known[s] = too_tall(s)
        return TALL if known[s] else None
    for reserve, plan in enumerate(slots(length)):
        for slot in plan:
            passed = []
            for s in [*range(slot, int(length)), *range(slot - 1, -1, -1)]:
                if (reason := why_not(s)) is None:
                    rows.append({"second": s, "slot": slot, "moved_by": s - slot, "moved_because": list(dict.fromkeys(passed)), "reserve": bool(reserve)})
                    break
                passed.append(reason)
            else:
                if not reserve:
                    raise ValueError(f"fewer than {N} usable frames")
                return sorted(rows, key=lambda r: (r["reserve"], r["second"]))            # a short film has fewer reserves
    return sorted(rows, key=lambda r: (r["reserve"], r["second"]))


def picture(file: Path, second: int, out: Path) -> Path:
    """The labelled frame, cut out as in the fourth test."""
    if not out.exists():
        film = about(file)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "1", "-ss", f"{second - .01:.3f}", "-i", str(file), "-frames:v", "1", "-vf", on_canvas(film["width"], film["height"]),
                        "-q:v", "2", str(out)], check=True)
    return out


def draw_film(film: dict, detect, pose, person_limit: float, folder: Path) -> tuple[list[dict], dict]:
    """-> (rows of the list, how often a second was passed over and why)"""
    file, tried = RAW / "video" / film["file"], folder / "tried"
    tried.mkdir(parents=True, exist_ok=True)
    fade = in_fade(grey_copy(str(file)))
    looked = Counter()

    def too_tall(s: int) -> bool:
        looked["seconds the finder looked at"] += 1
        p = picture(file, s, tried / f"{film['film']}_{s:04d}.jpg")
        bad = tallest_head(imread(p), detect, pose, person_limit) > TOO_TALL
        looked[TALL] += bad
        if bad:
            p.unlink()
        return bad
    rows = choose(film["seconds"], {int(s) for s in np.flatnonzero(fade[::FPS])}, too_tall)
    out = []
    for r in rows:
        name = f"{film['film']}_{r['second']:04d}"
        (tried / f"{name}.jpg").replace(folder / f"{name}.jpg")
        out.append({"name": name, "film": film["film"]} | r | {"film_area": area(film["width"], film["height"]), "sha256": sha(folder / f"{name}.jpg"), "looks": {}})
    for p in tried.glob("*"):
        p.unlink()
    by_second = {r["second"]: r for r in out}
    (folder / "looks").mkdir(exist_ok=True)
    for s, pics in film_pictures(file, sorted(by_second)):
        for k, img in pics.items():
            if k:
                p = folder / "looks" / f"{by_second[s]['name']}_{k:+d}.jpg"
                p.write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                by_second[s]["looks"][str(k)] = sha(p)
    return out, dict(looked) | {"moved": sum(r["moved_by"] != 0 for r in out), "seconds_in_fades": int(fade[::FPS].sum())}


def main() -> None:
    gentle()
    from sitecam.run import load_thresholds
    from tools.eval_fourth import Methods
    todo = films()
    if len(todo) < FILMS:
        raise SystemExit(f"{len(todo)} films with \"test\": \"5\" in data/sources.json; the plan asks for {FILMS}")
    if missing := [f["file"] for f in todo if not (RAW / "video" / f["file"]).exists()]:
        raise SystemExit(f"not fetched: {', '.join(missing)}")
    m, person, rows, notes = Methods.load(new=False, threads=1), load_thresholds(DATA / "thresholds_2.json")[PERSON], [], {}
    FRAMES.mkdir(parents=True, exist_ok=True)
    for f in todo:
        got, notes[f["film"]] = draw_film(f, m.detect, m.pose, person, FRAMES)
        rows += got
        print(f["film"], sum(not r["reserve"] for r in got), "frames,", sum(r["reserve"] for r in got), "reserves,", notes[f["film"]], flush=True)
    rows.sort(key=lambda r: r["reserve"])                       # reserves last; the order of films and seconds stays
    if LIST.exists() and [r["name"] for r in json.loads(LIST.read_text(encoding="utf-8"))["frames"]] != [r["name"] for r in rows]:
        raise SystemExit(f"the draw differs from {LIST.name}; the frames are fixed, stopping")
    LIST.write_text(json.dumps({"test": "5", "seed": None, "drawn_by": "programs only; nobody looked at a picture", "per_film": notes, "frames": rows}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(rows), "frames ->", LIST.name)


if __name__ == "__main__":
    main()

"""Draw the frames of the fifth version's test (docs/design.md, "Test of the fifth version"). Nobody looks at a picture while this runs.

    python -m tools.draw_frames_5            # every film with "test": "5" in data/sources.json -> data/frames_manifest_5.json, data/frames/ and data/frames/looks/

The films are listed in data/sources.json with "film", "file", "test": "5". Every film gives 20 frames and up to 20 reserves, evenly spaced; each reserve lies halfway between two
frames. A film under 61 seconds gives as many frames as fit at the same distance, from its start on, and no reserves. A second is passed over only for reasons a program can see: a
fade, less than 3 seconds from another frame, less than 2 seconds from an end of the film, no picture there, or a head taller than 15% of the picture. That last check uses the finder of the program and nothing else of its output: the picture is not shown, and what else was found is neither stored
nor printed. Titles, pictures without people and children are for the labeller, who marks them as unusable; the next reserve of the film then takes their place.

Beside every frame the ten pictures around it are stored, one every 0.2 seconds from 1.0 second before to 1.0 second after, because the program judges a person several times.
Where the film has a gap the list says which of them do not exist; the picture in the middle must be the frame itself.
A second run must give the same list, otherwise it stops.
"""
from __future__ import annotations

import json
import subprocess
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
from tools.three_looks import SAME_PICTURE, about, film_pictures, on_canvas, places

GAP_S, EDGE_S, FILMS = 3, 2, 12
LIST, LOOKS = DATA / "frames_manifest_5.json", FRAMES / "looks"
TALL = "a head taller than 15% of the picture (finder)"
NO_PICTURE = "no picture at this second"


def films() -> list[dict]:
    return [v for v in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"] if v.get("test") == "5"]


def tallest_head(img: np.ndarray, detect, pose, person_limit: float) -> float:
    """Height of the tallest head the finder of version 5 places, as a part of the picture height; 0 without any."""
    det, body = detect(img), pose(img)
    people = sure_people(det, body, person_limit)
    people = one_per_head(people, [h.box for h in heads(people.boxes, det, body)])
    return max((whole_height(h.box) / img.shape[0] for h in heads(people.boxes, det, body) if h.box is not None), default=0.0)


def planned(length: float) -> int:
    """How many frames the plan asks for: 20, or as many as fit into a short film at the fixed distance."""
    return min(N, max(0, (int(length - EDGE_S) - EDGE_S) // GAP_S + 1))


def choose(length: float, fades: set[int], against) -> list[dict]:
    """Frames and reserves of one film. against: second -> reason why the picture there cannot be used, or None; asked only when nothing else speaks against the second.

    Usually: for every planned second the first one from there on that is not passed over; if the film ends first, the nearest earlier one. A film in which 20 frames do
    not fit that way is gone through once from its start: every usable second that is far enough from the frame before it. No other way gives more frames at this distance.
    """
    rows, known = [], {}

    def why_not(s: int) -> str | None:
        if s < EDGE_S or s > length - EDGE_S:
            return "too near an end of the film"
        if s in fades:
            return "fade"
        if any(abs(s - r["second"]) < GAP_S for r in rows):
            return f"less than {GAP_S} s from another frame"
        if s not in known:
            known[s] = against(s)
        return known[s]

    def take(slot: int, seconds, reserve: bool) -> bool:
        passed = []
        for s in seconds:
            if (reason := why_not(s)) is None:
                rows.append({"second": s, "slot": slot, "moved_by": s - slot, "moved_because": list(dict.fromkeys(passed)), "reserve": reserve})
                return True
            passed.append(reason)
        return False
    frames, reserves = slots(length)
    anywhere = lambda slot: [*range(slot, int(length)), *range(slot - 1, -1, -1)]
    if planned(length) == N and all(take(slot, anywhere(slot), False) for slot in frames):
        all(take(slot, anywhere(slot), True) for slot in reserves)                      # stops when there is no room for more
    else:
        rows.clear()
        first = EDGE_S
        while take(first, range(first, int(length)), len(rows) >= N):
            first = rows[-1]["second"] + GAP_S
    return sorted(rows, key=lambda r: (r["reserve"], r["second"]))


def picture(file: Path, second: int, out: Path) -> Path | None:
    """The labelled frame, cut out as in the fourth test. None if the film is over."""
    if not out.exists():
        film = about(file)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "1", "-ss", f"{second - .01:.3f}", "-i", str(file), "-frames:v", "1", "-vf", on_canvas(film["width"], film["height"]),
                        "-q:v", "2", str(out)], check=True)
    return out if out.exists() else None


def neighbours(file: Path, frame_of: dict[int, Path], folder: Path) -> tuple[dict[int, dict], set[int]]:
    """Stores the ten pictures around every frame. frame_of: second -> its picture. -> (second -> what the list says about them, seconds whose middle picture is missing or
    is not the frame)"""
    out, bad = {}, set()
    for s, pics in film_pictures(file, sorted(frame_of)):
        differs = float(np.abs(pics[0].astype(int) - imread(frame_of[s])).mean()) if 0 in pics else None
        if differs is None or differs > SAME_PICTURE:
            bad.add(s)
            continue
        out[s] = {"middle_picture_differs_by": round(differs, 2), "no_picture_at": [k for k in places(s) if k not in pics], "looks": {}}
        for k, img in pics.items():
            if k:
                p = folder / f"{frame_of[s].stem}_{k:+d}.jpg"
                p.write_bytes(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                out[s]["looks"][str(k)] = sha(p)
    return out, bad


def draw_film(film: dict, detect, pose, person_limit: float, folder: Path) -> tuple[list[dict], dict]:
    """-> (rows of the list, what the list says about the film: frames asked for and drawn, how often a second was passed over and why)"""
    file, tried = RAW / "video" / film["file"], folder / "tried"
    tried.mkdir(parents=True, exist_ok=True)
    fade = in_fade(grey_copy(str(file)))
    looked: dict[int, str | None] = {}
    name = lambda s: f"{film['film']}_{s:04d}"

    def against(s: int) -> str | None:
        if s not in looked:
            p = picture(file, s, tried / f"{name(s)}.jpg")
            looked[s] = NO_PICTURE if p is None else TALL if tallest_head(imread(p), detect, pose, person_limit) > TOO_TALL else None
        return looked[s]
    while True:
        rows = choose(film["seconds"], {int(s) for s in np.flatnonzero(fade[::FPS])}, against)
        around, bad = neighbours(file, {r["second"]: tried / f"{name(r['second'])}.jpg" for r in rows}, tried)
        if not bad:
            break
        looked |= dict.fromkeys(bad, NO_PICTURE)                        # a gap in the film at this very second: another second is taken
    out = []
    (folder / "looks").mkdir(exist_ok=True)
    for r in rows:
        s = r["second"]
        (tried / f"{name(s)}.jpg").replace(folder / f"{name(s)}.jpg")
        for k in around[s]["looks"]:
            (tried / f"{name(s)}_{int(k):+d}.jpg").replace(folder / "looks" / f"{name(s)}_{int(k):+d}.jpg")
        out.append({"name": name(s), "film": film["film"]} | r | {"film_area": area(film["width"], film["height"]), "sha256": sha(folder / f"{name(s)}.jpg")} | around[s])
    for p in tried.glob("*"):
        p.unlink()
    asked = list(looked.values())
    return out, {"seconds": film["seconds"], "frames_planned": planned(film["seconds"]), "frames_drawn": sum(not r["reserve"] for r in out), "reserves": sum(r["reserve"] for r in out),
                 "seconds the finder looked at": len(asked) - asked.count(NO_PICTURE), TALL: asked.count(TALL), NO_PICTURE: asked.count(NO_PICTURE),
                 "moved": sum(r["moved_by"] != 0 for r in out), "seconds_in_fades": int(fade[::FPS].sum()), "frames_with_a_gap_around_them": sum(bool(r["no_picture_at"]) for r in out)}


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

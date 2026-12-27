"""Three looks at one person instead of one (docs/design.md, "Several frames per person"): the pictures around a labelled frame, who is who in
them, and the decision by majority. That is close to the rule of the program (sitecam/rules.py, VoteRule), but not the same: the plan of the test says where they differ.

    python -m tools.three_looks                 # development: data/heads/three_looks/ for the 16 used films; goes on where it stopped

The same functions serve the test of the fifth version, if three looks are adopted.
"""
from __future__ import annotations

import json
import pickle
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from sitecam.boxes import iou_matrix
from sitecam.config import FRAME_H, FRAME_W, MIN_HEAD_PX, MIN_VOTES, PERSON, POSE_PERSON, PROCESS_FPS, TOO_TALL
from sitecam.finder import WideFinder
from sitecam.headcheck import cut, head_size, whole_height
from sitecam.paths import DATA, FRAMES, RAW
from sitecam.tracker import PersonTracker
from tools.common import gentle, imread

SPAN = 5                                    # pictures before and after the labelled one, at PROCESS_FPS per second: one second each way
BEFORE, AFTER = (-5, -4, -3), (5, 4, 3)     # where the other two looks may lie, the farthest first
SAME_PICTURE = 6.0                          # the stored labelled frame is a compressed copy of the middle picture
CUT, SAME_PERSON = 20.0, 0.5                # change between neighbours in grey levels; overlap of a track with the person in the labelled frame


# ---- pictures
def places(second: float) -> list[int]:
    """-5 to 5, fewer at the start of a film. Place 0 is the labelled frame: the first picture from second - 0.01 on, as in the tools that draw frames; the others
    are the first pictures from each further fifth of a second on."""
    return [k for k in range(-SPAN, SPAN + 1) if k >= np.floor((.01 - second) * PROCESS_FPS + 1e-4)]


def which(t: float, seconds: list[float]) -> tuple[float, int]:
    """(labelled second, place) of the picture at this time of the film, by the same sum as in the filter of ffmpeg below."""
    for s in seconds:
        if -SPAN <= (k := int(np.floor((t - (s - .01)) * PROCESS_FPS + 1e-4))) <= SPAN:
            return s, k
    raise ValueError(f"the picture at {t} s belongs to no labelled frame")


def about(file: Path) -> dict:
    """Codec, size and shape of a pixel. Some films store narrow pixels that have to be stretched."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,sample_aspect_ratio", "-of", "json", str(file)],
                       capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    a, b = (int(x) for x in s.get("sample_aspect_ratio", "1:1").split(":"))
    return {"codec": s["codec_name"], "width": s["width"] * (a / b if a and b else 1), "height": s["height"]}


def on_canvas(width: float, height: float) -> str:
    """ffmpeg filter: as large as possible in 1920 x 1080 without changing the shape, the rest grey."""
    k = min(FRAME_W / width, FRAME_H / height)
    return f"scale={round(width * k)}:{round(height * k)}:flags=bicubic,setsar=1,pad={FRAME_W}:{FRAME_H}:(ow-iw)/2:(oh-ih)/2:color=0x727272"


def command(file: Path, seconds: list[float], card: bool, canvas: str) -> list[str]:
    """ffmpeg call that goes through the film once and writes the pictures of all places around these labelled seconds, in their order. card: decode on an NVIDIA
    card; then only the chosen pictures reach the processor. showinfo writes the exact time of every chosen picture into the log."""
    place = lambda t, s: f"floor(({t}-{s - .01:.4f})*{PROCESS_FPS:g}+.0001)"
    pick = "+".join(f"between({place('t', s)},-{SPAN},{SPAN})*(isnan(prev_selected_t)+gt({place('t', s)},{place('prev_selected_t', s)}))" for s in seconds)
    return ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-threads", "1", "-filter_threads", "1", *(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if card else []), "-i", str(file), "-an",
            "-vf", f"select='{pick}',{'hwdownload,format=nv12,' if card else ''}showinfo=checksum=0,{canvas}", "-t", f"{max(seconds) + 2:.2f}", "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]


def picture_times(log, times: queue.Queue, last: deque) -> None:
    """Reads ffmpeg's log to its end and passes on the time of every chosen picture, in their order. last: the end of the log, for a message."""
    step = None
    for line in log:
        last.append(line.decode(errors="replace"))
        if m := re.search(rb"config in time_base:\s*(\d+)/(\d+)", line):
            step = int(m[1]) / int(m[2])
        elif m := re.search(rb"showinfo.*\bpts:\s*(-?\d+)\s", line):
            times.put(int(m[1]) * step)


def film_pictures(file: Path, seconds: list[float]):
    """Yields (labelled second, place -> picture of 1920 x 1080) in the order of the film. Every picture gets its place from its own time. A place for which the film has
    no picture is not there; counting the pictures instead would put all later ones into the wrong place."""
    todo = sorted(set(seconds))
    if any(b - a < 2 * SPAN / PROCESS_FPS + .2 for a, b in zip(todo, todo[1:])):
        raise ValueError("labelled frames too close together")
    film = about(file)
    card = film["codec"] in ("vp8", "vp9", "h264")                      # what the card of this laptop decodes; AV1 goes to the processor
    p = subprocess.Popen(command(file, todo, card, on_canvas(film["width"], film["height"])), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    size, times, last = 3 * FRAME_W * FRAME_H, queue.Queue(), deque(maxlen=8)
    reader = threading.Thread(target=picture_times, args=(p.stderr, times, last), daemon=True)
    reader.start()
    try:
        now, pics = 0, {}
        while len(raw := p.stdout.read(size)) == size:
            s, k = which(times.get(timeout=60), todo)
            while todo[now] != s:
                yield todo[now], pics
                now, pics = now + 1, {}
            pics[k] = np.frombuffer(raw, np.uint8).reshape(FRAME_H, FRAME_W, 3)
        if p.wait():                                                    # otherwise a decoder that stops would look like a film with a gap
            raise RuntimeError("ffmpeg stopped: " + "".join(last))
        for s in todo[now:]:
            yield s, pics
            pics = {}
    finally:
        p.kill()
        p.wait()
        reader.join()


def without_cuts(pics: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Only the pictures that belong to the same scene as the labelled one. A place without a picture ends the row like a cut: nobody knows what happened in between."""
    small = {k: cv2.cvtColor(cv2.resize(p, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(float) for k, p in pics.items()}
    keep = {0}
    for step in (-1, 1):
        k = 0
        while k + step in small and np.abs(small[k + step] - small[k]).mean() <= CUT:
            k += step
            keep.add(k)
    return {k: pics[k] for k in sorted(keep) if k in pics}


# ---- who is who
def follow(pics: dict[int, np.ndarray], detect, finder: WideFinder, tracker: PersonTracker) -> dict[int, dict[str, tuple[list[float], list[float] | None]]]:
    """Place -> track -> (person box, head box or None), from the program's own finder and tracker."""
    out = {}
    for k in sorted(pics):
        det = detect(pics[k])
        people = finder.people(pics[k], det)
        tracks = tracker.update(people.boxes, people.scores, pics[k].shape[:2])
        heads = finder.heads([b for _, b, _ in tracks], det) if tracks else []
        out[k] = {t: (b, h.box) for (t, b, _), h in zip(tracks, heads)}
    return out


def can_be_judged(box) -> bool:
    return box is not None and head_size(box) >= MIN_HEAD_PX and whole_height(box) <= TOO_TALL * FRAME_H


def whose_track(people, tracks: dict[int, dict]) -> dict[int, str]:
    """Person -> track, by the overlap in the labelled frame, the largest first. One track belongs to one person: a second one must not borrow the looks of the first."""
    now, out = tracks.get(0, {}), {}
    if not now or not len(people):
        return out
    names = list(now)
    fits = iou_matrix(people, [now[t][0] for t in names])
    for i, j in sorted(zip(*np.nonzero(fits >= SAME_PERSON)), key=lambda x: -fits[x]):
        if i not in out and names[j] not in out.values():
            out[int(i)] = names[j]
    return out


def other_looks(people, tracks: dict[int, dict]) -> list[dict[str, tuple[int, list[float]]]]:
    """For every person of the labelled frame: "before" and "after" -> (place, head box)."""
    mine = whose_track(people, tracks)
    return [looks_of(mine[i], tracks) if i in mine else {} for i in range(len(people))]


def looks_of(me: str, tracks: dict[int, dict]) -> dict[str, tuple[int, list[float]]]:
    out = {}
    for side, places in (("before", BEFORE), ("after", AFTER)):
        for k in places:
            if me in tracks.get(k, {}) and can_be_judged(tracks[k][me][1]):
                out[side] = k, tracks[k][me][1]
                break
    return out


# ---- decision
def together(scores) -> float:
    """One score for all looks at a person: at least the limit exactly when more than half of the judgements are. NaN is no judgement."""
    s = np.sort([x for x in scores if x == x])[::-1]
    return float(s[len(s) // 2]) if len(s) else float("nan")


# ---- development
def main() -> None:
    gentle()
    from sitecam.run import load_thresholds
    from tools.develop_fifth import HEADS, frames_of, look
    from tools.eval_fourth import Methods
    from tools.head_features import USED_UP
    assert len(("before", "now", "after")) == MIN_VOTES
    out = HEADS / "three_looks"
    out.mkdir(exist_ok=True)
    files = {v["film"]: RAW / "video" / v["file"] for v in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"]}
    frames, person = frames_of([*USED_UP, 4]), load_thresholds(DATA / "thresholds_2.json")[PERSON]
    rows = look(frames, pickle.loads((HEADS / "looks_5.pkl").read_bytes()), person, one=True, close=True)
    m, begun, n = Methods.load(new=False, threads=1), time.time(), 0
    for film in dict.fromkeys(r["film"] for r, _ in frames):
        todo = {r["second"]: r["name"] for r, _ in frames if r["film"] == film and not (out / f"{r['name']}.pkl").exists()}
        for second, pics in film_pictures(files[film], list(todo)) if todo else ():
            name = todo[second]
            same = float(np.abs(pics[0].astype(int) - imread(FRAMES / f"{name}.jpg")).mean()) if 0 in pics else None
            if same is None or same > SAME_PICTURE:
                raise SystemExit(f"{name}: the middle picture is not the labelled frame (difference {same})")
            kept = without_cuts(pics)
            tracks = follow(kept, m.detect, WideFinder(m.pose, person, one=True), PersonTracker(high=POSE_PERSON))
            here = [i for i, x in enumerate(rows) if x["frame"] == name and x["found"]]
            looks = {(i, side): (k, box, cv2.imencode(".png", cut(kept[k], box))[1].tobytes())
                     for i, mine in zip(here, other_looks([rows[i]["place_of_call"] for i in here], tracks)) for side, (k, box) in mine.items()}
            (out / f"{name}.pkl").write_bytes(pickle.dumps({"pictures": len(pics), "kept": len(kept), "difference_of_the_labelled_picture": same, "looks": looks}))
            n += 1
            print(n, name, len(pics), len(kept), f"{same:.1f}", len(looks), f"{(time.time() - begun) / n:.1f} s per frame", flush=True)
            time.sleep(.05)
    print("done:", len(list(out.glob("*.pkl"))), "of", len(frames))


if __name__ == "__main__":
    main()

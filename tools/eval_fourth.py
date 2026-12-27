"""Score the new test of the fourth version once (docs/design.md, "Fourth version" and the notes below it).

    python -m tools.eval_fourth --check      # what is still missing; scores nothing
    python -m tools.eval_fourth              # results/fourth_version.json

Needs the committed labels of data/frames_manifest_4.json, the author's check (data/labels/author_check_4.json, sheet from
`python -m tools.check_sheet 4`) and the locked model files. It stops if anything is missing, changed or not committed, and it does not score
twice: a stored result, also one in the history of the repository, ends the program.

The speed mark is measured by tools/bench_program.py and is not part of this program's result.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict

import numpy as np

from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.boxes import height, iou_matrix
from sitecam.config import HELMET, IOU_SMALL, MIN_PERSON_PX, NO_HELMET, PERSON, POSE_PERSON, POSE_POINT
from sitecam.detector import Detections, Detector
from sitecam.finder import FACE, SHOULDERS, Pose, PoseNet, heads, split, sure_people
from sitecam.headcheck import Features, HeadCheck, head_size
from sitecam.label_store import HEAD, LabelStore
from sitecam.label_store import check as by_the_rules
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, RESULTS, ROOT
from sitecam.run import load_thresholds
from sitecam.scoring import people_of, person_calls
from tools.common import imread, manifest, sha, write_result
from tools.eval_third import PHOTO_HEAD, SEED, everybody, on_grey, second_step, shrink

RUNTIME = "openvino-GPU.0"                      # the number format of the program: 16 bits for the finders, 32 for the second step
ENTRIES = ("version_3", "version_3_lower_limits", "new_finder_old_step", "version_4", "version_4_plain_reading", "never_alert", "always_alert")
MAIN, BEFORE, SIMPLE = "version_4", "version_3", ("never_alert", "always_alert")
PLAIN = "version_4_plain_reading"               # information beside marks 1 and 3: heads only from the detector or from a sure face
LOWER = {PERSON: .25, HELMET: .05, NO_HELMET: .05}
FOUND, WRONG, AHEAD, NOBODY, FPS, MINUTES = .60, .05, .10, 10, 5, 10
CASES, CASE_PEOPLE, WEARERS, WEARER_PEOPLE = 30, 12, 60, 15
ONE_PERSON, STRETCH_S, DRAWS = .20, 30, 2000
RESULT = "fourth_version.json"


# ---- what every entry says about one frame
def plain_reading(pose: Pose) -> Pose:
    """The plan word by word: only people from 0.35 up lend their points, and without a sure face point the shoulders do not count."""
    k = pose.people.scores >= POSE_PERSON
    points = pose.points[k].copy()
    points[(points[:, FACE, 2] < POSE_POINT).all(1), SHOULDERS, 2] = 0
    return Pose(split(pose.people, POSE_PERSON)[0], points)


class Methods:
    """detect, pose: the two networks; old, new: the second step of version 3 and of version 4 (None while it is not trained)."""

    def __init__(self, detect, pose, limits: dict[int, float], old: HeadCheck, new: HeadCheck | None):
        self.detect, self.pose, self.limits, self.old, self.new = detect, pose, limits, old, new

    @classmethod
    def load(cls, runtime: str = RUNTIME, exact: bool = False, new: bool = True, threads: int = 2) -> "Methods":
        features = Features(MODELS / "dinov2_small.onnx", runtime, threads)
        read = lambda name: json.loads((MODELS / name).read_text(encoding="utf-8"))
        step = lambda name: HeadCheck(features, *(read(name)[k] for k in ("weights", "offset", "limit")))
        return cls(Detector(MODELS / "ppe2.onnx", runtime, threads=threads, exact=exact), PoseNet(MODELS / "yolo11n_pose.onnx", runtime, threads, exact),
                   load_thresholds(DATA / "thresholds_2.json"), step("headcheck.json"), step("headcheck_4.json") if new else None)

    def __call__(self, img: np.ndarray) -> dict[str, tuple[Detections, list[dict[str, str]]]]:
        det, pose = self.detect(img, conf=.05), self.pose(img)
        people = sure_people(det, pose, self.limits[PERSON])
        found = heads(people.boxes, det, pose)
        said = lambda check, parts=found: (people, [{"helmet": p.status} for p in check.judge(img, parts)])
        out = {"version_3": second_step(img, det, self.limits, self.old), "version_3_lower_limits": second_step(img, det, self.limits | LOWER, self.old),
               "new_finder_old_step": said(self.old), "never_alert": (people, everybody(people, UNKNOWN)), "always_alert": (people, everybody(people, MISSING))}
        return out | ({"version_4": said(self.new), PLAIN: said(self.new, heads(people.boxes, det, plain_reading(pose)))} if self.new else {})


def without_exceptions(label: dict) -> dict:
    """The label as if small people were not boxed and no area were marked "ignore"."""
    small = {b["id"] for b in label["boxes"] if b["cls"] == "person" and height(b["box"]) < MIN_PERSON_PX}
    return label | {"boxes": [b for b in label["boxes"] if b["cls"] != "ignore" and b["id"] not in small and b.get("person") not in small]}


def where_nobody_is(label: dict, people: Detections, states: list[dict[str, str]]) -> list[list[float]]:
    """The boxes behind the calls that fit nobody, so that somebody can look at them after scoring."""
    alone = lambda i: [s if j == i else {"helmet": UNKNOWN} for j, s in enumerate(states)]
    return [[round(float(v), 1) for v in b] for i, b in enumerate(people.boxes) if person_calls(label, people, alone(i), "helmet")[1]]


def run(frames: list[tuple[dict, dict]], methods) -> tuple[list[dict], dict[str, list], dict]:
    """-> (rows of the frames, per entry one (calls, calls that fit nobody) per frame, and about the calls that fit nobody: their number per entry
    without the exceptions, and their places for the main entry)"""
    calls, strict, places = defaultdict(list), defaultdict(int), {}
    for row, label in frames:
        for name, (people, states) in methods(imread(FRAMES / f"{row['name']}.jpg")).items():
            calls[name].append(person_calls(label, people, states, "helmet"))
            strict[name] += person_calls(without_exceptions(label), people, states, "helmet")[1]
            if name == MAIN and calls[name][-1][1]:
                places[row["name"]] = where_nobody_is(label, people, states)
    return [r for r, _ in frames], dict(calls), {"without_exceptions": dict(strict), "places": places}


# ---- which frames, and are there enough cases? Both come from the labels alone.
def judged(frames: list[tuple[dict, dict]]) -> list[dict]:
    """Every labelled person who is tall enough and whose head could be judged."""
    out = []
    for r, lab in frames:
        head = {b["person"]: b["id"] for b in lab["boxes"] if b["cls"] in ("helmet", "no_helmet")}
        ids = [b["id"] for b in lab["boxes"] if b["cls"] == "person"]                   # in the order of people_of()
        out += [{"film": r["film"], "frame": r["name"], "who": p["who"], "bare": p["helmet"] == MISSING, "head": head[i]}
                for i, p in zip(ids, people_of(lab)) if p["scored"] and p["helmet"] != UNKNOWN]
    return out


def cases(frames: list[tuple[dict, dict]]) -> dict[str, int]:
    bare, worn = ([p for p in judged(frames) if p["bare"] == b] for b in (True, False))
    who = lambda x: len({(p["film"], p["who"]) for p in x})
    return {"heads_without": len(bare), "people_without": who(bare), "helmet_wearers": len(worn), "people_with_helmet": who(worn)}


def enough(c: dict[str, int]) -> bool:
    return (c["heads_without"] >= CASES and c["people_without"] >= CASE_PEOPLE and c["helmet_wearers"] >= WEARERS
            and c["people_with_helmet"] >= WEARER_PEOPLE)


def frames_to_score(rows: list[dict], load) -> tuple[list[tuple[dict, dict]], bool, list[str]]:
    """load: name -> label, or None when there is none yet. -> (frames, were the additional ones needed?, what is missing).
    The first frames of every film always count; the additional ones only when the first give too few cases, and then all of them."""
    def part(reserve: bool):
        got = [(r, load(r["name"])) for r in rows if r["reserve"] == reserve]
        return [(r, lab) for r, lab in got if lab is not None and not lab["unusable"]], sum(lab is None for _, lab in got), len(got)
    first, todo, n = part(False)
    if todo or not n:
        return first, False, [f"labels of the first frames: {todo} of {n}"]
    if enough(cases(first)):
        return first, False, []
    more, todo, n = part(True)
    return first + more, True, [f"the first frames give too few cases {cases(first)}; labels of the additional frames: {todo} of {n}"] if todo or not n else []


# ---- shares
def groups(rows: list[dict], frames: list[tuple[list[dict], int]], missing: bool) -> dict[str, dict[int, dict]]:
    """film -> stretch of 30 s -> person -> [called, frames]"""
    out: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for r, (calls, _) in zip(rows, frames):
        stretch = out[r["film"]][int(r["second"] // STRETCH_S)]
        for c in calls:
            if c["missing"] == missing:
                stretch[c["who"]][0] += c["flagged"]
                stretch[c["who"]][1] += 1
    return out


def people(rows, frames, missing: bool) -> dict[tuple, tuple[int, int]]:
    """(film, number) -> (frames in which the person was called, frames)"""
    out: dict = defaultdict(lambda: [0, 0])
    for film, stretches in groups(rows, frames, missing).items():
        for s in stretches.values():
            for who, (h, n) in s.items():
                out[film, who][0] += h
                out[film, who][1] += n
    return {k: tuple(v) for k, v in out.items()}


def shares(rows, frames, missing: bool) -> dict:
    """The share of all heads and the share in which every person counts once; `decides` names the one held against the marks."""
    p = people(rows, frames, missing)
    called, n = sum(h for h, _ in p.values()), sum(m for _, m in p.values())
    part = max((m for _, m in p.values()), default=0) / max(n, 1)
    return {"called": called, "of": n, "people": len(p), "all_heads": called / n if n else None, "largest_part_of_one_person": part,
            "every_person_once": float(np.mean([h / m for h, m in p.values()])) if p else None,
            "decides": "every_person_once" if part > ONE_PERSON else "all_heads"}


def draws(rows, entries: list, missing: bool, once: bool, by_film: bool = True, n: int = DRAWS, seed: int = 0) -> list[float] | None:
    """95% range of the share of entries[0], or of its lead over entries[1], when the material is drawn again: films with replacement, then
    stretches inside each drawn film (by_film), or stretches of all films together. Both entries always get the same draw. A draw without any head of the
    wanted kind counts as a lead of 0; a share alone cannot be given for it."""
    films = []
    for film, stretches in groups(rows, entries[0], missing).items():
        who = sorted({w for s in stretches.values() for w in s}, key=str)
        table = np.zeros((len(entries), len(stretches), len(who), 2))
        for e, frames in enumerate(entries):
            for i, s in enumerate(groups(rows, frames, missing)[film].values()):
                for w, v in s.items():
                    table[e, i, who.index(w)] = v
        films.append(table)
    rng, out = np.random.default_rng(seed), []
    where = np.array([(f, i) for f, t in enumerate(films) for i in range(t.shape[1])])
    for _ in range(n):
        if by_film:
            took = [films[f][:, rng.integers(0, films[f].shape[1], films[f].shape[1])] for f in rng.integers(0, len(films), len(films))]
        else:
            pick = where[rng.integers(0, len(where), len(where))]
            took = [t[:, pick[pick[:, 0] == f, 1]] for f, t in enumerate(films)]
        each = np.concatenate([t.sum(1) for t in took], 1)                    # entry x person x (called, frames)
        each = each[:, each[0, :, 1] > 0]
        if each.shape[1]:
            v = (each[..., 0] / each[..., 1]).mean(1) if once else each[..., 0].sum(1) / each[..., 1].sum(1)
            out.append(v[0] - v[1] if len(entries) > 1 else v[0])
        elif len(entries) > 1:
            out.append(0.0)
    return [float(q) for q in np.quantile(out, [.025, .975])] if out else None


def rounded(x):
    """For the stored file only; the marks are decided on the full numbers."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return [rounded(v) for v in x] if isinstance(x, list) else round(x, 4) if isinstance(x, float) else x


# ---- tables and marks
def tally(rows, frames) -> dict:
    calls = [c for f, _ in frames for c in f]
    bare, worn = [c for c in calls if c["missing"]], [c for c in calls if not c["missing"]]
    return {"frames": len(rows), "heads_without": len(bare), "found": sum(c["flagged"] for c in bare), "helmet_wearers": len(worn),
            "wearers_called": sum(c["flagged"] for c in worn), "calls_that_fit_nobody": sum(e for _, e in frames),
            "missed_because": {"person_not_found": sum(not c["found"] for c in bare), "head_not_judged": sum(c["found"] and c["said"] == UNKNOWN for c in bare),
                               "judged_a_hard_hat": sum(c["said"] == OK for c in bare)}}


def tables(rows, calls: dict[str, list]) -> dict[str, dict]:
    """One table per entry; why something was missed says nothing about the two that judge no head."""
    return {e: {k: v for k, v in tally(rows, c).items() if k != "missed_because" or e not in SIMPLE} for e, c in calls.items()}


def per_film(rows, frames) -> dict[str, dict]:
    out = {}
    for film in dict.fromkeys(r["film"] for r in rows):
        k = [i for i, r in enumerate(rows) if r["film"] == film]
        r, f = [rows[i] for i in k], [frames[i] for i in k]
        out[film] = tally(r, f) | {"people_without": len(people(r, f, True)), "people_with_helmet": len(people(r, f, False))}
    return out


def found_and_lead(rows, calls: dict[str, list], entry: str) -> dict:
    """Marks 1 and 3 for one entry."""
    bare, old, pair = shares(rows, calls[entry], True), shares(rows, calls[BEFORE], True), [calls[entry], calls[BEFORE]]
    key, once = bare["decides"], bare["decides"] == "every_person_once"
    found, lead = bare[key], bare[key] - old[key]
    span = draws(rows, pair, True, once)
    return {"1_finds_60_percent": found >= FOUND - 1e-9, "3_ten_points_more_than_version_3": lead >= AHEAD - 1e-9 and span[0] > 0, "found": found, "found_counts": key,
            "found_range95": draws(rows, pair[:1], True, once), "lead": lead, "lead_range95": span, "lead_range95_drawing_stretches_only": draws(rows, pair, True, once, by_film=False)}


def marks(rows, calls: dict[str, list], ok: bool) -> dict:
    """The first four marks. True, False, or None when there are too few cases (marks 1 to 3). Beside them marks 1 and 3 in the plain reading of
    the plan, as information: it says whether a mark is met only because more heads are placed than the plan says."""
    worn = shares(rows, calls[MAIN], False)
    fit_nobody = 100 * sum(e for _, e in calls[MAIN]) / len(rows)
    out = {"calls_per_100_frames_that_fit_nobody": fit_nobody, "4_at_most_10_calls_per_100_frames_that_fit_nobody": fit_nobody <= NOBODY + 1e-9}
    if not ok:
        return {"1_finds_60_percent": None, "2_at_most_5_percent_of_wearers": None, "3_ten_points_more_than_version_3": None} | out
    main, plain, wrong = found_and_lead(rows, calls, MAIN), found_and_lead(rows, calls, PLAIN), worn[worn["decides"]]
    return {k: main.pop(k) for k in ("1_finds_60_percent",)} | {"2_at_most_5_percent_of_wearers": wrong <= WRONG + 1e-9} | main | out | {
        "wearers_called": wrong, "wearers_count": worn["decides"], "wearers_called_range95": draws(rows, [calls[MAIN]], False, worn["decides"] == "every_person_once"),
        "plain_reading": plain}


def speed_mark() -> bool | None:
    """Mark 5, from the full run of tools/bench_program.py; None while there is none."""
    p = RESULTS / "program_speed.json"
    r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return r["pictures_per_second"] >= FPS if r and r["minutes"] >= MINUTES else None


# ---- the photos of cloth head coverings, repeated
def photo_check(frames, m: Methods) -> dict[str, int]:
    """Both second steps on the labelled heads, and the whole new program on the photo."""
    rng = np.random.default_rng(SEED)
    out = dict.fromkeys(("photos", "old_second_step", "new_second_step", "heads_the_new_finder_places", "of_these_called_by_the_new_second_step"), 0)
    for row, label in frames:
        boxes, size = [b["box"] for b in label["boxes"] if b["cls"] == "no_helmet"], rng.uniform(*PHOTO_HEAD)
        if not boxes:
            continue
        full, box = shrink(imread(FRAMES / f"{row['name']}.jpg"), max(boxes, key=head_size), size)
        out["photos"] += 1
        out["old_second_step"] += m.old.scores(full, [box])[0] >= m.old.limit
        out["new_second_step"] += m.new.scores(full, [box])[0] >= m.new.limit
        full, box = on_grey(full, box)
        det, pose = m.detect(full), m.pose(full)
        found = [p for p in heads(sure_people(det, pose, m.limits[PERSON]).boxes, det, pose) if p.box is not None]
        hit = [p for p in found if iou_matrix([p.box], [box])[0, 0] >= IOU_SMALL]
        if hit:
            best = max(hit, key=lambda p: iou_matrix([p.box], [box])[0, 0])
            out["heads_the_new_finder_places"] += 1
            out["of_these_called_by_the_new_second_step"] += m.new.judge(full, [best])[0].status == MISSING
    return {k: int(v) for k, v in out.items()}


# ---- lock
def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8", "replace").strip()


def scored_before(result: str = RESULT) -> bool:
    return (RESULTS / result).exists() or bool(git("log", "--all", "--format=%h", "--", f"results/{result}"))


def locked_files() -> dict[str, str]:
    """Model file -> SHA-256 it must have."""
    read = lambda name: json.loads((RESULTS / name).read_text(encoding="utf-8"))
    third = read("third_version.json")["models_sha256"]
    out = {n: third[n] for n in ("ppe2.onnx", "headcheck.json", "dinov2_small.onnx")} | {"yolo11n_pose.onnx": read("pose_export.json")["file_sha256"]}
    dev = RESULTS / "headcheck_dev_4.json"
    return out | {"headcheck_4.json": read(dev.name)["model_sha256"] if dev.exists() else "not trained yet"}


def label_or_none(name: str) -> dict | None:
    """The label by the rules of the label store. A file that breaks them stops the program, because a head linked to nobody, a second head of one
    person or a misspelt class would be left out of the counts without a word."""
    p = LABELS / "ai_draft" / f"{name}.json"
    if not p.exists():
        return None
    try:
        label = by_the_rules(json.loads(p.read_text(encoding="utf-8")))
    except (KeyError, TypeError, ValueError) as e:                       # a LabelError is a ValueError
        raise SystemExit(f"data/labels/ai_draft/{name}.json: {type(e).__name__}: {e}") from None
    if alone := [b["id"] for b in label["boxes"] if b["cls"] in HEAD and b["person"] is None]:
        raise SystemExit(f"data/labels/ai_draft/{name}.json: the heads {alone} belong to nobody")
    return label


def author(frames, k: int = 4) -> tuple[dict, list[str]]:
    """The author's check, and what is wrong with it. The sheet shows one head per person; the answer counts for all heads of that person listed
    beside it. A head named wrong or unclear must not be in the labels any more, and no other head may have been added since."""
    check, sheet = LABELS / f"author_check_{k}.json", LABELS / f"check_sheet_{k}.json"
    if not (check.exists() and sheet.exists()):
        return {}, [f"the author's check: data/labels/author_check_{k}.json and check_sheet_{k}.json"]
    c, s = (json.loads(p.read_text(encoding="utf-8")) for p in (check, sheet))
    place = lambda n: {(h["frame"], h["id"]) for h in s[str(n)]["heads"]}
    now = {(r["name"], b["id"]) for r, lab in frames for b in lab["boxes"] if b["cls"] == "no_helmet" and b["person"] is not None}
    left = [n for n in (*c["named_wrong"], *c.get("named_unclear", [])) if place(n) & now]
    unseen = {(p["frame"], p["head"]) for p in judged(frames) if p["bare"]} - {h for n in s for h in place(n)}
    return {"people_looked_at": len(s), "named_wrong": len(c["named_wrong"]), "named_unclear": len(c.get("named_unclear", []))}, [
        *([f"heads of the numbers {left}, which the author named wrong or unclear, are still in the labels"] if left else []),
        *([f"{len(unseen)} heads without a hard hat are not on the sheet that the author saw"] if unseen else [])]


def still_missing() -> tuple[list, bool, dict, list[str]]:
    """-> (frames to score, were the additional frames needed?, the author's check, what is missing)"""
    if not (DATA / "frames_manifest_4.json").exists():
        return [], False, {}, ["data/frames_manifest_4.json: the frames are not drawn"]
    frames, more, out = frames_to_score(manifest(4), label_or_none)
    nobody = [p["frame"] for p in judged(frames) if p["who"] is None]
    out += [f"{len(nobody)} judged people without a number, for example in {nobody[0]}"] if nobody else []
    gone = [r["name"] for r, _ in frames if not (FRAMES / f"{r['name']}.jpg").exists() or sha(FRAMES / f"{r['name']}.jpg") != r["sha256"]]
    out += [f"{len(gone)} pictures are missing or not the drawn ones"] if gone else []
    check, wrong = author(frames)
    out += wrong + [f"models/{n} is missing or not the locked file" for n, want in locked_files().items() if not (MODELS / n).exists() or sha(MODELS / n) != want]
    if git("status", "--porcelain", "sitecam", "tools", "data", "results", "docs/design.md"):
        out.append("programs, labels, limits or results are not committed")
    return frames, more, check, out


def main() -> None:
    if scored_before():
        raise SystemExit(f"results/{RESULT} exists or existed; the test is scored once")
    frames, more, check, missing = still_missing()
    if "--check" in sys.argv or missing:
        print("\n".join(["still missing:", *missing]) if missing else f"everything is there: {cases(frames)}")
        raise SystemExit(1 if missing else 0)
    c, m = cases(frames), Methods.load()
    ok = enough(c)
    rows, calls, nobody = run(frames, m)
    assert set(calls) == set(ENTRIES)
    shown = lambda s: s if ok else {k: s[k] for k in ("called", "of", "people")}              # too few cases: counts, no percentages
    out = {"what": "scored once", "runtime": RUNTIME, "models_sha256": locked_files(), "limit_of_the_new_second_step": m.new.limit, "commit": git("rev-parse", "HEAD"),
           "labelling": {"drafted_by": "an AI assistant that had seen no model output", "checked_by": "a second AI pass", "author": check},
           "frames": len(frames), "additional_frames_were_needed": more, "cases": c, "enough_cases": ok,
           "marks": marks(rows, calls, ok) | {"calls_per_100_frames_without_exceptions": 100 * nobody["without_exceptions"][MAIN] / len(rows)},
           "calls_that_fit_nobody": nobody,
           "entries": {e: t | {"without_a_hard_hat": shown(shares(rows, calls[e], True)), "with_a_hard_hat": shown(shares(rows, calls[e], False))}
                       for e, t in tables(rows, calls).items()},
           "per_film": {e: per_film(rows, c) for e, c in calls.items() if e not in SIMPLE},
           "photos_of_cloth_head_coverings": photo_check(LabelStore(LABELS / "ai_draft", manifest("3c")).usable(), m)}
    write_result(RESULT, rounded(out))
    print(json.dumps(rounded(out["marks"]) | {"5_speed": speed_mark()}, indent=1))


if __name__ == "__main__":
    main()

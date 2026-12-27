"""Score the test of the fifth version once (docs/design.md, "Test of the fifth version").

    python -m tools.eval_fifth --check      # what is still missing; scores nothing
    python -m tools.eval_fifth              # results/fifth_version.json

Versions 3, 4 and 5 on the same frames. The way of counting differs from the fourth test in four points, all fixed before a film was fetched: a call
fits a person by the place of the head or by the body; at most 100 helmet wearers count per film; no frame shows a head taller than 15% of the picture; and a person is
judged by three looks within two seconds, as the program does it. The result from the single labelled frame is computed for every version as well and stands next to it. It
stops if anything is missing, changed or not committed, and it does not score twice.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from sitecam.associate import MISSING, OK, UNKNOWN, judge
from sitecam.boxes import centre, height, inside, iou_matrix
from sitecam.config import FRAME_H, HELMET, IOU_BIG, MIN_PERSON_PX, NO_HELMET, NO_VEST, PERSON, POSE_PERSON, TOO_TALL, VEST
from sitecam.detector import Detector
from sitecam.finder import PoseNet, WideFinder, heads, one_per_head, sure_people
from sitecam.headcheck import HeadCheck, whole_height
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, RESULTS
from sitecam.run import load_thresholds
from sitecam.scoring import ignore_areas, people_of
from sitecam.tracker import PersonTracker
from tools import eval_fourth as four
from tools.common import imread, manifest, sha, write_result
from tools.eval_fourth import RUNTIME, author, draws, found_and_lead, git, judged, label_or_none, per_film, rounded, shares, tally, without_exceptions
from tools.three_looks import SPAN, follow, other_looks, together, without_cuts

SINGLE, OTHER = "_single_frame", "version_5_other_network"          # the other candidate for version 5 is scored for information only
VERSIONS = ("version_3", "version_4", "version_5", OTHER)
ENTRIES = (*(v + s for v in VERSIONS for s in ("", SINGLE)), "never_alert", "always_alert")
MAIN, SIMPLE = "version_5", ("never_alert", "always_alert")
RESULT, SEED, MOST_WEARERS, FILMS, FRAMES_PER_FILM = "fifth_version.json", 20261231, 100, 12, 20
LEAST = {"heads_without": 60, "people_without": 30, "films_without": 6, "helmet_wearers": 300, "people_with_helmet": 75, "films_with_helmet": 8}
WRONG, NOBODY = .05, 10
USED = ("barn", "shijiazhuang", "shibuya", "philippines", "bam", "netherlands", "malta1", "malta2", "09", "11", "12", "16", "19", "20", "35a", "35b")


# ---- what every version says about one frame
class OldFinder:
    """The finder of version 3 in the form that three_looks.follow() needs: the detector alone."""

    def __init__(self, limits: dict[int, float]):
        self.limits = limits

    def people(self, frame, det):
        return det.of(PERSON)

    def heads(self, boxes, det):
        parts = det.above(self.limits).of(HELMET, NO_HELMET, VEST, NO_VEST)
        return [s["helmet"] for s in judge(boxes, parts.boxes, parts.cls, parts.scores)]


class Methods:
    """checks: version -> second step. Every version is judged twice: on the labelled frame alone, and by three looks as in the running program."""

    def __init__(self, detect, pose, limits, checks: dict[str, HeadCheck]):
        self.detect, self.pose, self.limits, self.checks = detect, pose, limits, checks

    @classmethod
    def load(cls) -> "Methods":
        step = lambda name: HeadCheck.load(MODELS / name, None, RUNTIME, 2)
        chosen, other = chosen_files()
        return cls(Detector(MODELS / "ppe2.onnx", RUNTIME, threads=2), PoseNet(MODELS / "yolo11n_pose.onnx", RUNTIME, 2), load_thresholds(DATA / "thresholds_2.json"),
                   {"version_3": step("headcheck.json"), "version_4": step("headcheck_4.json"), "version_5": step(chosen), OTHER: step(other)})

    def sure(self, version: str, det, pose):
        """The people of the labelled frame."""
        if version == "version_3":
            return det.above(self.limits).of(PERSON)
        people = sure_people(det, pose, self.limits[PERSON])
        return one_per_head(people, [h.box for h in heads(people.boxes, det, pose)]) if self.checks[version].one_per_person else people

    def __call__(self, img: np.ndarray, around: dict[int, np.ndarray] | None = None) -> dict[str, tuple]:
        """entry -> (people, head box or None per person, state per person, number of judgements per person). around: place -> picture."""
        pics = without_cuts({0: img} | (around or {}))
        seen = {id(p): (self.detect(p), self.pose(p)) for p in pics.values()}
        det, pose = seen[id(img)]
        out = {}
        for version, check in self.checks.items():
            state = lambda s: UNKNOWN if s != s else MISSING if s >= check.limit else OK
            number = lambda s: float("nan") if s is None else s
            finder = OldFinder(self.limits) if version == "version_3" else WideFinder(lambda p: seen[id(p)][1], self.limits[PERSON], check.one_per_person)
            people = self.sure(version, det, pose)
            boxes = [h.box for h in (finder.heads(people.boxes, det) if version == "version_3" else heads(people.boxes, det, pose))]
            has = [i for i, b in enumerate(boxes) if b is not None]
            looks = [[float("nan")] for _ in boxes]
            for i, s in zip(has, check.scores(img, [boxes[i] for i in has])):
                looks[i] = [number(s)]
            out[f"{version}{SINGLE}"] = people, boxes, [state(x[0]) for x in looks], [int(x[0] == x[0]) for x in looks]
            if len(pics) > 1:
                tracks = follow(pics, lambda p: seen[id(p)][0], finder, PersonTracker(high=self.limits[PERSON] if version == "version_3" else POSE_PERSON))
                for i, b in enumerate(people.boxes):
                    looks[i] += [number(check.scores(pics[k], [box])[0]) for k, box in other_looks(b, tracks).values()]
            out[version] = people, boxes, [state(together(x)) for x in looks], [sum(v == v for v in x) for x in looks]
        people, boxes, *_ = out["version_5"]
        return out | {"never_alert": (people, boxes, [UNKNOWN] * len(boxes), []), "always_alert": (people, boxes, [MISSING] * len(boxes), [])}


def chosen_files() -> tuple[str, str]:
    """(second step of version 5, second step of the other candidate), by the speed condition of the plan."""
    files = {k: v["model"] for k, v in json.loads((RESULTS / "version_5.json").read_text(encoding="utf-8")).items() if isinstance(v, dict)}
    chosen = json.loads((RESULTS / "speed_condition.json").read_text(encoding="utf-8"))["version_5"]
    return files.pop(chosen), next(iter(files.values()))


# ---- whom a call fits
def head_area(box) -> list[float]:
    """The labelled head down to the chin; a helmet box holds only the shell."""
    return [box[0], box[1], box[2], max(box[3], box[1] + whole_height(box))]


def fit(label: dict, people, boxes: list, states: list[str]) -> tuple[list[dict], list[list[float]]]:
    """-> (every labelled person who is scored, with what was said about them; the person boxes of the calls that fit nobody).

    First by the head: its centre lies in the head of a labelled person. Then, for those still free on both sides, by the body: overlap of at least
    a half. Every labelled person takes one box, the best score first; every further call about the same person fits nobody.
    """
    gt, areas = people_of(label), ignore_areas(label)
    ids = [b["id"] for b in label["boxes"] if b["cls"] == "person"]
    head = {b["person"]: head_area(b["box"]) for b in label["boxes"] if b["cls"] in ("helmet", "no_helmet")}
    order = sorted((i for i, b in enumerate(people.boxes) if height(b) >= MIN_PERSON_PX), key=lambda i: -people.scores[i])
    whose: dict[int, int] = {}
    free = lambda: [j for j in range(len(gt)) if j not in whose.values()]
    for i in order:
        if boxes[i] is not None:
            c = centre(boxes[i])
            here = [j for j in free() if ids[j] in head and inside(c, head[ids[j]])]
            if here:
                whose[i] = min(here, key=lambda j: np.hypot(*np.subtract(c, centre(head[ids[j]]))))
    ious = iou_matrix(people.boxes, [g["box"] for g in gt])
    for i in order:
        if i not in whose and (here := [j for j in free() if ious[i, j] >= IOU_BIG]):
            whose[i] = max(here, key=lambda j: ious[i, j])
    nobody = [[round(float(v), 1) for v in people.boxes[i]] for i in order if i not in whose and states[i] == MISSING and not any(inside(centre(people.boxes[i]), a) for a in areas)]
    said = {j: states[i] for i, j in whose.items()}
    return [{"id": ids[j], "who": g["who"], "missing": g["helmet"] == MISSING, "flagged": said.get(j) == MISSING, "found": j in said, "said": said.get(j)}
            for j, g in enumerate(gt) if g["scored"] and g["helmet"] != UNKNOWN], nobody


# ---- which frames and which wearers; both come from the labels alone
def frames_to_score(rows: list[dict], load) -> tuple[list[tuple[dict, dict]], bool, list[str]]:
    """20 usable frames per film: an unusable one is replaced by the next reserve of its film. Only if that gives too few cases, all other usable
    reserves join. load: name -> label or None. -> (frames, were the additional ones needed?, what is missing)"""
    todo, first, rest = [], [], []
    for film in dict.fromkeys(r["film"] for r in rows):
        mine = [r for r in rows if r["film"] == film]
        want, got = sum(not r["reserve"] for r in mine), 0
        for r in sorted(mine, key=lambda r: r["reserve"]):                     # stable: the drawn order stays
            if got == want:
                rest.append(r)
                continue
            label = load(r["name"])
            if label is None:
                todo.append(r["name"])
                got += 1
            elif not label["unusable"]:
                first.append((r, label))
                got += 1
    if todo or not rows:
        return first, False, [f"labels of {len(todo)} frames, for example {todo[0]}" if todo else "frames"]
    if enough(cases(first)):
        return first, False, []
    more = [(r, load(r["name"])) for r in rest]
    missing = [r["name"] for r, lab in more if lab is None]
    return first + [(r, lab) for r, lab in more if lab and not lab["unusable"]], True, [f"the first frames give too few cases {cases(first)}; labels of {len(missing)} additional frames"] if missing else []


def counted_wearers(frames: list[tuple[dict, dict]]) -> set[tuple[str, int]]:
    """(frame, id) of the helmet wearers that count: per film the first 100 in an order drawn with a fixed seed."""
    out = set()
    who: dict[str, list] = defaultdict(list)
    for r, label in frames:
        ids = [b["id"] for b in label["boxes"] if b["cls"] == "person"]
        who[r["film"]] += [(r["name"], i) for i, g in zip(ids, people_of(label)) if g["scored"] and g["helmet"] not in (MISSING, UNKNOWN)]
    for film, all_ in who.items():
        random.Random(f"{SEED} {film}").shuffle(all_ := sorted(all_))
        out |= set(all_[:MOST_WEARERS])
    return out


def cases(frames: list[tuple[dict, dict]]) -> dict[str, int]:
    keep, out = counted_wearers(frames), {}
    people = [p | {"id": i} for r, lab in frames for i, p in with_ids(r, lab)]
    for bare, a, b, c in ((True, "heads_without", "people_without", "films_without"), (False, "helmet_wearers", "people_with_helmet", "films_with_helmet")):
        x = [p for p in people if p["bare"] == bare and (bare or (p["frame"], p["id"]) in keep)]
        out |= {a: len(x), b: len({(p["film"], p["who"]) for p in x}), c: len({p["film"] for p in x})}
    return out


def with_ids(row: dict, label: dict) -> list[tuple[int, dict]]:
    head = {b["id"]: b["person"] for b in label["boxes"] if b["cls"] in ("helmet", "no_helmet")}
    return [(head[p["head"]], p) for p in judged([(row, label)])]


def enough(c: dict[str, int]) -> bool:
    return all(c[k] >= v for k, v in LEAST.items())


def pictures_around(row: dict) -> dict[int, np.ndarray]:
    return {int(k): imread(FRAMES / "looks" / f"{row['name']}_{int(k):+d}.jpg") for k in row.get("looks", {})}


def run(frames, methods) -> tuple[list[dict], dict[str, list], dict]:
    keep, calls, strict, places, looks = counted_wearers(frames), defaultdict(list), defaultdict(int), {}, defaultdict(int)
    for row, label in frames:
        for name, (people, boxes, states, judged_times) in methods(imread(FRAMES / f"{row['name']}.jpg"), pictures_around(row)).items():
            said, nobody = fit(label, people, boxes, states)
            calls[name].append(([c for c in said if c["missing"] or (row["name"], c["id"]) in keep], len(nobody)))
            strict[name] += len(fit(without_exceptions(label), people, boxes, states)[1])
            if name == MAIN:
                for n in judged_times:
                    looks[str(n)] += 1
                if nobody:
                    places[row["name"]] = nobody
    return [r for r, _ in frames], dict(calls), {"without_exceptions": dict(strict), "places": places, "found_people_by_number_of_judgements": dict(sorted(looks.items(), reverse=True))}


def marks(rows, calls: dict[str, list], ok: bool) -> dict:
    """The first four marks for version 5: True, False, or None when there are too few cases (marks 1 to 3)."""
    per_100 = 100 * sum(e for _, e in calls[MAIN]) / len(rows)
    last = {"4_at_most_10_calls_per_100_frames_that_fit_nobody": per_100 <= NOBODY + 1e-9, "calls_per_100_frames_that_fit_nobody": per_100}
    if not ok:
        return {"1_finds_60_percent": None, "2_at_most_5_percent_of_wearers": None, "3_ten_points_more_than_version_3": None} | last
    worn, m = shares(rows, calls[MAIN], False), found_and_lead(rows, calls, MAIN)
    wrong = worn[worn["decides"]]
    return {"1_finds_60_percent": m.pop("1_finds_60_percent"), "2_at_most_5_percent_of_wearers": wrong <= WRONG + 1e-9} | m | last | {
        "wearers_called": wrong, "wearers_count": worn["decides"], "wearers_called_range95": draws(rows, [calls[MAIN]], False, worn["decides"] == "every_person_once")}


def single_frame(calls: dict[str, list]) -> dict[str, list]:
    """The same versions, judged on the labelled frame alone."""
    return {v: calls[v + SINGLE] for v in VERSIONS}


def by_film_once(rows, calls: list) -> dict[str, float | None]:
    """Every film counts the same: the mean of the shares per film, as information beside the marks."""
    films = per_film(rows, calls).values()
    mean = lambda a, b: float(np.mean(v)) if (v := [t[a] / t[b] for t in films if t[b]]) else None
    return {"found": mean("found", "heads_without"), "wearers_called": mean("wearers_called", "helmet_wearers")}


# ---- lock
def locked_files() -> dict[str, str]:
    read = lambda name: json.loads((RESULTS / name).read_text(encoding="utf-8"))
    both = [v for v in read("version_5.json").values() if isinstance(v, dict)]
    return four.locked_files() | {v["model"]: v["model_sha256"] for v in both} | {v["features_file"]: v["features_sha256"] for v in both}


def speed_mark() -> bool | None:
    p = RESULTS / "program_speed_5.json"
    r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    if not r or r["minutes"] < four.MINUTES or chosen_files()[0] not in r["models_sha256"]:          # not measured, or with the other network
        return None
    return r["pictures_per_second"] >= four.FPS


def still_missing() -> tuple[list, bool, dict, list[str]]:
    if not (DATA / "frames_manifest_5.json").exists():
        return [], False, {}, ["data/frames_manifest_5.json: the frames are not drawn"]
    rows = manifest(5)
    films = {r["film"] for r in rows}
    out = [f"only {len(films)} films; the plan asks for {FILMS}"] if len(films) < FILMS else []
    out += [f"the film {f} was used before" for f in sorted(films & set(USED))]
    out += [f"{f}: not {FRAMES_PER_FILM} frames" for f in sorted(films) if sum(r["film"] == f and not r["reserve"] for r in rows) != FRAMES_PER_FILM]
    frames, more, todo = frames_to_score(rows, label_or_none)
    out += todo
    tall = [r["name"] for r, lab in frames for b in lab["boxes"] if b["cls"] in ("helmet", "no_helmet") and whole_height(b["box"]) > TOO_TALL * FRAME_H]
    out += [f"{len(tall)} heads are taller than 15% of the picture, for example in {tall[0]}; such a frame is unusable"] if tall else []
    nobody = [p["frame"] for p in judged(frames) if p["who"] is None]
    out += [f"{len(nobody)} judged people without a number, for example in {nobody[0]}"] if nobody else []
    gone = [r["name"] for r, _ in frames if not (FRAMES / f"{r['name']}.jpg").exists() or sha(FRAMES / f"{r['name']}.jpg") != r["sha256"]]
    out += [f"{len(gone)} pictures are missing or not the drawn ones"] if gone else []
    lonely = [r["name"] for r, _ in frames if len(r.get("looks", {})) != 2 * SPAN or any(
        not (q := FRAMES / "looks" / f"{r['name']}_{int(k):+d}.jpg").exists() or sha(q) != h for k, h in r["looks"].items())]
    out += [f"{len(lonely)} frames without the ten pictures around them, for example {lonely[0]}"] if lonely else []
    if not (RESULTS / "speed_condition.json").exists():
        return frames, more, {}, [*out, "results/speed_condition.json: which network version 5 uses is not decided (python -m tools.looks_round speed)"]
    check, wrong = author(frames, 5)
    out += wrong + [f"models/{n} is missing or not the locked file" for n, want in locked_files().items() if not (MODELS / n).exists() or sha(MODELS / n) != want]
    if git("status", "--porcelain", "sitecam", "tools", "data", "results", "docs/design.md"):
        out.append("programs, labels, limits or results are not committed")
    return frames, more, check, out


def main() -> None:
    if four.scored_before(RESULT):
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
    table = lambda e: {k: v for k, v in tally(rows, calls[e]).items() if k != "missed_because" or e not in SIMPLE}
    photos = SimpleNamespace(old=m.checks["version_4"], new=m.checks["version_5"], detect=m.detect, pose=m.pose, limits=m.limits)
    out = {"what": "scored once", "runtime": RUNTIME, "models_sha256": locked_files(), "second_step_of_version_5": chosen_files()[0], "limit_of_version_5": m.checks["version_5"].limit, "commit": git("rev-parse", "HEAD"),
           "labelling": {"drafted_by": "an AI assistant that had seen no model output", "checked_by": "a second AI pass", "author": check},
           "frames": len(frames), "additional_frames_were_needed": more, "cases": c, "helmet_wearers_labelled": sum(not p["bare"] for p in judged(frames)), "enough_cases": ok,
           "marks": marks(rows, calls, ok) | {"calls_per_100_frames_without_exceptions": 100 * nobody["without_exceptions"][MAIN] / len(rows)},
           "marks_from_the_single_frame": marks(rows, single_frame(calls), ok) | {"calls_per_100_frames_without_exceptions": 100 * nobody["without_exceptions"][MAIN + SINGLE] / len(rows)},
           "calls_that_fit_nobody": nobody, "every_film_once": {e: by_film_once(rows, calls[e]) for e in ENTRIES} if ok else None,
           "entries": {e: table(e) | {"without_a_hard_hat": shown(shares(rows, calls[e], True)), "with_a_hard_hat": shown(shares(rows, calls[e], False))} for e in ENTRIES},
           "per_film": {e: per_film(rows, calls[e]) for e in ENTRIES if e not in SIMPLE},
           "photos_of_cloth_head_coverings": four.photo_check(LabelStore(LABELS / "ai_draft", manifest("3c")).usable(), photos)}
    write_result(RESULT, rounded(out))
    print(json.dumps({"three looks": rounded(out["marks"]) | {"5_speed": speed_mark()}, "single frame": rounded(out["marks_from_the_single_frame"])}, indent=1))


if __name__ == "__main__":
    main()

"""Score the test of the fifth version once (docs/design.md, "Test of the fifth version").

    python -m tools.eval_fifth --labels     # for the labeller: what is left to do, what breaks the rules
    python -m tools.eval_fifth --check      # what is still missing; scores nothing
    python -m tools.eval_fifth              # results/fifth_version.json, then results/fifth_version_photos.json
    python -m tools.eval_fifth --again "what went wrong"     # only after a crash before the result was stored
    python -m tools.eval_fifth --photos     # only after a crash during the photos

Versions 3, 4 and 5 on the same frames. The way of counting differs from the fourth test in four points, all fixed before a film was fetched: a call
fits a person by the place of the head or by the body; at most 100 helmet wearers count per film; no frame shows a head taller than 15% of the picture; and a person is
judged by three looks within two seconds, which is close to what the program does. The result from the single labelled frame is computed for every version as well and stands next to it. It
stops if anything is missing, changed or not committed, and it does not score twice.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from sitecam.associate import MISSING, OK, UNKNOWN, judge
from sitecam.boxes import centre, height, inside, iou_matrix
from sitecam.config import FRAME_H, HELMET, IOU_BIG, IOU_SMALL, MIN_PERSON_PX, NO_HELMET, NO_VEST, PERSON, POSE_PERSON, TOO_TALL, VEST
from sitecam.detector import Detector
from sitecam.finder import PoseNet, WideFinder, heads, one_per_head, sure_people
from sitecam.headcheck import HeadCheck, head_size, whole_height
from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, MODELS, RESULTS
from sitecam.run import load_thresholds
from sitecam.scoring import ignore_areas, people_of, person_calls
from sitecam.tracker import PersonTracker
from tools import eval_fourth as four
from tools.common import imread, manifest, sha, write_result
from tools.eval_fourth import RUNTIME, author, draws, found_and_lead, git, judged, label_or_none, per_film, rounded, shares, tally, without_exceptions
from tools.eval_third import PHOTO_HEAD, on_grey, shrink
from tools.three_looks import SAME_PICTURE, SPAN, follow, other_looks, together, without_cuts

SINGLE, OTHER = "_single_frame", "version_5_other_network"          # the other candidate for version 5 is scored for information only
VERSIONS = ("version_3", "version_4", "version_5", OTHER)
ENTRIES = (*(v + s for v in VERSIONS for s in ("", SINGLE)), "never_alert", "always_alert")
MAIN, SIMPLE = "version_5", ("never_alert", "always_alert")
RESULT, STARTED, PHOTOS = "fifth_version.json", "fifth_version_started.json", "fifth_version_photos.json"
SEED, MOST_WEARERS, FILMS, GAP_S = 20261231, 100, 12, 3
OLD_WAY = ("heads_without", "found", "helmet_wearers", "wearers_called", "calls_that_fit_nobody")
REASONS = ("title", "blend", "child", "tall_head", "nobody")            # why a picture is unusable, docs/labelling_rules_5.md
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
    """checks: version -> second step. Every version is judged twice: on the labelled frame alone, and by three looks."""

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
                for i, mine in enumerate(other_looks(people.boxes, tracks)):
                    looks[i] += [number(check.scores(pics[k], [box])[0]) for k, box in mine.values()]
            out[version] = people, boxes, [state(together(x)) for x in looks], [sum(v == v for v in x) for x in looks]
        people, boxes, *_ = out[MAIN if MAIN in self.checks else next(iter(self.checks))]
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
def finished(name: str) -> dict | None:
    """The label, if the labeller has marked it as finished. An empty file that nobody finished must not pass for a picture without people."""
    label = label_or_none(name)
    return label if label and label["done"] else None


def frames_to_score(rows: list[dict], load, enough_or_not: bool = True) -> tuple[list[tuple[dict, dict]], bool, list[str]]:
    """As many usable frames per film as were drawn for it: an unusable one is replaced by the next reserve of its film. Only if that gives too few cases, all other usable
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
        return first, False, [f"finished labels of {len(todo)} frames, for example {todo[0]}" if todo else "frames"]
    if not enough_or_not or enough(cases(first)):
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


def as_in_the_fourth_test(label: dict, people, states) -> dict[str, int]:
    """One frame counted in the old way: a call fits a person by the body box alone, from the single frame, and every wearer counts."""
    calls, extra = person_calls(label, people, [{"helmet": s} for s in states], "helmet")
    bare = [c["flagged"] for c in calls if c["missing"]]
    worn = [c["flagged"] for c in calls if not c["missing"]]
    return dict(zip(OLD_WAY, (len(bare), sum(bare), len(worn), sum(worn), extra)))


def run(frames, methods) -> tuple[list[dict], dict[str, list], dict]:
    keep, calls, strict, places, looks = counted_wearers(frames), defaultdict(list), defaultdict(int), {}, defaultdict(int)
    old_way = {v: Counter({k: 0 for k in OLD_WAY}) for v in VERSIONS}
    for row, label in frames:
        for name, (people, boxes, states, judged_times) in methods(imread(FRAMES / f"{row['name']}.jpg"), pictures_around(row)).items():
            said, nobody = fit(label, people, boxes, states)
            calls[name].append(([c for c in said if c["missing"] or (row["name"], c["id"]) in keep], len(nobody)))
            strict[name] += len(fit(without_exceptions(label), people, boxes, states)[1])
            if name.endswith(SINGLE):
                old_way[name.removesuffix(SINGLE)].update(as_in_the_fourth_test(label, people, states))
            if name == MAIN:
                for n in judged_times:
                    looks[str(n)] += 1
                if nobody:
                    places[row["name"]] = nobody
    return [r for r, _ in frames], dict(calls), {"without_exceptions": dict(strict), "places": places, "found_people_by_number_of_judgements": dict(sorted(looks.items(), reverse=True)),
                                              "counted_as_in_the_fourth_test": {v: dict(c) for v, c in old_way.items()}}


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


# ---- the photos
def photo_check(frames, m: Methods) -> dict:
    """The photos of cloth head coverings with a head of the usual size, in the middle of a grey picture: "too close to judge" depends on the height of the whole picture.
    Both second steps on the labelled head, then the whole of version 5. A head without a judgement counts as not called, and is counted."""
    rng = np.random.default_rng(four.SEED)
    old, new = m.checks["version_4"], m.checks[MAIN]
    out = {"photos": 0, "version_4": {"called": 0, "not_judged": 0}, "version_5": {"called": 0, "not_judged": 0}, "heads_the_finder_of_version_5_places": 0, "of_these_called_by_version_5": 0}
    for row, label in frames:
        boxes, size = [b["box"] for b in label["boxes"] if b["cls"] == "no_helmet"], rng.uniform(*PHOTO_HEAD)
        if not boxes:
            continue
        full, box = on_grey(*shrink(imread(FRAMES / f"{row['name']}.jpg"), max(boxes, key=head_size), size))
        out["photos"] += 1
        for name, check in (("version_4", old), ("version_5", new)):
            s = check.scores(full, [box])[0]
            none = s is None or s != s
            out[name]["not_judged"] += none
            out[name]["called"] += not none and bool(s >= check.limit)
        det, pose = m.detect(full), m.pose(full)
        people = m.sure(MAIN, det, pose)
        found = [p for p in heads(people.boxes, det, pose) if p.box is not None and iou_matrix([p.box], [box])[0, 0] >= IOU_SMALL]
        if found:
            best = max(found, key=lambda p: iou_matrix([p.box], [box])[0, 0])
            out["heads_the_finder_of_version_5_places"] += 1
            out["of_these_called_by_version_5"] += new.judge(full, [best])[0].status == MISSING
    return out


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


def inputs() -> dict[str, str]:
    """Everything the result depends on besides the programs, with its checksum. A repeat after a crash must have the same."""
    names = {r["name"] for r in manifest(5)}
    labels = sorted(p for p in (LABELS / "ai_draft").glob("*.json") if p.stem in names)
    files = [DATA / "frames_manifest_5.json", DATA / "thresholds_2.json", LABELS / "author_check_5.json", LABELS / "check_sheet_5.json", RESULTS / "speed_condition.json", RESULTS / "version_5.json", *labels]
    return {p.name: sha(p) for p in files} | locked_files()


def label_problems(rows: list[dict]) -> list[str]:
    """What is wrong with the finished labels, by the rules in docs/labelling_rules_5.md."""
    out = []
    for r in rows:
        if (lab := finished(r["name"])) is None:
            continue
        if lab["unusable"]:
            if lab.get("why") not in REASONS:
                out.append(f"{r['name']}: unusable without a reason; one of {', '.join(REASONS)}")
            continue
        people = [b for b in lab["boxes"] if b["cls"] == "person"]
        if not any(height(b["box"]) >= MIN_PERSON_PX for b in people):
            out.append(f"{r['name']}: nobody of {MIN_PERSON_PX} px in it; by the rules such a picture is unusable, reason nobody")
        if any(whole_height(b["box"]) > TOO_TALL * FRAME_H for b in lab["boxes"] if b["cls"] in ("helmet", "no_helmet")):
            out.append(f"{r['name']}: a head is taller than 15% of the picture; by the rules it is unusable, reason tall_head")
        if any(b.get("who") is None for b in people):
            out.append(f"{r['name']}: a person without a number")
        if len(who := [b.get("who") for b in people]) != len(set(who)):
            out.append(f"{r['name']}: two people with the same number")
    return out


def pictures_problems(frames) -> list[str]:
    """The drawn pictures: are they the ones from the list, and is every one of the ten around them there or known not to exist?"""
    changed = lambda p, h: not p.exists() or sha(p) != h
    gone = [r["name"] for r, _ in frames if changed(FRAMES / f"{r['name']}.jpg", r["sha256"])]
    around = {str(k) for k in range(-SPAN, SPAN + 1) if k}
    lonely = [r["name"] for r, _ in frames if {*r.get("looks", {}), *map(str, r.get("no_picture_at", []))} != around
              or any(changed(FRAMES / "looks" / f"{r['name']}_{int(k):+d}.jpg", h) for k, h in r["looks"].items())]
    other = [r["name"] for r, _ in frames if not r.get("middle_picture_differs_by", 1e9) <= SAME_PICTURE]
    return [*([f"{len(gone)} pictures are missing or not the drawn ones"] if gone else []),
            *([f"{len(lonely)} frames without the ten pictures around them, for example {lonely[0]}"] if lonely else []),
            *([f"{len(other)} frames whose middle picture was not compared with the frame, or is another one, for example {other[0]}"] if other else [])]


def drawn() -> dict[str, dict]:
    """What the drawing program wrote down about every film."""
    return json.loads((DATA / "frames_manifest_5.json").read_text(encoding="utf-8"))["per_film"]


def still_missing() -> tuple[list, bool, dict, list[str]]:
    if not (DATA / "frames_manifest_5.json").exists():
        return [], False, {}, ["data/frames_manifest_5.json: the frames are not drawn"]
    rows, notes = manifest(5), drawn()
    films = {r["film"] for r in rows}
    out = [f"the film {f} was used before" for f in sorted(films & set(USED))]
    for f in sorted(films):
        got = sorted(r["second"] for r in rows if r["film"] == f and not r["reserve"])
        n = notes.get(f, {"frames_drawn": 0, "frames_planned": 0})
        if len(got) != n["frames_drawn"] or len(got) > n["frames_planned"]:
            out.append(f"{f}: {len(got)} frames in the list, but {n['frames_drawn']} drawn and {n['frames_planned']} planned")
        if any(b - a < GAP_S for a, b in zip(got, got[1:])):
            out.append(f"{f}: frames less than {GAP_S} seconds apart")
    frames, more, todo = frames_to_score(rows, finished)
    if not todo and len(used := {r["film"] for r, _ in frames}) < FILMS:               # a film of which nothing can be used is no film of the test
        out.append(f"only {len(used)} films with usable frames; the plan asks for {FILMS}")
    out += todo + label_problems(rows) + pictures_problems(frames)
    if not (RESULTS / "speed_condition.json").exists():
        return frames, more, {}, [*out, "results/speed_condition.json: which network version 5 uses is not decided (python -m tools.looks_round speed)"]
    if (fast := speed_mark()) is None:
        out.append("results/program_speed_5.json: ten minutes of the whole program with this network (python -m tools.bench_program --version 5)")
    elif not fast and json.loads((RESULTS / "speed_condition.json").read_text(encoding="utf-8"))["version_5"] == "with_the_larger_network":
        out.append("the program with the larger network is below 5 pictures per second: by the plan version 5 has the smaller one, and the ten minutes are run again with it")
    check, wrong = author(frames, 5)
    out += wrong + [f"models/{n} is missing or not the locked file" for n, want in locked_files().items() if not (MODELS / n).exists() or sha(MODELS / n) != want]
    if git("status", "--porcelain", "sitecam", "tools", "data", "results", "docs/design.md"):
        out.append("programs, labels, limits or results are not committed")
    return frames, more, check, out


def lost(rows: list[dict], frames) -> dict[str, dict]:
    """Film -> frames asked for, usable ones that are scored, and why others are not. For every film, so that a film with few frames cannot pass unseen."""
    out = {}
    for f, n in drawn().items():
        why = Counter(lab.get("why", "no reason given") for r in rows if r["film"] == f and (lab := finished(r["name"])) and lab["unusable"])
        out[f] = {"planned": n["frames_planned"], "drawn": n["frames_drawn"], "scored": sum(r["film"] == f for r, _ in frames), "unusable": dict(why), "with_a_gap": sum(bool(r["no_picture_at"]) for r, _ in frames if r["film"] == f)}
    return out


def print_lost(films: dict[str, dict]) -> None:
    for f, n in films.items():
        if n["scored"] < n["planned"]:
            print(f"fewer frames than planned: {f}, {n['scored']} of {n['planned']}; {n['drawn']} drawn; unusable: {', '.join(f'{v} {k}' for k, v in n['unusable'].items()) or 'none'}")


def note_the_start(again: str | None) -> list[dict]:
    """Stored before the first frame is judged. After a crash the scoring may go on, but only with the same labels, pictures, models and limits, and with the reason."""
    p, now = RESULTS / STARTED, {"at": datetime.now().astimezone().isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD"), "inputs": inputs()}
    if not p.exists() and four.scored_before(STARTED):
        raise SystemExit(f"results/{STARTED} was committed once and is gone; it has to be restored first")
    starts = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    if starts:
        if not again:
            raise SystemExit(f"the scoring was started at {starts[-1]['at']} and did not finish. The plan says what may be repeated: python -m tools.eval_fifth --again \"what went wrong\"")
        if changed := sorted(k for k in {*now["inputs"], *starts[0]["inputs"]} if now["inputs"].get(k) != starts[0]["inputs"].get(k)):
            raise SystemExit(f"not the same as at the first start: {', '.join(changed[:5])}. A repeat with other labels, pictures, models or limits would be a second test")
        now["why_again"] = again
    write_result(STARTED, [*starts, now])
    return [*starts, now]


def score_photos(m: Methods | None = None) -> None:
    if not (RESULTS / RESULT).exists():
        raise SystemExit("the photos come after the main result")
    if four.scored_before(PHOTOS):
        raise SystemExit(f"results/{PHOTOS} exists or existed; the photos are scored once")
    write_result(PHOTOS, {"what": "photos of cloth head coverings, each in the middle of a grey picture of 1920 x 1080; a check, not one of the marks", "runtime": RUNTIME, "commit": git("rev-parse", "HEAD")}
                 | photo_check(LabelStore(LABELS / "ai_draft", manifest("3c")).usable(), m or Methods.load()))


def main() -> None:
    if "--labels" in sys.argv:                                             # for the labeller: nothing about any program
        rows = manifest(5)
        frames, _, todo = frames_to_score(rows, finished, enough_or_not=False)
        print("\n".join([*todo, *label_problems(rows)]) or "nothing is left")
        return
    if "--photos" in sys.argv:
        return score_photos()
    if four.scored_before(RESULT):
        raise SystemExit(f"results/{RESULT} exists or existed; the test is scored once")
    frames, more, check, missing = still_missing()
    films = lost(manifest(5), frames) if frames else {}
    if "--check" in sys.argv or missing:
        print("\n".join(["still missing:", *missing]) if missing else f"everything is there: {cases(frames)}")
        print_lost(films)
        raise SystemExit(1 if missing else 0)
    starts = note_the_start(sys.argv[sys.argv.index("--again") + 1] if "--again" in sys.argv else None)
    c, m = cases(frames), Methods.load()
    ok = enough(c)
    rows, calls, nobody = run(frames, m)
    old_way = nobody.pop("counted_as_in_the_fourth_test")
    assert set(calls) == set(ENTRIES)
    shown = lambda s: s if ok else {k: s[k] for k in ("called", "of", "people")}              # too few cases: counts, no percentages
    table = lambda e: {k: v for k, v in tally(rows, calls[e]).items() if k != "missed_because" or e not in SIMPLE}
    out = {"what": "scored once", "starts": [{k: v for k, v in s.items() if k != "inputs"} for s in starts], "runtime": RUNTIME, "models_sha256": locked_files(), "second_step_of_version_5": chosen_files()[0],
           "limit_of_version_5": m.checks["version_5"].limit, "commit": git("rev-parse", "HEAD"),
           "labelling": {"drafted_by": "an AI assistant that had seen no model output", "checked_by": "a second AI pass", "author": check},
           "frames": len(frames), "frames_per_film": films, "films_with_fewer_frames_than_planned": [f for f, n in films.items() if n["scored"] < n["planned"]],
           "additional_frames_were_needed": more, "cases": c, "helmet_wearers_labelled": sum(not p["bare"] for p in judged(frames)), "enough_cases": ok,
           "marks": marks(rows, calls, ok) | {"calls_per_100_frames_without_exceptions": 100 * nobody["without_exceptions"][MAIN] / len(rows)},
           "marks_from_the_single_frame": marks(rows, single_frame(calls), ok) | {"calls_per_100_frames_without_exceptions": 100 * nobody["without_exceptions"][MAIN + SINGLE] / len(rows)},
           "calls_that_fit_nobody": nobody, "every_film_once": {e: by_film_once(rows, calls[e]) for e in ENTRIES} if ok else None,
           "entries": {e: table(e) | {"without_a_hard_hat": shown(shares(rows, calls[e], True)), "with_a_hard_hat": shown(shares(rows, calls[e], False))} for e in ENTRIES},
           "counted_as_in_the_fourth_test": {"what": "the same frames, the single frame, by the body box alone; only for comparing with the fourth test"} | old_way,
           "per_film": {e: per_film(rows, calls[e]) for e in ENTRIES if e not in SIMPLE}}
    write_result(RESULT, rounded(out))
    print(json.dumps({"three looks": rounded(out["marks"]) | {"5_speed": speed_mark()}, "single frame": rounded(out["marks_from_the_single_frame"])}, indent=1))
    for e in (v + s for v in VERSIONS[:3] for s in ("", SINGLE)):
        print(f"{e}: " + ", ".join(f"{k} {out['entries'][e][k]}" for k in OLD_WAY))
    print_lost(films)
    score_photos(m)


if __name__ == "__main__":
    main()

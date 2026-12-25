"""Plant known mistakes in the code one at a time and check that the tests notice each one.

    python -m tools.mutation_check             # writes results/mutation_check.json
    python -m tools.mutation_check --no-save

Each mistake replaces one exact piece of text, which must occur exactly once. The damaged copy lives in a
temporary folder; the files in the repository are never touched. Exit code 1 if a mistake gets through.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sitecam.paths import ROOT
from tools.common import write_result

# (file, right text, wrong text, what is wrong, test file that should notice)
MUTATIONS = [
    ("sitecam/rules.py", "ts - r.start >= self.hold_s - EPS", "ts - r.start > self.hold_s + EPS", "alert one frame late", "rules"),
    ("sitecam/rules.py", "            r.last = None\n            if r.ok_since", "            if r.ok_since", "seeing the helmet does not end the run", "rules"),
    ("sitecam/rules.py", "ts - r.last > self.max_gap_s + EPS", "ts - r.last > 99", "long gaps are bridged", "rules"),
    ("sitecam/rules.py", "if not r.alerted and ts", "if ts", "same person alerts again and again", "rules"),
    ("sitecam/rules.py", "if r.alerted and ts - r.ok_since >= self.rearm_s - EPS", "if r.alerted", "one sight of the helmet is enough to alert again", "rules"),
    ("sitecam/rules.py", "self.runs.setdefault((track, kind), _Run())", "self.runs.setdefault(track, _Run())", "helmet and vest share one clock", "rules"),
    ("sitecam/associate.py", "OK if c == good else MISSING", "MISSING if c == good else OK", "helmet and no helmet swapped", "associate"),
    ("sitecam/associate.py", "s > out[i][part].score", "s > 0", "last box wins instead of the strongest", "associate"),
    ("sitecam/associate.py", "        if d < best_d:", "        if best is None:", "first person wins instead of the nearest", "associate"),
    ("sitecam/associate.py", "    if w >= 0.8 * h:", "    if False:", "bent-over people not handled", "associate"),
    ("sitecam/scoring.py", '    for j, g in enumerate(gt):\n        if not g["scored"] or g[part] == UNKNOWN:', '    for j, g in enumerate(gt):\n        if not g["scored"]:', "people with an unclear head are scored", "associate"),
    ("sitecam/scoring.py", '"missed": len(missing) - right', '"missed": sum(c["found"] and not c["flagged"] for c in missing)', "people never found are not counted as missed", "associate"),
    ("sitecam/scoring.py", 'elif states[i][part] == MISSING and not any', 'elif False and not any', "flags on things that are not people are forgotten", "associate"),
    ("sitecam/scoring.py", 'enough_cases=t["missing"] >= MIN_CASES', "enough_cases=True", "percentages from too few cases", "associate"),
    ("sitecam/scoring.py", "groups[b].append(t)", "groups[len(groups)].append(t)", "neighbouring frames treated as independent", "associate"),
    ("sitecam/scoring.py", ".above({PERSON: person_limit})", "", "weak person boxes excuse mistakes", "associate"),
    ("sitecam/metrics.py", "~used & ~gt_skip & (ious[i] >= iou_thr)", "~gt_skip & (ious[i] >= iou_thr)", "one label counts several times", "boxes"),
    ("sitecam/metrics.py", "np.flip(np.maximum.accumulate(np.flip(precision)))", "precision", "average precision without the envelope", "boxes"),
    ("sitecam/metrics.py", "np.where(idx < len(recall), envelope", "np.where(True, envelope", "recall never reached is not zero", "boxes"),
    ("sitecam/metrics.py", "        if f1 > best_f1:", "        if limit < 9:", "lowest limit instead of best F1", "boxes"),
    ("sitecam/boxes.py", "<= iou_thr] if len(rest)", "<= 1] if len(rest)", "duplicates are kept", "boxes"),
    ("sitecam/detector.py", "(cy - h / 2 - top) / scale", "(cy - h / 2) / scale", "padding forgotten", "detector"),
    ("sitecam/detector.py", "k = self.scores >= lim if len(lim)", "k = self.scores >= 0 if len(lim)", "score limits ignored", "detector"),
    ("sitecam/stream.py", "                    self.session += 1", "                    pass", "reconnect goes unnoticed by the tracker", "stream"),
    ("sitecam/stream.py", "            cap.release()\n            if outage is None:", "            if outage is None:", "broken connections are left open", "stream"),
    ("sitecam/stream.py", "WAITS[min(n, len(WAITS)) - 1]", "WAITS[0]", "pause between attempts does not grow", "stream"),
    ("sitecam/stream.py", "                if outage:\n                    outage.back, outage = now, None", "                if outage:\n                    outage.back, outage = last, None", "drops look shorter than they were", "stream"),
    ("sitecam/stream.py", "if ok and now - asked < STALL_S:", "if ok:", "a frozen stream that reports success is believed", "stream"),
    ("tools/pick_frames.py", "if far_enough(picked, f, s):", "if True:", "test frames may be neighbours", "tools"),
    ("sitecam/pipeline.py", "            self.tracker.reset()\n            self.rule.reset()", "            pass", "old people carried over a break", "pipeline"),
    ("sitecam/pipeline.py", "to_jpeg(crop_around(safe, a", "to_jpeg(crop_around(frame, a", "picture saved without blur", "pipeline"),
    ("sitecam/pipeline.py", "if height(t[1]) >= smallest", "if True", "people too small to judge raise alerts", "pipeline"),
    ("sitecam/blur.py", "y2 - .2 * h, x2 + .15 * w, y2 + 1.2 * h", "y1, x2 + .15 * w, y2", "blur covers the helmet instead of the face", "pipeline"),
    ("sitecam/events.py", 'v[:1] in ("=", "+", "-", "@", "\\t", "\\r")', "False", "formula in a note reaches the spreadsheet", "events"),
    ("sitecam/events.py", "now_utc() if verdict else None", "now_utc()", "taking a decision back leaves its time", "events"),
    ("sitecam/api.py", 'if request.method != "GET" and origin and origin !=', "if False and origin !=", "foreign pages may post decisions", "events"),
    ("sitecam/label_store.py", "        if len(owners) != len(set(owners)):", "        if False:", "one person with helmet and no helmet", "labels"),
    ("sitecam/label_store.py", 'if lab["done"] and not lab["unusable"]', 'if lab["done"] or lab["boxes"]', "unfinished frames are scored", "labels"),
    ("sitecam/headcheck.py", "return max(box[2] - box[0], .75 * (box[3] - box[1]))", "return max(box[2] - box[0], box[3] - box[1])", "the cut-out shows which kind of box it came from", "headcheck"),
    ("sitecam/headcheck.py", "box[1] - CUT_ABOVE * s, side", "box[1], side", "cut-out starts too low", "headcheck"),
    ("sitecam/headcheck.py", "np.stack(cuts)[..., ::-1]", "np.stack(cuts)", "red and blue swapped", "headcheck"),
    ("sitecam/headcheck.py", "if head_size(b) >= smallest]", "if True]", "heads too small to judge are judged", "headcheck"),
    ("sitecam/headcheck.py", "MIN_HEAD_PX * img.shape[0] / FRAME_H", "MIN_HEAD_PX", "smallest head does not follow the size of the picture", "headcheck"),
    ("sitecam/headcheck.py", "Part(MISSING if s >= self.limit else OK", "Part(OK if s >= self.limit else MISSING", "hard hat and no hard hat swapped", "headcheck"),
    ("sitecam/headcheck.py", "        out = [Part() for _ in heads]", "        out = list(heads)", "the detector's opinion survives when a head is not judged", "headcheck"),
    ("sitecam/rules.py", "2 * len(missing) <= len(v)", "2 * len(missing) < len(v)", "half of the votes count as a majority", "headcheck"),
    ("sitecam/rules.py", "len(v) < self.min_votes", "len(v) < 1", "one or two judgements are enough", "headcheck"),
    ("sitecam/rules.py", "if ts - x[0] <= self.hold_s + EPS] + [(ts, status)]", "] + [(ts, status)]", "old votes never expire", "headcheck"),
    ("sitecam/rules.py", "if last is not None and ts - last < self.rearm_s - EPS:", "if False:", "majority alerts again every second", "headcheck"),
    ("sitecam/rules.py", "        if status not in (MISSING, OK):\n            return None\n        key", "        key", "unknown counts as a vote", "headcheck"),
    ("sitecam/pipeline.py", "if self.votes.due(ts, t, \"helmet\")]", "]", "every head is judged in every frame", "headcheck"),
    ("sitecam/pipeline.py", "            self.votes.reset()\n", "", "votes carried over a break", "headcheck"),
    ("tools/head_features.py", "min(head_size(box), LARGEST)", "LARGEST", "small public heads are enlarged", "third_tools"),
    ("tools/found_heads.py", ".max() < SAME_HEAD:", ".max() < 2:", "one head is used twice", "third_tools"),
    ("tools/train_headcheck.py", 'k = films["name"] != f', 'k = films["name"] != ""', "a film is judged by a classifier that has seen it", "third_tools"),
    ("tools/train_headcheck.py", "<= MOST_WRONG * wearers + 1e-9", "< MOST_WRONG * wearers - 1e-9", "limit stops one call too early", "third_tools"),
    ("tools/train_headcheck.py", "w[bare == c] *= len(w) / 2 / w[bare == c].sum()", "pass", "the rare class weighs less", "third_tools"),
    ("tools/rival_pictures.py", "if score >= limits[c]]", "]", "weak guesses become labels for the rival", "third_tools"),
    ("tools/eval_third.py", "bb[\"wearers_called\"] / bb[\"helmet_wearers\"] <= B_WRONG", "bb[\"wearers_called\"] / bb[\"helmet_wearers\"] <= 2 * B_WRONG", "pass mark for false calls doubled", "third_tools"),
    ("tools/eval_third.py", 'two["people_without"] >= A_PEOPLE', "True", "verdict from too few people", "third_tools"),
    ("tools/eval_third.py", "round((f + 1 - w) / 2, 4)", "round(f, 4)", "always alert looks best", "third_tools"),
    ("tools/eval_third.py", 'said = bb["found"] + bb["wearers_called"] + bb["called_elsewhere"]', 'said = bb["found"] + bb["wearers_called"]', "calls on things that are not people are forgotten", "third_tools"),
    ("tools/eval_third.py", "s = min(size / head_size(box), 1.0)", "s = size / head_size(box)", "small photos are enlarged", "third_tools"),
    ("tools/draw_frames_3.py", "< REST * change", "< 9 * change", "movement and cuts taken for fades", "third_data"),
    ("tools/draw_frames_3.py", "abs(s - t) >= GAP_S", "s != t", "frames of test B may be neighbours", "third_data"),
    ("tools/fetch_openimages.py", "found[name] - child", "found[name]", "pictures with children stay in the draw", "third_data"),
    ("tools/fetch_openimages.py", "row[4] == LICENCE and", "", "any licence is accepted", "third_data"),
    ("tools/update_readme.py", '"met" if v else "**missed**"\n    next_best', '"met"\n    next_best', "missed marks are shown as met", "readme"),
    ("tools/update_readme.py", "    return e if fits else None", "    return e", "texts judged by eye are shown for other counts", "readme"),
    ("tools/common.py", 'return MAIL.sub("[e-mail address removed]", text)', "return text", "e-mail addresses reach the credit list", "third_data"),
    ("tools/check_sheet.py", "if key not in best or", "if True or", "the sheet shows the last picture of a person, not the largest", "third_tools"),
    ("tools/unclear_heads.py", 'b["id"] not in judged', 'b["id"] in judged', "clear heads counted as unclear ones", "associate"),
    ("sitecam/baseline.py", "(hue < 35) | (hue > 90)", "(hue >= 0)", "green leaves pass as helmets", "tools"),
]

# compares README.md with results/, which this program is about to change; it says nothing about the code
README_TEST = "test_readme_numbers_come_from_results"


def tests_pass(file: str | None, text: str, pattern: str) -> bool:
    """Copy the package, put `text` into `file` (None: change nothing) and run the matching tests on the copy."""
    with tempfile.TemporaryDirectory(prefix="sitecam_mut_") as tmp:
        t = Path(tmp)
        for folder in ("sitecam", "tools", "web", "docs", "results"):
            shutil.copytree(ROOT / folder, t / folder, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "README.md", t)
        (t / "data").mkdir()
        for f in [*(ROOT / "data").glob("*.json"), *(ROOT / "data").glob("*.csv")]:
            shutil.copy(f, t / "data")
        if file:
            (t / file).write_text(text, encoding="utf-8")
        env = dict(os.environ, SITECAM_SRC=tmp, PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-p", "no:cacheprovider", "-k", f"not {README_TEST}",
                            *map(str, (ROOT / "tests").glob(pattern))], env=env, cwd=ROOT, capture_output=True, text=True)
        if r.returncode not in (0, 1):
            raise SystemExit(f"tests did not run: {r.stdout[-800:]}{r.stderr[-800:]}")
        return r.returncode == 0


def caught(m: tuple) -> bool:
    file, right, wrong, _why, test = m
    text = (ROOT / file).read_text(encoding="utf-8")
    if text.count(right) != 1:
        raise SystemExit(f"{file}: this text must occur exactly once, found {text.count(right)}: {right!r}")
    return not tests_pass(file, text.replace(right, wrong), f"test_{test}*.py")


def main() -> None:
    if not tests_pass(None, "", "test_*.py"):
        raise SystemExit("the tests already fail on an undamaged copy; fix that first")
    with ThreadPoolExecutor(2) as pool:
        got = list(pool.map(caught, MUTATIONS))
    rows = [{"file": m[0], "mistake": m[3], "caught": ok} for m, ok in zip(MUTATIONS, got)]
    for r in rows:
        if not r["caught"]:
            print("NOT CAUGHT:", r["file"], "-", r["mistake"])
    print(f"{sum(got)} of {len(got)} caught")
    if "--no-save" not in sys.argv:
        write_result("mutation_check.json", {"planted": len(got), "caught": sum(got), "mistakes": rows})
    raise SystemExit(0 if all(got) else 1)


if __name__ == "__main__":
    main()

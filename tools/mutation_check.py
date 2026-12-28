"""Plant known mistakes in the code one at a time and check that the tests notice each one.

    python -m tools.mutation_check             # writes results/mutation_check.json
    python -m tools.mutation_check --no-save --threads 4
    python -m tools.mutation_check --only finder fourth      # the mistakes that these test files should notice; saves nothing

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
from tools.common import gentle, write_result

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
    ("sitecam/headcheck.py", "elif head_size(b) >= smallest:", "elif True:", "heads too small to judge are judged", "headcheck"),
    ("sitecam/headcheck.py", "MIN_HEAD_PX * img.shape[0] / FRAME_H", "MIN_HEAD_PX", "smallest head does not follow the size of the picture", "headcheck"),
    ("sitecam/headcheck.py", "Part(MISSING if s >= self.limit else OK", "Part(OK if s >= self.limit else MISSING", "hard hat and no hard hat swapped", "headcheck"),
    ("sitecam/headcheck.py", "out[i] = Part(why=why) if s is None", "out[i] = heads[i] if s is None", "the detector's opinion survives when a head is not judged", "headcheck"),
    ("sitecam/rules.py", "2 * len(missing) <= len(v)", "2 * len(missing) < len(v)", "half of the votes count as a majority", "headcheck"),
    ("sitecam/rules.py", "len(v) < self.min_votes", "len(v) < 1", "one or two judgements are enough", "headcheck"),
    ("sitecam/rules.py", "if ts - x[0] <= self.hold_s + EPS] + [(ts, status)]", "] + [(ts, status)]", "old votes never expire", "headcheck"),
    ("sitecam/rules.py", "if last is not None and ts - last < self.rearm_s - EPS:", "if False:", "majority alerts again every second", "headcheck"),
    ("sitecam/rules.py", "        if status not in (MISSING, OK):\n            return None\n        key", "        key", "unknown counts as a vote", "headcheck"),
    ("sitecam/pipeline.py", "if self.votes.due(ts, t, \"helmet\") and ts - self.looked", "if ts - self.looked", "every head is judged in every frame", "headcheck"),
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
    ("tools/update_readme.py", '- 1 == r["C"]["photos"])\n    return e if fits else None', '- 1 == r["C"]["photos"])\n    return e', "texts judged by eye are shown for other counts", "readme"),
    ("tools/common.py", 'return MAIL.sub("[e-mail address removed]", text)', "return text", "e-mail addresses reach the credit list", "third_data"),
    ("tools/check_sheet.py", "if key not in best or", "if True or", "the sheet shows the last picture of a person, not the largest", "third_tools"),
    ("tools/unclear_heads.py", 'b["id"] not in judged', 'b["id"] in judged', "clear heads counted as unclear ones", "associate"),
    ("sitecam/baseline.py", "(hue < 35) | (hue > 90)", "(hue >= 0)", "green leaves pass as helmets", "tools"),
    ("sitecam/finder.py", "p = p[p[:, 4] >= conf]", "p = p[p[:, 4] >= 0]", "every cell of the pose network is a person", "finder"),
    ("sitecam/finder.py", "(points[..., 1] - top) / scale", "points[..., 1] / scale", "padding forgotten for the body points", "finder"),
    ("sitecam/finder.py", ">= SAME_INSIDE).any()", ">= 9).any()", "one person twice when one box lies inside the other", "finder"),
    ("sitecam/finder.py", "(iou_matrix([box], people)[0] >= SAME_IOU).any() or ", "", "one person twice when the boxes overlap", "finder"),
    ("sitecam/finder.py", "return join(split(pose.people, POSE_PERSON)[0], split(det.of(PERSON), limit)[0])", "return split(pose.people, POSE_PERSON)[0]", "people that only the detector sees are lost", "finder"),
    ("sitecam/finder.py", "np.minimum(out.scores[n:], POSE_PERSON - 1e-3)", "out.scores[n:]", "a weak box may start a track", "finder"),
    ("sitecam/finder.py", "np.maximum(out.scores[:n], POSE_PERSON)", "out.scores[:n]", "a sure person of the detector may not start a track", "finder"),
    ("sitecam/finder.py", ">= POSE_POINT] for part", ">= 0] for part", "unsure points place heads", "finder"),
    ("sitecam/finder.py", "y - FACE_BELOW_TOP * size", "y", "head placed below the eyes", "finder"),
    ("sitecam/finder.py", "    elif both:  ", "    elif False:  ", "nobody has a head from behind", "finder"),
    ("sitecam/finder.py", "if out[i].box is None and fits[j] >= POSE_FITS", "if fits[j] >= POSE_FITS", "body points replace a head the detector saw", "finder"),
    ("sitecam/finder.py", "if out[i].box is None and fits[j] >= POSE_FITS", "if out[i].box is None", "a person gets the head of the neighbour", "finder"),
    ("sitecam/finder.py", "{HELMET: WIDE_HEAD, NO_HELMET: WIDE_HEAD}", "{HELMET: 0, NO_HELMET: 0}", "any weak box is a head", "finder"),
    ("sitecam/finder.py", 'Part(box=s["helmet"].box', 'Part(s["helmet"].status, box=s["helmet"].box', "the detector's opinion about a head survives", "finder"),
    ("sitecam/pipeline.py", "if finder and not headcheck:", "if False:", "wide finder without a second step", "finder"),
    ("sitecam/pipeline.py", 's["helmet"] = head', "pass", "heads of the wide finder are not used", "finder"),
    ("sitecam/run.py", "high=POSE_PERSON if wide else limits[PERSON]", "high=limits[PERSON]", "tracker keeps the limit of the old finder", "finder"),
    ("tools/train_headcheck_4.py", "return TOGETHER.get(film, film)", "return film", "one part of a site is judged by a classifier that has seen the other", "fourth"),
    ("tools/train_headcheck_4.py", "k = trained_on != g", 'k = trained_on != ""', "a film is judged by a classifier that has seen it (fourth version)", "fourth"),
    ("tools/eval_fourth.py", "if enough(cases(first)):", "if True:", "too few cases go unnoticed", "fourth"),
    ("tools/eval_fourth.py", 'if lab is not None and not lab["unusable"]]', "if lab is not None]", "unusable frames are scored", "fourth"),
    ("tools/eval_fourth.py", 'if p["scored"] and p["helmet"] != UNKNOWN]', 'if p["helmet"] != UNKNOWN]', "people too small to score count as cases", "fourth"),
    ("tools/eval_fourth.py", 'len({(p["film"], p["who"]) for p in x})', 'len({p["who"] for p in x})', "number 1 of every film is one person", "fourth"),
    ("tools/eval_fourth.py", "part > ONE_PERSON", "part > 1", "one person may decide the result", "fourth"),
    ("tools/eval_fourth.py", 'int(r["second"] // STRETCH_S)', 'r["second"]', "neighbouring frames are drawn one by one", "fourth"),
    ("tools/eval_fourth.py", "for f in rng.integers(0, len(films), len(films))]", "for f in range(len(films))]", "the range ignores that films differ", "fourth"),
    ("tools/eval_fourth.py", "lead >= AHEAD - 1e-9 and span[0] > 0", "lead >= AHEAD - 1e-9", "a lead by chance passes", "fourth"),
    ("tools/eval_fourth.py", "wrong <= WRONG + 1e-9", "wrong <= 2 * WRONG", "mark for wrongly called wearers doubled", "fourth"),
    ("tools/eval_fourth.py", "fit_nobody <= NOBODY + 1e-9", "fit_nobody <= 2 * NOBODY", "mark for calls that fit nobody doubled", "fourth"),
    ("tools/eval_fourth.py", 'r["minutes"] >= MINUTES', 'r["minutes"] > 0', "a short run counts as the speed test", "fourth"),
    ("tools/eval_fourth.py", "self.limits | LOWER, self.old)", "self.limits, self.old)", "the cheap repair is not tried", "fourth"),
    ("tools/eval_fourth.py", '"version_4": said(self.new)', '"version_4": said(self.old)', "the main entry uses the old second step", "fourth"),
    ("tools/eval_fourth.py", ' or bool(git("log", "--all", "--format=%h", "--", f"results/{result}"))', "", "deleting the result opens the lock", "fourth"),
    ("tools/eval_fourth.py", " or sha(MODELS / n) != want]", "]", "another model file is scored", "fourth"),
    ("tools/eval_fourth.py", 'if git("status", "--porcelain", "sitecam", "tools", "data", "results", "docs/design.md"):', "if False:", "scored with changes nobody can see later", "fourth"),
    ("tools/eval_fourth.py", """ or sha(FRAMES / f"{r['name']}.jpg") != r["sha256"]]""", "]", "other pictures than the labelled ones are scored", "fourth"),
    ("tools/eval_fourth.py", 'if p["who"] is None]', "if False]", "people without a number are scored", "fourth"),
    ("tools/eval_fourth.py", "if place(n) & now]", "if False]", "a head the author named wrong is scored", "fourth"),
    ("tools/eval_fourth.py", "if unseen else []", "if False else []", "heads the author never saw are scored", "fourth"),
    ("tools/eval_fourth.py", "shown = lambda s: s if ok else", "shown = lambda s: s if True else", "percentages from too few cases (fourth version)", "fourth"),
    ("tools/check_sheet.py", 'height(b["box"]) > height(p["box"])', "False", "the sheet shows the first head, not the largest", "fourth"),
    ("tools/check_sheet.py", "if tall and (", "if (", "the sheet shows people who are not scored", "fourth"),
    ("tools/bench_program.py", "round((n1 - n0) / (t1 - t0), 4)", "round(n1 / t1, 4)", "pictures of the warm-up count for the speed", "fourth"),
    ("tools/export_pose.py", 'if p.key != "date"]', "]", "no two exports are the same", "fourth"),
    ("tools/export_pose.py", "if (got := sha(weights)) != want:", "if False:", "other weights are exported", "fourth"),
    ("tools/eval_fourth.py", "        elif len(entries) > 1:", "        elif False:", "a draw without any bare head is left out of the range", "fourth"),
    ("tools/eval_fourth.py", "    points[(points[:, FACE, 2] < POSE_POINT).all(1), SHOULDERS, 2] = 0", "    pass", "the plain reading still places heads from the shoulders", "fourth"),
    ("tools/eval_fourth.py", "PLAIN: said(self.new, heads(people.boxes, det, plain_reading(pose)))", "PLAIN: said(self.new)", "the plain reading is a copy of the main entry", "fourth"),
    ("tools/eval_fourth.py", "found_and_lead(rows, calls, PLAIN)", "found_and_lead(rows, calls, MAIN)", "marks of the plain reading come from the main entry", "fourth"),
    ("tools/eval_fourth.py", 'if b["cls"] != "ignore" and ', "if ", "areas marked ignore stay an exception", "fourth"),
    ("tools/eval_fourth.py", 'if b["cls"] == "person" and height(b["box"]) < MIN_PERSON_PX}', "if False}", "small people stay an exception", "fourth"),
    ("tools/repair_fourth.py", 'group(f) != without for f in d["name"]', 'group(f) != "" for f in d["name"]', "the third answer has seen the film it judges", "fourth"),
    ("tools/repair_fourth.py", "<= (1 - FEWER) * b[", "<= b[", "a repair that changes nothing is adopted", "fourth"),
    ("tools/repair_fourth.py", "< A_HEAD] = UNKNOWN", "< A_HEAD] = OK", "things are judged to wear a hard hat", "fourth"),
    ("tools/repair_fourth.py", "alone & (people.scores < POSE_ALONE)", "(people.scores < POSE_ALONE)", "people the detector supports need the higher score, too", "fourth"),
    ("sitecam/finder.py", "[0, 0] < SAME_HEAD for k in keep)", "[0, 0] < 9 for k in keep)", "several people with one head stay several", "fifth"),
    ("sitecam/finder.py", "np.argsort(-people.scores, kind=\"stable\"):\n        if boxes[i] is None", "np.argsort(people.scores, kind=\"stable\"):\n        if boxes[i] is None", "the weaker box of one person stays", "fifth"),
    ("sitecam/finder.py", "if self.one else out", "if True else out", "version 4 joins people by their heads, too", "fifth"),
    ("sitecam/headcheck.py", "whole_height(b) > self.too_tall * img.shape[0]", "whole_height(b) > self.too_tall * FRAME_H", "too close does not follow the size of the picture", "fifth"),
    ("sitecam/headcheck.py", "return head_size(box) / .75", "return box[3] - box[1]", "a helmet box is taken for the whole head", "fifth"),
    ("sitecam/headcheck.py", 'if ok else (None, NOT_A_HEAD)', 'if True else (None, NOT_A_HEAD)', "things are judged like heads", "fifth"),
    ("sitecam/pipeline.py", "            self.looked.clear()\n", "", "things of the old scene are remembered after a break", "fifth"),
    ("sitecam/pipeline.py", " and ts - self.looked.get(t, -1e9) >= self.votes.every_s - 1e-6]", "]", "a thing is looked at in every picture", "fifth"),
    ("sitecam/pipeline.py", "sum(p.why == TOO_CLOSE for p in judged.values())", "0", "nobody is told that somebody is too close", "fifth"),
    ("tools/develop_fifth.py", 'return "london" if group(film) in LONDON else group(film)', "return group(film)", "films from one place judge each other", "fifth"),
    ("tools/develop_fifth.py", "for s in both.values()):", "for s in [both[\"film\"]]):", "the limit need not hold for a new place", "fifth"),
    ("tools/develop_fifth.py", "min(share[p], MOST_WEIGHT)", "share[p]", "one head may count for a whole place", "fifth"),
    ("tools/develop_fifth.py", 'elif not (scope and r["tall"]):', "elif True:", "heads that are too close stay in the count", "fifth"),
    ("tools/update_readme.py", 'w["all"] == v["wearers_called"] == sum(', 'w["all"] == sum(', "causes are shown for another number of wrong calls", "readme"),
    ("tools/eval_fifth.py", "        if boxes[i] is not None:\n            c = centre", "        if False:\n            c = centre", "the place of the head does not count for a call", "eval_fifth"),
    ("tools/eval_fifth.py", "if j not in whose.values()]", "]", "one labelled person takes several boxes", "eval_fifth"),
    ("tools/eval_fifth.py", "max(box[3], box[1] + whole_height(box))", "box[3]", "a head ends at the brim of the helmet", "eval_fifth"),
    ("tools/eval_fifth.py", "if i not in whose and states[i] == MISSING", "if False and states[i] == MISSING", "calls that fit nobody are forgotten (fifth version)", "eval_fifth"),
    ("tools/eval_fifth.py", "set(all_[:MOST_WEARERS])", "set(all_)", "one film with many wearers decides mark 2", "eval_fifth"),
    ("tools/eval_fifth.py", 'random.Random(f"{SEED} {film}").shuffle(all_ := sorted(all_))', "all_ = sorted(all_)", "the wearers of the first frames count, not a drawn sample", "eval_fifth"),
    ("tools/eval_fifth.py", "for f in sorted(films & set(USED))]", "for f in []]", "a used film passes as new", "eval_fifth"),
    ("tools/eval_fifth.py", "whole_height(b[\"box\"]) > TOO_TALL * FRAME_H for b in", "False for b in", "frames with a head that is too tall are scored", "eval_fifth"),
    ("tools/eval_fifth.py", '            elif not label["unusable"]:', "            else:", "unusable frames are scored (fifth version)", "eval_fifth"),
    ("tools/eval_fifth.py", "if four.scored_before(RESULT):", "if (RESULTS / RESULT).exists():", "deleting the result opens the lock (fifth version)", "eval_fifth"),
    ("tools/eval_fifth.py", "if self.checks[version].one_per_person else people", "if False else people", "version 5 is scored without one call per person", "eval_fifth"),
    ("tools/eval_fifth.py", "return {v: calls[v + SINGLE] for v in VERSIONS}", "return {v: calls[v] for v in VERSIONS}", "the result from the single frame is a copy of the three looks", "eval_fifth"),
    ("tools/eval_fifth.py", "for r, _ in frames}) < FILMS:", "for r in rows}) < FILMS:", "a film without a single usable frame counts as a place", "eval_fifth"),
    ("tools/eval_fifth.py", "[state(together(x)) for x in looks]", "[state(x[0]) for x in looks]", "the other looks are taken and not used", "eval_fifth"),
    ("tools/eval_fifth.py", "return files.pop(chosen), next(iter(files.values()))", "return tuple(files.values())", "the speed condition does not decide the network", "eval_fifth"),
    ("tools/eval_fifth.py", 'if {*r.get("looks", {}), *map(str, r.get("no_picture_at", []))} != around\n              or any(', "if False or any(", "frames without the pictures around them are scored", "eval_fifth"),
    ("tools/eval_fifth.py", ' or chosen_files()[0] not in r["models_sha256"]:', ":", "the speed was measured with another network", "eval_fifth"),
    ("sitecam/detector.py", 'if _last.get("picture") is not bgr or', "if not _last or", "the second picture gets the numbers of the first", "detector"),
    ("tools/second_step_round.py", "others = bare & (where != p)", "others = bare", "the limit is chosen with the left-out place", "eval_fifth"),
    ("tools/second_step_round.py", "<= (1 - SIXTH) * before[", "<= before[", "an idea that changes nothing helps", "eval_fifth"),
    ("tools/three_looks.py", "if len(s) else float", "if len(s) > 2 else float", "one or two judgements count for nothing", "three_looks"),
    ("tools/three_looks.py", "float(s[len(s) // 2])", "float(s[(len(s) - 1) // 2])", "half of the judgements are enough for a call", "three_looks"),
    ("tools/three_looks.py", ".mean() <= CUT:", ".mean() <= 999:", "people are followed across a cut", "three_looks"),
    ("tools/three_looks.py", "np.nonzero(fits >= SAME_PERSON)", "np.nonzero(fits >= -1)", "the looks of somebody else are taken", "three_looks"),
    ("tools/three_looks.py", "and can_be_judged(tracks[k][me][1]):", "and tracks[k][me][1]:", "heads too small or too tall are judged in the other looks", "three_looks"),
    ("tools/three_looks.py", '("before", BEFORE), ("after", AFTER)', '("before", BEFORE[::-1]), ("after", AFTER[::-1])', "the nearest look is taken instead of the farthest", "three_looks"),
    ("tools/three_looks.py", "{s - .01:.4f}", "{s + .15:.4f}", "the middle picture is not the labelled frame", "three_looks"),
    ("tools/looks_round.py", "if head:\n                    each", "if True:\n                    each", "things are judged in the other looks", "three_looks"),
    ("tools/looks_round.py", '<= fewest + 2]', '<= fewest + 99]', "a worse variant wins by its mean", "three_looks"),
    ("tools/draw_frames_5.py", "TALL if tallest_head(imread(p), detect, pose, person_limit) > TOO_TALL else None", "None", "pictures with a head that is too tall are drawn", "three_looks"),
    ("tools/draw_frames_5.py", 'if any(abs(s - r["second"]) < GAP_S for r in rows):', "if False:", "frames of the fifth test may be neighbours", "three_looks"),
    ("tools/draw_frames_5.py", "if s < EDGE_S or s > length - EDGE_S:", "if False:", "a frame without room for the other looks is drawn", "three_looks"),
    ("tools/draw_frames_5.py", "        if s in fades:", "        if False:", "a fade is drawn", "three_looks"),
    # the four repairs before the fifth test
    ("tools/eval_fifth.py", "full, box = on_grey(*shrink(imread(FRAMES / f\"{row['name']}.jpg\"), max(boxes, key=head_size), size))", "full, box = shrink(imread(FRAMES / f\"{row['name']}.jpg\"), max(boxes, key=head_size), size)", "a photo without its grey surround is too close to judge", "eval_fifth"),
    ("tools/eval_fifth.py", "out[name][\"called\"] += not none and bool(s >= check.limit)", "out[name][\"called\"] += bool(s >= check.limit)", "the photos stop when a head is not judged", "eval_fifth"),
    ("tools/eval_fifth.py", "    write_result(RESULT, rounded(out))\n", "    score_photos(m)\n    write_result(RESULT, rounded(out))\n", "a crash with the photos loses the main result", "eval_fifth"),
    ("tools/eval_fifth.py", "        if not again:\n", "        if False:\n", "a second start after a crash goes unnoticed", "eval_fifth"),
    ("tools/eval_fifth.py", "if now[\"inputs\"].get(k) != starts[0][\"inputs\"].get(k)):", "if False):", "labels may change between a crash and the repeat", "eval_fifth"),
    ("tools/eval_fifth.py", "raise SystemExit(f\"results/{STARTED} was committed once and is gone; it has to be restored first\")", "pass", "deleting the note of the start hides a crash", "eval_fifth"),
    ("tools/eval_fifth.py", "    if four.scored_before(PHOTOS):", "    if False:", "the photos are scored twice", "eval_fifth"),
    ("tools/draw_frames_5.py", "        while take(first, range(first, int(length)), len(rows) >= N):", "        while False:", "a short film gives no frames", "three_looks"),
    ("tools/draw_frames_5.py", "return min(N, max(0, (int(length - EDGE_S) - EDGE_S) // GAP_S + 1))", "return N", "the plan asks a short film for 20 frames", "three_looks"),
    ("tools/draw_frames_5.py", "            first = rows[-1][\"second\"] + GAP_S\n", "            first = rows[-1][\"slot\"] + GAP_S\n", "the written place of a moved frame in a short film is wrong", "three_looks"),
    ("tools/eval_fifth.py", "return label if label and label[\"done\"] else None", "return label", "a label that nobody finished counts", "eval_fifth"),
    ("tools/eval_fifth.py", "if not any(height(b[\"box\"]) >= MIN_PERSON_PX for b in people):", "if False:", "an empty picture passes as usable", "eval_fifth"),
    ("tools/eval_fifth.py", "if lab.get(\"why\") not in REASONS:", "if False:", "a frame is dropped without a reason", "eval_fifth"),
    ("tools/eval_fifth.py", "if n[\"scored\"] < n[\"planned\"]:\n", "if False:\n", "a film that lost frames is not named", "eval_fifth"),
    ("tools/eval_fifth.py", "[f for f, n in films.items() if n[\"scored\"] < n[\"planned\"]]", "[]", "the result does not name films that lost frames", "eval_fifth"),
    ("tools/three_looks.py", "s, k = which(times.get(timeout=60), todo)", "s, k = which(times.get(timeout=60), todo); k = list(range(-SPAN, SPAN + 1))[len(pics)]", "behind a gap every picture gets the wrong place", "three_looks"),
    ("tools/three_looks.py", "        if p.wait():  ", "        if False:  ", "a decoder that stops looks like a gap", "three_looks"),
    ("tools/three_looks.py", "while k + step in small and np.abs(small[k + step] - small[k])", "while abs(k + step) <= SPAN and np.abs(small.get(k + step, small[k]) - small[k])", "people are followed across a gap", "eval_fifth"),
    ("tools/draw_frames_5.py", "if differs is None or differs > SAME_PICTURE:", "if differs is None:", "the middle picture may be another one", "three_looks"),
    ("tools/draw_frames_5.py", "[k for k in places(s) if k not in pics]", "[]", "a gap is not written down", "three_looks"),
    ("tools/eval_fifth.py", "if not r.get(\"middle_picture_differs_by\", 1e9) <= SAME_PICTURE]", "if False]", "frames whose middle picture is another one are scored", "eval_fifth"),
    ("tools/eval_fifth.py", "len(worn), sum(worn), extra)", "len(worn), sum(worn), 0)", "the old way of counting hides the calls that fit nobody", "eval_fifth"),
    ("tools/three_looks.py", "if i not in out and names[j] not in out.values():", "if i not in out:", "two people share the looks of one track", "three_looks"),
    # the public version
    ("sitecam/run.py", 'default=MODELS / "headcheck_5.json"', 'default=MODELS / "headcheck_4.json"', "the program starts as an older version", "get_models"),
    ("tools/get_models.py", "        if (MODELS / name).exists():\n            continue\n", "", "files of the user are overwritten", "get_models"),
    ("tools/get_models.py", "    if (got := sha(source)) != want:", "    if False:", "a damaged file is copied", "get_models"),
    ("tools/get_models.py", "export_features.make(SIZE[version], download=True)", "export_features.make(\"small\", download=True)", "version 5 gets the network of version 4", "get_models"),
    ("tools/get_models.py", 'w["bytes"], w["sha256"])', 'w["bytes"], None)', "a download is not checked", "get_models"),
    ("tools/example_picture.py", "blur_areas(img, [grow(h) for h in heads if h is not None])", "img", "the example picture shows a face", "get_models"),
    ("tools/update_readme.py", "== want and all(set(c)", "and all(set(c)", "causes are shown for another number of errors (fifth test)", "readme"),
    ("tools/update_readme.py", '"All five marks are met." if met == "all" else', '"All five marks are met." if True else', "a missed mark is told as met", "readme"),
    ("tools/update_readme.py", "if high > .05 else\n", "if False else\n", "the upper end of the range is not told", "readme"),
    ("tools/update_readme.py", '"3": lambda x: x["lead"] >= .1', '"3": lambda x: True', "a mark that hangs on one film is told as safe", "readme"),
    ("tools/update_readme.py", 'keep = [f for f in r["per_film"]["version_5"] if f != film and', 'keep = [f for f in r["per_film"]["version_5"] if', "leaving a film out changes nothing", "readme"),
    ("tools/update_readme.py", 'met = lambda x: "no verdict" if x is None else "met" if x else "**missed**"\n    span', 'met = lambda x: "met"\n    span', "every mark of the fifth test reads met", "readme"),
    ("tools/update_readme.py", "only = m[mark] and not plain[mark]", "only = False", "a mark met only by the milder reading is not named", "readme"),
    ("tools/update_readme.py", 'if c["all"] != a["calls_that_fit_nobody"] or c["malta"]', 'if c["malta"]', "what was seen by eye is shown for other counts of calls", "readme"),
    ("tools/update_readme.py", 'v["pictures_per_second"] >= 5 if speed else None', 'v["pictures_per_second"] >= 5 if v else None', "a short run is shown as a met speed mark", "readme"),
]

# compares README.md with results/, which this program is about to change; it says nothing about the code
README_TEST = "test_readme_numbers_come_from_results"


def tests_pass(file: str | None, text: str, pattern: str) -> bool:
    """Copy the package, put `text` into `file` (None: change nothing) and run the matching tests on the copy."""
    with tempfile.TemporaryDirectory(prefix="sitecam_mut_") as tmp:
        t = Path(tmp)
        for folder in ("sitecam", "tools", "web", "docs", "results", "weights"):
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
    gentle()
    if not tests_pass(None, "", "test_*.py"):
        raise SystemExit("the tests already fail on an undamaged copy; fix that first")
    only = [a for a in sys.argv[sys.argv.index("--only") + 1:] if not a.startswith("--")] if "--only" in sys.argv else None
    chosen = [m for m in MUTATIONS if not only or m[4] in only]
    with ThreadPoolExecutor(int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 2) as pool:
        got = list(pool.map(caught, chosen))
    rows = [{"file": m[0], "mistake": m[3], "caught": ok} for m, ok in zip(chosen, got)]
    for r in rows:
        if not r["caught"]:
            print("NOT CAUGHT:", r["file"], "-", r["mistake"])
    print(f"{sum(got)} of {len(got)} caught")
    if "--no-save" not in sys.argv and not only:
        write_result("mutation_check.json", {"planted": len(got), "caught": sum(got), "mistakes": rows})
    raise SystemExit(0 if all(got) else 1)


if __name__ == "__main__":
    main()

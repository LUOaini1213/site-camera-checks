"""Write every number of the README from results/. A number that does not exist yet reads "pending".

    python -m tools.update_readme            # rewrite the marked parts
    python -m tools.update_readme --check    # exit code 1 if the README differs from results/

README.md contains blocks <!-- auto:name --> ... <!-- /auto -->; everything between is replaced.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import date

from sitecam.config import NAMES
from sitecam.paths import DATA, LABELS, RESULTS, ROOT

BLOCK = re.compile(r"<!-- auto:(\w+) -->.*?<!-- /auto -->", re.S)
FILMS = {"09": "15 Apr 2025", "16": "12 May 2025", "20": "16 May 2025"}


def load(name: str) -> dict | None:
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def verdict(ok: bool | None) -> str:
    return "no verdict" if ok is None else "pass" if ok else "**missed**"


def pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def validation() -> str:
    r = load("validation.json")
    if not r:
        return "**Pending.** The full training run has not been done yet, so there is no accuracy figure for any class."
    marks = {"helmet": .6, "vest": .6, "Person": .6, "no_helmet": .4, "no_vest": .4}
    rows = [[n, r["classes"][n]["labelled"], f"{r['classes'][n]['ap50']:.2f}", pct(r["classes"][n]["precision"]),
             pct(r["classes"][n]["recall"]),
             f"{marks[n]:.2f}: {verdict(r['classes'][n]['ap50'] >= marks[n])}" if n in marks else ""] for n in NAMES]
    return table(["Class", "Labelled", "AP50", "Precision", "Recall", "Pass mark for AP50"], rows)


def rate_cells(d: dict) -> list[str]:
    if d["enough_cases"]:
        return [pct(d["precision"]), pct(d["recall"])]
    return ["too few cases", "too few cases"]


def site_frames() -> str:
    r = load("site_frames.json")
    if not r:
        return ("**Pending.** The frames are labelled but not scored yet. There is no precision or recall on real site video.")
    s, lab = r["scores"], r["labelling"]
    names = [("The system", "missing_helmet_per_person"), ("Colour rule (simple method)", "simple_colour_rule"),
             ("Never alert (simple method)", "simple_never_alert")]
    out = [f"{lab['frames']} frames. An AI assistant drafted the labels and a second AI pass checked them. The author looked at all "
           f"{lab['author_looked_at']} \"no helmet\" cases and found {lab['author_named_wrong']} wrong.", "", "People without a helmet, per person:", ""]
    out.append(table(["Method", "People judged", "Really without", "Right", "Wrong", "Missed", "Precision", "Recall"],
                     [[n, *(s["all"][k][c] for c in ("people", "missing", "right", "wrong", "missed")), *rate_cells(s["all"][k])]
                      for n, k in names]))
    out += ["", "Boxes per class:", "",
            table(["Class", "Labelled", "Right", "Wrong", "Missed", "Precision", "Recall"],
                  [[n, d["labelled"], d["right"], d["wrong"], d["missed"], *rate_cells(d)] for n, d in s["all"]["boxes"].items()])]
    m, h, c = s["all"]["missing_helmet_per_person"], s["all"]["boxes"]["helmet"], s["all"]["simple_colour_rule"]
    if m["enough_cases"]:
        lo = m["range95"]
        out += ["", f"* \"No helmet\", precision at least 50% and recall at least 50%: {pct(m['precision'])} (95% range {pct(lo['precision'][0])} to "
                f"{pct(lo['precision'][1])}), {verdict(m['precision'] >= .5)}, and {pct(m['recall'])} ({pct(lo['recall'][0])} to {pct(lo['recall'][1])}), "
                f"{verdict(m['recall'] >= .5)}.",
                f"* \"Helmet\" boxes, precision at least 80% and recall at least 60%: {pct(h['precision'])}, {verdict(h['precision'] >= .8)}, "
                f"and {pct(h['recall'])}, {verdict(h['recall'] >= .6)}.",
                f"* The colour rule, which has learned nothing, found {pct(c['recall'])} of the cases with a precision of {pct(c['precision'])}."]
    e = json.loads((DATA / "error_review.json").read_text(encoding="utf-8"))
    f, g = e["false_no_helmet"], e["missed_no_helmet"]
    if (f["total"], g["total"]) == (m["wrong"], m["missed"]):
        out += [f"* What went wrong: {f['black_or_dark_hard_hat']} of the {f['total']} false calls are black or dark hard hats taken for hair. "
                f"{g['dark_blue_cloth_head_covering_of_one_person_taken_for_a_helmet']} of the {g['total']} missed cases are one person whose dark blue cloth head covering was taken for a helmet."]
    return "\n".join(out)


def review_of_second_test(counts: dict) -> dict | None:
    """What was judged by eye about the second test, but only if it was written for these very counts."""
    e = json.loads((DATA / "error_review.json").read_text(encoding="utf-8")).get("second_test")
    same = e and (e["second_version"]["wrong"], e["second_version"]["missed"]) == (counts["wrong"], counts["missed"])
    return e if same else None


def second_test() -> str:
    """Both versions of the detector on the same 100 new frames. Which numbers are shown was fixed before scoring."""
    old, new, public = load("site_frames_2_v1.json"), load("site_frames_2_v2.json"), load("validation_2.json")
    if not (old and new and public):
        return "**Pending.** The second version is not trained or not scored yet."
    a, b, lab = old["scores"]["all"], new["scores"]["all"], new["labelling"]
    k = "missing_helmet_per_person"
    out = [f"{lab['frames']} new frames, labelled in the same way. The author looked at all {lab['author_looked_at']} \"no helmet\" cases and found "
           f"{lab['author_named_wrong']} wrong.", "",
           table(["People without a helmet", "People judged", "Really without", "Right", "Wrong", "Missed"],
                 [[n, *(s[c] for c in ("people", "missing", "right", "wrong", "missed"))] for n, s in
                  (("First version, public pictures only", a[k]), ("Second version, with 100 frames of this site", b[k]),
                   ("Never alert (simple method)", b["simple_never_alert"]),
                   ("Colour rule (simple method, on the second version's person boxes)", b["simple_colour_rule"]))]), "",
           table(["Boxes", "Labelled", "First: precision", "First: recall", "Second: precision", "Second: recall"],
                 [[n, a["boxes"][n]["labelled"], *rate_cells(a["boxes"][n]), *rate_cells(b["boxes"][n])] for n in a["boxes"]]), ""]
    if not b[k]["enough_cases"]:
        out.append(f"* There are only {b[k]['missing']} people without a helmet in these frames, fewer than the 20 asked for in advance. So the "
                   "pass mark for \"no helmet\" gets no verdict, and the table gives counts only.")
    e, said = review_of_second_test(b[k]), load("unclear_heads.json")
    if e and said:
        r, n = e["independent_review"], said["second_test_second_version"]
        site, black, simple = r["cases_on_the_site"], r["false_calls_of_the_first_version_on_black_hard_hats"], b["simple_colour_rule"]
        out += [f"* **Fewer false calls, not better at finding people.** False calls fell from {a[k]['wrong']} to {b[k]['wrong']}, but the second version said "
                f"\"no helmet\" only {n['called_no_helmet_in_total']} times in {lab['frames']} frames, close to never alerting. The single correct call of both versions is a "
                f"passer-by on the road. Of the {site} cases on the site, the first version found {r['right_calls_on_the_site']['first_version']} and the second "
                f"{r['right_calls_on_the_site']['second_version']}. The colour rule found {simple['right']} of {simple['missing']}, with {simple['wrong']} false calls.",
                f"* {black} of the {a[k]['wrong']} false calls of the first version were black hard hats, apparently one worker who is also in the training frames. "
                "So this does not show that black hats are recognised on other people.",
                f"* {e['second_version']['missed_because_called_a_helmet']} of the {b[k]['missed']} cases that the second version missed are a cloth head covering that it "
                f"calls a helmet. The {b[k]['missing']} cases are {e['people_without_helmet_by_eye']} people; {r['cases_of_the_most_frequent_person']} of them are one worker "
                "within about a minute of film.",
                "* By the rule set in advance, the second version does not count as better at finding people without a helmet: that needed more correct "
                "calls as well as fewer false ones."]
    h, g = a["boxes"]["helmet"], b["boxes"]["helmet"]
    marks = [verdict(x["precision"] >= .8 and x["recall"] >= .6) for x in (h, g)]
    out.append(f"* \"Helmet\" boxes, precision at least 80% and recall at least 60%: first version {pct(h['precision'])} and {pct(h['recall'])}, {marks[0]}; second version "
               f"{pct(g['precision'])} and {pct(g['recall'])}, {marks[1]}. Wrong helmet boxes went from {h['wrong']} to {g['wrong']} and wrong Person boxes from "
               f"{a['boxes']['Person']['wrong']} to {b['boxes']['Person']['wrong']}.")
    v = load("validation.json")
    out.append(f"* On the 200 public pictures, AP50 went from {v['classes']['helmet']['ap50']:.2f} to {public['classes']['helmet']['ap50']:.2f} for helmet and from "
               f"{v['classes']['no_helmet']['ap50']:.2f} to {public['classes']['no_helmet']['ap50']:.2f} for no_helmet.")
    return "\n".join(out)


def third_development() -> str:
    """What is known while the three tests are not scored: one film left out at a time."""
    r = load("headcheck_dev.json")
    if not r:
        return "**Pending.** The second step is not trained yet."
    films, names = list(r["second_step"]), ["detector_version_1", "detector_version_2", "colour_rule", "second_step"]
    seen = {"09", "16", "20"}
    star = lambda m, f: "\\*" if m == "detector_version_2" and f in seen | {"all"} else ""
    total = lambda m, k: f"{sum(r[m][f][k] for f in films)}{star(m, 'all')}"
    wearers = lambda f: r["second_step"][f]["people"] - r["second_step"][f]["missing"]
    head = ["Film", "First version", "Second version", "Colour rule", "Second step"]
    rows_a = [[f, r["second_step"][f]["missing"], *(f"{r[m][f]['right']}{star(m, f)}" for m in names)] for f in films]
    rows_b = [[f, wearers(f), *(f"{r[m][f]['wearers_called']}{star(m, f)}" for m in names)] for f in films]
    cases, worn = total("second_step", "missing"), sum(wearers(f) for f in films)
    fair = r["second_step_with_the_limit_from_the_other_five_films"]["counts"].values()
    t, v = r["training_heads"], r["public_validation_pictures"]
    return "\n".join([
        "**Development only, not a test.** One film at a time was left out, the classifier was trained on everything else, and it judged the heads that "
        "the second version of the detector finds in the left-out film. The three tests are not scored yet.", "",
        "Heads without a hard hat that were found:", "",
        table([head[0], "Without a hard hat", *head[1:]], [*rows_a, ["all", cases, *(total(m, "right") for m in names)]]), "",
        "Helmet wearers wrongly called \"no hard hat\":", "",
        table([head[0], "Helmet wearers", *head[1:]], [*rows_b, ["all", worn, *(total(m, "wearers_called") for m in names)]]), "",
        "\\* The second version of the detector was trained on the frames of films 09, 16 and 20, so its figures there, and in its total, say nothing.", "",
        f"* The limit is {r['limit']:.2f}: the lowest one that calls at most {pct(r['most_wrong_allowed'])} of the helmet wearers wrongly. It was chosen on these same scores. With the "
        f"limit for each film chosen on the other five films, {sum(x['right'] for x in fair)} of {cases} are found and {sum(x['wearers_called'] for x in fair)} of {worn} helmet "
        "wearers wrongly called.",
        f"* The {cases} cases belong to few people, and the same workers appear in several films. This table is likely to look better than a new site would.",
        f"* Trained on {t['films']['hard_hat']} heads with and {t['films']['no_hard_hat']} without a hard hat from the films, {t['Construction-PPE']['hard_hat']} and "
        f"{t['Construction-PPE']['no_hard_hat']} from Construction-PPE, and {t['Open Images']['hard_hat']} and {t['Open Images']['no_hard_hat']} from Open Images.",
        f"* On the 200 public validation pictures it finds {v['without_found']} of {v['without']} heads without a helmet and wrongly calls {v['hard_hats_called']} of {v['hard_hats']} helmets."])


def third() -> str:
    """The three tests of the third version. What is shown, and every mark, was fixed before scoring."""
    r = load("third_version.json")
    if not r:
        return third_development()
    label = {"second_step": "Second step (third version)", "detector_version_3": "Rival: detector trained again on the same pictures", "detector_version_2": "Second version",
             "colour_rule": "Colour rule (simple method)", "always_alert": "Always alert (simple method)", "never_alert": "Never alert (simple method)"}
    a, b, c, m, lab = r["A"], r["B"], r["C"], r["marks"], r["labelling"]
    of = lambda x, y: f"{x} of {y}" + (f" ({pct(x / y)})" if y else "")
    rows = [[n, of(a[k]["found"], a[k]["cases"]), of(b[k]["wearers_called"], b[k]["helmet_wearers"]), of(b[k]["found"], b[k]["cases"]), a[k]["called_elsewhere"] + b[k]["called_elsewhere"],
             "n/a" if m["balance"][k] is None else pct(m["balance"][k])] for k, n in label.items()]
    s, v3, p = a["second_step"], r["version_3_with_its_limit_moved"], r["A_people_called_in_more_than_half_of_their_frames"]
    lo, wo = r["A_found_range95_drawing_people"] or [None] * 2, r["B_wearers_called_range95_drawing_30_s"] or [None] * 2
    who = {k: f"{v['author_looked_at']} in {k} ({v['author_named_wrong']} wrong)" for k, v in lab["author"].items()}
    return "\n".join([
        f"{lab['frames']['A']} frames from Malta (test A), {lab['frames']['B']} from Haringey film 35 (test B) and {lab['frames']['C']} photos of people with a cloth head covering "
        f"(test C). The labels were drafted by AI assistants that had seen no model output and checked by a second AI pass. The author looked at heads without a hard hat: {', '.join(who.values())}.", "",
        table(["Method", "A: heads without a hard hat found", "B: helmet wearers wrongly called", "B: heads without a hard hat found", "Calls on things that are not people", "Balance of A and B"], rows), "",
        f"* A, at least 60% found: {of(s['found'], s['cases'])}, 95% range {pct(lo[0])} to {pct(lo[1])}, {verdict(m['A_finds_60_percent'])}. The cases are at least {s['people_without']} people; "
        f"{p[0]} of {p[1]} were called in more than half of their frames.",
        f"* A, at least 15 points more than the rival: {verdict(m['A_15_points_more_than_version_3'])}. With the rival's limit moved until it calls as many helmet wearers wrongly in B as the "
        f"second step, it finds {of(v3['A']['found'], v3['A']['cases'])} in A.",
        f"* B, at most 5% of helmet wearers wrongly called: {of(b['second_step']['wearers_called'], b['second_step']['helmet_wearers'])}, 95% range {pct(wo[0])} to {pct(wo[1])}, "
        f"{verdict(m['B_at_most_5_percent_of_wearers'])}.",
        f"* B, precision and recall for \"no hard hat\" at least 50%: {verdict(m['B_precision_and_recall_50_percent'])}.",
        f"* C, at least 70% called \"no hard hat\": {of(c['second_step_on_labelled_heads'], c['photos'])}, {verdict(m['C_calls_70_percent'])}. The finder by itself sees "
        f"{c['heads_the_finder_sees']} of these heads, and the second step calls {c['second_step_on_heads_of_the_finder']} of them. The second version calls {c['detector_version_2']}, the rival {c['detector_version_3']}.",
        f"* Better than every other method on the balance of A and B: {verdict(m['beats_every_other_method'])}."])


def headcheck_speed() -> str:
    r = load("headcheck_speed.json")
    if not r:
        return "**Pending.**"
    return (table(["Way of running it", "Median time per head", "95 of 100 heads within"], [[n, f"{d['median_ms']:.0f} ms", f"{d['p95_ms']:.0f} ms"] for n, d in r["runs"].items()]) +
            f"\n\nOne computer ({r['processor']}, {r['processor_threads']} threads). Other programs used {r['busy_before_percent']:.0f}% of the processor just before. "
            "One head per person and second is judged.")


def alerts() -> str:
    r = load("alerts.json")
    if not r or len(r["films"]) < len(FILMS):
        return "**Pending.** Needs the trained model."
    rows = []
    for part in ("helmet", "vest"):
        n = {k: sum(f[k][part] for f in r["films"].values()) for k in ("every_frame", "timer", "tracked")}
        ok = n["tracked"] <= .1 * n["every_frame"] if n["every_frame"] else None
        rows.append([f"no {part}", n["every_frame"], n["timer"], n["tracked"], verdict(ok)])
    return ("Counted with the first version on films 09, 16 and 20. The table shows how many alerts there are, not how many are right.\n\n" +
            table(["Item", "Every frame", "Timer, no tracking", "Tracking and 3 s in a row", "At most 10% of the first?"], rows))


def drops() -> str:
    r = load("stream_drops.json")
    if not r:
        return "**Pending.**"
    return table(["What was broken", "Switched off for", "Recovered", "Seconds until a new picture", "Attempts", f"Within {r['pass_mark_s']:.0f} s"],
                 [[n, f"{d['seconds_off']} s", "yes" if d["recovered"] else "no", d.get("seconds_to_recover", "n/a"), d.get("attempts", "n/a"),
                   verdict(d["recovered"] and d["seconds_to_recover"] <= r["pass_mark_s"])] for n, d in r["drops"].items()])


def speed() -> str:
    r = load("speed.json")
    if not r:
        return "**Pending.** Will be measured with the trained model."
    return table(["Way of running it", "Frames per second", "Median time per frame", "At least 5"],
                 [[n, d["frames_per_second"], f"{d['median_ms']} ms", verdict(d["frames_per_second"] >= 5)] for n, d in r["runs"].items()])


def training() -> str:
    r = load("training.json")
    if not r:
        return "**Pending.**"
    return (f"First version: {r['epochs']} epochs with batch size {r['batch']} took {r['minutes_in_epochs']:.0f} minutes and used at most "
            f"{r['peak_gpu_gb']} GB of a 4 GB graphics card.")


def videos() -> str:
    rows = {r["video"]: r for r in csv.DictReader((RESULTS / "video_choice.csv").open())}
    src = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"]
    day = lambda v: "not stated" if not v["filmed"] else FILMS.get(v["film"]) or f"{date.fromisoformat(v['filmed']):%d %b %Y}".lstrip("0")
    use = {1: "first test, then training", 2: "second test, then training of the third version", 3: "test {} of the third version"}
    tall = lambda f: pct(int(rows[f]["frames_with_person_ge_120px"]) / int(rows[f]["sampled_frames"])) if f in rows else "not measured"
    return table(["Film", "By", "Filmed", "Length", "Used for", "Sampled frames with a person 120 px or taller"],
                 [[f"[{v['film']}]({v['page'].replace('(', '%28').replace(')', '%29')})", v["author"], day(v), f"{v['seconds'] / 60:.0f} min", use[v.get("round", 1)].format(v.get("test")),
                   tall(v["film"])] for v in src])


def tests() -> str:
    r = load("mutation_check.json")
    if not r:
        return "**Pending.**"
    return f"{r['caught']} of {r['planted']} deliberate mistakes planted in the code were caught by the tests (`results/mutation_check.json`)."


K = "missing_helmet_per_person"


def intro() -> str:
    one, a, b, r = load("site_frames.json"), load("site_frames_2_v1.json"), load("site_frames_2_v2.json"), None
    if one and a and b:
        one, a, b = (x["scores"]["all"][K] for x in (one, a, b))
        r = review_of_second_test(b)
    if not r:
        return "**Pending.** The accuracy on real site video is not measured yet."
    site = r["independent_review"]
    return (f"Trained on public pictures only, the first version found {one['right']} of {one['missing']} such cases on real site video and raised "
            f"{one['wrong']} false ones, mostly because it took black hard hats for hair. After 100 labelled frames of the same site were added to the "
            f"training, the second version raised {b['wrong']} false calls on 100 new frames instead of {a['wrong']}, but it hardly ever says \"no helmet\" "
            f"any more: it found {b['right']} of {b['missing']} cases, a passer-by on the road, and {site['right_calls_on_the_site']['second_version']} of the "
            f"{site['cases_on_the_site']} on the site.")


def state() -> str:
    t, one = load("training.json"), load("site_frames.json")
    if not (t and one):
        return "**Pending.**"
    heads = [json.loads((LABELS / f"author_check{x}.json").read_text(encoding="utf-8"))["heads"] for x in ("", "_2")]
    frames = 2 * one["labelling"]["frames"]
    return table(["Part", "State"], [
        ["Reading the stream, reconnecting, tracking, rule, event page, CSV record", "works, tested"],
        ["First version, trained on 800 public pictures",
         f"done: {t['epochs']} epochs in {t['minutes_in_epochs']:.0f} minutes, epoch {t['best_epoch']} kept (`results/training.json`)"],
        ["Second version, with 100 labelled frames of the site", "done: 40 more epochs, last epoch used"],
        [f"{frames} test frames from real site video", "labels drafted by an AI assistant and checked by a second AI pass; the author looked only at the "
         f"\"no helmet\" heads ({heads[0]} and {heads[1]})"],
        ["Accuracy on real site video", "first version: **pass mark missed**. Second version: too few cases for a verdict; close to never alerting"],
        ["Third version, a second look at every head", "built and tested, see below" if load("third_version.json") else
         "built and trained; the figures so far are from its own development. **The three tests are drawn but not scored**"],
        ["Alert counts on the full films", "measured with the first version"],
        ["Speed of the detector", "measured" if load("speed.json") else "**pending**, needs an idle computer"]])


def photos() -> str:
    review = json.loads((DATA / "openimages_review.json").read_text(encoding="utf-8"))
    drawn = json.loads((DATA / "openimages_drawn.json").read_text(encoding="utf-8"))["pictures"]
    used = json.loads((DATA / "rival_pictures.json").read_text(encoding="utf-8"))["open_images_pictures"]
    c = json.loads((DATA / "frames_manifest_3c.json").read_text(encoding="utf-8"))["frames"]
    return (f"- **Photos for the third version:** {used} pictures from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), by Flickr users, listed as "
            f"CC BY 2.0. {len(drawn):,} were drawn at random by their checked labels (hard hat, turban, bandana, cap, knit cap); not all of them still exist. The detector found "
            f"{review['heads']:,} heads in them. An AI assistant looked at every one and removed {len(review['removed']):,}, among them everybody who might be under 18.\n"
            f"- **Test C:** {len(c)} photos of {len(c)} adults with a cloth head covering, from Wikimedia Commons, by {len({r['uploader'] for r in c})} uploaders.")


def left_out() -> str:
    u, one, a, b = (load(n) for n in ("unclear_heads.json", "site_frames.json", "site_frames_2_v1.json", "site_frames_2_v2.json"))
    if not (u and one and a and b):
        return "- **Pending.**"
    p, q = u["first_test_first_version"], u["second_test_first_version"]
    total = lambda x: x["people_judged"] + x["people_with_unclear_head"]
    seen = lambda r, g: pct(r["scores"][g]["boxes"]["Person"]["recall"])
    every, tall = "drawn_from_all_seconds", "drawn_with_person_detector"
    return (f"- People whose head could not be judged are left out: {p['people_with_unclear_head']} of {total(p)} in the first test, "
            f"{q['people_with_unclear_head']} of {total(q)} in the second. The first version called {p['called_no_helmet_with_unclear_head']} of them \"no helmet\" "
            "in the first test. Nobody knows how many of those calls were right. Apart from the \"no helmet\" heads, no person checked the labels, so recall may "
            "look too high.\n"
            "- Most frames of both tests were drawn from seconds in which a stock person detector saw somebody. That can make recall look better than it is. "
            f"Share of people found in those frames and in the 20 or so drawn without it: first test {seen(one, tall)} and {seen(one, every)}; second test "
            f"{seen(a, tall)} and {seen(a, every)} (first version), {seen(b, tall)} and {seen(b, every)} (second version).")


def to_fetch() -> str:
    s = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    gb = sum(x["bytes"] for x in [s["training_images"], s["start_weights"], *s["videos"]]) / 1e9
    t = load("training.json")
    return (f"`tools.fetch_data` downloads about {gb:.1f} GB. The trained weights are not in this repository; training the first version took "
            f"{t['minutes_in_epochs']:.0f} minutes on a 4 GB graphics card." if t else f"`tools.fetch_data` downloads about {gb:.1f} GB.")


def zh() -> str:
    one, a, b, u = (load(n) for n in ("site_frames.json", "site_frames_2_v1.json", "site_frames_2_v2.json", "unclear_heads.json"))
    if not (one and a and b and u):
        return "**Pending.**"
    x, y, z = (r["scores"]["all"][K] for r in (one, a, b))
    n = u["second_test_second_version"]["called_no_helmet_in_total"]
    return "\n".join([
        "1. 这个程序看工地摄像头的视频流，发现有人几秒钟都没戴安全帽或没穿反光衣，就记一条，附时间和打了码的截图，由人来确认。",
        "2. 断线重连、跟踪、报警规则、网页、导出记录都已做好并测过。模型训练了两版：第一版只用公开图片，第二版加了同一工地的 100 张画面。"
        "第三版让检测模型只负责找头，另一个小模型判断是不是安全帽；" + ("三组新测试的结果见上文。" if load("third_version.json") else "三组新测试的画面已抽好，还没打分。"),
        f"3. 两次测试各 100 张，标注由 AI 起草、另一遍 AI 复查，作者只看了所有“没戴安全帽”的头（{one['labelling']['author_looked_at']} 个和 {b['labelling']['author_looked_at']} 个）。",
        f"4. 第一次测试“没戴帽”准确率 {pct(x['precision'])}、找出率 {pct(x['recall'])}，没达标。第二次测试误报从 {y['wrong']} 次降到 {z['wrong']} 次，"
        f"但第二版 100 张里只说过 {n} 次“没戴帽”，{z['missing']} 例里两版都只找到 {z['right']} 例，还不能用来找没戴帽的人。",
        "5. 训练图来自 Construction-PPE（CC BY 4.0，部分是生成的图），第三版另加 Open Images 的照片（CC BY 2.0）；视频来自 Wikimedia Commons（作者 Acabashi 和 Frank Vincentz，CC BY-SA）。"])


BLOCKS = {f.__name__: f for f in (intro, state, photos, left_out, to_fetch, zh, validation, site_frames, second_test, third, headcheck_speed, alerts, drops, speed, training, videos, tests)}


def render(text: str) -> str:
    return BLOCK.sub(lambda m: f"<!-- auto:{m[1]} -->\n{BLOCKS[m[1]]()}\n<!-- /auto -->", text)


def main() -> None:
    p = ROOT / "README.md"
    old = p.read_text(encoding="utf-8")
    new = render(old)
    if "--check" in sys.argv:
        raise SystemExit(0 if new == old else "README.md does not match results/; run python -m tools.update_readme")
    p.write_text(new, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

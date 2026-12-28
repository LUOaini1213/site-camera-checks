"""Write every number of the README and of three pages in docs/ from results/. A number that does not exist yet reads "pending".

    python -m tools.update_readme            # rewrite the marked parts
    python -m tools.update_readme --check    # exit code 1 if a page differs from results/

The pages contain blocks <!-- auto:name --> ... <!-- /auto -->; everything between is replaced. What a person or an AI
assistant judged by eye comes from data/error_review.json and docs/fifth_test_errors.json, and is shown only if it fits the stored counts.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from datetime import date
from urllib.parse import quote

from sitecam.config import NAMES
from sitecam.paths import DATA, LABELS, RESULTS, ROOT

BLOCK = re.compile(r"<!-- auto:(\w+) -->.*?<!-- /auto -->", re.S)
K = "missing_helmet_per_person"
FILMS = {"09": "15 Apr 2025", "16": "12 May 2025", "20": "16 May 2025"}


PAGES = ("README.md", "docs/results.md", "docs/reproduce.md", "docs/versions.md")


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


def of(x: int, y: int, what: str = "") -> str:
    """"3 of 4 heads (75%)" """
    return f"{x} of {y}{' ' * bool(what)}{what}" + (f" ({pct(x / y)})" if y else "")


def by_eye() -> dict:
    return json.loads((DATA / "error_review.json").read_text(encoding="utf-8"))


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
    e = by_eye()
    f, g = e["false_no_helmet"], e["missed_no_helmet"]
    if (f["total"], g["total"]) == (m["wrong"], m["missed"]):
        out += [f"* What went wrong: {f['black_or_dark_hard_hat']} of the {f['total']} false calls are black or dark hard hats taken for hair. "
                f"{g['dark_blue_cloth_head_covering_of_one_person_taken_for_a_helmet']} of the {g['total']} missed cases are one person whose dark blue cloth head covering was taken for a helmet."]
    return "\n".join(out)


def review_of_second_test(counts: dict) -> dict | None:
    """What was judged by eye about the second test, but only if it was written for these very counts."""
    e = by_eye().get("second_test")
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
        "the second version of the detector finds in the left-out film." + ("" if load("third_version.json") else " The three tests are not scored yet."), "",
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


def review_of_third_test(r: dict | None) -> dict | None:
    """What was judged by eye about the third version, but only if it fits the stored counts."""
    e = by_eye().get("third_version")
    if not (r and e):
        return None
    a, b, x, y, n = r["A"]["second_step"], r["B"]["second_step"], e["A"], e["B"], e["number_49"]
    fits = (x["missed_person_not_found"] + x["missed_head_not_found"] + x["missed_judged_a_hard_hat"] == a["cases"] - a["found"]
            and x["missed_person_not_found"] == a["cases"] - a["cases_whose_person_was_found"]
            and x["people_labelled"] - x["people_with_unclear_head"] == a["cases"] + a["helmet_wearers"]
            and y["people_labelled"] - y["people_with_unclear_head"] == b["cases"] + b["helmet_wearers"]
            and (y["cases_of_the_first_person"] + y["cases_of_the_second_person"], y["found_of_the_first_person"] + y["found_of_the_second_person"])
            == (b["cases"], b["found"]) and n["cases_in_A_if_kept"] - n["frames_in_A"] == a["cases"] and n["photos_in_C_if_kept"] - 1 == r["C"]["photos"])
    return e if fits else None


def third_verdict(r: dict) -> str:
    """How many of the six marks were met, in words."""
    words = ["none", "one", "two", "three", "four", "five", "six"]
    m = [v for k, v in r["marks"].items() if k != "balance"]
    return f"{words[sum(v is True for v in m)]} of {words[len(m)]} pass marks met"


def intro() -> str:
    r = load("fifth_version.json")
    return fifth_intro(r) if r else "**Pending.** The fifth version is not tested yet."


def fourth_result() -> str:
    r = load("fourth_version.json")
    return fourth_intro(r) if r else "**Pending.**"


def fourth_intro(r: dict) -> str:
    e, old, m = r["entries"]["version_4"], r["entries"]["version_3"], r["marks"]
    five = [*(m[k] for k in sorted(m) if k[0] in "1234"), speed_ok()]
    words = ["none", "one", "two", "three", "four", "five"]
    n = lambda v: words[sum(x is v for x in five)]
    return (f"The fourth version was tested once, on {r['frames']} frames from six films from six new places. It found {of(e['found'], e['heads_without'], 'heads without a hard hat')}; the third version found "
            f"{old['found']} on the same frames. But it wrongly called {of(e['wearers_called'], e['helmet_wearers'], 'helmet wearers')}, where 5% was the mark, and made {m['calls_per_100_frames_that_fit_nobody']:.0f} calls per 100 frames "
            f"that fit no labelled person, where 10 was the mark. Of five marks set in advance {n(True)} are met and {n(False)} are missed" + (", and one, the speed over ten minutes, is not measured yet." if n(None) == "one" else "."))


def speed_ok(name: str = "program_speed.json") -> bool | None:
    v = load(name)
    return v["pictures_per_second"] >= 5 if v and v["minutes"] >= 10 else None


def third_result() -> str:
    r = load("third_version.json")
    e = review_of_third_test(r)
    if not e:
        return "**Pending.** The third version is not tested yet."
    a, b, m = r["A"], r["B"], r["marks"]
    s, v3, w = a["second_step"], a["detector_version_3"], b["second_step"]
    handed = s["found"] + e["A"]["missed_judged_a_hard_hat"]
    return (f"In the third version a second small program judges every head that the detector finds. On two short films from another site, in Malta, with at "
            f"least {s['people_without']} people without a hard hat, it found {of(s['found'], s['cases'], 'such heads')}. "
            f"That {'meets' if m['A_finds_60_percent'] else 'misses'} the 60% set in advance. Its lead of {100 * (s['found'] - v3['found']) / s['cases']:.0f} points over a "
            f"detector retrained on the same pictures {'meets' if m['A_15_points_more_than_version_3'] else 'misses'} the 15 asked for. Most misses are people or heads that the "
            f"detector never found: of the {handed} such heads it handed over, {s['found']} were judged correctly ({pct(s['found'] / handed)}). On {r['labelling']['frames']['B']} new frames "
            f"of the first site, in London, it wrongly called {of(w['wearers_called'], w['helmet_wearers'], 'helmet wearers')} and found {w['found']} of {w['cases']} heads without a hard hat, "
            f"against {b['detector_version_2']['found']} for the second version. But {e['B']['cases_of_the_first_person']} of those {w['cases']} show one man.")


def third_marks() -> str:
    """Every mark next to its result."""
    r = load("third_version.json")
    if not r:
        return "**Pending.** The three tests are not scored yet."
    a, b, c, m = r["A"], r["B"], r["C"], r["marks"]
    s, v3, w, bal = a["second_step"], a["detector_version_3"], b["second_step"], m["balance"]
    lo, wo = r["A_found_range95_drawing_people"], r["B_wearers_called_range95_drawing_30_s"]
    said = w["found"] + w["wearers_called"] + w["called_elsewhere"]
    met = lambda v: "no verdict" if v is None else "met" if v else "**missed**"
    next_best = max((v, k) for k, v in bal.items() if k != "second_step")
    return "\n".join([table(["Test", "Mark, set in advance", "Result", ""], [
        ["**A**: two films from Malta, another site", "finds at least 60% of the heads without a hard hat",
         f"{of(s['found'], s['cases'])}, 95% range {pct(lo[0])} to {pct(lo[1])}", met(m["A_finds_60_percent"])],
        ["A", "at least 15 points more than the rival, a detector retrained on the same pictures",
         f"{pct(s['found'] / s['cases'])} against {pct(v3['found'] / v3['cases'])}: {100 * (s['found'] - v3['found']) / s['cases']:.0f} points", met(m["A_15_points_more_than_version_3"])],
        ["**B**: a new film of the first site, London", "calls at most 5% of the helmet wearers \"no hard hat\"",
         f"{of(w['wearers_called'], w['helmet_wearers'])}, 95% range {pct(wo[0])} to {pct(wo[1])}", met(m["B_at_most_5_percent_of_wearers"])],
        ["B", "precision and recall for \"no hard hat\" at least 50% each",
         f"{pct(w['found'] / said)} ({w['found']} of {said} calls) and {pct(w['found'] / w['cases'])} ({w['found']} of {w['cases']} heads)", met(m["B_precision_and_recall_50_percent"])],
        ["**C**: photos of people with a cloth head covering", "calls at least 70% of the heads \"no hard hat\"",
         f"{of(c['second_step_on_labelled_heads'], c['photos'])}, when the place of the head is given", met(m["C_calls_70_percent"])],
        ["A and B", "better than every other method, each at its own limit, on the average of the two",
         f"{pct(bal['second_step'])} against {pct(next_best[0])} for the next best", met(m["beats_every_other_method"])]]), "",
        "**Precision** is the share of reported cases that are right. **Recall** is the share of real cases that are found."])


def third_methods() -> str:
    r = load("third_version.json")
    if not r:
        return "**Pending.**"
    label = {"second_step": "**Third version, second step**", "detector_version_3": "Rival: detector retrained on the same pictures", "detector_version_2": "Second version",
             "colour_rule": "Colour rule (simple method)", "always_alert": "Always alert (simple method)", "never_alert": "Never alert (simple method)"}
    a, b, bal = r["A"], r["B"], r["marks"]["balance"]
    return "\n".join([
        table(["Method, at its own limit", "A: heads without a hard hat found", "B: heads without a hard hat found", "B: helmet wearers wrongly called", "Calls that fit no labelled person, A + B", "Balance"],
              [[n, of(a[k]["found"], a[k]["cases"]), of(b[k]["found"], b[k]["cases"]), of(b[k]["wearers_called"], b[k]["helmet_wearers"]),
                f"{a[k]['called_elsewhere']} + {b[k]['called_elsewhere']}", "n/a" if bal[k] is None else pct(bal[k])] for k, n in label.items()]), "",
        "\"Balance\" is the average of the share found in A and the share of helmet wearers left alone in B."])


def third_notes() -> str:
    """What a reader should know before trusting the tables. Texts judged by eye come from data/error_review.json."""
    r, dev = load("third_version.json"), load("headcheck_dev.json")
    e = review_of_third_test(r)
    if not (e and dev):
        return "* **Pending.**"
    a, b, c, moved, p = r["A"], r["B"], r["C"], r["version_3_with_its_limit_moved"], r["A_people_called_in_more_than_half_of_their_frames"]
    s, w, ea, eb = a["second_step"], b["second_step"], e["A"], e["B"]
    said, missed, ma, mb = s["found"] + s["wearers_called"] + s["called_elsewhere"], s["cases"] - s["found"], moved["A"], moved["B"]
    balance = (ma["found"] / ma["cases"] + 1 - mb["wearers_called"] / mb["helmet_wearers"]) / 2
    check = {t: json.loads((LABELS / f"author_check_3{t}.json").read_text(encoding="utf-8")) for t in "abc"}
    wrong, unclear = sum(len(x["named_wrong"]) for x in check.values()), sorted({n for x in check.values() for n in x["named_unclear"]})
    photos = len(json.loads((DATA / "frames_manifest_3c.json").read_text(encoding="utf-8"))["frames"])
    cloth = a["colour_rule"]
    return "\n".join([
        f"* **No general win over the rival.** The rival's limit matters. At its lowest limit ({moved['limit']}) it finds {ma['found']} of {ma['cases']} in A, as many as the second step, and wrongly "
        f"calls {mb['wearers_called']} of {mb['helmet_wearers']} helmet wearers in B. Its balance is then {100 * balance:.1f}%, above the second step's {100 * r['marks']['balance']['second_step']:.1f}%. "
        f"But it finds only {mb['found']} of {mb['cases']} heads without a hard hat in B.",
        f"* **B rests on two people.** {eb['cases_of_the_first_person']} of the {w['cases']} cases show one surveyor ({eb['found_of_the_first_person']} found), {eb['cases_of_the_second_person']} show another "
        f"worker (both found). A man in the same shirt as the surveyor is in one training frame, which the rival also saw.",
        f"* **Where A fails.** Of the {missed} misses {ea['missed_person_not_found']} are people and {ea['missed_head_not_found']} are heads that the detector did not find. {ea['missed_judged_a_hard_hat']} "
        f"were wrongly judged to be hard hats, {ea['judged_a_hard_hat_on_light_baseball_caps']} of them on {ea['people_with_those_caps']} people in yellow or pale baseball caps. "
        f"{p[0]} of the {p[1]} people were called in more than half of their frames.",
        f"* **When it speaks up in A, it is mostly right:** {of(s['found'], said, 'calls')}. But {of(s['wearers_called'], s['helmet_wearers'], 'helmet wearers')} were wrongly called. These are only "
        f"{ea['people_among_the_helmet_wearers']} people, and all {s['wearers_called']} calls concern one of them.",
        f"* **Calls that fit no labelled person.** In A these are {ea['calls_that_fit_no_labelled_person']}. In B they are {eb['calls_that_fit_no_labelled_person']}.",
        f"* **C gives the program the place of the head.** By itself the detector finds {c['heads_the_finder_sees']} of the {c['photos']} heads, and the second step calls "
        f"{'all' if c['second_step_on_heads_of_the_finder'] == c['heads_the_finder_sees'] else c['second_step_on_heads_of_the_finder']} {c['heads_the_finder_sees']}. On the whole photo the second version calls "
        f"{c['detector_version_2']} and the rival {c['detector_version_3']}.",
        f"* **The colour rule,** which only looks for bright helmet colours, found more in A ({pct(cloth['found'] / cloth['cases'])}) but wrongly called {pct(b['colour_rule']['wearers_called'] / b['colour_rule']['helmet_wearers'])} of the helmet wearers in B.",
        "* **Only single frames are tested.** On video the majority of the last 3 seconds decides. That vote has not been tested.",
        f"* **Labels.** AI assistants that had seen no model output drafted them, and a second AI pass checked them. The author looked at sheets of heads without a hard hat "
        f"({check['a']['heads']} in A, one per person; {check['b']['heads']} in B; {check['c']['heads']} in C), named {'none' if not wrong else wrong} wrong and could not judge number "
        f"{', '.join(map(str, unclear))}, without saying on which sheet. So number {', '.join(map(str, unclear))} of A (one person, {e['number_49']['frames_in_A']} frames) and of C are both \"cannot tell\". "
        f"Of the {photos} photos chosen for C one was left out because the person may not be an adult and one because of this check; {c['photos']} were scored.",
        f"* The limit of the second step, {r['limit_of_the_second_step']:.2f}, was set on the six training films. The tests were scored once."])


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
    day = lambda v: "not stated" if not v["filmed"] else v["filmed"] if len(v["filmed"]) < 10 else FILMS.get(v["film"]) or f"{date.fromisoformat(v['filmed']):%d %b %Y}".lstrip("0")
    use = {1: "first test, then training", 2: "second test, then training of the third version", 3: "test {} of the third version, then training of the fourth",
           4: "new test of the fourth version, then development of the fifth", 5: "test of the fifth version"}
    long = lambda s: f"{s / 60:.0f} min" if s >= 300 else f"{s // 60:.0f}:{s % 60:02.0f}"
    tall = lambda f: pct(int(rows[f]["frames_with_person_ge_120px"]) / int(rows[f]["sampled_frames"])) if f in rows else "not measured"
    return table(["Film", "By", "Filmed", "Length", "Used for", "Sampled frames with a person 120 px or taller"],
                 [[f"[{v['film']}]({quote(v['page'], safe=':/%')})", v["author"], day(v), long(int(v["seconds"])), use[v.get("round", 1)].format(v.get("test")),
                   tall(v["film"])] for v in src])


def tests() -> str:
    r = load("mutation_check.json")
    if not r:
        return "**Pending.**"
    return f"{r['caught']} of {r['planted']} deliberate mistakes planted in the code were caught by the tests (`results/mutation_check.json`)."


def early() -> str:
    """The first and the second version in one table; the full tables are in docs/results.md."""
    one, a, b, v, u = (load(n) for n in ("site_frames.json", "site_frames_2_v1.json", "site_frames_2_v2.json", "validation.json", "unclear_heads.json"))
    e = review_of_second_test(b["scores"]["all"][K]) if b else None
    if not (one and a and e and v and u):
        return "**Pending.**"
    s, a, b, first = one["scores"]["all"], a["scores"]["all"], b["scores"]["all"], by_eye()
    n, box = lambda d: f"{d['right']} / {d['wrong']} / {d['missed']}", s["boxes"]["helmet"]
    m, x, pub, f, g, r = s[K], b[K], v["classes"]["no_helmet"], first["false_no_helmet"], first["missed_no_helmet"], e["independent_review"]
    return "\n".join([
        table(["Heads without a helmet: right / wrong / missed", f"First test, {m['missing']} cases", f"Second test, {x['missing']} cases"], [
            ["First version, public pictures only", n(m), n(a[K])],
            ["Second version, plus the 100 frames of the first test", "trained on these frames", n(x)],
            ["Colour rule (simple method)", n(s["simple_colour_rule"]), n(b["simple_colour_rule"])],
            ["Never alert (simple method)", n(s["simple_never_alert"]), n(b["simple_never_alert"])]]), "",
        f"* **First version: missed.** For \"no helmet\" it had a precision of {pct(pub['precision'])} and a recall of {pct(pub['recall'])} on public pictures, but {pct(m['precision'])} and {pct(m['recall'])} on the "
        f"site films. The marks were 50% each. {f['black_or_dark_hard_hat']} of the {f['total']} false calls are black or dark hard hats taken for hair. "
        f"{g['dark_blue_cloth_head_covering_of_one_person_taken_for_a_helmet']} of the {g['total']} misses are one man whose dark blue cloth head covering was taken for a helmet.",
        f"* **Second version: fewer false calls, not better at finding people.** It said \"no helmet\" only {u['second_test_second_version']['called_no_helmet_in_total']} times in 100 frames. Its one correct call is a "
        f"passer-by on the road; of the {r['cases_on_the_site']} cases on the site it found {'none' if not r['right_calls_on_the_site']['second_version'] else r['right_calls_on_the_site']['second_version']}. "
        f"{x['missing']} cases are fewer than the 20 asked for, so there is no verdict.",
        f"* **Boxes around helmets,** marks 80% precision and 60% recall. First test: {pct(box['precision'])}, {'met' if box['precision'] >= .8 else '**missed**'}, and {pct(box['recall'])}, "
        f"{'met' if box['recall'] >= .6 else '**missed**'}. Second test: " + ("both versions met both marks." if all(z["boxes"]["helmet"]["precision"] >= .8 and z["boxes"]["helmet"]["recall"] >= .6 for z in (a, b))
                                                                                else "see the full results."),
        "* The author looked at all of these heads without a helmet and named none wrong. All labels were drafted by an AI assistant and checked by a second AI pass."])


def other() -> str:
    """Everything that was measured besides accuracy, one line each."""
    d, al, h, t, m = (load(n) for n in ("stream_drops.json", "alerts.json", "headcheck_speed.json", "training.json", "mutation_check.json"))
    if not (d and al and h and t and m):
        return "* **Pending.**"
    slow = max(x["seconds_to_recover"] for x in d["drops"].values())
    n = {k: sum(f[k]["helmet"] for f in al["films"].values()) for k in ("every_frame", "timer", "tracked")}
    fast = min(h["runs"].items(), key=lambda x: x[1]["median_ms"])
    cpu = h["runs"]["onnxruntime on the processor"]["median_ms"]
    return "\n".join([
        f"* **Stream drops.** The stream was broken in {len(d['drops'])} ways, once each. The program recovered every time, at the latest {slow} seconds after the stream was back (mark: {d['pass_mark_s']:.0f} seconds)." if d["passed"] else
        f"* **Stream drops.** Not every one of the {len(d['drops'])} forced drops was recovered in time.",
        f"* **Fewer repeats.** On three films of the first site the first version gave {n['every_frame']:,} \"no helmet\" alarms frame by frame, {n['timer']} with a 10-second timer and {n['tracked']} with tracking "
        "and 3 seconds in a row (mark: at most a tenth of the first number). This counts alerts, not how many are right.",
        f"* **Speed of the second step.** {cpu:.0f} ms per head on the processor and {fast[1]['median_ms']:.0f} ms on the built-in graphics of one laptop. " +
        ("The speed of the detector is in the full results." if load("speed.json") else "The speed of the detector itself is **not measured yet**."),
        f"* **Tests.** {m['caught']} of {m['planted']} mistakes planted in the code on purpose were caught."])


def versions() -> str:
    """One line for every version and its test."""
    one, b, r3, r4, r5 = load("site_frames.json"), load("site_frames_2_v2.json"), load("third_version.json"), load("fourth_version.json"), load("fifth_version.json")
    if not (one and b and r3 and r4 and r5):
        return "**Pending.**"
    m, x, s, w, v4 = one["scores"]["all"][K], b["scores"]["all"][K], r3["A"]["second_step"], r3["B"]["second_step"], r4["entries"]["version_4"]
    v5 = r5["entries"]["version_5"]
    return table(["Version", "What was new", "Test, scored once", "Heads without a hard hat found", "Wrong calls", "Marks"], [
        ["1", "detector trained on public pictures", "100 frames, one site in London", of(m["right"], m["missing"]), f"{m['wrong']} heads", "missed"],
        ["2", "plus 100 labelled frames of that site", "100 other frames of the site", of(x["right"], x["missing"]), f"{x['wrong']} heads", "too few cases"],
        ["3", "a second network judges every head", "two films from Malta; a new London film", f"{of(s['found'], s['cases'])}; {of(w['found'], w['cases'])}", f"{of(w['wearers_called'], w['helmet_wearers'], 'helmet wearers')} in London", third_verdict(r3).replace(" pass marks met", " met")],
        ["4", "a third network finds more people", f"{r4['frames']} frames, six places", of(v4["found"], v4["heads_without"]), f"{of(v4['wearers_called'], v4['helmet_wearers'], 'helmet wearers')}; {r4['marks']['calls_per_100_frames_that_fit_nobody']:.0f} calls per 100 frames that fit nobody",
         f"{met_of_five(r4['marks'], speed_ok())} of five met"],
        ["**5**", "a larger picture network, trained with darkened and blurred copies; three looks", f"{r5['frames']} frames, 18 films", of(v5["found"], v5["heads_without"]),
         f"{of(v5['wearers_called'], v5['helmet_wearers'], 'helmet wearers')}; {r5['marks']['calls_per_100_frames_that_fit_nobody']:.0f} calls per 100 frames that fit nobody", f"{met_of_five(r5['marks'], speed_ok('program_speed_5.json'))} of five met".replace("all of", "all")]])


def met_of_five(marks: dict, speed: bool | None) -> str:
    return ("none", "one", "two", "three", "four", "all")[sum(v is True for v in [*(marks[k] for k in marks if k[0] in "1234"), speed])]


# ---- fourth version
ENTRIES = {"version_4": "**Fourth version**", "new_finder_old_step": "New finder, second step of the third version", "version_3_lower_limits": "Third version with lower finder limits", "version_3": "Third version",
           "always_alert": "Always alert (simple method)", "never_alert": "Never alert (simple method)"}
FILM = {"barn": "Barn, Germany", "shijiazhuang": "Building site, China", "shibuya": "Station, Japan", "philippines": "Army engineers, Philippines", "bam": "Citadel of Bam, Iran",
        "netherlands": "Bridge, Netherlands", "malta": "Malta, both films", "35": "London 35, both parts"}


def fourth_methods() -> str:
    r = load("fourth_version.json")
    if not r:
        return "**Pending.**"
    return table(["Method, on the same frames", "Heads without a hard hat found", "Helmet wearers wrongly called", "Calls that fit no labelled person"],
                 [[n, of(e["found"], e["heads_without"]), of(e["wearers_called"], e["helmet_wearers"]), e["calls_that_fit_nobody"]] for k, n in ENTRIES.items() for e in [r["entries"][k]]])


def fourth_films() -> str:
    r = load("fourth_version.json")
    if not r:
        return "**Pending.** The new test is not scored yet."
    a, b = r["per_film"]["version_4"], r["per_film"]["version_3"]
    return table(["Film, 20 frames each", "Heads without a hard hat", "Fourth version found", "Third version found", "Helmet wearers", "Fourth: wrongly called", "Third: wrongly called", "Fourth: calls that fit nobody", "Third"],
                 [[FILM[f], f"{x['heads_without']} ({x['people_without']} people)", x["found"], b[f]["found"], f"{x['helmet_wearers']} ({x['people_with_helmet']} people)", x["wearers_called"], b[f]["wearers_called"],
                   x["calls_that_fit_nobody"], b[f]["calls_that_fit_nobody"]] for f, x in a.items()])


def review_of_fourth_test(r: dict | None) -> dict | None:
    """What was judged by eye, but only if it fits the stored counts."""
    e = by_eye().get("fourth_version_test")
    if not (r and e):
        return None
    v, w, n, m = r["entries"]["version_4"], e["wearers_called"], e["calls_that_fit_nobody"], e["missed"]
    fits = (w["all"] == v["wearers_called"] == sum(w["by_cause"].values()) and n["all"] == v["calls_that_fit_nobody"] == n["second_boxes"] + n["real_people_boxed_differently"] + n["arms"] + n["things"]
            and m["all"] == v["heads_without"] - v["found"] == m["found_but_boxed_differently"] + m["mostly_hidden_by_others_or_by_things"])
    return e if fits else None


def fourth_notes() -> str:
    r = load("fourth_version.json")
    e = review_of_fourth_test(r)
    if not e:
        return "* **Pending.**"
    v, c, w, n, m, p, old = (r["entries"]["version_4"], r["cases"], e["wearers_called"], e["calls_that_fit_nobody"], e["missed"], r["photos_of_cloth_head_coverings"], r["entries"]["new_finder_old_step"])
    k, top = w["by_cause"], max(r["per_film"]["version_4"].values(), key=lambda x: x["helmet_wearers"])
    wrong_place = k["cut_out_shows_another_place"] + k["helmet_cut_off_by_the_edge_of_the_picture"]
    return "\n".join([
        f"* **Wrong calls on helmet wearers.** An AI assistant looked at all {w['all']}. In {w['all'] - wrong_place} the program looked at the right head and judged it wrongly: dark or against the light {k['dark_or_against_the_light']}, "
        f"goggles, ear muffs, a lamp or stickers on the helmet {k['goggles_ear_muffs_lamp_or_stickers_on_the_helmet']}, small or blurred {k['small_or_blurred']}, head bent {k['head_bent_or_seen_from_an_unusual_side']}, black-and-white film "
        f"{k['black_and_white_film']}, and {k['clear_view']} with a clear view. In {k['cut_out_shows_another_place']} it looked at a sleeve, a back or a neighbour, and in {k['helmet_cut_off_by_the_edge_of_the_picture']} the picture edge cut the helmet off.",
        f"* **The limit did not carry over.** It was set so that at most 5% of the wearers in the older films were called. Most of those films show one site. In new places it was too low. The second step trained again also did worse here than the old one: "
        f"{v['wearers_called']} wrong calls against {old['wearers_called']}, with the same {v['found']} heads found.",
        f"* **Calls that fit no labelled person.** Of {n['all']}, {n['second_boxes']} are second boxes on one person, {n['of_these_in_close_ups']} of them in close-ups where a face fills the picture. {n['real_people_boxed_differently']} are real people whose "
        f"label has another shape, {n['arms']} are arms and {n['things']} are things.",
        f"* **Misses.** All {m['all']} are counted as people not found. {m['found_but_boxed_differently']} of them were found and called, but with a box that overlaps the label by less than half. The other {m['mostly_hidden_by_others_or_by_things']} are mostly hidden.",
        f"* **Few places, uneven.** The {c['heads_without']} heads without a hard hat belong to {c['people_without']} people and the {c['helmet_wearers']} helmet wearers to {c['people_with_helmet']}, but {top['helmet_wearers']} of the wearers are in one film, the station in Japan.",
        f"* **Cloth head coverings,** checked again on the {p['photos']} photos of the third version: {p['new_second_step']} are called when the place of the head is given, as before.",
        f"* **Labels.** An AI assistant that had seen no model output drafted them, a second AI pass checked them, and the author looked at the {r['labelling']['author']['people_looked_at']} people without a hard hat and named "
        f"{'none' if not r['labelling']['author']['named_wrong'] else r['labelling']['author']['named_wrong']} wrong. Only single frames are tested, not the vote over 3 seconds."])


# ---- fifth version, its test
FIFTH = {"version_5": "**Fifth version**", "version_4": "Fourth version", "version_3": "Third version", "always_alert": "Always alert (simple method)", "never_alert": "Never alert (simple method)"}
FILMS_5 = {"aanekoski": "Tent frame, Äänekoski, Finland", "republique": "Street works, Paris", "ljubljana": "Street works, Ljubljana", "nyshed": "Street, New York", "nynight": "Street at night, New York",
           "parisscaffold": "Scaffold, Paris", "indonesia": "School repair, Indonesia", "manila": "Subway site, Manila", "tram": "Tram works, Saint-Étienne", "kolkata": "House demolition, Kolkata",
           "hongkong": "Bamboo scaffold, Hong Kong", "quezon": "Station site, Quezon City", "miqua": "Concreting, Cologne", "tampere": "Building site, Tampere, Finland", "santos": "Bridge, Santos, Brazil",
           "archive": "City archive, Cologne", "chernobyl": "Chernobyl, Ukraine", "palawan": "School, Palawan, Philippines"}
TENTH = lambda v: f"{100 * v:.1f}%"


def errors_of_fifth_test(r: dict | None) -> dict[str, Counter] | None:
    """Causes of the errors, judged by eye one by one, but only if they are as many as the stored result says."""
    p = ROOT / "docs" / "fifth_test_errors.json"
    if not (r and p.exists()):
        return None
    d, v = json.loads(p.read_text(encoding="utf-8")), r["entries"]["version_5"]
    out = {k: Counter(x["cause"] for x in rows) for k, rows in d["cases"].items()}
    want = {"wrong_calls_on_helmet_wearers": v["wearers_called"], "people_not_found": v["missed_because"]["person_not_found"], "calls_that_fit_nobody": v["calls_that_fit_nobody"],
            "heads_judged_to_be_a_hard_hat": v["missed_because"]["judged_a_hard_hat"]}
    return out if {k: sum(c.values()) for k, c in out.items()} == want and all(set(c) <= set(d["causes"][k]) for k, c in out.items()) else None


def without_film(r: dict, film: str | None = None, only=None) -> dict[str, float]:
    """The result of the fifth test without one film, or for some films only."""
    keep = [f for f in r["per_film"]["version_5"] if f != film and (only is None or f in only)]
    add = lambda e, k: sum(r["per_film"][e][f][k] for f in keep)
    bare, worn, found, called = (add("version_5", k) for k in ("heads_without", "helmet_wearers", "found", "wearers_called"))
    return {"found": found, "of": bare, "share": found / bare, "lead": (found - add("version_3", "found")) / bare, "wearers_called": called / worn,
            "nobody": 100 * add("version_5", "calls_that_fit_nobody") / sum(r["frames_per_film"][f]["scored"] for f in keep)}


def hangs_on(r: dict) -> dict[str, list[str]]:
    """Mark -> films without which it would be missed, for the marks that are met. Only the values are looked at, not the ranges."""
    reached = {"1": lambda x: x["share"] >= .6, "2": lambda x: x["wearers_called"] <= .05, "3": lambda x: x["lead"] >= .1, "4": lambda x: x["nobody"] <= 10}
    met = {k: next(v for m, v in r["marks"].items() if m[:2] == f"{k}_") for k in reached}
    return {k: [f for f in r["per_film"]["version_5"] if not good(without_film(r, f))] for k, good in reached.items() if met[k]}


def fifth_intro(r: dict) -> str:
    v, m, films = r["entries"]["version_5"], r["marks"], r["per_film"]["version_5"]
    a, b, alone = films["nyshed"], films["nynight"], hangs_on(r)
    missed, met, c = v["heads_without"] - v["found"], met_of_five(m, speed_ok("program_speed_5.json")), r["cases"]
    high, seen = m["wearers_called_range95"][1], r["entries"]["always_alert"]["wearers_called"]           # "always alert" calls everybody the program finds
    close = f" The third is met only just: without the film from {FILMS_5[alone['3'][0]].split(', ')[-1]} the lead over the third version is {100 * without_film(r, alone['3'][0])['lead']:.1f} points, not the 10 asked for." if alone.get("3") else ""
    return "\n".join([
        f"**In a single test on {len(films)} unseen public films, with pass marks fixed beforehand, it found {pct(m['found'])} of {v['heads_without']} heads without a hard hat and wrongly flagged {TENTH(m['wearers_called'])} of {v['helmet_wearers']} helmet sightings.** "
        "A sighting is one head in one picture; " f"they show {c['people_without']} people without and {c['people_with_helmet']} with a hard hat. " +
        ("All five marks are met." if met == "all" else f"Of the five marks {met} are met.") + close, "",
        "What matters most before anybody uses it:", "",
        f"1. **It misses people in a crowd.** {v['missed_because']['person_not_found']} of the {missed} missed heads belong to people it did not find at all, most of them half hidden. On a street in New York it found {a['found']} of {a['heads_without']}, among a crowd at night {b['found']} of {b['heads_without']}.",
        f"2. **On another site more than 5% of the helmets may be called wrongly.** The 95% range goes from {TENTH(m['wearers_called_range95'][0])} to {TENTH(high)}. And helmets it never saw count as correct: of the {seen} it found it called {TENTH(v['wearers_called'] / seen)}." if high > .05 else
        f"2. **Helmets it never saw count as correct.** Of the {seen} it found it called {TENTH(v['wearers_called'] / seen)}.",
        "3. **Alerts on a real camera are not tested.** The test looks at single moments in edited films, and close views were left out. Nobody has counted alerts per day on a fixed camera or on an empty site. A person has to check every alert."])


def fifth_marks() -> str:
    """The five marks, three looks beside the single frame."""
    r, s = load("fifth_version.json"), load("program_speed_5.json")
    if not r:
        return "**Pending.**"
    v, one, m, n = r["entries"]["version_5"], r["entries"]["version_5_single_frame"], r["marks"], r["marks_from_the_single_frame"]
    met = lambda x: "no verdict" if x is None else "met" if x else "**missed**"
    span = lambda k, f=lambda x: f"{100 * x:.0f}": f"{f(m[k][0])} to {f(m[k][1])}"
    ten = lambda x: f"{100 * x:.1f}"
    alone = hangs_on(r).get("3") if m["3_ten_points_more_than_version_3"] else None
    just = f"; without {FILMS_5[alone[0]].split(', ')[-1]} {ten(without_film(r, alone[0])['lead'])}, missed" if alone else ""
    share = lambda e, a, b: f"{e[a]} of {e[b]}, {TENTH(e[a] / e[b])}"
    return table(["Mark, set in advance", "Result with three looks", "95% range", "From one single frame", ""], [
        ["at least 60% of the heads without a hard hat found", share(v, "found", "heads_without"), span("found_range95") + "%", share(one, "found", "heads_without"), met(m["1_finds_60_percent"])],
        ["at most 5% of the helmet sightings wrongly called", share(v, "wearers_called", "helmet_wearers"), span("wearers_called_range95", ten) + "%", share(one, "wearers_called", "helmet_wearers"), met(m["2_at_most_5_percent_of_wearers"])],
        ["at least 10 points more found than the third version, range above zero", f"{ten(m['lead'])} points", span("lead_range95"), f"{ten(n['lead'])} points", met(m["3_ten_points_more_than_version_3"]) + just],
        ["at most 10 calls per 100 frames that fit no labelled person", f"{m['calls_per_100_frames_that_fit_nobody']:.1f}", "", f"{n['calls_per_100_frames_that_fit_nobody']:.1f}", met(m["4_at_most_10_calls_per_100_frames_that_fit_nobody"])],
        ["at least 5 pictures per second for the whole program, ten minutes on a laptop", f"{s['pictures_per_second']:.1f}" if s else "not measured", f"single minutes {min(s['by_minute']):.1f} to {max(s['by_minute']):.1f}" if s else "", "",
         met(speed_ok("program_speed_5.json"))]])


def fifth_compare() -> str:
    r = load("fifth_version.json")
    if not r:
        return "**Pending.**"
    old = r["counted_as_in_the_fourth_test"]
    per = lambda n: f"{n} ({100 * n / r['frames']:.0f} per 100 frames)"
    way = lambda o: f"{o['found']} / {o['wearers_called']} / {o['calls_that_fit_nobody']}" if o else ""
    return table(["On the same frames", "Heads without a hard hat found", "Helmet sightings wrongly called", "Calls that fit no labelled person", "Counted as in the fourth test: found / wrongly called / fit nobody"],
                 [[n, of(e["found"], e["heads_without"]), f"{e['wearers_called']} of {e['helmet_wearers']} ({TENTH(e['wearers_called'] / e['helmet_wearers'])})", per(e["calls_that_fit_nobody"]), way(old.get(k))] for k, n in FIFTH.items() for e in [r["entries"][k]]])


def fifth_films() -> str:
    r = load("fifth_version.json")
    if not r:
        return "**Pending.**"
    films, frames, old = r["per_film"]["version_5"], r["frames_per_film"], r["per_film"]["version_4"]
    cell = lambda n, k, people: f"{n} of {k} ({people} {'person' if people == 1 else 'people'})" if k else ""
    order = sorted(films, key=lambda f: (-films[f]["heads_without"], -films[f]["helmet_wearers"]))
    return table(["Film", "Frames scored, of planned", "Heads without a hard hat found", "Helmet sightings wrongly called", "Calls that fit nobody", "Fourth version: found / wrongly called"],
                 [[FILMS_5[f], f"{frames[f]['scored']} of {frames[f]['planned']}", cell(films[f]["found"], films[f]["heads_without"], films[f]["people_without"]),
                   cell(films[f]["wearers_called"], films[f]["helmet_wearers"], films[f]["people_with_helmet"]), films[f]["calls_that_fit_nobody"], f"{old[f]['found']} / {old[f]['wearers_called']}"] for f in order])


def fifth_notes() -> str:
    e = errors_of_fifth_test(load("fifth_version.json"))
    if not e:
        return "* **Pending.**"
    lost, judged, wrong, nobody = e["people_not_found"], e["heads_judged_to_be_a_hard_hat"], e["wrong_calls_on_helmet_wearers"], e["calls_that_fit_nobody"]
    return "\n".join([
        f"* **{sum(lost.values())} people not found.** {lost['hidden_by_people']} are mostly hidden by other people and {lost['hidden_by_things']} partly by a digger shovel, a barrier or scaffold poles. {lost['small_in_the_background']} are small, {lost['taken_together_with_a_neighbour']} were taken together with a neighbour, "
        f"{lost['in_plain_view']} stood in plain view, and {lost['found_but_box_under_80_px']} were found with a box just under the 80 px that count.",
        f"* **{sum(judged.values())} heads taken for hard hats.** {judged['cap']} caps, {judged['hair']} with short or smooth hair, {judged['bent']} times one worker who bends down.",
        f"* **{sum(wrong.values())} wrong calls on helmets.** {wrong['edge']} at the edge of the picture, {wrong['small']} very small or blurred, {wrong['bent']} on bent heads, {wrong['dark']} in the shade, {wrong['ear_muffs']} half covered by ear muffs, and {wrong['other_place']} times the program looked at another place.",
        f"* **{sum(nobody.values())} calls that fit no labelled head.** All show real people, none a thing, and by an independent recount none of them wears a hard hat. {nobody['bent_worker_without_a_visible_head']} times it is the same worker, bent down so far that the labels say \"cannot tell\"."])


def fifth_limits() -> str:
    """What the marks do not say, short."""
    r, s = load("fifth_version.json"), load("program_speed_5.json")
    if not (r and s and errors_of_fifth_test(r)):
        return "- **Pending.**"
    v, films, again, one = r["entries"]["version_5"], r["per_film"]["version_5"], load("fourth_recounted.json")["counts"], r["entries"]["version_5_single_frame"]
    four = r["entries"]["version_4"]
    both, ten = ([f for f, t in films.items() if t["heads_without"] >= k and t["helmet_wearers"] >= k] for k in (1, 10))
    tent, b, t = without_film(r, "aanekoski"), without_film(r, only=both), without_film(r, only=ten)
    drawn = json.loads((DATA / "frames_manifest_5.json").read_text(encoding="utf-8"))["per_film"].values()
    looked, tall = sum(n["seconds the finder looked at"] for n in drawn), sum(n["a head taller than 15% of the picture (finder)"] for n in drawn)
    blind = json.loads((ROOT / "docs" / "fifth_test_errors.json").read_text(encoding="utf-8"))["people_whose_head_nobody_could_judge"]
    everybody, a, slow = blind["people"] + v["heads_without"] + v["helmet_wearers"], r["labelling"]["author"], sum(x < 5 for x in s["by_minute"])
    words = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    return "\n".join([
        f"- **The films are uneven.** {films['aanekoski']['heads_without']} of the {v['heads_without']} heads come from volunteers who put up a tent, not from a building site; without them {pct(tent['share'])} are found. In the {words[len(both)]} films that show heads of both kinds it is {b['found']} of {b['of']} ({pct(b['share'])}), "
        f"in the {words[len(ten)]} with at least ten of each {t['found']} of {t['of']} ({pct(t['share'])}).",
        f"- **{len(films)} films are not {len(films)} places.** Two each come from New York, Paris, Cologne and the subway works in Manila. If every person counts once, {pct(v['without_a_hard_hat']['every_person_once'])} of the heads are found and {TENTH(v['with_a_hard_hat']['every_person_once'])} of the helmets called.",
        f"- **A third of the people count in no mark:** for {blind['people']} of {everybody:,} the labels say \"cannot tell\". The program called {blind['called']} of them.",
        f"- **Close views were left out.** When the frames were drawn, {tall} of the {looked} seconds that were looked at were refused because of a head taller than 15% of the picture. The program does not judge such heads, but says so.",
        f"- **The fifth version does not find more than the fourth** ({v['found']} against {four['found']} heads). Its gain is in the wrong calls ({v['wearers_called']} against {four['wearers_called']}). Three looks did not help here: the single frame gives {one['found']} and {one['wearers_called']} as well, with {one['calls_that_fit_nobody']} "
        f"instead of {v['calls_that_fit_nobody']} calls that fit nobody.",
        f"- **This test was easier than the fourth.** Counted in the new way, the fourth version would have had {again['three_looks']['calls_that_fit_nobody_per_100_frames']:.0f} calls per 100 frames that fit nobody there, not {again['as_tested']['calls_that_fit_nobody_per_100_frames']:.0f}.",
        f"- **The speed is an average.** {words[slow].capitalize()} of the {words[len(s['by_minute'])]} minutes were below 5 pictures per second.",
        f"- **AI assistants made the labels** without seeing any output of the program, and a second AI pass checked every picture. The author looked at a sheet of all {a['people_looked_at']} people without a hard hat and named {'none' if not a['named_wrong'] else a['named_wrong']} wrong. No person checked the helmets or the \"cannot tell\"."])


# ---- fifth version, development
CHANGES = {"one_call_per_person": "One call per person", "too_close": "Too close to judge", "more_people": "More people (0.25)", "not_a_head": "\"Not a head\""}


def add_up(t: dict[str, dict], groups=None) -> dict[str, int]:
    return {k: sum(t[g][k] for g in groups or t) for k in next(iter(t.values()))}


def three(t: dict) -> str:
    return f"{t['found']} / {t['wearers_called']} / {t['calls_that_fit_nobody']}"


def chosen_fifth() -> dict | None:
    """The candidate that is version 5, after its speed condition."""
    v, c = load("version_5.json"), load("speed_condition.json")
    return v[c["version_5"]] if v and c else None


def fifth() -> str:
    r, v = load("fifth_dev.json"), chosen_fifth()
    if not (r and v):
        return "**Pending.** The fifth version is not built yet."
    new = ("barn", "shijiazhuang", "shibuya", "philippines", "bam", "netherlands")
    before, three_, one = r["before"]["place"], v["three_looks"]["place"], v["single_frame"]["place"]
    w, all_ = add_up(v["with_the_limit_from_the_other_places"]["three_looks"]), add_up(three_)
    row = lambda n, t: [n, of(t["found"], t["heads_without"]), of(t["wearers_called"], t["helmet_wearers"]), f"{t['calls_that_fit_nobody']} ({100 * t['calls_that_fit_nobody'] / t['frames']:.0f} per 100 frames)"]
    return "\n".join([
        f"**Development figures, not a test.** All 16 films are used up. Each was judged by classifiers that had seen nothing from its place, with the final limit ({v['limit']:.2f}). The changes: a larger picture network ({'DINOv2-base' if 'base' in v['features_file'] else 'DINOv2-small'}); training with cut-outs "
        "that are made dark, blurred, grey or turned; one call per person when two heads lie on each other; a head taller than 15% of the picture is \"too close to judge\"; \"not a head\" as a third answer; and three looks at a person within two seconds, of which more than half must say \"no hard hat\".", "",
        table(["", "Heads without a hard hat found", "Helmet wearers wrongly called", "Calls that fit no labelled person"],
              [row("Six newer films: fourth version, as tested, all heads", add_up(before, new)), row("Six newer films: fifth version, three looks", add_up(three_, new)), row("Six newer films: fifth version, single frame", add_up(one, new)),
               row(f"All {add_up(three_)['frames']} frames: fifth version, three looks", add_up(three_)), row(f"All {add_up(one)['frames']} frames: fifth version, single frame", add_up(one))]), "",
        "Heads that are too close are left out of the rows of the fifth version.", "",
        "* **Three looks are close to what the program does, but not the same.** It judges every person once per second and needs three of four looks within three seconds. The test takes two of three within two seconds, and one look if there is only one. The tests before counted one single frame. The test of this version shows both.",
        f"* **These numbers flatter.** The version was chosen four times on the same films, and one rule was changed after its numbers were seen. The fourth version had 5% wrong calls in development and 9% in its test. The limit was chosen on all places together: chosen on the other places only, it gives {w['wearers_called']} wrong calls instead of {all_['wearers_called']}.",
        "* **More films of the same kind do not help.** Trained on fewer places, the second step was not worse. What seems to count is variety, not the number of heads.",
        "* These figures are older than the test of this version, whose result is in the [README](../README.md). Every table is in [results.md](results.md)."])


def three_looks() -> str:
    r = load("fifth_round_3.json")
    if not r:
        return "**Pending.**"
    names = {"version_5": "Before, single frame", "version_5+D": "Three looks", "A+D": "Three looks, changed cut-outs", "B+D": "Three looks, larger network", "A+B+D, single frame": "Both, single frame", "A+B+D": "**Both, three looks**"}
    name = lambda p: {"london": "London, seven films"}.get(p, FILM.get(p, p))
    j = r["people_by_number_of_judgements"]["worn"]
    v, limits = load("version_5.json")["with_the_larger_network"], [t["limit"] for t in r["tables"]["A+B+D"].values()]
    end, other = add_up(v["three_looks"]["place"]), add_up(v["with_the_limit_from_the_other_places"]["three_looks"])
    return "\n".join([
        "**Development only, not a test,** and the fourth choice on the same films. Each cell: helmet wearers wrongly called / heads without a hard hat found / calls that fit nobody. Every place was judged by classifiers that had seen nothing from it, with a limit chosen on the other places so that "
        "equally many heads are found there. Heads that are too close are left out.", "",
        table(["Place left out", *names.values()], [*([name(p), *(three(r["tables"][k][p]) for k in names)] for p in r["tables"]["version_5"]), ["**all**", *(three(r["sums"][k]) for k in names)],
                                                    ["mean share of wearers called per place", *(f"{100 * r['sums'][k]['mean_share_of_wearers_called_per_place']:.1f}%" for k in names)],
                                                    ["worst place", *(f"{name(r['sums'][k]['worst_place'])}: {100 * r['sums'][k]['worst_share']:.0f}%" for k in names)]]), "",
        f"Of the helmet wearers that were found {j['3']} were judged three times, {j['2']} twice, {j['1']} once and {j['0']} never, because of cuts, people who leave the picture, or heads that cannot be judged.", "",
        f"The limits in this table lie between {min(limits):.2f} and {max(limits):.2f}, one for each place. With the final limit {v['limit']:.2f} there are {end['wearers_called']} wrong calls, not {r['sums']['A+B+D']['wearers_called']}, {end['found']} heads found and {end['calls_that_fit_nobody']} calls that fit nobody. "
        f"With the same rule applied to the other places only: {other['wearers_called']}, {other['found']} and {other['calls_that_fit_nobody']}."])


def learning_curve() -> str:
    r = load("learning_curve.json")
    if not r:
        return "**Pending.**"
    return "\n".join([
        "**Development only.** The recipe of the fifth version before the last round, trained on fewer places; the public pictures are always in. Every place was judged by classifiers that had seen nothing from it, on one single frame per person.", "",
        table(["Other places used for training", "Labelled heads from films", "Helmet wearers wrongly called, average (lowest to highest)", "Heads without a hard hat found"],
              [[k, f"{x['film_heads_on_average']:.0f}", f"{x['wearers_called']:.0f} ({x['lowest_and_highest_wearers_called'][0]} to {x['lowest_and_highest_wearers_called'][1]})", f"{x['found']:.0f}"] for k, x in r["mean"].items()]), "",
        "The wrong calls do not fall when more places are added. Which places are used matters more than how many."])


VARIANTS = {"version_5": "Fifth version", "A_changed_cut_outs": "Training with changed cut-outs", "B_larger_network": "Larger picture network", "C_average_with_the_old_recipe": "Average with the old second step"}


def fifth_round() -> str:
    r = load("fifth_round_2.json")
    if not r:
        return "**Pending.**"
    name = lambda p: {"london": "London, seven films"}.get(p, FILM.get(p, p))
    cell = lambda t: f"{t['wearers_called']} of {t['helmet_wearers']} / {t['found']} of {t['heads_without']} / {t['calls_that_fit_nobody']}"
    names = [k for k in VARIANTS if k in r["sums"]]
    places = list(r["tables"]["version_5"])
    return "\n".join([
        "**Development only, not a test.** Every place was judged by classifiers that had seen nothing from it. The limit was chosen on the other places so that every variant finds as many heads there as the fifth version. "
        "Each cell: helmet wearers wrongly called / heads without a hard hat found / calls that fit nobody. Heads that are too close are left out.", "",
        table(["Place left out", *(VARIANTS[k] for k in names)], [
            *([name(p), *(cell(r["tables"][k][p]) for k in names)] for p in places), ["**all**", *(cell(r["sums"][k]) for k in names)],
            ["mean share of wearers called per place", *(f"{100 * r['sums'][k]['mean_share_of_wearers_called_per_place']:.1f}%" for k in names)],
            ["worst place", *(f"{name(r['sums'][k]['worst_place'])}: {100 * r['sums'][k]['worst_share']:.0f}%" for k in names)]]), "",
        "None met the rule that was written down first, so the second step stayed. In the next round the first two were tried again together with three looks." if r["choice_before_the_speed_is_measured"] == "version_5" else f"Taken: {VARIANTS.get(r['choice_before_the_speed_is_measured'])}."])


def fifth_development() -> str:
    r = load("fifth_dev.json")
    if not r:
        return "**Pending.** The fifth version is not built yet."
    v, steps, c, groups = r["version_5"], r["second_steps"], r["changes"], list(r["groups"])
    name = lambda g: FILM.get(g, f"London {g}")
    before, chosen = r["before"]["place"], steps[steps["chosen"]]["tables"]["place"]
    cols = [before, chosen, *(c[k]["tables"]["place"] if k != "too_close" else c[k]["over_all_heads"]["place"] for k in CHANGES), v["tables"]["place"]["all_heads"], v["tables"]["place"]["heads_up_to_15_percent"]]
    head = ["Film (frames)", "Heads without / helmet wearers", "Fourth version", "New second step", *CHANGES.values(), "**Fifth version**", "Fifth, without heads that are too close"]
    rows = [[f"{name(g)} ({r['groups'][g]})", f"{before[g]['heads_without']} / {before[g]['helmet_wearers']}", *(three(t[g]) for t in cols)] for g in groups]
    rows.append(["**all**", f"{add_up(before)['heads_without']} / {add_up(before)['helmet_wearers']}", *(three(add_up(t)) for t in cols)])
    ways = lambda t: [f"{of(x['found'], x['heads_without'])}; {of(x['wearers_called'], x['wearers_judged'])}; {x['calls_that_fit_nobody']}" for w in ("film", "place") for x in [add_up(t[w])]]
    same, fair = r["before_at_the_new_rule_for_the_limit"], add_up(v["with_the_limit_from_the_other_places"]["heads_up_to_15_percent"])
    return "\n".join([
        "**Development only, not a test.** 494 frames of 16 used films. \"By film\": the film was left out of the training. \"By place\": everything from its place was left out; all London films are one place.", "",
        "**Second step.** Heads without a hard hat found; helmet wearers with a judged head wrongly called; calls that fit nobody:", "",
        table(["Training", "Limit", "By film", "By place"], [
            ["Fourth version, its own limit", "0.36", *ways(r["before"])], ["Fourth version, limit by the new rule", f"{same['limit']:.2f}", *ways(same["tables"])],
            *([n, f"{steps[k]['limit']:.2f}", *ways(steps[k]["tables"])] for k, n in (("a", "(a) heads of the six newer films added"), ("b", "(b) every place weighs the same"), ("c", "(c) also dark and tiny copies")))]), "",
        "By the rule written down first none of (a) to (c) could be taken, because each finds more than 3 points fewer heads than the fourth version at its own limit. That rule was changed after these numbers were seen; "
        f"see [design.md](design.md). Taken: ({steps['chosen']}).", "",
        "**Every change, by place.** Each cell: heads without a hard hat found / helmet wearers wrongly called / calls that fit nobody. The four changes are each tried alone on top of the new second step:", "",
        table(head, rows), "",
        *(f"* {CHANGES[k]}: {'adopted' if c[k]['rule']['adopted'] else 'not adopted'}. Calls that fit nobody {-100 * c[k]['rule']['place']['fewer_calls_that_fit_nobody']:+.0f}% by place, {-100 * c[k]['rule']['film']['fewer_calls_that_fit_nobody']:+.0f}% by film; "
          f"heads found {c[k]['rule']['place']['points_of_heads']:+.1f} points{' among heads that are not too close' if k == 'too_close' else ''}." for k in CHANGES),
        f"* With the limit for each place chosen on the other places, without heads that are too close: {of(fair['found'], fair['heads_without'])} found, {of(fair['wearers_called'], fair['helmet_wearers'])} helmet wearers wrongly called, "
        f"{fair['calls_that_fit_nobody']} calls that fit nobody on {fair['frames']} frames."])


FINDERS = {"version_3": "Third version", "version_3_lower_limits": "Third version with lower finder limits", "new_finder_old_step": "New finder, second step of the third version"}


def program_speed(name: str = "program_speed.json") -> str:
    r = load(name)
    return f"{r['pictures_per_second']:.1f} pictures per second over {r['minutes']:.0f} minutes" if r else "**not measured yet**"


def finder_rows(d: dict) -> list[list[str]]:
    a, b = d["Malta"], d["film 35"]
    return [[n, of(a[k]["found"], a[k]["heads_without"]), of(b[k]["found"], b[k]["heads_without"]), of(a[k]["wearers_called"], a[k]["helmet_wearers"]),
             of(b[k]["wearers_called"], b[k]["helmet_wearers"]), f"{a[k]['calls_that_fit_nobody']} + {b[k]['calls_that_fit_nobody']}"] for k, n in FINDERS.items()]


FINDER_HEAD = ["", "Malta: heads without a hard hat found", "Film 35: found", "Malta: helmet wearers wrongly called", "Film 35: wrongly called", "Calls that fit no labelled person"]


def fourth() -> str:
    """What is known before the new test is scored."""
    f, r = load("finder_dev_4.json"), load("headcheck_dev_4.json")
    if not (f and r):
        return "**Pending.** The fourth version is not trained yet."
    m, l, old = r["new_second_step"]["malta"], r["new_second_step"]["35"], f["number_format_of_the_program"]["Malta"]["new_finder_old_step"]
    row = ["**New finder, second step trained again**, each film judged by a classifier that has not seen it", of(m["right"], m["missing"]), of(l["right"], l["missing"]),
           of(m["wearers_called"], m["people"] - m["missing"]), of(l["wearers_called"], l["people"] - l["missing"]),
           f"{m['wrong'] - m['wearers_called']} + {l['wrong'] - l['wearers_called']}"]
    compare = "fewer" if m["right"] < old["found"] else "more" if m["right"] > old["found"] else "as many"
    return "\n".join([
        "**Development figures, not a test.** The limits of the new finder were chosen on these same frames.", "",
        table(FINDER_HEAD, [*finder_rows(f["number_format_of_the_program"]), row]), "",
        f"* The new finder is what helps. The second step that was trained again finds {compare} heads in Malta than the old one ({m['right']} against {old['found']}); its limit, {r['limit']:.2f}, follows from the rule "
        f"that at most {pct(r['most_wrong_allowed'])} of the helmet wearers of all used films may be wrongly called.",
        "* The main entry of the new test was fixed before: new finder and new second step, whatever the others reach.", *repair_line()])


def repair_line() -> list[str]:
    """What was tried against calls that fit nobody, in one line."""
    r = load("repairs_dev_4.json")
    if not r:
        return []
    a, m, c = r["all_groups"]["as_it_is"], r["tables"]["as_it_is"]["malta"], by_eye()["fourth_version_calls_that_fit_nobody"]
    if c["all"] != a["calls_that_fit_nobody"] or c["malta"] != m["calls_that_fit_nobody"]:
        return []
    return [f"* **Calls that fit no labelled person may miss their mark.** With one film left out at a time there are {a['calls_that_fit_nobody']} on {a['frames']} used frames, {m['calls_that_fit_nobody']} of them on "
            f"{m['frames']} frames from Malta. Looked at one by one, {c['real_people']} of the {c['all']} are real people whom the labels box differently or leave out, {c['things']} are things and {c['second_boxes']} second boxes. "
            + (f"Three repairs were tried, and none met the rule set before ([results.md](results.md))." if r["adopted"] == "as_it_is" else f"One repair was adopted: {REPAIR[r['adopted']]}.")]


REPAIR = {"as_it_is": "As it is", "not_a_head": "\"Not a head\" as a third answer", "seen_by_the_pose_network_alone": "Higher score for people only the pose network sees",
          "one_box_per_person": "One box per person", "together": "Several together"}


def repairs() -> list[str]:
    r = load("repairs_dev_4.json")
    if not r:
        return []
    groups, name = list(r["tables"]["as_it_is"]), lambda g: {"malta": "Malta", "35": "35"}.get(g, g)
    cell = lambda t: f"{t['calls_that_fit_nobody']}"
    rows = [[REPAIR[n], *(cell(t[g]) for g in groups), r["all_groups"][n]["calls_that_fit_nobody"], f"{r['rule'][n]['calls_per_100_frames']:.1f}", f"{r['all_groups'][n]['found']} ({t['malta']['found']})",
             f"{r['all_groups'][n]['wearers_called']} of {r['all_groups'][n]['wearers_judged']}", "" if n == "as_it_is" else "yes" if r["rule"][n]["meets_the_rule"] else "no"] for n, t in r["tables"].items()]
    return ["", "**Repairs against calls that fit nobody,** each film judged by classifiers that have not seen it. The numbers under the films are such calls.", "",
            table(["Repair", *(f"{name(g)} ({r['tables']['as_it_is'][g]['frames']} frames)" for g in groups), "All", "Per 100 frames", "Heads found (Malta)", "Helmet wearers wrongly called", "Meets the rule"], rows), "",
            f"The rule was written down before the repairs were computed: at most 10 per 100 frames and at least a quarter fewer, at most 5% of the helmet wearers called, at most 3 points of the heads lost. "
            + ("None meets it, so the program stays as it is." if r["adopted"] == "as_it_is" else f"Adopted: {REPAIR[r['adopted']]}.")]


def fourth_marks() -> str:
    """The five marks of the new test, each next to its result."""
    r, v = load("fourth_version.json"), load("program_speed.json")
    if not r:
        return "**Pending.** The new test is not scored yet: 20 frames from each of six films from six places, chosen from still previews only."
    m, e, met = r["marks"], r["entries"]["version_4"], lambda v: "no verdict" if v is None else "met" if v else "**missed**"
    enough, say = r["enough_cases"], {"all_heads": "", "every_person_once": ", every person counted once"}
    span = lambda k: f", 95% range {100 * m[k][0]:.0f} to {100 * m[k][1]:.0f}"
    plain = m.get("plain_reading") or {}

    def reading(mark: str, value: str) -> str:
        """The same mark if heads were placed exactly as the plan says; in words when only the milder reading meets it."""
        if not plain:
            return ""
        only = m[mark] and not plain[mark]
        return (f". **Met only because heads are also placed from the shoulders and from people with a weak score; by the plan word by word it is {value}, missed**" if only else
                f" (heads placed by the plan word by word: {value})")
    found, called = (f"{e[a]} of {e[b]}" + (f"; {pct(m[c])}{say[m[d]]}{span(c + '_range95')}%" if enough else "") for a, b, c, d in
                     (("found", "heads_without", "found", "found_counts"), ("wearers_called", "helmet_wearers", "wearers_called", "wearers_count")))
    speed = v and v["minutes"] >= 10
    return table(["Mark, set in advance", "Result", ""], [
        ["at least 60% of the heads without a hard hat found", found + reading("1_finds_60_percent", pct(plain.get("found"))), met(m["1_finds_60_percent"])],
        ["at most 5% of the helmet wearers wrongly called", called, met(m["2_at_most_5_percent_of_wearers"])],
        ["at least 10 points more found than the third version, 95% range above zero",
         f"{100 * m['lead']:.0f} points{span('lead_range95')}" + reading("3_ten_points_more_than_version_3", f"{100 * plain.get('lead', 0):.0f} points") if enough else f"{e['found']} against {r['entries']['version_3']['found']}", met(m["3_ten_points_more_than_version_3"])],
        ["at most 10 calls per 100 frames that fit no labelled person", f"{m['calls_per_100_frames_that_fit_nobody']:.1f}; {m['calls_per_100_frames_without_exceptions']:.1f} if small people and areas marked \"ignore\" were no exceptions", met(m["4_at_most_10_calls_per_100_frames_that_fit_nobody"])],
        ["at least 5 pictures per second for the whole program over 10 minutes", program_speed(), met(v["pictures_per_second"] >= 5 if speed else None)]])


def fourth_development() -> str:
    """Every development table of the fourth version."""
    f, r = load("finder_dev_4.json"), load("headcheck_dev_4.json")
    if not (f and r):
        return "**Pending.** The fourth version is not trained yet."
    new, old, cut, why, fair, t, v = (r[k] for k in ("new_second_step", "old_second_step", "helmet_wearers_with_a_judged_head", "why_missed", "with_the_limit_from_the_other_films",
                                                     "training_heads", "public_validation_pictures"))
    old, name = old["counts"], lambda g: {"malta": "Malta, both films", "35": "35, both parts"}.get(g, g)
    seen, h = lambda g: "\\*" if g not in ("malta", "35") else "", f["32_bit"]["Malta"]["heads"]
    row = lambda g: [name(g), new[g]["missing"], f"{old[g]['right']}{seen(g)}", new[g]["right"], fair["limits"][g], new[g]["people"] - new[g]["missing"], cut[g],
                     f"{old[g]['wearers_called']}{seen(g)}", new[g]["wearers_called"]]
    add = lambda d, k: sum(x[k] for x in d.values())
    total = ["all", add(new, "missing"), f"{add(old, 'right')}\\*", add(new, "right"), "", add(new, "people") - add(new, "missing"), sum(cut.values()), f"{add(old, 'wearers_called')}\\*", add(new, "wearers_called")]
    c, w = fair["counts"], why["malta"]
    return "\n".join([
        "**Development only, not a test.**", "",
        "**The new finder with the second step of the third version.** Its limits were chosen on these frames in a trial before. The code of this repository gives the same counts as the trial.", "",
        "With 32-bit numbers:", "", table(FINDER_HEAD, finder_rows(f["32_bit"])), "",
        "In the number format of the program (16 bits for both finders on the built-in graphics):", "", table(FINDER_HEAD, finder_rows(f["number_format_of_the_program"])), "",
        f"In Malta {h['points']} of the {h['points'] + h['detector']} heads were placed from the points of the second network, {h['of_these_from_the_shoulders']} of them from the shoulders only. Without the shoulders "
        f"{h['without_the_shoulders']['found']} heads would be found.", "",
        "**The second step, trained again.** One film at a time was left out (both Malta films together, both parts of film 35 together). A classifier trained on everything else judged the heads that the new finder "
        "cut out of it.", "",
        table(["Film", "Heads without a hard hat", "Old second step: found", "New: found", "Limit the other films would give", "Helmet wearers", "With a judged head", "Old: wrongly called", "New: wrongly called"],
              [*map(row, new), total]), "",
        "\\* The old second step was trained on films 09 to 20, so its figures there, and in its total, say little.", "",
        f"* The limit is {r['limit']:.2f}: the lowest one at which at most {pct(r['most_wrong_allowed'])} of the {sum(cut.values())} helmet wearers with a judged head are wrongly called. It was chosen on these same scores. With the limit for each "
        f"film chosen on the other films, {add(c, 'right')} of {add(c, 'missing')} heads are found and {add(c, 'wearers_called')} helmet wearers wrongly called.",
        f"* Of the {new['malta']['missed']} misses in Malta {w['person_not_found']} are people the finder did not see, {w['head_not_judged']} are heads it did not place, and {w['judged_a_hard_hat']} were judged to be hard hats.",
        f"* Trained on {t['films']['hard_hat']} heads with and {t['films']['no_hard_hat']} without a hard hat from the films, {t['Construction-PPE']['hard_hat']} and {t['Construction-PPE']['no_hard_hat']} from Construction-PPE, and "
        f"{t['Open Images']['hard_hat']} and {t['Open Images']['no_hard_hat']} from Open Images.",
        f"* On the 200 public validation pictures it finds {v['without_found']} of {v['without']} heads without a helmet and wrongly calls {v['hard_hats_called']} of {v['hard_hats']} helmets.", *repairs()])


def photos() -> str:
    review = json.loads((DATA / "openimages_review.json").read_text(encoding="utf-8"))
    drawn = json.loads((DATA / "openimages_drawn.json").read_text(encoding="utf-8"))["pictures"]
    used = json.loads((DATA / "rival_pictures.json").read_text(encoding="utf-8"))["open_images_pictures"]
    c, r = json.loads((DATA / "frames_manifest_3c.json").read_text(encoding="utf-8"))["frames"], load("third_version.json")
    return (f"- **Public photos, for training the third and fourth version:** {used} pictures from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) by Flickr users, listed as "
            f"CC BY 2.0. {len(drawn):,} were drawn at random by their checked labels (hard hat, turban, bandana, baseball cap, knit cap, beanie); not all of them still exist. The detector found "
            f"{review['heads']:,} heads in them. An AI assistant looked at every one and removed {len(review['removed']):,}, among them everybody who might be under 18.\n"
            f"- **Public photos, for test C:** {len(c)} photos of people with a cloth head covering, by {len({x['uploader'] for x in c})} uploaders on Wikimedia Commons, each under a free licence" +
            (f"; {r['C']['photos']} were scored." if r else "."))


def left_out() -> str:
    u, one, a, b, r = (load(n) for n in ("unclear_heads.json", "site_frames.json", "site_frames_2_v1.json", "site_frames_2_v2.json", "third_version.json"))
    e = review_of_third_test(r)
    if not (u and one and a and b and e):
        return "- **Pending.**"
    p, q, x, y = u["first_test_first_version"], u["second_test_first_version"], e["A"], e["B"]
    total = lambda z: z["people_judged"] + z["people_with_unclear_head"]
    seen = lambda z, g: pct(z["scores"][g]["boxes"]["Person"]["recall"])
    every, tall = "drawn_from_all_seconds", "drawn_with_person_detector"
    return (f"- **People whose head could not be judged are left out:** {p['people_with_unclear_head']} of {total(p)} in the first test, {q['people_with_unclear_head']} of {total(q)} in the second, "
            f"{x['people_with_unclear_head']} of {x['people_labelled']} in test A and {y['people_with_unclear_head']} of {y['people_labelled']} in test B. The first version called "
            f"{p['called_no_helmet_with_unclear_head']} of them \"no helmet\" in the first test; the second step called {x['called_with_unclear_head']} in A and {y['called_with_unclear_head']} in B. "
            "Nobody knows how many of those calls were right.\n"
            "- **Only heads without a hard hat were checked by a person.** All other labels rest on AI assistants alone, so recall may look too high.\n"
            "- **How frames were drawn.** Most frames of the first two tests come from seconds in which a stock person detector saw somebody. That can make recall look better than it is. "
            f"Share of people found in those frames and in the 20 or so drawn without it: first test {seen(one, tall)} and {seen(one, every)}; second test {seen(b, tall)} and {seen(b, every)} "
            "(second version). The frames of A and B were drawn without any detector.")


def to_fetch() -> str:
    s = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    gb = sum(x["bytes"] for x in [s["training_images"], s["start_weights"], s["pose_weights"], *s["videos"]]) / 1e9
    t = load("training.json")
    return (f"`tools.fetch_data` downloads about {gb:.1f} GB. The networks that the program needs come much faster with `python -m tools.get_models`; the commands below make them again from the start. "
            f"Training the first version took {t['minutes_in_epochs']:.0f} minutes on a 4 GB graphics card." if t else f"`tools.fetch_data` downloads about {gb:.1f} GB.")


def zh() -> str:
    r, four, s, e = load("fifth_version.json"), load("fourth_version.json"), load("program_speed_5.json"), errors_of_fifth_test(load("fifth_version.json"))
    if not (r and four and s and e):
        return "**Pending.**"
    v, m, old, was = r["entries"]["version_5"], r["marks"], r["entries"]["version_4"], four["entries"]["version_4"]
    films, lost = r["per_film"]["version_5"], e["people_not_found"]
    met, seen = met_of_five(m, speed_ok("program_speed_5.json")) == "all", r["entries"]["always_alert"]["wearers_called"]
    return "\n".join([
        "1. 这个程序看工地摄像头的视频流，发现有人没戴安全帽或没穿反光衣，就记一条，附时间和打了码的截图，由人来确认。",
        f"2. 第五版在 {len(films)} 段没见过的影片、{r['frames']} 张画面上测了一次：{v['heads_without']} 个没戴安全帽的头找到 {v['found']} 个（{pct(m['found'])}），戴了帽的 {v['helmet_wearers']} 人次里错报 {v['wearers_called']} 次"
        f"（{TENTH(m['wearers_called'])}），每 100 张画面有 {m['calls_per_100_frames_that_fit_nobody']:.0f} 次报警对不上任何人；笔记本电脑上每秒处理 {s['pictures_per_second']:.1f} 张。" + ("事先定的五条线都到了" if met else "事先定的五条线没有全到") +
        (f"，但第三条（比第三版多找到 10 个百分点）只是刚到：去掉卢布尔雅那那段影片就只多 {100 * without_film(r, 'ljubljana')['lead']:.1f} 个百分点。" if hangs_on(r).get("3") == ["ljubljana"] else "。"),
        f"3. 漏掉的 {v['heads_without'] - v['found']} 个头里，有 {sum(lost.values())} 个是程序根本没找到那个人，多半是被别人或东西挡住了。纽约一条街上只找到 {films['nyshed']['found']}/{films['nyshed']['heads_without']}，夜里人群中只找到 {films['nynight']['found']}/{films['nynight']['heads_without']}。"
        f"错报率的 95% 区间上端是 {TENTH(m['wearers_called_range95'][1])}，换一个工地有可能超过 5%；程序没看到的戴帽人也算作没报错，只算它看到的 {seen} 个，错报率是 {TENTH(v['wearers_called'] / seen)}。离镜头太近的画面没有放进测试，另有三分之一的人看不清头部，没有计分。",
        f"4. 第四版上次测试错报了 {was['wearers_called']}/{was['helmet_wearers']} 个戴帽的人，五条线有两条没到。在这次同样的画面上，它多找到 {old['found'] - v['found']} 个头，但错报 {old['wearers_called']} 个，第五版是 {v['wearers_called']} 个。",
        f"5. 标注由 AI 起草、另一遍 AI 复查，作者看过全部 {r['labelling']['author']['people_looked_at']} 个没戴安全帽的人。测的是影片里的瞬间，固定摄像头连着看几天会报对多少，还没有测过。它只能帮人检查，不能当安全系统用。",
        "6. 代码主要用 Claude Code 写成。影片来自 Wikimedia Commons，作者和许可见 ATTRIBUTION.md。训练图片和影片都不在仓库里，自己训练的两个小模型在 weights/，另外两个公开的模型由 tools/get_models.py 从官方地址下载。"])


BLOCKS = {f.__name__: f for f in (intro, versions, fourth_result, third_result, fifth_marks, fifth_compare, fifth_notes, fifth_limits, fifth_films, third_marks, third_methods, third_notes, early, other, photos, left_out, zh, to_fetch, videos,
                                  validation, site_frames, second_test, third_development, fourth, fourth_marks, fourth_methods, fourth_notes, fourth_films, fourth_development, fifth, fifth_development, fifth_round, three_looks, learning_curve, headcheck_speed, alerts, drops, speed, training, tests)}


def render(text: str) -> str:
    return BLOCK.sub(lambda m: f"<!-- auto:{m[1]} -->\n{BLOCKS[m[1]]()}\n<!-- /auto -->", text)


def main() -> None:
    for name in PAGES:
        p = ROOT / name
        old = p.read_text(encoding="utf-8")
        new = render(old)
        if "--check" not in sys.argv:
            p.write_text(new, encoding="utf-8", newline="\n")
        elif new != old:
            raise SystemExit(f"{name} does not match results/; run python -m tools.update_readme")


if __name__ == "__main__":
    main()

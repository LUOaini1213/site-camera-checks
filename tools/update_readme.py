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
from sitecam.paths import DATA, RESULTS, ROOT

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
                   ("Colour rule (simple method)", b["simple_colour_rule"]))]), "",
           table(["Boxes", "Labelled", "First: precision", "First: recall", "Second: precision", "Second: recall"],
                 [[n, a["boxes"][n]["labelled"], *rate_cells(a["boxes"][n]), *rate_cells(b["boxes"][n])] for n in a["boxes"]]), ""]
    if not b[k]["enough_cases"]:
        out.append(f"* There are only {b[k]['missing']} people without a helmet in these frames, fewer than the 20 asked for in advance. So the "
                   "pass mark for \"no helmet\" gets no verdict, and the table gives counts only.")
    e = json.loads((DATA / "error_review.json").read_text(encoding="utf-8")).get("second_test")
    if e and (e["second_version"]["wrong"], e["second_version"]["missed"]) == (b[k]["wrong"], b[k]["missed"]):
        better = b[k]["right"] / max(1, b[k]["right"] + b[k]["wrong"]) > a[k]["right"] / max(1, a[k]["right"] + a[k]["wrong"])
        out.append(f"* **Half repaired.** False \"no helmet\" calls fell from {a[k]['wrong']} to {b[k]['wrong']}: black hard hats are now recognised. But both versions "
                   f"found only {b[k]['right']} of the {b[k]['missing']} cases. {e['second_version']['missed_because_called_a_helmet']} of the {b[k]['missed']} missed "
                   f"cases are a cloth head covering or bare head that the second version calls a helmet. The {b[k]['missing']} cases are {e['people_without_helmet_by_eye']} people.")
        if better and b[k]["right"] <= a[k]["right"]:
            out.append("* By the rule set in advance, the second version does not count as better at finding people without a helmet: that needed more correct "
                       "calls as well as fewer false ones.")
    h = b["boxes"]["helmet"]
    out.append(f"* \"Helmet\" boxes of the second version, precision at least 80% and recall at least 60%: {pct(h['precision'])}, "
               f"{verdict(h['precision'] >= .8)}, and {pct(h['recall'])}, {verdict(h['recall'] >= .6)}.")
    v = load("validation.json")
    out.append(f"* On the 200 public pictures, AP50 went from {v['classes']['helmet']['ap50']:.2f} to {public['classes']['helmet']['ap50']:.2f} for helmet and from "
               f"{v['classes']['no_helmet']['ap50']:.2f} to {public['classes']['no_helmet']['ap50']:.2f} for no_helmet.")
    return "\n".join(out)


def alerts() -> str:
    r = load("alerts.json")
    if not r or len(r["films"]) < len(FILMS):
        return "**Pending.** Needs the trained model."
    rows = []
    for part in ("helmet", "vest"):
        n = {k: sum(f[k][part] for f in r["films"].values()) for k in ("every_frame", "timer", "tracked")}
        ok = n["tracked"] <= .1 * n["every_frame"] if n["every_frame"] else None
        rows.append([f"no {part}", n["every_frame"], n["timer"], n["tracked"], verdict(ok)])
    return table(["Item", "Every frame", "Timer, no tracking", "Tracking and 3 s in a row", "At most 10% of the first?"], rows)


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
    r = load("training_probe.json")
    if not r:
        return "**Pending.**"
    return (f"Two trial epochs with batch size {r['batch']} took {r['seconds_per_epoch'][0]} s and {r['seconds_per_epoch'][1]} s "
            f"and used at most {r['peak_gpu_gb']} GB of the 4 GB card. That puts the planned {r['planned_epochs']} epochs at about "
            f"{r['estimated_minutes']} minutes. This is an estimate; the full run has not been done." if not load("validation.json") else
            f"Batch size {r['batch']}, {r['planned_epochs']} epochs, at most {r['peak_gpu_gb']} GB of the 4 GB card.")


def videos() -> str:
    rows = {r["video"]: r for r in csv.DictReader((RESULTS / "video_choice.csv").open())}
    src = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"]
    day = lambda v: FILMS.get(v["film"]) or f"{date.fromisoformat(v['filmed']):%d %b %Y}".lstrip("0")
    use = {1: "first test, then training", 2: "second test"}
    return table(["Film", "Filmed", "Length", "Used for", "Sampled frames with a person 120 px or taller"],
                 [[f"[{v['film']}]({v['page']})", day(v), f"{v['seconds'] / 60:.0f} min", use[v.get("round", 1)],
                   pct(int(rows[v["film"]]["frames_with_person_ge_120px"]) / int(rows[v["film"]]["sampled_frames"]))] for v in src])


def tests() -> str:
    r = load("mutation_check.json")
    if not r:
        return "**Pending.**"
    return f"{r['caught']} of {r['planted']} deliberate mistakes planted in the code were caught by the tests (`results/mutation_check.json`)."


BLOCKS = {f.__name__: f for f in (validation, site_frames, second_test, alerts, drops, speed, training, videos, tests)}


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

import json
import re
from pathlib import Path

import pytest

from sitecam.paths import RESULTS, ROOT
from tools import update_readme
from tools.update_readme import render, table, verdict


def test_readme_numbers_come_from_results():
    for page in update_readme.PAGES:
        text = (ROOT / page).read_text(encoding="utf-8")
        assert render(text) == text, "run python -m tools.update_readme"


def test_every_block_is_shown_somewhere_and_every_page_has_blocks():
    shown = [update_readme.BLOCK.findall((ROOT / page).read_text(encoding="utf-8")) for page in update_readme.PAGES]
    assert all(shown) and sorted(b for s in shown for b in s) == sorted(update_readme.BLOCKS)


def test_missing_results_read_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(update_readme, "RESULTS", tmp_path)
    for name in set(update_readme.BLOCKS) - {"photos", "to_fetch", "videos"}:
        assert "**Pending.**" in update_readme.BLOCKS[name](), name


def test_alert_block_needs_all_films_and_applies_the_mark(tmp_path, monkeypatch):
    monkeypatch.setattr(update_readme, "RESULTS", tmp_path)
    film = {"every_frame": {"helmet": 50, "vest": 0}, "timer": {"helmet": 6, "vest": 0}, "tracked": {"helmet": 5, "vest": 0}}
    (tmp_path / "alerts.json").write_text(json.dumps({"films": {"09": film}}))
    assert "Pending" in update_readme.alerts()
    (tmp_path / "alerts.json").write_text(json.dumps({"films": {f: film for f in ("09", "16", "20")}}))
    text = update_readme.alerts()
    assert "| no helmet | 150 | 18 | 15 | pass |" in text and "| no vest | 0 | 0 | 0 | no verdict |" in text
    film["tracked"]["helmet"] = 6
    (tmp_path / "alerts.json").write_text(json.dumps({"films": {f: film for f in ("09", "16", "20")}}))
    assert "| no helmet | 150 | 18 | 18 | **missed** |" in update_readme.alerts()


def test_small_parts():
    assert table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---|\n| 1 | 2 |"
    assert (verdict(True), verdict(False), verdict(None)) == ("pass", "**missed**", "no verdict")


@pytest.mark.skipif(not (RESULTS / "stream_drops.json").exists(), reason="drop test not run")
def test_drop_result_is_consistent():
    r = json.loads((RESULTS / "stream_drops.json").read_text(encoding="utf-8"))
    assert len(r["drops"]) == 3
    assert r["passed"] == all(d["recovered"] and d["seconds_to_recover"] <= r["pass_mark_s"] for d in r["drops"].values())
    for d in r["drops"].values():
        assert d["seconds_without_picture"] > d["seconds_to_recover"]


def test_what_was_judged_by_eye_is_only_shown_for_the_counts_it_was_written_for():
    now = json.loads((RESULTS / "site_frames_2_v2.json").read_text(encoding="utf-8"))["scores"]["all"]["missing_helmet_per_person"]
    assert update_readme.review_of_second_test(now)
    assert update_readme.review_of_second_test(now | {"missed": now["missed"] + 1}) is None


def test_what_was_judged_by_eye_about_the_third_version_must_fit_the_counts():
    r = json.loads((RESULTS / "third_version.json").read_text(encoding="utf-8"))
    assert update_readme.review_of_third_test(r)
    for test, method, key in (("A", "second_step", "found"), ("A", "second_step", "helmet_wearers"), ("B", "second_step", "found")):
        other = json.loads(json.dumps(r))
        other[test][method][key] += 1
        assert update_readme.review_of_third_test(other) is None
    assert update_readme.review_of_third_test(None) is None


def test_missed_marks_are_shown_as_missed(tmp_path, monkeypatch):
    r = json.loads((RESULTS / "third_version.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(update_readme, "RESULTS", tmp_path)

    def rows(**change):
        (tmp_path / "third_version.json").write_text(json.dumps(r | {"marks": r["marks"] | change}), encoding="utf-8")
        return [line.split("|")[-2].strip() for line in update_readme.third_marks().split("\n")[2:8]]
    assert rows() == ["**missed**", "**missed**", "met", "met", "met", "met"]
    assert rows(A_finds_60_percent=True, C_calls_70_percent=False, B_at_most_5_percent_of_wearers=None) == ["met", "**missed**", "no verdict", "met", "**missed**", "met"]
    assert update_readme.third_verdict(r) == "four of six pass marks met"


def test_hand_drawn_or_hand_labelled_is_not_claimed():
    for page in update_readme.PAGES:
        assert "hand-labelled" not in (ROOT / page).read_text(encoding="utf-8").lower()


def test_new_test_reads_pending_until_it_is_scored_and_then_shows_every_mark(tmp_path, monkeypatch):
    dev = {n: (RESULTS / n).read_text(encoding="utf-8") for n in ("finder_dev_4.json", "headcheck_dev_4.json")}
    monkeypatch.setattr(update_readme, "RESULTS", tmp_path)
    for n, text in dev.items():
        (tmp_path / n).write_text(text, encoding="utf-8")
    assert "**Pending.**" in update_readme.fourth_marks() and "not a test" in update_readme.fourth() and "not a test" in update_readme.fourth_development()
    m = {"1_finds_60_percent": True, "2_at_most_5_percent_of_wearers": False, "3_ten_points_more_than_version_3": True, "4_at_most_10_calls_per_100_frames_that_fit_nobody": False,
         "calls_per_100_frames_that_fit_nobody": 12.5, "calls_per_100_frames_without_exceptions": 14, "found": .7, "found_counts": "every_person_once", "found_range95": [.6, .8], "wearers_called": .1, "wearers_count": "all_heads",
         "wearers_called_range95": [.05, .2], "lead": .12, "lead_range95": [.01, .2]}
    r = {"marks": m, "enough_cases": True, "entries": {"version_4": {"found": 70, "heads_without": 100, "wearers_called": 9, "helmet_wearers": 90}, "version_3": {"found": 58}}}

    def rows(**change):
        (tmp_path / "fourth_version.json").write_text(json.dumps(r | change), encoding="utf-8")
        return [[c.strip() for c in line.split("|")[2:4]] for line in update_readme.fourth_marks().split("\n")[2:]]
    assert rows() == [["70 of 100; 70%, every person counted once, 95% range 60 to 80%", "met"], ["9 of 90; 10%, 95% range 5 to 20%", "**missed**"],
                      ["12 points, 95% range 1 to 20", "met"], ["12.5; 14.0 if small people and areas marked \"ignore\" were no exceptions", "**missed**"], ["**not measured yet**", "no verdict"]]
    few = {k: None for k in m if k[0] in "123"} | {k: m[k] for k in m if k[0] in "4c"}
    assert rows(enough_cases=False, marks=few)[0] == ["70 of 100", "no verdict"] and rows(enough_cases=False, marks=few)[2] == ["70 against 58", "no verdict"]
    for minutes, fps, want in ((10, 5, "met"), (10, 4.9, "**missed**"), (1, 9, "no verdict")):
        (tmp_path / "program_speed.json").write_text(json.dumps({"minutes": minutes, "pictures_per_second": fps}))
        assert rows()[4][1] == want
    m["plain_reading"] = {"1_finds_60_percent": False, "found": .58, "3_ten_points_more_than_version_3": True, "lead": .1}
    assert "**Met only because heads are also placed from the shoulders" in rows()[0][0] and "it is 58%, missed" in rows()[0][0] and rows()[0][1] == "met"
    assert rows()[2] == ["12 points, 95% range 1 to 20 (heads placed by the plan word by word: 10 points)", "met"]


def test_what_was_judged_by_eye_about_calls_that_fit_nobody_must_fit_the_counts(tmp_path, monkeypatch):
    r = json.loads((RESULTS / "repairs_dev_4.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(update_readme, "RESULTS", tmp_path)
    (tmp_path / "repairs_dev_4.json").write_text(json.dumps(r), encoding="utf-8")
    assert "25 of the 42 are real people" in update_readme.repair_line()[0] and "none met the rule" in update_readme.repair_line()[0]
    r["all_groups"]["as_it_is"]["calls_that_fit_nobody"] += 1
    (tmp_path / "repairs_dev_4.json").write_text(json.dumps(r), encoding="utf-8")
    assert update_readme.repair_line() == []


def test_the_fourth_test_is_told_with_its_misses(monkeypatch):
    r = json.loads((RESULTS / "fourth_version.json").read_text(encoding="utf-8"))
    text = update_readme.fourth_intro(r)
    assert "64 of 78" in text and "46 of 522" in text and "two are missed" in text
    assert text == update_readme.fourth_result() and "three of five met" in update_readme.versions() and "all five met" in update_readme.versions()
    better = json.loads(json.dumps(r))
    better["marks"] |= {k: True for k in r["marks"] if k[0] in "1234"}
    for speed, words in ((True, "five are met and none are missed"), (False, "four are met and one are missed"), (None, "four are met and none are missed, and one, the speed")):
        monkeypatch.setattr(update_readme, "speed_ok", lambda speed=speed: speed)
        assert words in update_readme.fourth_intro(better).replace("one is missed", "one are missed")


def test_what_was_judged_by_eye_about_the_fourth_version_must_fit_the_counts():
    r = json.loads((RESULTS / "fourth_version.json").read_text(encoding="utf-8"))
    assert update_readme.review_of_fourth_test(r) and update_readme.review_of_fourth_test(None) is None
    for key in ("wearers_called", "calls_that_fit_nobody", "found"):
        other = json.loads(json.dumps(r))
        other["entries"]["version_4"][key] += 1
        assert update_readme.review_of_fourth_test(other) is None


def test_the_fifth_test_is_told_with_its_weak_points(monkeypatch):
    r = json.loads((RESULTS / "fifth_version.json").read_text(encoding="utf-8"))
    text, limits = update_readme.fifth_intro(r), update_readme.fifth_limits()
    for words in ("18 unseen public films", "78% of 370", "3.6% of 443 helmet sightings", "All five marks are met. The third is met only just: without the film from Ljubljana", "9.3 points", "64 of the 80 missed", "15 of 31", "9 of 22",
                  "1.3% to 6.4%", "of the 340 it found it called 4.7%", "are not tested"):
        assert words in text, words
    for words in ("72% are found", "104 of 153 (68%)", "47 of 80 (59%)", "not 18 places", "69% of the heads", "409 of 1,222", "called 54", "585 of the 938", "290 against 301", "16 against 55", "with 5 instead of 9", "10 calls per 100 frames", "Two of the ten minutes",
                  "all 91 people", "AI assistants"):
        assert words in limits, words
    assert not re.search(r"one in \d+ people|accura", text + limits)                                          # sightings are not people
    m = json.loads(json.dumps(r))
    m["marks"] |= {"2_at_most_5_percent_of_wearers": False, "3_ten_points_more_than_version_3": False, "wearers_called_range95": [.01, .049]}
    text = update_readme.fifth_intro(m)
    assert "Of the five marks three are met." in text and "All five" not in text and "Ljubljana" not in text and "95% range" not in text and "never saw count as correct" in text
    monkeypatch.setattr(update_readme, "speed_ok", lambda *a: None)
    assert "Of the five marks four are met." in update_readme.fifth_intro(r)


def test_a_mark_that_hangs_on_one_film_is_found():
    r = json.loads((RESULTS / "fifth_version.json").read_text(encoding="utf-8"))
    assert update_readme.hangs_on(r) == {"1": [], "2": [], "3": ["ljubljana"], "4": []}
    whole, m = update_readme.without_film(r), r["marks"]
    assert [round(whole[k], 4) for k in ("share", "wearers_called", "lead")] == [m["found"], m["wearers_called"], m["lead"]] and whole["nobody"] == m["calls_per_100_frames_that_fit_nobody"]
    r["per_film"]["version_5"]["nynight"]["calls_that_fit_nobody"] += 14                                    # 23 of 225 frames: missed, so nothing hangs on a film any more
    r["marks"]["4_at_most_10_calls_per_100_frames_that_fit_nobody"] = False
    assert set(update_readme.hangs_on(r)) == {"1", "2", "3"}
    r["marks"]["4_at_most_10_calls_per_100_frames_that_fit_nobody"] = True
    r["per_film"]["version_5"]["nynight"]["calls_that_fit_nobody"] -= 1                                     # 22 are met, but not without every film
    assert "ljubljana" not in update_readme.hangs_on(r)["4"] and "aanekoski" in update_readme.hangs_on(r)["4"]


def test_a_third_of_the_people_count_in_no_mark(monkeypatch):
    """The number comes from the labels themselves. They are read beside this file, because the check with planted mistakes copies only the programs."""
    from sitecam.associate import UNKNOWN
    from sitecam.scoring import people_of
    from tools import eval_fourth
    from tools.common import manifest
    from tools.eval_fifth import finished, frames_to_score
    monkeypatch.setattr(eval_fourth, "LABELS", Path(__file__).resolve().parents[1] / "data" / "labels")
    r = json.loads((RESULTS / "fifth_version.json").read_text(encoding="utf-8"))
    people = [p for _, label in frames_to_score(manifest(5), finished)[0] for p in people_of(label) if p["scored"]]
    stored = json.loads((ROOT / "docs" / "fifth_test_errors.json").read_text(encoding="utf-8"))["people_whose_head_nobody_could_judge"]
    v = r["entries"]["version_5"]
    assert sum(p["helmet"] == UNKNOWN for p in people) == stored["people"] == len(people) - v["heads_without"] - v["helmet_wearers"] and stored["called"] <= stored["found"] <= stored["people"]


def test_marks_of_the_fifth_test_show_a_miss_as_a_miss(tmp_path, monkeypatch):
    r = json.loads((RESULTS / "fifth_version.json").read_text(encoding="utf-8"))
    speed = (RESULTS / "program_speed_5.json").read_text(encoding="utf-8")
    monkeypatch.setattr(update_readme, "RESULTS", tmp_path)
    (tmp_path / "program_speed_5.json").write_text(speed, encoding="utf-8")

    def rows(**change):
        (tmp_path / "fifth_version.json").write_text(json.dumps(r | {"marks": r["marks"] | change}), encoding="utf-8")
        return [[c.strip() for c in line.split("|")[2:6]] for line in update_readme.fifth_marks().split("\n")[2:]]
    assert [x[3] for x in rows()] == ["met", "met", "met; without Ljubljana 9.3, missed", "met", "met"] and rows()[1][:3] == ["16 of 443, 3.6%", "1.3 to 6.4%", "16 of 443, 3.6%"]
    now = rows(**{"1_finds_60_percent": False, "3_ten_points_more_than_version_3": None})
    assert [x[3] for x in now] == ["**missed**", "met", "no verdict", "met", "met"]


def test_causes_of_the_fifth_test_must_fit_the_counts():
    r = json.loads((RESULTS / "fifth_version.json").read_text(encoding="utf-8"))
    assert update_readme.errors_of_fifth_test(r) and update_readme.errors_of_fifth_test(None) is None
    for change in (lambda v: v.update(wearers_called=17), lambda v: v.update(calls_that_fit_nobody=8), lambda v: v["missed_because"].update(person_not_found=65), lambda v: v["missed_because"].update(judged_a_hard_hat=15)):
        other = json.loads(json.dumps(r))
        change(other["entries"]["version_5"])
        assert update_readme.errors_of_fifth_test(other) is None
    cases = json.loads((ROOT / "docs" / "fifth_test_errors.json").read_text(encoding="utf-8"))["cases"]
    assert {b["frame"]: sum(x["frame"] == b["frame"] for x in cases["calls_that_fit_nobody"]) for b in cases["calls_that_fit_nobody"]} == {f: len(b) for f, b in r["calls_that_fit_nobody"]["places"].items()}
    films = lambda *kinds: {f: sum(x["frame"].startswith(f + "_") for k in kinds for x in cases[k]) for f in r["per_film"]["version_5"]}
    assert films("people_not_found", "heads_judged_to_be_a_hard_hat") == {f: t["heads_without"] - t["found"] for f, t in r["per_film"]["version_5"].items()}
    assert films("wrong_calls_on_helmet_wearers") == {f: t["wearers_called"] for f, t in r["per_film"]["version_5"].items()}


def test_the_fifth_version_is_marked_as_development():
    for text in (update_readme.fifth(), update_readme.fifth_development(), update_readme.three_looks()):
        assert "not a test" in text.split("\n")[0]
    assert "none of (a) to (c) could be taken" in update_readme.fifth_development()
    text = update_readme.fifth()
    assert "one rule was changed after its numbers were seen" in text and "fifth version, single frame" in text and "fifth version, three looks" in text

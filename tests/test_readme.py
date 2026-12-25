import json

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

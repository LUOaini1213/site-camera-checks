import json

import pytest

from sitecam.paths import RESULTS, ROOT
from tools import update_readme
from tools.update_readme import render, table, verdict


def test_readme_numbers_come_from_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert render(text) == text, "run python -m tools.update_readme"


def test_missing_results_read_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(update_readme, "RESULTS", tmp_path)
    for block in ("validation", "site_frames", "second_test", "alerts", "drops", "speed", "training", "tests", "intro", "state", "left_out", "zh", "third", "headcheck_speed"):
        assert "**Pending.**" in update_readme.BLOCKS[block]()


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


def test_hand_drawn_or_hand_labelled_is_not_claimed():
    assert "hand-labelled" not in (ROOT / "README.md").read_text(encoding="utf-8").lower()

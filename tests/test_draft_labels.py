import json

import pytest

from sitecam.label_store import check
from tools.draft_labels import start, to_label


def test_parts_are_linked_to_their_person_and_nothing_is_marked_done():
    draft = {"people": [{"box": [10, 10, 110, 310], "head": "helmet", "head_box": [30, 10, 80, 50], "body": None},
                        {"box": [300, 0, 1990, 400], "head": None, "body": "no_vest", "body_box": [310, 90, 390, 200]}],
             "ignore": [[500, 500, 600, 600]]}
    label = check(to_label(draft))
    assert [(b["id"], b["cls"], b["person"]) for b in label["boxes"]] == [
        (1, "person", None), (2, "helmet", 1), (3, "person", None), (4, "no_vest", 3), (5, "ignore", None)]
    assert label["boxes"][2]["box"][2] == 1920          # cut at the edge of the picture
    assert label["done"] is False                       # only the author can finish a frame


def test_a_judgement_without_its_box_is_refused():
    with pytest.raises(SystemExit):
        to_label({"people": [{"box": [0, 0, 100, 300], "head": "no_helmet"}]})


def test_drafts_never_replace_the_authors_work(tmp_path):
    drafts, hand = tmp_path / "d", tmp_path / "h"
    drafts.mkdir(), hand.mkdir()
    for n in ("a", "b"):
        (drafts / f"{n}.json").write_text(json.dumps({"boxes": [], "done": False, "who": "draft"}))
    (hand / "a.json").write_text(json.dumps({"boxes": [], "done": True, "who": "author"}))
    assert start(drafts, hand) == 1
    assert json.loads((hand / "a.json").read_text())["who"] == "author"
    assert json.loads((hand / "b.json").read_text())["done"] is False


def test_the_page_gets_the_notes_of_its_own_frame(tmp_path):
    from fastapi.testclient import TestClient

    from sitecam.label_store import LabelStore
    from tools.label import create_app
    rows = [{"name": "x", "reserve": False}, {"name": "y", "reserve": False}]
    page = TestClient(create_app(LabelStore(tmp_path, rows), tmp_path, {"x": ["look at the left man"]}), base_url="http://127.0.0.1")
    assert page.get("/api/labels/x").json()["notes"] == ["look at the left man"]
    assert page.get("/api/labels/y").json()["notes"] == []

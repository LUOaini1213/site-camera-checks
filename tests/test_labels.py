import json
import socket

import pytest
from fastapi.testclient import TestClient

from sitecam.label_store import LabelError, LabelStore, check
from tools.build_rules import outputs
from tools.label import create_app, free_port
from sitecam.paths import ROOT

FRAMES = [{"name": n, "film": "16", "second": 0, "reserve": r, "drawn_from": "any"}
          for n, r in [("a", False), ("b", False), ("s1", True), ("s2", True)]]
PERSON = {"id": 1, "cls": "person", "box": [10, 10, 60, 210], "person": None}
HELMET = {"id": 2, "cls": "helmet", "box": [20, 10, 40, 30], "person": 1}


@pytest.fixture
def store(tmp_path):
    return LabelStore(tmp_path / "hand", FRAMES)


def test_saved_label_comes_back(store):
    store.save("a", {"boxes": [PERSON, HELMET], "done": True, "seconds": 12.34})
    again = LabelStore(store.folder, FRAMES).load("a")
    assert again["boxes"][1] == HELMET and again["done"] and again["seconds"] == 12.3 and again["frame"] == "a"
    assert not list(store.folder.glob("*.tmp"))
    assert store.load("b") == {"boxes": [], "done": False, "unusable": False, "seconds": 0}


@pytest.mark.parametrize("bad", [
    {"boxes": [PERSON | {"cls": "dog"}]}, {"boxes": [PERSON | {"box": [10, 10, 10, 20]}]},
    {"boxes": [PERSON | {"box": [10, 10, 1921, 20]}]}, {"boxes": [PERSON, PERSON]}, {"boxes": [HELMET]},
    {"boxes": [PERSON, HELMET, HELMET | {"id": 3, "cls": "no_helmet"}]}])
def test_impossible_labels_are_refused(bad, store):
    with pytest.raises(LabelError):
        check(bad)
    with pytest.raises(LabelError):
        store.save("a", bad)
    assert not (store.folder / "a.json").exists()


def test_vest_and_helmet_on_one_person_are_fine():
    vest = {"id": 3, "cls": "vest", "box": [15, 50, 55, 110], "person": 1}
    assert len(check({"boxes": [PERSON, HELMET, vest]})["boxes"]) == 3
    assert check({"boxes": [HELMET | {"person": None}]})["boxes"][0]["person"] is None


def test_each_unusable_frame_brings_one_reserve(store):
    assert [f["name"] for f in store.active()] == ["a", "b"]
    store.save("a", {"unusable": True})
    assert [f["name"] for f in store.active()] == ["a", "b", "s1"]
    store.save("s1", {"unusable": True})
    assert [f["name"] for f in store.active()] == ["a", "b", "s1", "s2"]
    store.save("b", {"done": True})
    store.save("s2", {"done": True, "boxes": [PERSON]})
    assert [f["name"] for f, _ in store.finished()] == ["b", "s2"]
    assert [p["state"] for p in store.progress()] == ["unusable", "done", "unusable", "done"]


def test_a_frame_counts_only_when_it_was_finished(store):
    store.save("a", {"boxes": [PERSON], "done": False})
    assert store.finished() == [] and store.progress()[0]["state"] == "draft"
    store.save("a", {"boxes": [PERSON], "done": True})
    assert [f["name"] for f, _ in store.finished()] == ["a"]


def test_label_server(store, tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"pic")
    web = TestClient(create_app(store, tmp_path))
    assert "canvas" in web.get("/").text and web.get("/frames/a.jpg").content == b"pic"
    assert web.get("/frames/zzz.jpg").status_code == 404 and web.get("/api/labels/zzz").status_code == 404
    assert web.put("/api/labels/a", json={"boxes": [PERSON], "seconds": 3}).json()["done"] is False
    assert web.get("/api/frames").json()[0] == {"name": "a", "state": "draft", "boxes": 1, "seconds": 3.0}
    assert web.put("/api/labels/a", json={"boxes": [HELMET]}).status_code == 422
    assert web.put("/api/labels/..%2Fx", json={}).status_code in (404, 405)


def test_page_never_asks_for_model_output():
    page = (ROOT / "web" / "label.html").read_text(encoding="utf-8")
    server = (ROOT / "tools" / "label.py").read_text(encoding="utf-8")
    for word in ("onnx", "predict", "Detector", "thresholds"):
        assert word not in page and word not in server


def test_rules_files_match_their_source():
    for name, text in outputs().items():
        assert (ROOT / name).read_text(encoding="utf-8") == text, f"run python -m tools.build_rules ({name})"
    assert len(json.loads(outputs()["web/rules.json"])) == 9


def test_a_port_in_use_is_skipped():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        taken = s.getsockname()[1]
        assert taken < free_port(taken) <= taken + 50

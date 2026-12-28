"""The networks in weights/ and the script that puts everything into models/. Nothing is downloaded here."""
import json
import re

import cv2
import numpy as np
import pytest

from sitecam import run
from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.paths import ROOT
from tools import example_picture as x
from tools import get_models as g
from tools import update_readme


def test_the_files_in_weights_are_the_listed_ones_and_name_no_folder_of_a_computer():
    listed = json.loads((g.WEIGHTS / "files.json").read_text(encoding="utf-8"))
    assert {p.name for p in g.WEIGHTS.iterdir()} == {*listed, "files.json", "README.md"}
    for name, d in listed.items():
        raw = (g.WEIGHTS / name).read_bytes()
        assert g.sha(g.WEIGHTS / name) == d["sha256"] and len(raw) < 50e6
        assert not any(word in raw for word in (b"Users", b"Desktop", b"/home/")) and not re.search(rb"[A-Z]:\\{1,2}[\w -]{3}", raw), name
    assert g.network_sha(g.WEIGHTS / "ppe2.onnx") == listed["ppe2.onnx"]["network_sha256"]


def test_the_second_step_in_weights_is_the_one_that_was_tested():
    r = json.loads((ROOT / "results" / "fifth_version.json").read_text(encoding="utf-8"))
    listed = json.loads((g.WEIGHTS / "files.json").read_text(encoding="utf-8"))
    for name in ("headcheck_5.json", "headcheck_4.json"):
        assert listed[name]["sha256"] == r["models_sha256"][name]
    assert listed["ppe2.onnx"]["sha256_of_the_tested_file"] == r["models_sha256"]["ppe2.onnx"] and r["second_step_of_version_5"] == "headcheck_5.json"


@pytest.fixture
def empty(tmp_path, monkeypatch):
    """A computer with nothing in models/ yet. Downloads and exports only write a line."""
    done = []
    monkeypatch.setattr(g, "MODELS", tmp_path / "models")
    monkeypatch.setattr(g, "RAW", tmp_path / "raw")
    monkeypatch.setattr(g, "download", lambda url, dest, size, digest: done.append((url, size, digest)))
    monkeypatch.setattr(g.export_pose, "make", lambda: (done.append("pose"), (tmp_path / "models" / "yolo11n_pose.onnx").write_text("x")))
    monkeypatch.setattr(g.export_features, "make", lambda size, download: (done.append((size, download)), (tmp_path / "models" / f"dinov2_{size}.onnx").write_text("x")))
    return tmp_path / "models", done


def test_an_empty_folder_gets_everything_for_either_version(empty):
    folder, done = empty
    g.get(5)
    want = json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))["pose_weights"]
    assert {p.name for p in folder.iterdir()} == set(g.needed(5)) == {"ppe2.onnx", "headcheck_5.json", "yolo11n_pose.onnx", "dinov2_base.onnx"}
    assert done == [(want["url"], want["bytes"], want["sha256"]), "pose", ("base", True)]
    assert g.state("ppe2.onnx") == g.state("headcheck_5.json") == "there" and "other library versions" in g.state("dinov2_base.onnx") and g.state("headcheck_4.json") == "missing"
    (folder / "ppe2.onnx").write_text("mine")
    g.get(4)
    assert (folder / "ppe2.onnx").read_text() == "mine" and "not the published file" in g.state("ppe2.onnx") and done[-1] == ("small", True) and done.count("pose") == 1


def test_a_damaged_file_in_weights_is_not_copied(empty, tmp_path, monkeypatch):
    folder, _ = empty
    monkeypatch.setattr(g, "WEIGHTS", tmp_path)
    (tmp_path / "files.json").write_text(json.dumps({"ppe2.onnx": {"sha256": "0"}}))
    (tmp_path / "ppe2.onnx").write_text("damaged")
    with pytest.raises(SystemExit, match="expected 0"):
        g.get(5)
    assert not (folder / "ppe2.onnx").exists()


def test_the_program_is_version_5_unless_told_otherwise():
    a = run.arguments().parse_args(["--source=rtsp://x/site"])
    assert a.headcheck.name == "headcheck_5.json" and a.finder == "wide" and [a.model.name, a.headcheck.name, a.pose.name] == g.needed(5)[:3]
    a.headcheck = ROOT / "nowhere.json"
    with pytest.raises(SystemExit, match="tools.get_models"):
        run.build(a, None)


def test_heads_in_the_example_picture_cannot_be_recognised():
    img = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
    out = x.draw(img, [[100, 100, 300, 800], [900, 100, 1100, 800], [1500, 100, 1700, 800]], [[150, 110, 210, 190], [950, 110, 1010, 190], None], [MISSING, OK, UNKNOWN], 1.0)
    assert len(np.unique(out[112:188, 152:208].reshape(-1, 3), axis=0)) <= 16                # 4 x 4 blocks
    assert out[400, 101].tolist() == list(x.SAYS[MISSING][1]) and out[400, 901].tolist() == list(x.SAYS[OK][1]) and out[400, 1501].tolist() == img[400, 1501].tolist()
    stored = cv2.imdecode(np.fromfile(str(ROOT / "docs" / "img" / "example.jpg"), np.uint8), 1)
    assert stored.shape == (720, 1280, 3)


def test_only_one_picture_from_a_film_is_public_and_it_is_credited():
    pictures = [p.name for p in (ROOT / "docs").rglob("*") if p.suffix.lower() in (".jpg", ".png", ".gif", ".webp", ".mp4")]
    assert pictures == ["example.jpg"]
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "by Coyau" in text and "CC BY-SA 3.0" in text and "docs/img/example.jpg" in text
    name = x.FRAME.split("_")[0]
    film = next(v for v in json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))["videos"] if v["film"] == name)
    assert (film["author"], film["licence"]) == ("Coyau", "CC BY-SA 3.0") and update_readme.FILMS_5[name] == "Scaffold, Paris"

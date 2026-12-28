"""Put the networks of the program into models/, so that it runs without any training.

    python -m tools.get_models              # version 5: downloads 353 MB, needs 370 MB in models/
    python -m tools.get_models --version 4  # version 4: downloads 95 MB, needs 111 MB
    python -m tools.get_models --check      # says what is there and downloads nothing

What was trained here lies in weights/ and is copied. The two published networks come from where their makers publish them: YOLO11n-pose from the release page of
Ultralytics, DINOv2 from Hugging Face. Each download must have the SHA-256 written down here, then it is turned into an ONNX file and compared with PyTorch.
A file that is already in models/ stays as it is.
"""
from __future__ import annotations

import argparse
import json
import shutil

from sitecam.paths import DATA, MODELS, RAW, RESULTS, ROOT
from tools import export_features, export_pose
from tools.common import sha
from tools.fetch_data import download

WEIGHTS = ROOT / "weights"
SIZE = {5: "base", 4: "small"}
STORED = {"yolo11n_pose.onnx": "pose_export.json", "dinov2_base.onnx": "features_export_base.json", "dinov2_small.onnx": "features_export.json"}


def network_sha(path) -> str:
    """SHA-256 of the network inside an ONNX file, without the notes about how it was made."""
    import hashlib

    import onnx
    return hashlib.sha256(onnx.load(str(path)).graph.SerializeToString(deterministic=True)).hexdigest()


def needed(version: int) -> list[str]:
    return ["ppe2.onnx", f"headcheck_{version}.json", "yolo11n_pose.onnx", f"dinov2_{SIZE[version]}.onnx"]


def state(name: str) -> str:
    """Is it there, and is it the file the test was made with?"""
    p, trained = MODELS / name, json.loads((WEIGHTS / "files.json").read_text(encoding="utf-8")).get(name)
    if not p.exists():
        return "missing"
    if trained:
        return "there" if sha(p) in (trained["sha256"], trained.get("sha256_of_the_tested_file")) else "there, but not the published file"
    same = json.loads((RESULTS / STORED[name]).read_text(encoding="utf-8"))["file_sha256"] == sha(p)
    return "there" if same else "there, written by other library versions than in the test"


def copy(name: str) -> None:
    want, source = json.loads((WEIGHTS / "files.json").read_text(encoding="utf-8"))[name]["sha256"], WEIGHTS / name
    if (got := sha(source)) != want:
        raise SystemExit(f"weights/{name}: SHA-256 is {got}, expected {want}")
    shutil.copyfile(source, MODELS / name)


def pose() -> None:
    w = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["pose_weights"]
    if not (RAW / "weights" / w["file"]).exists():
        download(w["url"], RAW / "weights" / w["file"], w["bytes"], w["sha256"])
    export_pose.make()


def get(version: int) -> None:
    MODELS.mkdir(exist_ok=True)
    for name in needed(version):
        if (MODELS / name).exists():
            continue
        print("making", name, flush=True)
        if name == "yolo11n_pose.onnx":
            pose()
        elif name.startswith("dinov2"):
            export_features.make(SIZE[version], download=True)
        else:
            copy(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, choices=sorted(SIZE), default=5)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not a.check:
        get(a.version)
    found = {n: state(n) for n in needed(a.version)}
    print("\n".join(f"{n}: {s}" for n, s in found.items()))
    raise SystemExit(1 if "missing" in found.values() else 0)


if __name__ == "__main__":
    main()

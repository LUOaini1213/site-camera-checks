"""Small helpers shared by the tools."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from sitecam.paths import RESULTS


def imread(path) -> np.ndarray:
    """cv2.imread that also works when the folder name is not plain ASCII on Windows."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_result(name: str, data: dict, folder: Path = RESULTS) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("written:", f"{folder.name}/{name}")


def refuse_probe(weights_or_model: str) -> None:
    """Runs named probe* or plumbing* are only for testing the program; their numbers must not be kept."""
    if any(w in str(weights_or_model) for w in ("probe", "plumbing")):
        raise SystemExit("this is a test model; its accuracy must not go into results/. Use --plumbing to run without saving there.")

"""Small helpers shared by the tools."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from sitecam.paths import DATA, RESULTS


def imread(path) -> np.ndarray:
    """cv2.imread that also works when the folder name is not plain ASCII on Windows."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


MAIL = re.compile(r"[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}")


def no_address(text: str) -> str:
    """Some photographers put an e-mail address into their name or title. A credit list must not spread it."""
    return MAIL.sub("[e-mail address removed]", text)


def gentle() -> None:
    """Let other programs on this computer go first."""
    import os

    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_result(name: str, data: dict, folder: Path = RESULTS) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    half = folder / f"{name}.tmp"
    half.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    half.replace(folder / name)                                         # in one step: a crash cannot leave half a result
    print("written:", f"{folder.name}/{name}")


def refuse_probe(weights_or_model: str) -> None:
    """Runs named probe* or plumbing* are only for testing the program; their numbers must not be kept."""
    if any(w in str(weights_or_model) for w in ("probe", "plumbing")):
        raise SystemExit("this is a test model; its accuracy must not go into results/. Use --plumbing to run without saving there.")


def tag(round_: int | str) -> str:
    """File name ending of a test round: round 1 has none, round 2 is "_2", the tests of the third version are "_3a" to "_3c"."""
    return "" if round_ == 1 else f"_{round_}"


def manifest(round_: int | str = 1) -> list[dict]:
    """The test frames of one round, in display order, reserves last."""
    return json.loads((DATA / f"frames_manifest{tag(round_)}.json").read_text(encoding="utf-8"))["frames"]

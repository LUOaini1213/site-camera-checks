"""Where things live. Everything heavy sits in git-ignored folders."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PPE = DATA / "ppe" / "construction-ppe"
FRAMES = DATA / "frames"
LABELS = DATA / "labels"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"
MODELS = ROOT / "models"
VAR = ROOT / "var"


def quiet_ultralytics() -> None:
    """Call before the first ``import ultralytics``.

    Keeps its settings file inside this repo instead of the user's profile, and turns off the
    online checks and usage reporting it does by default.
    """
    cfg = DATA / ".ultralytics"
    cfg.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cfg)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("YOLO_VERBOSE", "false")

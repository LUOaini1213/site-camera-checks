"""Write YOLO11n-pose as one ONNX file for the wider finder of the fourth version (1280 x 736).

    python -m tools.export_pose          ->  models/yolo11n_pose.onnx and results/pose_export.json

The weights are used as Ultralytics publishes them (AGPL-3.0, trained on COCO; `python -m tools.fetch_data` downloads them). The program
stops if their SHA-256 differs from the one in data/sources.json. The time of the export is taken out of the file, so that the same library versions give
the same bytes again; a second run says whether they did. It also checks that ONNX Runtime gives the same numbers as PyTorch.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from sitecam.config import SITE_INPUT
from sitecam.detector import load_network
from sitecam.paths import DATA, MODELS, RAW, RESULTS, quiet_ultralytics
from tools.common import sha, write_result

OUT = MODELS / "yolo11n_pose.onnx"
CLOSE = 0.01             # largest difference from PyTorch: pixels of the 1280 x 736 input, or score


def official(weights: Path) -> Path:
    """Stop if the file is not the published one."""
    want = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["pose_weights"]["sha256"]
    if (got := sha(weights)) != want:
        raise SystemExit(f"{weights.name}: SHA-256 is {got}, expected {want}")
    return weights


def without_date(path: Path) -> None:
    """Remove the entries that differ from run to run."""
    import onnx
    m = onnx.load(str(path))
    keep = [p for p in m.metadata_props if p.key != "date"]
    del m.metadata_props[:]
    m.metadata_props.extend(sorted(keep, key=lambda p: p.key))
    path.write_bytes(m.SerializeToString(deterministic=True))


def make() -> float:
    """Writes the ONNX file and returns the largest difference from PyTorch."""
    weights = official(RAW / "weights" / "yolo11n-pose.pt")
    quiet_ultralytics()
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:             # the export writes next to the weights
        copy = Path(shutil.copy(weights, tmp))
        made = Path(YOLO(str(copy)).export(format="onnx", imgsz=list(SITE_INPUT), opset=17, simplify=False, device="cpu"))
        without_date(made)
        MODELS.mkdir(exist_ok=True)
        shutil.move(made, OUT)
    x = np.random.default_rng(0).random((1, 3, *SITE_INPUT), np.float32)
    net = YOLO(str(weights)).model.eval().float()
    with torch.no_grad():
        want = net(torch.from_numpy(x))[0].numpy()
    worst = float(np.abs(load_network(OUT, "onnxruntime-cpu", 2)(x) - want).max())
    if worst > CLOSE:
        raise SystemExit(f"the exported file does not give the same numbers as PyTorch: {worst}")
    return worst


def main() -> None:
    worst, weights = make(), RAW / "weights" / "yolo11n-pose.pt"
    old = RESULTS / "pose_export.json"
    same = json.loads(old.read_text(encoding="utf-8"))["file_sha256"] == sha(OUT) if old.exists() else None
    print("largest difference from PyTorch:", f"{worst:.1e}", "| same bytes as the stored export:", same)
    if same is False:
        raise SystemExit("other library versions give another file; results/pose_export.json was not changed")
    write_result("pose_export.json", {"network": "YOLO11n-pose", "licence": "AGPL-3.0", "weights_sha256": sha(weights), "file_sha256": sha(OUT),
                                      "megabytes": round(OUT.stat().st_size / 1e6, 1), "input": list(SITE_INPUT), "largest_difference_from_pytorch": worst})


if __name__ == "__main__":
    main()

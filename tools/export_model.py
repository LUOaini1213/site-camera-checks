"""Write the trained network as one ONNX file for site pictures (1280 x 736).

    python -m tools.export_model --run ppe_y11n_640        ->  models/ppe.onnx
"""
from __future__ import annotations

import argparse
import shutil

from sitecam.config import SITE_INPUT
from sitecam.paths import MODELS, RUNS, quiet_ultralytics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ppe_y11n_640")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--out", default="ppe.onnx")
    a = ap.parse_args()
    quiet_ultralytics()
    from ultralytics import YOLO
    made = YOLO(str(RUNS / a.run / "weights" / a.weights)).export(format="onnx", imgsz=list(SITE_INPUT), opset=17,
                                                                  simplify=False, device="cpu")
    MODELS.mkdir(exist_ok=True)
    shutil.move(made, MODELS / a.out)
    print("written:", f"models/{a.out}")


if __name__ == "__main__":
    main()

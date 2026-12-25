"""Fine-tune YOLO11n on the Construction-PPE pictures.

    python -m tools.train                       # full run; the same command continues after an interruption
    python -m tools.train --name probe --epochs 2 --stop-after 1
    python -m tools.train --name ppe_y11n_640_site --epochs 40 --data data/ppe2/train.yaml --start runs/ppe_y11n_640/weights/best.pt

After every epoch the weights and the optimiser state go to runs/<name>/weights/last.pt and one line to
runs/<name>/epoch_log.csv (seconds and peak GPU memory). Nothing is uploaded and no logger is used.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from sitecam.paths import DATA, PPE, RAW, RUNS, quiet_ultralytics


def dataset_yaml() -> Path:
    """The dataset's own data.yaml with an absolute folder, so it works from any directory."""
    text = (PPE / "data.yaml").read_text(encoding="utf-8")
    out = DATA / "ppe" / "train.yaml"
    out.write_text(text.replace("path: construction-ppe", f"path: {PPE.as_posix()}"), encoding="utf-8")
    return out


def epochs_done(last: Path) -> int | None:
    """Epochs already finished in this checkpoint; -1 when the run is complete; None when there is none."""
    if not last.exists():
        return None
    import torch
    e = torch.load(last, map_location="cpu", weights_only=False)["epoch"]
    return -1 if e == -1 else e + 1


def log_epochs(model, path: Path, stop_after: int) -> None:
    import torch
    state = {"n": 0}

    def start(_trainer):
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        state["t"] = time.time()

    def saved(trainer):
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(["epoch", "seconds", "peak_gpu_gb", "batch", "imgsz"])
            gb = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0
            w.writerow([trainer.epoch + 1, round(time.time() - state["t"], 1), round(gb, 2),
                        trainer.args.batch, trainer.args.imgsz])
        state["n"] += 1
        if stop_after and state["n"] >= stop_after:
            print(f"stopping after {state['n']} epoch(s) as asked; run the same command to continue", flush=True)
            raise SystemExit(0)

    model.add_callback("on_train_epoch_start", start)
    model.add_callback("on_model_save", saved)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ppe_y11n_640")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--data", default="", help="another dataset file, made by tools.site_windows")
    ap.add_argument("--start", default=str(RAW / "weights" / "yolo11n.pt"), help="weights to start from")
    ap.add_argument("--batch", type=int, default=8)     # 16 does not fit in 4 GB
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stop-after", type=int, default=0, help="end after this many epochs (to test resuming)")
    a = ap.parse_args()
    quiet_ultralytics()
    from ultralytics import YOLO
    last = RUNS / a.name / "weights" / "last.pt"
    done = epochs_done(last)
    if done == -1:
        raise SystemExit(f"{a.name} is already finished: {last.with_name('best.pt')}")
    model = YOLO(str(last if done else a.start))
    log_epochs(model, RUNS / a.name / "epoch_log.csv", a.stop_after)
    if done:
        print(f"continuing after epoch {done}", flush=True)
        model.train(resume=True)
    else:
        # amp=False: 16-bit training gives no detections on a GTX 1650
        model.train(data=str(Path(a.data).resolve() if a.data else dataset_yaml()), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, workers=a.workers,
                    project=str(RUNS), name=a.name, exist_ok=True, seed=0, deterministic=False, amp=False,
                    cos_lr=True, close_mosaic=10, patience=0, plots=False, val=True, save=True)
    print("finished:", RUNS / a.name / "weights" / "best.pt")


if __name__ == "__main__":
    main()

"""Second look at a head: cut it out of the picture and decide "hard hat" or "no hard hat".

The detector says where a head is. DINOv2-small (Meta, Apache-2.0) turns the cut-out into 768 numbers, and a logistic
regression turns these into a score from 0 to 1 for "no hard hat". The answer is only that score: what else covers the head is
not decided, not stored and not shown. Rules and reasons: docs/design.md, "Third version".
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .associate import MISSING, OK, Part
from .config import CUT_ABOVE, CUT_PX, CUT_SIDE, FRAME_H, MIN_HEAD_PX
from .paths import VAR

MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)     # red, green, blue


def head_size(box) -> float:
    """Width of the head. A helmet box holds only the shell, a bare-head box the whole head down to the chin; the
    larger of the width and 3/4 of the height is about the same for both."""
    return max(box[2] - box[0], .75 * (box[3] - box[1]))


def head_square(box) -> tuple[float, float, float]:
    """Left, top and side of the square to cut out. Uses only the middle, the top and the size of the box, so that the cut-out
    does not show which kind of box it came from."""
    s = head_size(box)
    side = CUT_SIDE * s
    return (box[0] + box[2]) / 2 - side / 2, box[1] - CUT_ABOVE * s, side


def cut(img: np.ndarray, box, out: int = CUT_PX) -> np.ndarray:
    """The head as a square picture; parts outside the picture repeat its edge."""
    left, top, side = head_square(box)
    x, y, n = round(left), round(top), max(round(side), 1)
    H, W = img.shape[:2]
    a, b, c, d = min(max(x, 0), W - 1), min(max(y, 0), H - 1), max(min(x + n, W), 1), max(min(y + n, H), 1)
    c, d = max(c, a + 1), max(d, b + 1)
    part = cv2.copyMakeBorder(img[b:d, a:c], max(b - y, 0), max(y + n - d, 0), max(a - x, 0), max(x + n - c, 0), cv2.BORDER_REPLICATE)
    return cv2.resize(part, (out, out), interpolation=cv2.INTER_AREA if n > out else cv2.INTER_CUBIC)


def to_input(cuts: list[np.ndarray]) -> np.ndarray:
    """Blue-green-red pictures -> (n, 3, side, side) numbers as DINOv2 expects them."""
    x = np.stack(cuts)[..., ::-1].astype(np.float32) / 255
    return np.ascontiguousarray(((x - MEAN) / STD).transpose(0, 3, 1, 2), np.float32)


class Features:
    """The exported DINOv2-small file. runtime: "onnxruntime-cpu" or "openvino-<device>", as for the detector."""

    def __init__(self, model_path, runtime: str = "onnxruntime-cpu", threads: int = 0):
        if runtime == "onnxruntime-cpu":
            import onnxruntime as ort
            o = ort.SessionOptions()
            if threads:
                o.intra_op_num_threads = threads
            s = ort.InferenceSession(str(model_path), o, providers=["CPUExecutionProvider"])
            name = s.get_inputs()[0].name
            self._run = lambda x: s.run(None, {name: x})[0]
        elif runtime.startswith("openvino-"):
            import openvino as ov
            core = ov.Core()
            core.set_property({"CACHE_DIR": str(VAR / "openvino_cache")})
            # 32-bit numbers: with OpenVINO's default of 16 bits this network gives wrong results on the built-in graphics
            settings = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}
            settings |= {"INFERENCE_NUM_THREADS": threads} if threads and runtime.endswith("CPU") else {}
            m = core.compile_model(str(model_path), runtime.split("-", 1)[1], settings)
            self._run = lambda x: m(x)[0]
        else:
            raise ValueError(f"unknown runtime {runtime}")

    def __call__(self, cuts: list[np.ndarray]) -> np.ndarray:
        """One head at a time: the exported file takes one picture, and there are rarely more than a few per second."""
        return np.concatenate([self._run(x[None]) for x in to_input(cuts)]) if cuts else np.zeros((0, 768), np.float32)


class HeadCheck:
    """features: function from cut-outs to rows of numbers; weights, offset and limit come from tools/train_headcheck.py."""

    def __init__(self, features, weights, offset: float, limit: float):
        self.features, self.weights, self.offset, self.limit = features, np.asarray(weights, float), float(offset), float(limit)

    @classmethod
    def load(cls, path: Path | str, features_path: Path | str, runtime: str = "onnxruntime-cpu", threads: int = 0) -> "HeadCheck":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(Features(features_path, runtime, threads), d["weights"], d["offset"], d["limit"])

    def scores(self, img: np.ndarray, boxes) -> list[float | None]:
        """Score for "no hard hat" per head box; None when the head is too small to judge."""
        smallest = MIN_HEAD_PX * img.shape[0] / FRAME_H
        big = [i for i, b in enumerate(boxes) if head_size(b) >= smallest]
        out: list[float | None] = [None] * len(boxes)
        if big:
            x = np.asarray(self.features([cut(img, boxes[i]) for i in big]), float)
            for i, z in zip(big, x @ self.weights + self.offset):
                out[i] = float(1 / (1 + np.exp(-z)))
        return out

    def judge(self, img: np.ndarray, heads: list[Part]) -> list[Part]:
        """Replace what the detector said about each head. Nothing found by the detector stays "unknown"."""
        found = [i for i, h in enumerate(heads) if h.box is not None]
        out = [Part() for _ in heads]
        for i, s in zip(found, self.scores(img, [heads[i].box for i in found])):
            if s is not None:
                out[i] = Part(MISSING if s >= self.limit else OK, s if s >= self.limit else 1 - s, heads[i].box)
        return out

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
from .detector import load_network
from .paths import MODELS

TOO_CLOSE, NOT_A_HEAD = "too close to judge", "not a head"
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)     # red, green, blue


def head_size(box) -> float:
    """Width of the head. A helmet box holds only the shell, a bare-head box the whole head down to the chin; the
    larger of the width and 3/4 of the height is about the same for both."""
    return max(box[2] - box[0], .75 * (box[3] - box[1]))


def whole_height(box) -> float:
    """Height of the whole head, also when the box holds only the shell of a helmet."""
    return head_size(box) / .75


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
        # 32-bit numbers: with OpenVINO's default of 16 bits this network gives wrong results on the built-in graphics
        self._run = load_network(model_path, runtime, threads, exact=True)

    def __call__(self, cuts: list[np.ndarray]) -> np.ndarray:
        """One head at a time: the exported file takes one picture, and there are rarely more than a few per second."""
        return np.concatenate([self._run(x[None]) for x in to_input(cuts)]) if cuts else np.zeros((0, 768), np.float32)


def network_of(path: Path | str) -> Path:
    """The picture network that a file of the second step was trained with."""
    return MODELS / json.loads(Path(path).read_text(encoding="utf-8")).get("features_file", "dinov2_small.onnx")


class HeadCheck:
    """features: function from cut-outs to rows of numbers; weights, offset and limit come from the training tools.

    Fifth version: head = (weights, offset, limit) of a second classifier that says whether the cut-out shows a head at all; too_tall = part of
    the picture height above which a head is too close to judge; one_per_person tells the finder to keep one person per head.
    """

    def __init__(self, features, weights, offset: float, limit: float, head: tuple | None = None, too_tall: float | None = None, one_per_person: bool = False):
        self.features, self.weights, self.offset, self.limit = features, np.asarray(weights, float), float(offset), float(limit)
        self.head, self.too_tall, self.one_per_person = head and (np.asarray(head[0], float), float(head[1]), float(head[2])), too_tall, one_per_person

    @classmethod
    def load(cls, path: Path | str, features_path: Path | str | None = None, runtime: str = "onnxruntime-cpu", threads: int = 0) -> "HeadCheck":
        """features_path: leave it out to take the picture network that the file names."""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        features_path = features_path or network_of(path)
        head = (d["head_weights"], d["head_offset"], d["head_limit"]) if "head_weights" in d else None
        return cls(Features(features_path, runtime, threads), d["weights"], d["offset"], d["limit"], head, d.get("too_tall"), d.get("one_per_person", False))

    def look(self, img: np.ndarray, boxes) -> list[tuple[float | None, str]]:
        """(score for "no hard hat", "") per head box, or (None, reason) when the head is not judged."""
        smallest = MIN_HEAD_PX * img.shape[0] / FRAME_H
        out: list[tuple[float | None, str]] = [(None, "")] * len(boxes)
        fit = []
        for i, b in enumerate(boxes):
            if self.too_tall and whole_height(b) > self.too_tall * img.shape[0]:
                out[i] = None, TOO_CLOSE
            elif head_size(b) >= smallest:
                fit.append(i)
        if fit:
            x = np.asarray(self.features([cut(img, boxes[i]) for i in fit]), float)
            score = lambda weights, offset: 1 / (1 + np.exp(-(x @ weights + offset)))
            is_head = score(*self.head[:2]) >= self.head[2] if self.head else np.ones(len(fit), bool)
            for i, s, ok in zip(fit, score(self.weights, self.offset), is_head):
                out[i] = (float(s), "") if ok else (None, NOT_A_HEAD)
        return out

    def scores(self, img: np.ndarray, boxes) -> list[float | None]:
        """Score for "no hard hat" per head box; None when the head is not judged."""
        return [s for s, _ in self.look(img, boxes)]

    def judge(self, img: np.ndarray, heads: list[Part]) -> list[Part]:
        """Replace what the detector said about each head. Nothing found by the detector stays "unknown"."""
        found = [i for i, h in enumerate(heads) if h.box is not None]
        out = [Part() for _ in heads]
        for i, (s, why) in zip(found, self.look(img, [heads[i].box for i in found])):
            out[i] = Part(why=why) if s is None else Part(MISSING if s >= self.limit else OK, s if s >= self.limit else 1 - s, heads[i].box)
        return out

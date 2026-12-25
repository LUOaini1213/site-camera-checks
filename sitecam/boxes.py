"""Box helpers. Boxes are [x1, y1, x2, y2] in pixels.

iou_matrix and from_yolo are taken from sg-traffic-camera-analytics (MIT, (c) 2026 LUOaini1213),
see ATTRIBUTION.md.
"""
from __future__ import annotations

import numpy as np


def iou_matrix(a, b) -> np.ndarray:
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms_per_class(boxes, scores, cls, iou_thr: float) -> np.ndarray:
    """Greedy non-maximum suppression inside each class; kept indices, best score first."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    scores, cls = np.asarray(scores, float), np.asarray(cls, int)
    keep: list[int] = []
    for c in np.unique(cls):
        order = np.where(cls == c)[0]
        order = order[np.argsort(-scores[order], kind="stable")]
        while len(order):
            keep.append(int(order[0]))
            rest = order[1:]
            order = rest[iou_matrix(boxes[order[:1]], boxes[rest])[0] <= iou_thr] if len(rest) else rest
    return np.array(sorted(keep, key=lambda i: -scores[i]), int)


def from_yolo(line: str, w: int, h: int) -> tuple[int, list[float]]:
    c, cx, cy, bw, bh = line.split()
    cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
    return int(c), [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]


def centre(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def height(box) -> float:
    return box[3] - box[1]


def inside(point, box) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]

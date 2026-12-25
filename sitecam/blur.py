"""Make faces unreadable before a picture is written to disk, while leaving helmet or hair visible.

A reviewer still has to see whether there is a helmet, so only the part below the brim (or below the
hairline) is destroyed when the head was found. When only the person was found, the whole head area goes.
This relies on the detector: a person it misses is not blurred.
"""
from __future__ import annotations

import cv2
import numpy as np

from .associate import owner
from .config import HELMET, NO_HELMET


def face_areas(persons, boxes, cls) -> list[list[float]]:
    out, has_head = [], set()
    for (x1, y1, x2, y2), c in zip(boxes, cls):
        w, h = x2 - x1, y2 - y1
        if c == HELMET:                    # the box is the shell only; the face is below it
            out.append([x1 - .15 * w, y2 - .2 * h, x2 + .15 * w, y2 + 1.2 * h])
        elif c == NO_HELMET:               # the box is the whole head
            out.append([x1 - .1 * w, y1 + .3 * h, x2 + .1 * w, y2 + .1 * h])
        else:
            continue
        i = owner([x1, y1, x2, y2], persons, "helmet")
        if i is not None:
            has_head.add(i)
    for i, (x1, y1, x2, y2) in enumerate(persons):
        if i in has_head:
            continue
        w, h = x2 - x1, y2 - y1
        out.append([x1, y1 - .03 * h, x2, y1 + (.5 if w >= .8 * h else .22) * h])
    return out


def blur_areas(img: np.ndarray, areas) -> np.ndarray:
    """Copy of the picture with every area reduced to 4 x 4 averaged blocks."""
    out = img.copy()
    H, W = img.shape[:2]
    for x1, y1, x2, y2 in areas:
        a, b = max(int(x1), 0), max(int(y1), 0)
        c, d = min(int(np.ceil(x2)), W), min(int(np.ceil(y2)), H)
        if c <= a or d <= b:
            continue
        tiny = cv2.resize(img[b:d, a:c], (4, 4), interpolation=cv2.INTER_AREA)
        out[b:d, a:c] = cv2.resize(tiny, (c - a, d - b), interpolation=cv2.INTER_NEAREST)
    return out


def crop_around(img: np.ndarray, box, margin: float = 0.4, max_side: int = 640) -> np.ndarray:
    """The person with some surroundings, scaled down if large."""
    x1, y1, x2, y2 = box
    m = margin * (y2 - y1)
    H, W = img.shape[:2]
    c = img[max(int(y1 - m), 0):min(int(y2 + m), H), max(int(x1 - m), 0):min(int(x2 + m), W)]
    s = max_side / max(c.shape[:2])
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else c.copy()

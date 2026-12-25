"""The simple method for "no helmet": look at the colour of the top of the person box, no learning.

Helmets are plain and bright: white, yellow, orange, red or blue. If too few pixels of the head area
have such a colour, the person is called bare-headed.
"""
from __future__ import annotations

import cv2
import numpy as np

HEAD_H, HEAD_W = 0.10, 0.5       # head area: top 10% of the box, middle half of its width


def helmet_colour_share(img: np.ndarray, person) -> float:
    """Share of bright white or strongly coloured pixels in the head area."""
    x1, y1, x2, y2 = person
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    a, b = max(int(cx - HEAD_W * w / 2), 0), max(int(y1), 0)
    patch = img[b:max(int(y1 + HEAD_H * h), b + 1), a:max(int(cx + HEAD_W * w / 2), a + 1)]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    white = (s < 50) & (v > 180)
    strong = (s > 140) & (v > 110) & ((hue < 35) | (hue > 90))     # leaves out green leaves
    return float((white | strong).mean())


def best_limit(shares, has_helmet) -> tuple[float, float]:
    """(limit, balanced accuracy): at or above the limit means helmet. Lowest limit wins a tie."""
    shares, y = np.asarray(shares, float), np.asarray(has_helmet, bool)
    best = (0.0, 0.5)
    for limit in np.unique(shares):
        said = shares >= limit
        acc = (said[y].mean() + (~said[~y]).mean()) / 2
        if acc > best[1] + 1e-12:
            best = (float(limit), float(acc))
    return best

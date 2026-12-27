"""Which helmet, bare head or vest belongs to which person, and what that says about the person.

Nothing found near the head means "unknown", never "missing": far-away or half-hidden people would
otherwise raise most of the alerts. The price is that some real cases are not flagged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boxes import centre, height
from .config import HELMET, NO_HELMET, NO_VEST, VEST

OK, MISSING, UNKNOWN = "ok", "missing", "unknown"
# part -> (class that means OK, class that means missing, zone top, zone bottom, expected centre),
# heights as a fraction of the person box measured from its top
PARTS = {"helmet": (HELMET, NO_HELMET, -0.10, 0.35, 0.07), "vest": (VEST, NO_VEST, 0.10, 0.80, 0.38)}


@dataclass
class Part:
    status: str = UNKNOWN
    score: float = 0.0
    box: list[float] | None = None
    why: str = ""            # reason why a head that was found is not judged


def in_zone(point, person, top: float, bottom: float) -> bool:
    """Is the point where this body part should be? A person who is bent over (box nearly as wide as
    it is tall) can have the head anywhere in the box, so the whole box counts."""
    x1, y1, x2, y2 = person
    w, h = x2 - x1, y2 - y1
    if w >= 0.8 * h:
        top, bottom = -0.10, 1.0
    return x1 - 0.1 * w <= point[0] <= x2 + 0.1 * w and y1 + top * h <= point[1] <= y1 + bottom * h


def owner(box, persons, part: str) -> int | None:
    """Index of the person this helmet or vest box belongs to: among the people whose zone holds its
    centre, the one whose head (or chest) is expected closest to it, in units of body height."""
    _, _, top, bottom, expect = PARTS[part]
    c = centre(box)
    best, best_d = None, float("inf")
    for i, p in enumerate(persons):
        if not in_zone(c, p, top, bottom):
            continue
        h = max(height(p), 1e-6)
        d = np.hypot(c[0] - (p[0] + p[2]) / 2, c[1] - (p[1] + expect * h)) / h
        if d < best_d:
            best, best_d = i, float(d)
    return best


def judge(persons, boxes, cls, scores) -> list[dict[str, Part]]:
    """State of helmet and vest for every person box. The highest-scoring box decides."""
    out = [{k: Part() for k in PARTS} for _ in persons]
    for box, c, s in zip(boxes, cls, scores):
        for part, (good, bad, *_rest) in PARTS.items():
            if c not in (good, bad):
                continue
            i = owner(box, persons, part)
            if i is not None and s > out[i][part].score:
                out[i][part] = Part(OK if c == good else MISSING, float(s), [float(v) for v in box])
    return out

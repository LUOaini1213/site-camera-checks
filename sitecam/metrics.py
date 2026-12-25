"""Detection metrics written out in full so they can be checked by hand and resampled by block.

average_precision and the matching idea come from sg-traffic-camera-analytics (MIT, (c) 2026
LUOaini1213); predictions that must not be scored either way were added here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .boxes import iou_matrix


@dataclass
class Matched:
    """Scored predictions of one class: score, right or wrong, and the number of labelled boxes."""
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tp: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    n_gt: int = 0


def match(pred, scores, gt, iou_thr: float, pred_skip=None, gt_skip=None) -> Matched:
    """Greedy matching, best score first; every labelled box is used once.

    pred_skip marks predictions that are left out when they match nothing (too small, in an ignore
    area). gt_skip marks labelled boxes that are not scored: a prediction that lands on one is left out.
    """
    pred, gt = np.asarray(pred, float).reshape(-1, 4), np.asarray(gt, float).reshape(-1, 4)
    scores = np.asarray(scores, float).reshape(-1)
    pred_skip = np.zeros(len(pred), bool) if pred_skip is None else np.asarray(pred_skip, bool)
    gt_skip = np.zeros(len(gt), bool) if gt_skip is None else np.asarray(gt_skip, bool)
    ious, used = iou_matrix(pred, gt), np.zeros(len(gt), bool)
    s, tp = [], []
    for i in np.argsort(-scores, kind="stable"):
        cand = np.where(~used & ~gt_skip & (ious[i] >= iou_thr))[0]
        if len(cand):
            used[cand[np.argmax(ious[i, cand])]] = True
            s.append(scores[i]), tp.append(True)
        elif not pred_skip[i] and not (gt_skip & (ious[i] >= iou_thr)).any():
            s.append(scores[i]), tp.append(False)
    return Matched(np.array(s, float), np.array(tp, bool), int((~gt_skip).sum()))


def join(parts: list[Matched]) -> Matched:
    if not parts:
        return Matched()
    return Matched(np.concatenate([p.scores for p in parts]), np.concatenate([p.tp for p in parts]),
                   sum(p.n_gt for p in parts))


def average_precision(m: Matched) -> float:
    """COCO definition: mean over recall 0, 0.01, ... 1 of the best precision at that recall or more."""
    if m.n_gt == 0:
        return float("nan")
    if len(m.scores) == 0:
        return 0.0
    tp = m.tp[np.argsort(-m.scores, kind="stable")].astype(float)
    ctp = np.cumsum(tp)
    recall, precision = ctp / m.n_gt, ctp / np.arange(1, len(tp) + 1)
    envelope = np.flip(np.maximum.accumulate(np.flip(precision)))
    idx = np.searchsorted(recall, np.linspace(0, 1, 101) - 1e-12, side="left")
    return float(np.where(idx < len(recall), envelope[np.minimum(idx, len(recall) - 1)], 0.0).mean())


def precision_recall(m: Matched, limit: float) -> tuple[int, int, int]:
    """(right, wrong, missed) when only predictions with at least this score count."""
    k = m.scores >= limit
    right = int(m.tp[k].sum())
    return right, int(k.sum()) - right, m.n_gt - right


def best_f1_limit(m: Matched) -> float:
    """Score limit with the highest F1 = 2 TP / (2 TP + FP + FN); the higher limit wins a tie."""
    best, best_f1 = 1.0, -1.0
    for limit in np.unique(m.scores)[::-1]:
        tp, fp, fn = precision_recall(m, limit)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best, best_f1 = float(limit), f1
    return best


def ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None

"""Expected values are worked out by hand in the comments."""
import numpy as np
import pytest

from sitecam.boxes import from_yolo, iou_matrix, nms_per_class
from sitecam.metrics import Matched, average_precision, best_f1_limit, join, match, precision_recall


def test_iou_by_hand():
    # 10x10 boxes shifted by 5: overlap 5x10=50, union 100+100-50=150 -> 1/3
    assert iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(1 / 3)
    assert iou_matrix([[0, 0, 10, 10]], [[10, 0, 20, 10]])[0, 0] == 0   # only touching
    assert iou_matrix([], [[0, 0, 1, 1]]).shape == (0, 1)


def test_from_yolo():
    assert from_yolo("6 0.5 0.25 0.1 0.2", 200, 100) == (6, [90.0, 15.0, 110.0, 35.0])


def test_nms_keeps_best_of_overlapping_boxes_but_not_across_classes():
    b = [[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10], [50, 50, 60, 60]]   # first two overlap 9/11
    assert nms_per_class(b, [.5, .9, .4, .8], [0, 0, 1, 0], .6).tolist() == [1, 3, 2]
    assert nms_per_class(b, [.5, .9, .4, .8], [0, 0, 1, 0], .85).tolist() == [1, 3, 0, 2]


GT = [[0, 0, 10, 10], [100, 0, 110, 10]]


def test_each_label_is_used_once():
    # two good boxes on the first label: the better score is right, the other wrong; second label missed
    m = match([[0, 0, 10, 10], [0, 0, 10, 9]], [.6, .9], GT, .5)
    assert m.scores.tolist() == [.9, .6] and m.tp.tolist() == [True, False] and m.n_gt == 2
    assert precision_recall(m, .5) == (1, 1, 1)
    assert precision_recall(m, .9) == (1, 0, 1)      # the limit itself counts
    assert precision_recall(m, .95) == (0, 0, 2)


def test_overlap_limit():
    # shifted by 5 -> 1/3 overlap: too little at 0.5, enough at 0.3
    assert match([[5, 0, 15, 10]], [.9], GT, .5).tp.tolist() == [False]
    assert match([[5, 0, 15, 10]], [.9], GT, .3).tp.tolist() == [True]


def test_left_out_predictions_and_labels():
    far = [500, 500, 510, 510]
    assert len(match([far], [.9], GT, .5, pred_skip=[True]).tp) == 0          # unmatched and skipped
    assert match([GT[0]], [.9], GT, .5, pred_skip=[True]).tp.tolist() == [True]  # a hit still counts
    m = match([GT[0], GT[1]], [.9, .8], GT, .5, gt_skip=[True, False])        # first label is not scored
    assert m.tp.tolist() == [True] and m.scores.tolist() == [.8] and m.n_gt == 1


def test_average_precision_by_hand():
    # order right, wrong, right with 2 labels: recall .5,.5,1; precision 1,1/2,2/3 -> best-at-or-after 1,2/3,2/3
    # recall points 0..0.50 (51 of them) get 1, the other 50 get 2/3 -> (51 + 50*2/3)/101
    m = Matched(np.array([.9, .8, .7]), np.array([True, False, True]), 2)
    assert average_precision(m) == pytest.approx((51 + 50 * 2 / 3) / 101)
    # order wrong, right, right: precision 0, 1/2, 2/3, so the best at or after every recall point is 2/3
    assert average_precision(Matched(np.array([.9, .8, .7]), np.array([False, True, True]), 2)) == pytest.approx(2 / 3)
    # only half the labels are ever found: 51 points at 1, 50 points at 0
    assert average_precision(Matched(np.array([.9]), np.array([True]), 2)) == pytest.approx(51 / 101)
    assert average_precision(Matched(np.array([.9]), np.array([False]), 1)) == 0
    assert np.isnan(average_precision(Matched()))


def test_scores_need_not_be_sorted():
    m = Matched(np.array([.7, .9, .8]), np.array([True, True, False]), 2)
    assert average_precision(m) == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_best_f1_limit_by_hand():
    # 3 labels. limit .9: 1 right, 2 missed -> 2/4 = .5; .8: 2 right 1 missed -> 4/5; .6: 2,1,1 -> 4/6; .5: 3,1,0 -> 6/7
    m = Matched(np.array([.9, .8, .6, .5]), np.array([True, True, False, True]), 3)
    assert best_f1_limit(m) == .5
    assert best_f1_limit(Matched(np.array([.9, .8, .6]), np.array([True, True, False]), 3)) == .8


def test_join():
    a = Matched(np.array([.9]), np.array([True]), 2)
    b = Matched(np.array([.8]), np.array([False]), 1)
    assert join([a, b]).n_gt == 3 and join([a, b]).tp.tolist() == [True, False] and join([]).n_gt == 0

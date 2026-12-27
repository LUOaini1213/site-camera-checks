import numpy as np
import pytest

from sitecam.detector import Detections, Detector, decode, letterbox


def test_letterbox_1080p():
    img, s, left, top = letterbox(np.zeros((1080, 1920, 3), np.uint8), (736, 1280))
    # 1280/1920 = 2/3 -> 720 rows, 8 grey rows above and below
    assert img.shape == (736, 1280, 3) and s == pytest.approx(2 / 3) and (left, top) == (0, 8)
    assert (img[:8] == 114).all() and (img[728:] == 114).all() and (img[8:728] == 0).all()


def raw(*cells, classes=12):
    """cells: (cx, cy, w, h, class, score) -> network output (1, 4 + classes, cells)"""
    out = np.zeros((1, 4 + classes, len(cells)), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(cells):
        out[0, :4, i] = cx, cy, w, h
        out[0, 4 + c, i] = s
    return out


def test_decode_returns_picture_pixels():
    # centre (640, 368), 80 x 160 in the network input -> back through padding 8 and scale 2/3
    d = decode(raw((640, 368, 80, 160, 5, .9)), 2 / 3, 0, 8, (1080, 1920))
    assert d.boxes[0] == pytest.approx([900, 420, 1020, 660]) and d.cls.tolist() == [5]
    assert d.scores[0] == pytest.approx(.9)


def test_decode_limit_duplicates_and_edges():
    cells = raw((100, 100, 50, 50, 0, .5), (101, 100, 50, 50, 0, .8), (100, 100, 50, 50, 6, .3), (300, 300, 9, 9, 0, .05),
                (0, 0, 40, 40, 2, .6))
    d = decode(cells, 1, 0, 0, (400, 400), conf=.1)
    assert d.cls.tolist() == [0, 2, 6] and d.scores == pytest.approx([.8, .6, .3])
    assert d.boxes[1].tolist() == [0, 0, 20, 20]


def test_above_and_of():
    d = Detections(np.zeros((3, 4)), np.array([.5, .5, .9]), np.array([0, 6, 5]))
    assert d.above({0: .5, 6: .51}).cls.tolist() == [0]               # class 5 has no limit: never counts
    assert d.of(5, 6).cls.tolist() == [6, 5]
    empty = Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    assert len(empty.above({0: .1}).boxes) == 0


def test_both_networks_share_one_prepared_picture():
    from sitecam.detector import net_input
    a, b = np.full((1080, 1920, 3), 100, np.uint8), np.full((1080, 1920, 3), 200, np.uint8)
    first = net_input(a, (736, 1280))
    assert net_input(a, (736, 1280)) is first and net_input(b, (736, 1280))[0][0, 0, 300, 600] == pytest.approx(200 / 255)
    assert net_input(a, (736, 1280))[0][0, 0, 300, 600] == pytest.approx(100 / 255) and net_input(a, (320, 320))[0].shape == (1, 3, 320, 320)


def test_unknown_runtime():
    with pytest.raises(ValueError):
        Detector("x.onnx", "abacus")

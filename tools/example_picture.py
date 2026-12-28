"""The example picture of the README: one frame of the fifth test with what the program says about it.

    python -m tools.example_picture                 # docs/img/example.jpg; needs the frames of the test and the models

The frame is from a film by Coyau (CC BY-SA 3.0): two workers take down a scaffold in Paris, seen by a camera that does not move. The heads are blurred completely,
more than the program itself does. The picture is an adaptation and has the licence of the film.
"""
from __future__ import annotations

import cv2

from sitecam.associate import MISSING, OK
from sitecam.blur import blur_areas
from sitecam.boxes import iou_matrix
from sitecam.config import IOU_BIG
from sitecam.detector import Detector
from sitecam.finder import PoseNet
from sitecam.headcheck import HeadCheck
from sitecam.paths import DATA, FRAMES, MODELS, ROOT
from sitecam.run import load_thresholds
from tools.common import gentle, imread
from tools.eval_fifth import SINGLE, Methods

FRAME, WIDTH = "parisscaffold_0213", 1280
SAYS = {MISSING: ("no hard hat", (40, 40, 230)), OK: ("hard hat", (60, 160, 30))}          # colours as blue, green, red


def draw(img, people, heads, states, scale: float):
    """Boxes and words on a smaller copy with blurred heads."""
    grow = lambda b: [b[0] - .25 * (b[2] - b[0]), b[1] - .1 * (b[3] - b[1]), b[2] + .25 * (b[2] - b[0]), b[3] + .25 * (b[3] - b[1])]
    out = cv2.resize(blur_areas(img, [grow(h) for h in heads if h is not None]), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for b, s in zip(people, states):
        if s in SAYS:
            text, colour = SAYS[s]
            x1, y1, x2, y2 = (round(float(v) * scale) for v in b)
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
            cv2.rectangle(out, (x1 - 1, y1 - h - 12), (x1 + w + 8, y1), colour, -1)
            cv2.putText(out, text, (x1 + 4, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    gentle()
    m = Methods(Detector(MODELS / "ppe2.onnx", threads=2), PoseNet(MODELS / "yolo11n_pose.onnx", threads=2), load_thresholds(DATA / "thresholds_2.json"),
                {"version_5": HeadCheck.load(MODELS / "headcheck_5.json", None, threads=2)})
    img = imread(FRAMES / f"{FRAME}.jpg")
    people, heads, states, _ = m(img)["version_5" + SINGLE]
    assert (iou_matrix(people.boxes, people.boxes) >= IOU_BIG).sum() == len(people.boxes)
    out = ROOT / "docs" / "img" / "example.jpg"
    out.write_bytes(cv2.imencode(".jpg", draw(img, people.boxes, heads, states, WIDTH / img.shape[1]), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
    print("written:", out.name, states, f"{out.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()

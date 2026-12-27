"""Run an exported YOLO11 model (one ONNX file) with ONNX Runtime or OpenVINO."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .boxes import nms_per_class
from .config import LOW_CONF, NMS_IOU, SITE_INPUT
from .paths import VAR


@dataclass
class Detections:
    boxes: np.ndarray    # (n, 4) xyxy in picture pixels
    scores: np.ndarray
    cls: np.ndarray

    def of(self, *classes: int) -> "Detections":
        k = np.isin(self.cls, classes)
        return Detections(self.boxes[k], self.scores[k], self.cls[k])

    def above(self, thresholds: dict[int, float], default: float = 1.0) -> "Detections":
        lim = np.array([thresholds.get(int(c), default) for c in self.cls])
        k = self.scores >= lim if len(lim) else np.zeros(0, bool)
        return Detections(self.boxes[k], self.scores[k], self.cls[k])


def letterbox(img: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, float, float]:
    """Scale to fit (height, width) and pad with grey. Returns picture, scale, left and top padding."""
    H, W = size
    h, w = img.shape[:2]
    s = min(H / h, W / w)
    nh, nw = round(h * s), round(w * s)
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (H - nh) // 2, (W - nw) // 2
    out = np.full((H, W, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out, s, left, top


def decode(raw: np.ndarray, scale: float, left: float, top: float, shape: tuple[int, int],
           conf: float = LOW_CONF, iou: float = NMS_IOU) -> Detections:
    """Turn the raw output (1, 4 + classes, cells) into boxes in the original picture."""
    p = raw[0].T
    cls = p[:, 4:].argmax(1)
    score = p[np.arange(len(p)), 4 + cls]
    k = score >= conf
    p, cls, score = p[k], cls[k], score[k]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    b = np.stack([(cx - w / 2 - left) / scale, (cy - h / 2 - top) / scale,
                  (cx + w / 2 - left) / scale, (cy + h / 2 - top) / scale], 1)
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, shape[1])
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, shape[0])
    keep = nms_per_class(b, score, cls, iou)
    return Detections(b[keep], score[keep].astype(float), cls[keep].astype(int))


def load_network(model_path, runtime: str, threads: int = 0, exact: bool = False):
    """Function that takes the input array and returns the first output of an ONNX file.

    runtime: "onnxruntime-cpu" or "openvino-<device>", for example "openvino-GPU.0". exact: 32-bit numbers on OpenVINO, which uses 16 bits
    on the built-in graphics by default. ONNX Runtime always uses 32 bits.
    """
    if runtime == "onnxruntime-cpu":
        import onnxruntime as ort
        o = ort.SessionOptions()
        if threads:
            o.intra_op_num_threads = threads
        s = ort.InferenceSession(str(model_path), o, providers=["CPUExecutionProvider"])
        name = s.get_inputs()[0].name
        return lambda x: s.run(None, {name: x})[0]
    if runtime.startswith("openvino-"):
        import openvino as ov
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(VAR / "openvino_cache")})   # building for the GPU is slow once
        settings = {"PERFORMANCE_HINT": "LATENCY"} | ({"INFERENCE_PRECISION_HINT": "f32"} if exact else {})
        settings |= {"INFERENCE_NUM_THREADS": threads} if threads and runtime.endswith("CPU") else {}
        m = core.compile_model(str(model_path), runtime.split("-", 1)[1], settings)
        return lambda x: m(x)[0]
    raise ValueError(f"unknown runtime {runtime}")


_last: dict = {}         # the picture prepared last; both networks of the finder look at the same one


def net_input(bgr: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, float, float]:
    """Picture -> (1, 3, height, width) numbers from 0 to 1, red first, with scale and padding. The result of the last call is used again when the very same array
    comes a second time, so a picture must not be changed in place between the two networks."""
    if _last.get("picture") is not bgr or _last["size"] != size:
        img, s, left, top = letterbox(bgr, size)
        _last.update(picture=bgr, size=size, input=(np.ascontiguousarray(img[None, :, :, ::-1].transpose(0, 3, 1, 2), np.float32) / 255, s, left, top))
    return _last["input"]


class Detector:
    """runtime and exact: see load_network."""

    def __init__(self, model_path, runtime: str = "onnxruntime-cpu", size: tuple[int, int] = SITE_INPUT,
                 threads: int = 0, exact: bool = False):
        self.size, self.runtime = size, runtime
        self._run = load_network(model_path, runtime, threads, exact)

    def __call__(self, bgr: np.ndarray, conf: float = LOW_CONF) -> Detections:
        x, s, left, top = net_input(bgr, self.size)
        return decode(self._run(x), s, left, top, bgr.shape[:2], conf)

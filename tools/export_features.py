"""Write DINOv2-small as one ONNX file for the second look at heads.

    python -m tools.export_features          ->  models/dinov2_small.onnx and results/features_export.json

The network comes from the local Hugging Face cache (facebook/dinov2-small, Apache-2.0); nothing is downloaded unless
--download is given. The file takes one 224 x 224 picture and returns 768 numbers: the summary value and the mean over all
picture parts, scaled to length 1. The program checks that ONNX Runtime and OpenVINO give the same numbers as PyTorch.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from sitecam.config import CUT_PX
from sitecam.headcheck import Features
from sitecam.paths import MODELS
from tools.common import sha, write_result

NAME, REVISION = "facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056"
OUT = MODELS / "dinov2_small.onnx"


def network():
    """PyTorch module: pictures (n, 3, 224, 224) -> (n, 768)."""
    if "--download" not in sys.argv:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoModel

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = AutoModel.from_pretrained(NAME, revision=REVISION, attn_implementation="eager").eval()

        def forward(self, x):
            h = self.body(pixel_values=x).last_hidden_state
            return torch.nn.functional.normalize(torch.cat([h[:, 0], h[:, 1:].mean(1)], -1), dim=-1)
    return Net().eval()


def main() -> None:
    import torch
    torch.set_num_threads(3)
    net = network()
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(1, 3, CUT_PX, CUT_PX)).astype(np.float32))
    MODELS.mkdir(exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(net, (x,), str(OUT), input_names=["pictures"], output_names=["numbers"], opset_version=17, dynamo=False)
        want = net(x).numpy()
    worst = {}
    for runtime in ("onnxruntime-cpu", "openvino-CPU", "openvino-GPU.0"):
        try:
            got = Features(OUT, runtime, 3)._run(x.numpy())
        except RuntimeError as e:                       # no such device on this computer
            print(runtime, "not available:", str(e).splitlines()[0][:120])
            continue
        worst[runtime] = float(np.abs(got - want).max())
        print(runtime, "largest difference from PyTorch:", f"{worst[runtime]:.1e}", flush=True)
    if not worst or max(worst.values()) > 1e-4:
        raise SystemExit("the exported file does not give the same numbers as PyTorch")
    write_result("features_export.json", {"network": NAME, "revision": REVISION, "licence": "Apache-2.0", "file_sha256": sha(OUT),
                                          "megabytes": round(OUT.stat().st_size / 1e6, 1), "numbers_per_head": int(want.shape[1]),
                                          "largest_difference_from_pytorch": worst})


if __name__ == "__main__":
    main()

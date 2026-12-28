"""Write DINOv2-small as one ONNX file for the second look at heads.

    python -m tools.export_features          ->  models/dinov2_small.onnx and results/features_export.json
    python -m tools.export_features --base   ->  models/dinov2_base.onnx and results/features_export_base.json (fifth version)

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

# name, revision, SHA-256 of model.safetensors as Hugging Face lists it
NETWORKS = {"small": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056", "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"),
            "base": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415", "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841")}


def network(size: str = "small", download: bool | None = None):
    """PyTorch module: pictures (n, 3, 224, 224) -> (n, 768), or (n, 1536) for the larger network. Stops if the file is not the published one."""
    name, revision, want = NETWORKS[size]
    if not ("--download" in sys.argv if download is None else download):
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel
    if (got := sha(hf_hub_download(name, "model.safetensors", revision=revision))) != want:
        raise SystemExit(f"{name}: SHA-256 is {got}, expected {want}")

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = AutoModel.from_pretrained(name, revision=revision, attn_implementation="eager").eval()

        def forward(self, x):
            h = self.body(pixel_values=x).last_hidden_state
            return torch.nn.functional.normalize(torch.cat([h[:, 0], h[:, 1:].mean(1)], -1), dim=-1)
    return Net().eval()


def make(size: str, download: bool | None = None) -> dict:
    """Writes the ONNX file, compares it with PyTorch and returns what is known about it."""
    import torch
    torch.set_num_threads(2)
    net, out = network(size, download), MODELS / f"dinov2_{size}.onnx"
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(1, 3, CUT_PX, CUT_PX)).astype(np.float32))
    MODELS.mkdir(exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(net, (x,), str(out), input_names=["pictures"], output_names=["numbers"], opset_version=17, dynamo=False)
        want = net(x).numpy()
    worst = {}
    for runtime in ("onnxruntime-cpu", "openvino-CPU", "openvino-GPU.0"):
        try:
            got = Features(out, runtime, 2)._run(x.numpy())
        except RuntimeError as e:                       # no such device on this computer
            print(runtime, "not available:", str(e).splitlines()[0][:120])
            continue
        worst[runtime] = float(np.abs(got - want).max())
        print(runtime, "largest difference from PyTorch:", f"{worst[runtime]:.1e}", flush=True)
    if not worst or max(worst.values()) > 1e-4:
        raise SystemExit("the exported file does not give the same numbers as PyTorch")
    return {"network": NETWORKS[size][0], "revision": NETWORKS[size][1], "licence": "Apache-2.0", "file_sha256": sha(out), "megabytes": round(out.stat().st_size / 1e6, 1),
            "numbers_per_head": int(want.shape[1]), "largest_difference_from_pytorch": worst}


def main() -> None:
    size = "base" if "--base" in sys.argv else "small"
    write_result("features_export.json" if size == "small" else "features_export_base.json", make(size))


if __name__ == "__main__":
    main()

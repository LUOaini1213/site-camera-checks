# The networks trained here

`python -m tools.get_models` copies these files into `models/` and fetches the two published networks beside them. Checksums are in [files.json](files.json).

| File | Size | What it is | Trained on |
|---|---|---|---|
| `ppe2.onnx` | 10.8 MB | the detector: YOLO11n at 1280 x 736, twelve classes. Used by versions 2 to 5 | 800 pictures of Construction-PPE (CC BY 4.0) and 100 frames of three London films by Acabashi (CC BY-SA 4.0), from the start weights of Ultralytics |
| `headcheck_5.json` | 63 kB | the second step of version 5: two linear classifiers on the 1,536 numbers of DINOv2-base, with their limits | heads from Construction-PPE, from Open Images photos (CC BY 2.0) and from the films of all tests up to the fourth |
| `headcheck_4.json` | 16 kB | the second step of version 4: one linear classifier on the 768 numbers of DINOv2-small | the same without the films of the fourth test |

- **Licence:** AGPL-3.0, like the rest of the repository. The detector was trained from the weights of Ultralytics, which have that licence. The files contain no pictures. Authors of all pictures and films are named in [ATTRIBUTION.md](../ATTRIBUTION.md).
- **`ppe2.onnx` is not byte for byte the tested file.** Its notes named a folder on the author's computer; that line was shortened and the date removed. The network itself is the same: `network_sha256` in `files.json` is the checksum of the network without its notes, and `python -m tools.get_models --check` accepts both files.
- **Not here because of its size:** DINOv2-base, 346 MB, Apache-2.0, from [Hugging Face](https://huggingface.co/facebook/dinov2-base), revision `f9e44c81`. The script checks the SHA-256 `d73036b5...0c3aa0841`, writes it as an ONNX file and compares the numbers with PyTorch.
- **Not here because its maker publishes it:** YOLO11n-pose, 6 MB, AGPL-3.0, from the [release page of Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.3.0), handled in the same way.
- **What it cannot do** is in the [README](../README.md).

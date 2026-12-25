"""Are there validation pictures that nearly repeat a training picture?

    python -m tools.check_split

Every picture is reduced to 256 yes/no answers ("is this patch brighter than its left neighbour?"). Two
pictures of the same scene differ in few answers, unrelated ones in about half. Writes results/split_check.json.
"""
from __future__ import annotations

import cv2
import numpy as np

from sitecam.paths import PPE
from tools.common import write_result

NEAR = 40       # answers out of 256; the next closest pair in this dataset differs in 71


def fingerprint(grey: np.ndarray) -> np.ndarray:
    g = cv2.resize(grey, (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()


def nearest(val: np.ndarray, train: np.ndarray) -> np.ndarray:
    return (val[:, None] != train[None]).sum(2).min(1)


def main() -> None:
    def read(split: str) -> np.ndarray:
        return np.array([fingerprint(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8))
                         for p in sorted((PPE / "images" / split).glob("*"))])
    d = np.sort(nearest(read("val"), read("train")))
    write_result("split_check.json", {"validation_pictures": len(d), "near_repeats": int((d < NEAR).sum()),
                                      "limit": NEAR, "ten_smallest_differences_of_256": d[:10].tolist()})


if __name__ == "__main__":
    main()

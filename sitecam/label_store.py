"""Labels on disk: one small JSON file per frame, written in one step so a crash cannot leave half a file."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import FRAME_H, FRAME_W

CLASSES = ("person", "helmet", "no_helmet", "vest", "no_vest", "ignore")
HEAD, BODY = ("helmet", "no_helmet"), ("vest", "no_vest")


class LabelError(ValueError):
    pass


def check(label: dict) -> dict:
    """Return a clean copy or raise LabelError. Boxes are pixels of the 1920x1080 frame."""
    boxes, people = [], set()
    for b in label.get("boxes", []):
        x1, y1, x2, y2 = (round(float(v), 1) for v in b["box"])
        if b["cls"] not in CLASSES:
            raise LabelError(f"unknown class {b['cls']}")
        if not (0 <= x1 < x2 <= FRAME_W and 0 <= y1 < y2 <= FRAME_H):
            raise LabelError(f"box outside the picture or empty: {b['box']}")
        boxes.append({"id": int(b["id"]), "cls": b["cls"], "box": [x1, y1, x2, y2], "person": b.get("person")})
        if b["cls"] == "person":
            people.add(int(b["id"]))
            if b.get("who") is not None:            # number of this person over all frames, only in the tests that count people
                boxes[-1]["who"] = int(b["who"])
    if len({b["id"] for b in boxes}) != len(boxes):
        raise LabelError("two boxes have the same id")
    for part in (HEAD, BODY):
        owners = [b["person"] for b in boxes if b["cls"] in part and b["person"] is not None]
        if len(owners) != len(set(owners)):
            raise LabelError(f"one person has two boxes of {part}")
    for b in boxes:
        if b["cls"] in HEAD + BODY:
            if b["person"] is not None and b["person"] not in people:
                raise LabelError("box linked to a person that is not there")
        else:
            b["person"] = None
    clean = {"boxes": boxes, "done": bool(label.get("done")), "unusable": bool(label.get("unusable")), "seconds": round(max(float(label.get("seconds", 0)), 0), 1)}
    return clean | ({"why": str(label["why"])} if label.get("why") else {})             # why a picture is unusable, only in the test of the fifth version


class LabelStore:
    def __init__(self, folder: Path | str, frames: list[dict]):
        """frames: rows of data/frames_manifest.json in display order, reserves last."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.frames = frames

    def _path(self, name: str) -> Path:
        if name not in {f["name"] for f in self.frames}:
            raise KeyError(name)
        return self.folder / f"{name}.json"

    def load(self, name: str) -> dict:
        p = self._path(name)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"boxes": [], "done": False, "unusable": False, "seconds": 0}

    def save(self, name: str, label: dict) -> dict:
        p = self._path(name)
        clean = check(label) | {"frame": name,
                                "saved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(clean, indent=1) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, p)
        return clean

    def active(self) -> list[dict]:
        """The frames to label now: the main ones, plus one reserve for each frame marked unusable."""
        main = [f for f in self.frames if not f["reserve"]]
        spare = [f for f in self.frames if f["reserve"]]
        out, need = list(main), sum(self.load(f["name"])["unusable"] for f in main)
        for f in spare:
            if need <= 0:
                break
            out.append(f)
            need -= 0 if self.load(f["name"])["unusable"] else 1
        return out

    def progress(self) -> list[dict]:
        out = []
        for f in self.active():
            lab = self.load(f["name"])
            state = "unusable" if lab["unusable"] else "done" if lab["done"] else "draft" if lab["boxes"] else "todo"
            out.append({"name": f["name"], "state": state, "boxes": len(lab["boxes"]), "seconds": lab["seconds"]})
        return out

    def usable(self) -> list[tuple[dict, dict]]:
        """(frame row, label) of every frame to score that has a file and is not marked unusable, finished or not."""
        return [(f, self.load(f["name"])) for f in self.active()
                if self._path(f["name"]).exists() and not self.load(f["name"])["unusable"]]

    def finished(self) -> list[tuple[dict, dict]]:
        """(frame row, label) of every usable frame that was completed."""
        rows = [(f, self.load(f["name"])) for f in self.active()]
        return [(f, lab) for f, lab in rows if lab["done"] and not lab["unusable"]]

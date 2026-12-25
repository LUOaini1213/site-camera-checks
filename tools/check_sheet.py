"""One picture with every "no helmet" head of the drafts, numbered, for a quick check by the author.

    python -m tools.check_sheet          # var/draft/check_sheet.jpg and data/labels/check_sheet.json (number -> frame and box)
    python -m tools.check_sheet 2        # the same for the second test: check_sheet_2
    python -m tools.check_sheet 3a       # test A: one picture (the largest head) of every person without a hard hat; also 3b and 3c
"""
from __future__ import annotations

import json
import sys

from PIL import Image, ImageDraw

from sitecam.label_store import LabelStore
from sitecam.paths import FRAMES, LABELS, VAR
from tools.common import manifest, tag
from tools.draft_labels import DRAFTS, font

COLUMNS, TILE, GAP = 5, 300, 8


def largest_per_person(found: list[dict]) -> list[dict]:
    """One head for every person number, the tallest; a head without a number stays."""
    best = {}
    for i, h in enumerate(found):
        key = h.get("who", f"head {i}")
        if key not in best or h["box"][3] - h["box"][1] > best[key]["box"][3] - best[key]["box"][1]:
            best[key] = h
    return list(best.values())


def main() -> None:
    k = sys.argv[1] if len(sys.argv) > 1 else 1
    k = int(k) if str(k).isdigit() else k
    store, found = LabelStore(DRAFTS, manifest(k)), []
    for f in store.active():
        label = store.load(f["name"])
        if not label["unusable"]:
            who = {b["id"]: b.get("who") for b in label["boxes"]}
            found += [{"frame": f["name"], "id": b["id"], "box": b["box"]} | ({"who": who[b["person"]]} if who.get(b["person"]) is not None else {})
                      for b in label["boxes"] if b["cls"] == "no_helmet"]
    if k == "3a":
        found = largest_per_person(found)
    lines = -(-len(found) // COLUMNS)
    sheet = Image.new("RGB", (COLUMNS * (TILE + GAP) + GAP, lines * (TILE + GAP) + GAP), "white")
    for i, h in enumerate(found):
        im = Image.open(FRAMES / f"{h['frame']}.jpg").convert("RGB")
        x1, y1, x2, y2 = h["box"]
        side = max(x2 - x1, y2 - y1) * 2.4
        left, top = (x1 + x2) / 2 - side / 2, y1 - side * .18
        tile = im.crop(tuple(round(v) for v in (left, top, left + side, top + side))).resize((TILE, TILE), Image.LANCZOS)
        d, z = ImageDraw.Draw(tile), TILE / side
        d.rectangle([(x1 - left) * z, (y1 - top) * z, (x2 - left) * z, (y2 - top) * z], outline="#ff3b3b", width=2)
        d.rectangle([0, 0, 58, 42], fill="black")
        d.text((29, 21), str(i + 1), fill="white", font=font(32), anchor="mm")
        sheet.paste(tile, (GAP + i % COLUMNS * (TILE + GAP), GAP + i // COLUMNS * (TILE + GAP)))
    out = VAR / "draft" / f"check_sheet{tag(k)}.jpg"
    sheet.save(out, quality=90)
    (LABELS / f"check_sheet{tag(k)}.json").write_text(json.dumps({i + 1: h for i, h in enumerate(found)}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(found), "heads ->", out, sheet.size)


if __name__ == "__main__":
    main()

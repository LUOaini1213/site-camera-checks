"""One picture with every "no helmet" head of the drafts, numbered, for a quick check by the author.

    python -m tools.check_sheet          # var/draft/check_sheet.jpg and data/labels/check_sheet.json (number -> frame and box)
    python -m tools.check_sheet 2        # the same for the second test: check_sheet_2
    python -m tools.check_sheet 3a       # test A: one picture (the largest head) of every person without a hard hat; also 3b and 3c
    python -m tools.check_sheet 4        # test of the fourth version: every such person of every film once, on at most two sheets
    python -m tools.check_sheet 5        # the same for the test of the fifth version

In rounds 4 and 5 the JSON file also lists all heads of each person, because the answer to one picture counts for all of them. Only frames that will be
scored are used, and only people tall enough to be scored.
"""
from __future__ import annotations

import json
import sys

from PIL import Image, ImageDraw

from sitecam.boxes import height
from sitecam.config import MIN_PERSON_PX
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


def people_of_round_4(frames: list[tuple[dict, dict]]) -> list[dict]:
    """The largest bare head of every (film, number), with the list of all bare heads of that person."""
    out: dict[tuple, dict] = {}
    for row, label in frames:
        people = {b["id"]: b for b in label["boxes"] if b["cls"] == "person"}
        for b in label["boxes"]:
            if b["cls"] == "no_helmet" and b["person"] in people:
                who, tall = people[b["person"]].get("who"), height(people[b["person"]]["box"]) >= MIN_PERSON_PX
                p = out.setdefault((row["film"], who), {"film": row["film"], "who": who, "frame": None, "heads": []})
                p["heads"].append({"frame": row["name"], "id": b["id"], "box": b["box"]})
                if tall and (p["frame"] is None or height(b["box"]) > height(p["box"])):
                    p |= {"frame": row["name"], "id": b["id"], "box": b["box"]}
    return [p for p in out.values() if p["frame"]]


def unchanged(found: list[dict], k: int = 4) -> None:
    """Once the author has answered, the list may not change under the answer: tools/eval_fourth.py would take heads as seen that nobody looked at."""
    answer, stored = LABELS / f"author_check_{k}.json", LABELS / f"check_sheet_{k}.json"
    if answer.exists() and not (stored.exists() and json.loads(stored.read_text(encoding="utf-8")) == numbered(found)):
        raise SystemExit("the labels have changed since the author's answer. A new sheet needs a new answer: remove data/labels/" + answer.name + " first")


def round_4(k: int = 4) -> None:
    from tools import eval_fifth, eval_fourth
    program = {4: eval_fourth, 5: eval_fifth}[k]
    frames, _, missing = program.frames_to_score(manifest(k), eval_fifth.finished if k == 5 else eval_fourth.label_or_none)
    if missing:
        raise SystemExit("\n".join(missing))
    found, columns = people_of_round_4(frames), 6
    unchanged(found, k)
    page = max(30, -(-len(found) // 2))
    for i in range(0, len(found), page):
        out = VAR / "draft" / f"check_sheet_{k}_{i // page + 1}.jpg"
        picture(found[i:i + page], columns, i + 1).save(out, quality=90)
        print("sheet:", out.relative_to(VAR.parent))
    write_list(k, found)
    print(len(found), "people,", sum(len(p["heads"]) for p in found), "heads")


def numbered(found: list[dict]) -> dict[str, dict]:
    return {str(i + 1): h for i, h in enumerate(found)}


def write_list(k, found: list[dict]) -> None:
    (LABELS / f"check_sheet{tag(k)}.json").write_text(json.dumps(numbered(found), indent=1) + "\n", encoding="utf-8", newline="\n")


def picture(found: list[dict], columns: int = COLUMNS, first: int = 1) -> Image.Image:
    """The heads in a grid, numbered from `first`."""
    lines = -(-len(found) // columns)
    sheet = Image.new("RGB", (columns * (TILE + GAP) + GAP, lines * (TILE + GAP) + GAP), "white")
    for i, h in enumerate(found):
        im = Image.open(FRAMES / f"{h['frame']}.jpg").convert("RGB")
        x1, y1, x2, y2 = h["box"]
        side = max(x2 - x1, y2 - y1) * 2.4
        left, top = (x1 + x2) / 2 - side / 2, y1 - side * .18
        tile = im.crop(tuple(round(v) for v in (left, top, left + side, top + side))).resize((TILE, TILE), Image.LANCZOS)
        d, z = ImageDraw.Draw(tile), TILE / side
        d.rectangle([(x1 - left) * z, (y1 - top) * z, (x2 - left) * z, (y2 - top) * z], outline="#ff3b3b", width=2)
        d.rectangle([0, 0, 58, 42], fill="black")
        d.text((29, 21), str(i + first), fill="white", font=font(32), anchor="mm")
        sheet.paste(tile, (GAP + i % columns * (TILE + GAP), GAP + i // columns * (TILE + GAP)))
    return sheet


def main() -> None:
    k = sys.argv[1] if len(sys.argv) > 1 else 1
    if str(k) in ("4", "5"):
        return round_4(int(k))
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
    sheet = picture(found)
    out = VAR / "draft" / f"check_sheet{tag(k)}.jpg"
    sheet.save(out, quality=90)
    write_list(k, found)
    print(len(found), "heads ->", out, sheet.size)


if __name__ == "__main__":
    main()

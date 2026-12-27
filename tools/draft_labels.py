"""Pictures and files for drafting labels by eye, without any detector.

    python -m tools.draft_labels grid m16_0202                 # var/draft/m16_0202_grid.jpg: the frame with a pixel grid
    python -m tools.draft_labels crops m16_0202 "[[1446,273,1620,892]]"   # each rough person box enlarged, with pixel scales
    python -m tools.draft_labels save m16_0202 draft.json      # check and store in data/labels/ai_draft/
    python -m tools.draft_labels overlay m16_0202              # var/draft/m16_0202_overlay.jpg: the stored draft drawn on the frame
    python -m tools.draft_labels start all                     # put the drafts on the labelling page; never replaces a file that is there

All coordinates are pixels of the 1920 x 1080 frame. A draft is {"unusable": false, "people": [{"box": [x1,y1,x2,y2],
"head": "helmet" | "no_helmet" | null, "head_box": [...] | null, "body": "vest" | "no_vest" | null, "body_box": [...] | null}],
"ignore": [[x1,y1,x2,y2]]}. null means "cannot tell". The tested model is never loaded here.
In the Malta frames (test A) every person also gets "who": a number for the same person in all frames of both films, going by clothing,
build and place; the same number when in doubt. In the photos of test C only the main person is drawn. In the test of the fifth version a draft also says
"done": true when the picture is finished, and "why" if it is unusable (docs/labelling_rules_5.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sitecam.label_store import LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, VAR
from tools.common import manifest, tag

OUT, DRAFTS = VAR / "draft", LABELS / "ai_draft"
COLOUR = {"person": "#3aa0ff", "helmet": "#17c964", "no_helmet": "#ff3b3b", "vest": "#ffb020", "no_vest": "#c050ff", "ignore": "#bbbbbb"}


def font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def store() -> LabelStore:
    rows = [r for k in (1, 2, "3a", "3b", "3c", 4, 5) if (DATA / f"frames_manifest{tag(k)}.json").exists() for r in manifest(k)]
    return LabelStore(DRAFTS, rows)


def scaled(im: Image.Image, box: list[float], zoom: float, step: int) -> Image.Image:
    """The part `box` of the frame enlarged by `zoom`, with a line and a number every `step` frame pixels."""
    x1, y1, x2, y2 = (int(v) for v in box)
    out = im.crop((x1, y1, x2, y2)).resize((round((x2 - x1) * zoom), round((y2 - y1) * zoom)), Image.LANCZOS)
    pad = 34
    sheet = Image.new("RGB", (out.width + pad, out.height + 16), "white")
    sheet.paste(out, (pad, 16))
    d, f = ImageDraw.Draw(sheet, "RGBA"), font(12)
    for x in range(-(-x1 // step) * step, x2 + 1, step):
        px = pad + (x - x1) * zoom
        d.line((px, 12, px, sheet.height), fill=(255, 255, 255, 70))
        d.text((px, 0), str(x), fill="black", font=f, anchor="ma")
    for y in range(-(-y1 // step) * step, y2 + 1, step):
        py = 16 + (y - y1) * zoom
        d.line((pad - 4, py, sheet.width, py), fill=(255, 255, 255, 70))
        d.text((pad - 5, py), str(y), fill="black", font=f, anchor="rm")
    return sheet


def grid(name: str) -> Path:
    im = Image.open(FRAMES / f"{name}.jpg").convert("RGB")
    p = OUT / f"{name}_grid.jpg"
    scaled(im, [0, 0, im.width, im.height], 0.8, 100).save(p, quality=88)
    return p


def crops(name: str, boxes: list[list[float]]) -> list[Path]:
    """Sheets with up to four people each; every person is about 620 px tall."""
    im = Image.open(FRAMES / f"{name}.jpg").convert("RGB")
    tiles = []
    for n, (x1, y1, x2, y2) in enumerate(boxes, 1):
        mx, my = max(14, (x2 - x1) * .2), max(14, (y2 - y1) * .12)
        b = [max(0, x1 - mx), max(0, y1 - my), min(im.width, x2 + mx), min(im.height, y2 + my)]
        zoom = min(620 / (b[3] - b[1]), 520 / (b[2] - b[0]), 6)
        t = scaled(im, b, zoom, 10 if zoom > 3 else 20 if zoom > 1.4 else 50)
        ImageDraw.Draw(t).text((40, 20), f"P{n}", fill="yellow", font=font(26), stroke_width=2, stroke_fill="black")
        tiles.append(t)
    made = []
    for k in range(0, len(tiles), 4):
        row = tiles[k:k + 4]
        s = Image.new("RGB", (sum(t.width for t in row) + 10 * (len(row) - 1), max(t.height for t in row)), "#333333")
        x = 0
        for t in row:
            s.paste(t, (x, 0))
            x += t.width + 10
        p = OUT / f"{name}_crops{k // 4 + 1}.jpg"
        s.save(p, quality=90)
        made.append(p)
    return made


def to_label(draft: dict) -> dict:
    boxes = []

    def add(cls, box, person=None):
        x1, y1, x2, y2 = (float(v) for v in box)
        boxes.append({"id": len(boxes) + 1, "cls": cls, "person": person,
                      "box": [max(0, x1), max(0, y1), min(1920, x2), min(1080, y2)]})
        return boxes[-1]["id"]

    for p in draft.get("people", []):
        owner = add("person", p["box"])
        if p.get("who") is not None:
            boxes[-1]["who"] = int(p["who"])
        for part in ("head", "body"):
            if p.get(part):
                if not p.get(f"{part}_box"):
                    raise SystemExit(f"{part} is {p[part]} but {part}_box is missing")
                add(p[part], p[f"{part}_box"], owner)
    for b in draft.get("ignore", []):
        add("ignore", b)
    return {"boxes": boxes, "done": bool(draft.get("done")), "unusable": bool(draft.get("unusable")), "seconds": 0} | ({"why": draft["why"]} if draft.get("why") else {})


def overlay(name: str, folder: Path = DRAFTS) -> Path:
    im = Image.open(FRAMES / f"{name}.jpg").convert("RGB")
    d = ImageDraw.Draw(im)
    for b in json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))["boxes"]:
        d.rectangle(b["box"], outline=COLOUR[b["cls"]], width=3)
        if b["cls"] == "person":
            d.text((b["box"][0] + 3, b["box"][3] - 26), f"#{b['id']}", fill="white", font=font(22), stroke_width=2, stroke_fill="black")
    p = OUT / f"{name}_overlay.jpg"
    im.resize((1440, 810), Image.LANCZOS).save(p, quality=88)
    return p


def start(drafts: Path = DRAFTS, hand: Path = LABELS / "hand") -> int:
    """Copy every draft for which the author has no file yet. All stay unfinished until the author confirms them. The fifth version's test has no such page: its labels are
    finished by the labeller."""
    hand.mkdir(parents=True, exist_ok=True)
    fifth = {r["name"] for r in manifest(5)} if (DATA / "frames_manifest_5.json").exists() else set()
    new = [p for p in sorted(drafts.glob("*.json")) if not (hand / p.name).exists() and p.stem not in fifth]
    for p in new:
        label = json.loads(p.read_text(encoding="utf-8"))
        if label["done"]:
            raise SystemExit(f"{p.name} is marked done; a draft must not be")
        (hand / p.name).write_bytes(p.read_bytes())
    return len(new)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    what, name = sys.argv[1:3]
    if what == "grid":
        print(grid(name))
    elif what == "crops":
        print(*crops(name, json.loads(sys.argv[3])), sep="\n")
    elif what == "save":
        label = store().save(name, to_label(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))))
        print(name, "saved:", len(label["boxes"]), "boxes")
    elif what == "overlay":
        print(overlay(name))
    elif what == "start":
        print(start(), "drafts put on the labelling page")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

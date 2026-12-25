"""Fetch the photos of test C (docs/design.md): adults with a cloth head covering, from Wikimedia Commons.

    python -m tools.fetch_commons              # says what would be fetched and downloads nothing
    python -m tools.fetch_commons list         # names, authors and licences of the candidates (a few API questions)
    python -m tools.fetch_commons previews     # small previews of the candidates for the sheets (about 10 MB)
    python -m tools.fetch_commons chosen       # the chosen photos, up to 1280 px wide (about 15 MB), and the frame list of test C

`list` puts the candidates in a random order (fixed seed). A person or an AI assistant then goes through the sheets in that order and
writes the numbers that do not fit into data/commons_review.json. The first ones left are the test, at most one per uploader.
"""
from __future__ import annotations

import html
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

from sitecam.config import FRAME_H, FRAME_W
from sitecam.paths import DATA, FRAMES, RAW
from tools.common import no_address, sha
from tools.fetch_data import AGENT

API = "https://commons.wikimedia.org/w/api.php"
SEED = 20261227
# group -> (photos wanted, candidates to look at, categories). Named after garments or building work, never after a religion or a people.
GROUPS = {"turban": (25, 60, ["Men wearing turbans"]),
          "headscarf": (10, 30, ["Women wearing headscarves"]),
          "keffiyeh": (10, 30, ["Men wearing keffiyeh"]),
          "building work": (15, 120, ["Construction workers in Cameroon", "Construction workers in Ethiopia", "Construction workers in Uganda",
                                      "Construction workers in Nigeria"])}
FREE = re.compile(r"^(CC0|Public domain|CC BY(-SA)? [1-4]\.[05])", re.I)
FOLDER, LIST, REVIEW, OUT = RAW / "commons", DATA / "commons_candidates.json", DATA / "commons_review.json", DATA / "frames_manifest_3c.json"
WIDE, SMALL, MIN_SIDE = (1280, 960, 500), 330, 600      # widths that Commons keeps ready; asking for others is refused


def ask(**question) -> dict:
    return json.loads(get(API + "?" + urllib.parse.urlencode({"action": "query", "format": "json", "formatversion": 2} | question)))


def get(url: str) -> bytes:
    """One request; waits and tries again when the server is busy or asks to slow down."""
    for wait in (10, 30, 60, 90, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                return r.read()
        except OSError as e:
            if not wait or getattr(e, "code", 0) in (400, 403, 404):
                raise
            print(f"{e}; waiting {wait} s", flush=True)
            time.sleep(wait)
    raise AssertionError


def plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text or "")).split())


def candidate(page: dict, group: str) -> dict | None:
    """One row of the list, or None if the file is no usable photo under a free licence with a named author."""
    if not page.get("imageinfo"):
        return None
    i = page["imageinfo"][0]
    meta = {k: plain(v["value"]) if isinstance(v.get("value"), str) else "" for k, v in i.get("extmetadata", {}).items()}
    licence, author = meta.get("LicenseShortName", ""), meta.get("Artist", "")
    if i.get("mime") != "image/jpeg" or min(i["width"], i["height"]) < MIN_SIDE or not FREE.match(licence) or not author:
        return None
    return {"title": page["title"], "group": group, "author": no_address(author[:200]), "uploader": i["user"], "licence": licence,
            "licence_url": meta.get("LicenseUrl", ""), "page": i["descriptionurl"], "width": i["width"], "height": i["height"], "preview": i["thumburl"]}


def members(category: str) -> list[dict]:
    """All files of a category with size, author and licence."""
    out, more = [], {}
    while True:
        r = ask(generator="categorymembers", gcmtitle=f"Category:{category}", gcmtype="file", gcmlimit=50, prop="imageinfo",
                iiprop="url|size|mime|user|extmetadata", iiurlwidth=SMALL, iiextmetadatafilter="Artist|LicenseShortName|LicenseUrl", **more)
        out += r.get("query", {}).get("pages", [])
        if "continue" not in r:
            return out
        more = r["continue"]
        time.sleep(5)


def pick(found: dict[str, list[dict]], seed: int = SEED) -> list[dict]:
    """Candidates in random order, one per uploader first, as many as will be looked at."""
    rng, out, titles = random.Random(seed), [], set()
    for group, rows in found.items():
        rows = sorted((r for r in rows if r["title"] not in titles), key=lambda r: r["title"])
        rng.shuffle(rows)
        first, later, seen = [], [], set()
        for r in rows:
            (later if r["uploader"] in seen else first).append(r)
            seen.add(r["uploader"])
        rows = (first + later)[:GROUPS[group][1]]
        titles |= {r["title"] for r in rows}
        out += rows
    return [r | {"number": n} for n, r in enumerate(out, 1)]


def without(rows: list[dict], refused: set[int]) -> list[dict]:
    """The candidates that are left. The titles of the others name people and their religion, and nobody needs them here."""
    return [r for r in rows if r["number"] not in refused]


def choose(rows: list[dict], refused: set[int]) -> list[dict]:
    """The first photos of every group that were not refused; what a group lacks is filled up from the others in order."""
    left = without(rows, refused)
    got = [r for g, (n, *_rest) in GROUPS.items() for r in [r for r in left if r["group"] == g][:n]]
    need = sum(n for n, *_rest in GROUPS.values()) - len(got)
    return sorted(got + [r for r in left if r not in got][:max(need, 0)], key=lambda r: r["number"])


def as_frame(img: np.ndarray) -> np.ndarray:
    """The photo in the middle of a grey 1920 x 1080 picture, so that the labelling tools can be used as they are."""
    s = min(FRAME_W / img.shape[1], FRAME_H / img.shape[0], 1.0)
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.full((FRAME_H, FRAME_W, 3), 114, np.uint8)
    y, x = (FRAME_H - img.shape[0]) // 2, (FRAME_W - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def save_list(rows: list[dict]) -> None:
    """Drop refused candidates from the list; their numbers and the reasons stay in the review."""
    d = json.loads(LIST.read_text(encoding="utf-8"))
    note = "Refused candidates are not listed; see commons_review.json for their numbers. Titles are the words of the uploaders."
    LIST.write_text(json.dumps(d | {"note": note, "candidates": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def load() -> list[dict]:
    return json.loads(LIST.read_text(encoding="utf-8"))["candidates"]


def fetch_list() -> None:
    if LIST.exists():
        raise SystemExit(f"{LIST.name} exists; the order is fixed")
    found = {g: [c for name in cats for p in members(name) if (c := candidate(p, g))] for g, (_n, _look, cats) in GROUPS.items()}
    rows = pick(found)
    LIST.write_text(json.dumps({"seed": SEED, "usable_files": {g: len(v) for g, v in found.items()}, "candidates": rows}, indent=1,
                               ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(len(rows), "candidates from", {g: len(v) for g, v in found.items()})


def fetch_previews() -> None:
    (FOLDER / "previews").mkdir(parents=True, exist_ok=True)
    for r in load():
        p = FOLDER / "previews" / f"{r['number']:03d}.jpg"
        if not p.exists():
            p.write_bytes(get(r["preview"]))
            time.sleep(.5)
    print(len(load()), "previews")


def fetch_chosen() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists; the photos are fixed")
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    refused = {int(n) for n in review["refused"]}
    (FOLDER / "chosen").mkdir(parents=True, exist_ok=True)
    chosen, rows, url = choose(load(), refused), [], {}
    todo = [r for r in chosen if not (FOLDER / "chosen" / f"{r['number']:03d}.jpg").exists()]
    for width in WIDE:
        group = [r for r in todo if next(w for w in WIDE if w < r["width"]) == width]
        for k in range(0, len(group), 40):
            pages = ask(titles="|".join(r["title"] for r in group[k:k + 40]), prop="imageinfo", iiprop="url", iiurlwidth=width)["query"]["pages"]
            url |= {p["title"]: p["imageinfo"][0]["thumburl"] for p in pages}
    for r in chosen:
        p = FOLDER / "chosen" / f"{r['number']:03d}.jpg"
        if not p.exists():
            p.write_bytes(get(url[r["title"]]))
            time.sleep(2)
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        name = f"c_{r['number']:03d}"
        cv2.imencode(".jpg", as_frame(img), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(FRAMES / f"{name}.jpg"))
        rows.append({"name": name, "film": "photo", "second": r["number"], "drawn_from": r["group"], "reserve": False,
                     "sha256": sha(FRAMES / f"{name}.jpg"), "photo_sha256": sha(p)} |
                    {k: r[k] for k in ("title", "author", "uploader", "licence", "licence_url", "page")})
    OUT.write_text(json.dumps({"test": "C", "seed": SEED, "frames": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    save_list(without(load(), refused))
    print(len(rows), "photos,", sum((FOLDER / "chosen" / f"{r['name'][2:]}.jpg").stat().st_size for r in rows) // 10**6, "MB,",
          len({r["uploader"] for r in rows}), "uploaders")


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"list": fetch_list, "previews": fetch_previews, "chosen": fetch_chosen}
    if step not in steps:
        for g, (n, look, cats) in GROUPS.items():
            print(f"{g}: {n} photos from up to {look} candidates in {', '.join(cats)}")
        print("nothing was downloaded; name a step: " + ", ".join(steps))
        return
    steps[step]()


if __name__ == "__main__":
    main()

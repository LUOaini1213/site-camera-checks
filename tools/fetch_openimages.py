"""Fetch the Open Images V7 pictures for the third version (docs/design.md, "Training pictures").

    python -m tools.fetch_openimages              # says what each step would transfer and downloads nothing
    python -m tools.fetch_openimages labels       # reads the 2.7 GB label file without saving it, draws the pictures
    python -m tools.fetch_openimages credits      # reads the 2.7 GB author file without saving it, keeps the drawn rows
    python -m tools.fetch_openimages pictures     # downloads the drawn pictures (about 0.4 GB)
    python -m tools.fetch_openimages used         # after the heads were looked at: writes into the credit list what was used

The pictures go to data/raw/openimages/ (git-ignored). The credit list with author, licence and page of every picture is
data/openimages_credits.csv. A picture without a readable credit line or under another licence than CC BY 2.0 is left out.
The public copy of the dataset holds only the pictures with labelled boxes. The others come from the address on Flickr that the
author file names (640 pixels wide or high). A picture that its author has taken down since is not there any more and is left out.
"""
from __future__ import annotations

import csv
import http.client
import io
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from sitecam.paths import DATA, RAW
from tools.common import no_address
from tools.fetch_data import AGENT

BASE = "https://storage.googleapis.com/openimages"
CLASS_FILE = f"{BASE}/v7/oidv7-class-descriptions.csv"
LABEL_FILE = f"{BASE}/v7/oidv7-train-annotations-human-imagelabels.csv"
AUTHOR_FILE = f"{BASE}/v6/oidv6-train-images-with-labels-with-rotation.csv"
PICTURE = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
SEED = 20261227
HARD_HAT = "hard hat"
WANTED = {HARD_HAT: 500, "turban": 400, "bandana": 150, "baseball cap": 150, "knit cap": 150, "beanie": 150}
CHILD = ("child", "toddler", "baby", "boy", "girl", "kindergarten", "child model", "child actor", "flower girl", "school uniform", "boy scouts of america")
LICENCE = "https://creativecommons.org/licenses/by/2.0/"
FOLDER, DRAWN, CREDITS = RAW / "openimages", DATA / "openimages_drawn.json", DATA / "openimages_credits.csv"
FIELDS = ["picture", "label", "author", "author_page", "title", "page", "licence", "small_copy"]
MAX_BYTES = 450_000_000


def stream(url: str, tries: int = 20, size: int = 1 << 22) -> Iterator[bytes]:
    """The file in pieces, continued from the same byte after a broken connection. Nothing is written to disk."""
    done, failed = 0, 0
    while True:
        try:
            req = urllib.request.Request(url, headers=AGENT | ({"Range": f"bytes={done}-"} if done else {}))
            with urllib.request.urlopen(req, timeout=60) as r:
                if done and r.status != 206:
                    raise SystemExit("the server cannot continue a broken download")
                left = int(r.headers["Content-Length"] or 0)             # some small files come without their size
                while b := r.read(size):
                    done, left, failed = done + len(b), left - len(b), 0
                    yield b
            if left <= 0:
                return
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                raise SystemExit(f"not there: {url}") from e
        except (OSError, http.client.HTTPException):
            pass
        failed += 1
        if failed > tries:
            raise SystemExit(f"gave up after {tries} tries at byte {done}")
        time.sleep(min(failed, 10))


def whole_lines(pieces: Iterator[bytes]) -> Iterator[bytes]:
    """The same bytes, cut so that every piece ends with the end of a line."""
    rest = b""
    for p in pieces:
        head, sep, tail = (rest + p).rpartition(b"\n")
        rest = tail
        if sep:
            yield head + sep
    if rest:
        yield rest + b"\n"


def class_ids(text: str) -> dict[str, list[str]]:
    """Codes of the wanted and the child classes by their name; stops if a wanted one is not there."""
    names = {}
    for code, name in list(csv.reader(io.StringIO(text)))[1:]:
        names.setdefault(name.strip().lower(), []).append(code)
    missing = [n for n in WANTED if n not in names]
    if missing:
        raise SystemExit(f"Open Images has no class named {missing}")
    return {n: names[n] for n in (*WANTED, *CHILD) if n in names}


def positives(pieces: Iterator[bytes], codes: dict[str, list[str]]) -> dict[str, set[str]]:
    """Pictures for which a person confirmed the class (confidence 1)."""
    name_of = {c.encode(): n for n, cs in codes.items() for c in cs}
    find = re.compile(rb"^([0-9a-f]{16}),[^,\n]*,(" + b"|".join(re.escape(c) for c in name_of) + rb"),1(?:\.0)?\r?$", re.M)
    out = {n: set() for n in codes}
    for p in whole_lines(pieces):
        for picture, code in find.findall(p):
            out[name_of[code]].add(picture.decode())
    return out


def draw(found: dict[str, set[str]], seed: int = SEED) -> list[dict]:
    """The wanted number per class at random. Left out: pictures with a child label, and pictures with both a hard hat
    and a cloth covering, because their label does not say which head is which."""
    rng = random.Random(seed)
    child = set().union(*(found.get(n, set()) for n in CHILD))
    cloth = set().union(*(found[n] for n in WANTED if n != HARD_HAT))
    taken, out = set(), []
    for name, n in WANTED.items():
        pool = sorted(found[name] - child - (cloth if name == HARD_HAT else found[HARD_HAT]) - taken)
        rng.shuffle(pool)
        taken |= set(pool[:n])
        out += [{"picture": p, "label": name} for p in sorted(pool[:n])]
    return out


def credit_rows(pieces: Iterator[bytes], drawn: dict[str, str]) -> list[dict]:
    """Author, page and licence of the drawn pictures; other licences and unreadable lines are left out."""
    wanted, out = {p.encode(): p for p in drawn}, []
    for piece in whole_lines(pieces):
        for line in piece.split(b"\n"):
            p = wanted.get(line[:16])
            if p is None:
                continue
            row = next(csv.reader([line.decode("utf-8").rstrip("\r")]))
            if len(row) == 12 and row[4] == LICENCE and row[6].strip() and row[3].startswith("https://"):
                out.append(dict(zip(FIELDS, (p, drawn[p], no_address(row[6]), row[5], no_address(row[7]), row[3], row[4], row[10]))))
    return sorted(out, key=lambda r: r["picture"])


def fetch_labels() -> None:
    if DRAWN.exists():
        raise SystemExit(f"{DRAWN.name} exists; the draw is fixed")
    codes = class_ids(b"".join(stream(CLASS_FILE)).decode("utf-8"))
    found = positives(progress(stream(LABEL_FILE)), codes)
    rows = draw(found)
    note = {"source": LABEL_FILE, "seed": SEED, "class_codes": codes, "pictures_with_the_label": {n: len(v) for n, v in found.items()},
            "drawn": {n: sum(r["label"] == n for r in rows) for n in WANTED}, "pictures": {r["picture"]: r["label"] for r in rows}}
    DRAWN.write_text(json.dumps(note, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(note["pictures_with_the_label"], note["drawn"], sep="\n")


def fetch_credits() -> None:
    drawn = json.loads(DRAWN.read_text(encoding="utf-8"))["pictures"]
    rows = credit_rows(progress(stream(AUTHOR_FILE)), drawn)
    with CREDITS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} of {len(drawn)} drawn pictures have a readable credit under CC BY 2.0")


def progress(pieces: Iterator[bytes]) -> Iterator[bytes]:
    n, t = 0, time.time()
    for i, p in enumerate(pieces):
        n += len(p)
        if i % 50 == 0:
            print(f"{n / 1e9:.2f} GB read, {n / 1e6 / max(time.time() - t, .1):.0f} MB/s", flush=True)
        yield p


def fetch_pictures() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(CREDITS.open(encoding="utf-8")))
    todo = [r for r in rows if not (FOLDER / f"{r['picture']}.jpg").exists()]
    have = sum(p.stat().st_size for p in FOLDER.glob("*.jpg"))

    def one(row: dict) -> int:
        nonlocal have
        p, data = row["picture"], b""
        if have > MAX_BYTES:
            return 0
        for url in (PICTURE.format(p), row["small_copy"]):
            try:
                data = data or b"".join(stream(url, tries=2)) if url.startswith("https://") else data
            except SystemExit:
                pass
        if data[:2] != b"\xff\xd8":                  # not a JPEG: gone, or a "not available" picture
            return -1
        (FOLDER / f"{p}.part").write_bytes(data)
        (FOLDER / f"{p}.part").replace(FOLDER / f"{p}.jpg")
        have += len(data)
        return 1
    with ThreadPoolExecutor(20) as pool:
        got = list(pool.map(one, todo))
    print(f"{sum(g == 1 for g in got)} fetched, {sum(g == -1 for g in got)} not there any more, {sum(g == 0 for g in got)} not fetched because of the "
          f"size limit; {have / 1e6:.0f} MB in {FOLDER.name}")


def usage(rows: list[dict], there: set[str], kept: set[str]) -> list[dict]:
    """The credit list with a last column: was this picture used for training?"""
    return [r | {"used": "training" if r["picture"] in kept else "no, no usable head" if r["picture"] in there else "no, not there any more"} for r in rows]


def mark_used() -> None:
    from tools.found_heads import reviewed
    rows = list(csv.DictReader(CREDITS.open(encoding="utf-8")))
    rows = usage(rows, {p.stem for p in FOLDER.glob("*.jpg")}, {h["picture"] for h in reviewed()})
    with CREDITS.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, [*FIELDS, "used"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print({u: sum(r["used"] == u for r in rows) for u in sorted({r["used"] for r in rows})})


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    steps = {"labels": fetch_labels, "credits": fetch_credits, "pictures": fetch_pictures, "used": mark_used}
    if step not in steps:
        for u in (CLASS_FILE, LABEL_FILE, AUTHOR_FILE):
            with urllib.request.urlopen(urllib.request.Request(u, headers=AGENT, method="HEAD"), timeout=30) as r:
                print(f"{int(r.headers['Content-Length']) / 1e6:8.1f} MB  read, not saved: {u}")
        print(f"about {sum(WANTED.values()) * .27:.0f} MB  saved: {sum(WANTED.values())} pictures, {PICTURE.format('<picture>')}")
        print("nothing was downloaded; name a step: " + ", ".join(steps))
        return
    steps[step]()


if __name__ == "__main__":
    main()

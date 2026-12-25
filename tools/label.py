"""Page for checking and correcting the labels of the test frames.

    python -m tools.label

Opens http://127.0.0.1:8901 in the browser (or the next free port). Every change is saved at once to data/labels/hand/, so the page
can be closed at any time and continued later. No model output is loaded or shown.
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import webbrowser
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from sitecam.api import guard
from sitecam.label_store import LabelError, LabelStore
from sitecam.paths import DATA, FRAMES, LABELS, ROOT

NOTES = LABELS / "ai_draft_notes.json"          # what the drafting pass was not sure about, shown beside the picture


def create_app(store: LabelStore, frames_dir: Path, notes: dict[str, list[str]] | None = None) -> FastAPI:
    app = FastAPI(title="Label frames", docs_url=None, redoc_url=None)
    guard(app)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (ROOT / "web" / "label.html").read_text(encoding="utf-8")

    @app.get("/rules.json")
    def rules() -> FileResponse:
        return FileResponse(ROOT / "web" / "rules.json", media_type="application/json")

    @app.get("/api/frames")
    def frames() -> list[dict]:
        return store.progress()

    @app.get("/frames/{name}.jpg")
    def picture(name: str) -> FileResponse:
        if name not in {f["name"] for f in store.frames}:
            raise HTTPException(404, "no such frame")
        return FileResponse(frames_dir / f"{name}.jpg", media_type="image/jpeg")

    @app.get("/api/labels/{name}")
    def load(name: str) -> dict:
        try:
            return store.load(name) | {"notes": (notes or {}).get(name, [])}
        except KeyError:
            raise HTTPException(404, "no such frame") from None

    @app.put("/api/labels/{name}")
    def save(name: str, label: dict) -> dict:
        try:
            return store.save(name, label)
        except KeyError:
            raise HTTPException(404, "no such frame") from None
        except (LabelError, TypeError, ValueError) as e:
            raise HTTPException(422, str(e)) from None

    return app


def free_port(first: int) -> int:
    """The first port from `first` on that nobody else on this computer uses."""
    for port in range(first, first + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("no free port found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8901)
    ap.add_argument("--out", type=Path, default=LABELS / "hand", help="folder for the label files")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    rows = json.loads((DATA / "frames_manifest.json").read_text(encoding="utf-8"))["frames"]
    missing = [r["name"] for r in rows if not (FRAMES / f"{r['name']}.jpg").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} pictures are missing. Run first: python -m tools.pick_frames --extract")
    notes = json.loads(NOTES.read_text(encoding="utf-8")) if NOTES.exists() else {}
    import uvicorn
    port = free_port(a.port)
    url = f"http://127.0.0.1:{port}"
    print(f"Labelling page: {url}   (labels go to {a.out}; stop with Ctrl+C)")
    if not a.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(LabelStore(a.out, rows), FRAMES, notes), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()

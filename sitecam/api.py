"""Web page and HTTP interface for the event record (FastAPI)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, ConfigDict

from .events import EventStore
from .paths import ROOT

LOCAL_HOSTS = {"127.0.0.1", "localhost", "testserver"}


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["confirmed", "false_alarm"] | None
    note: str = ""


def guard(app: FastAPI) -> None:
    """Refuse requests that a foreign web page could make a visitor's browser send, and add safe headers."""
    @app.middleware("http")
    async def check(request: Request, call_next):
        if request.url.hostname not in LOCAL_HOSTS:
            return Response("unknown host", 400)
        origin = request.headers.get("origin")
        if request.method != "GET" and origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return Response("cross-site request refused", 403)
        r = await call_next(request)
        r.headers.setdefault("X-Content-Type-Options", "nosniff")
        r.headers.setdefault("X-Frame-Options", "DENY")
        r.headers.setdefault("Referrer-Policy", "no-referrer")
        r.headers.setdefault("Cache-Control", "no-store")
        return r


def create_app(store: EventStore, status=lambda: {}) -> FastAPI:
    """status: function that returns the state of the stream reader for the page header."""
    app = FastAPI(title="Site camera checks", docs_url="/docs", redoc_url=None)
    guard(app)

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (ROOT / "web" / "events.html").read_text(encoding="utf-8")

    @app.get("/api/status")
    def get_status() -> dict:
        return {"events": store.summary(), "stream": status()}

    @app.get("/api/events")
    def events(verdict: Literal["open", "confirmed", "false_alarm"] | None = None,
               missing: Literal["helmet", "vest"] | None = None, limit: int = 200) -> list[dict]:
        return store.list(verdict, missing, max(1, min(limit, 1000)))

    @app.post("/api/events/{event_id}/review")
    def review(event_id: int, body: Review) -> dict:
        if not store.review(event_id, body.verdict, body.note):
            raise HTTPException(404, "no such event")
        return store.summary()

    @app.get("/api/events.csv")
    def export() -> Response:
        # the byte-order mark makes Excel read the file as UTF-8
        return Response("\ufeff" + store.to_csv(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="inspection_record.csv"'})

    @app.get("/pictures/{name}")
    def picture(name: str) -> FileResponse:
        p = (store.pictures / Path(name).name)
        if not p.is_file():
            raise HTTPException(404, "no such picture")
        return FileResponse(p, media_type="image/jpeg")

    return app

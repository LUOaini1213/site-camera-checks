"""Event record: one SQLite file plus one blurred picture per event."""
from __future__ import annotations

import csv
import io
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

VERDICTS = ("confirmed", "false_alarm")
FIELDS = ["id", "time_utc", "source", "stream_seconds", "missing", "missing_since_seconds", "person",
          "frames_seen_missing", "score", "picture", "verdict", "reviewed_utc", "note", "run"]


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class EventStore:
    def __init__(self, folder: Path | str):
        self.folder = Path(folder)
        self.pictures = self.folder / "pictures"
        self.pictures.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.folder / "events.sqlite", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, time_utc TEXT NOT NULL, source TEXT NOT NULL, stream_seconds REAL NOT NULL,
            missing TEXT NOT NULL, missing_since_seconds REAL NOT NULL, person TEXT NOT NULL,
            frames_seen_missing INTEGER NOT NULL, score REAL NOT NULL, picture TEXT NOT NULL,
            verdict TEXT CHECK (verdict IN ('confirmed', 'false_alarm')), reviewed_utc TEXT,
            note TEXT NOT NULL DEFAULT '', run TEXT NOT NULL)""")
        self._db.commit()

    def add(self, *, source: str, stream_seconds: float, missing: str, missing_since_seconds: float, person: str,
            frames_seen_missing: int, score: float, jpeg: bytes, run: str, time_utc: str | None = None) -> int:
        """The picture must already be blurred; this class never sees the original."""
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events (time_utc, source, stream_seconds, missing, missing_since_seconds, person,"
                " frames_seen_missing, score, picture, run) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time_utc or now_utc(), source, round(stream_seconds, 2), missing, round(missing_since_seconds, 2),
                 person, frames_seen_missing, round(score, 3), "", run))
            name = f"event_{cur.lastrowid:06d}.jpg"
            (self.pictures / name).write_bytes(jpeg)
            self._db.execute("UPDATE events SET picture = ? WHERE id = ?", (name, cur.lastrowid))
            self._db.commit()
            return cur.lastrowid

    def review(self, event_id: int, verdict: str | None, note: str = "") -> bool:
        """Set or clear (None) the reviewer's decision. False if there is no such event."""
        if verdict is not None and verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS} or null")
        with self._lock:
            cur = self._db.execute("UPDATE events SET verdict = ?, reviewed_utc = ?, note = ? WHERE id = ?",
                                   (verdict, now_utc() if verdict else None, note[:500], event_id))
            self._db.commit()
            return cur.rowcount == 1

    def list(self, verdict: str | None = None, missing: str | None = None, limit: int = 500) -> list[dict]:
        """Newest first. verdict="open" gives the ones nobody has looked at."""
        where, args = [], []
        if verdict == "open":
            where.append("verdict IS NULL")
        elif verdict:
            where.append("verdict = ?"), args.append(verdict)
        if missing:
            where.append("missing = ?"), args.append(missing)
        sql = "SELECT * FROM events" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id DESC LIMIT ?"
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, (*args, limit))]

    def summary(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT COALESCE(verdict, 'open') v, COUNT(*) n FROM events GROUP BY v")
            return {"open": 0, "confirmed": 0, "false_alarm": 0} | {r["v"]: r["n"] for r in rows}

    def to_csv(self) -> str:
        """Inspection record, oldest first. Text a spreadsheet could run as a formula is quoted."""
        buf = io.StringIO()
        w = csv.DictWriter(buf, FIELDS, lineterminator="\r\n")
        w.writeheader()
        for r in reversed(self.list(limit=1_000_000)):
            w.writerow({k: safe_cell(r[k]) for k in FIELDS})
        return buf.getvalue()

    def close(self) -> None:
        self._db.close()


def safe_cell(v):
    return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v

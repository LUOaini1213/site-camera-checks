import csv
import io

import pytest
from fastapi.testclient import TestClient

from sitecam.api import create_app
from sitecam.events import FIELDS, EventStore, safe_cell


@pytest.fixture
def store(tmp_path):
    s = EventStore(tmp_path)
    for i, kind in enumerate(["helmet", "vest", "helmet"]):
        s.add(source="film 16", stream_seconds=10.0 + i, missing=kind, missing_since_seconds=7.0 + i, person=f"s0-{i}",
              frames_seen_missing=16, score=.75, jpeg=b"\xff\xd8pic", run="test", time_utc=f"2026-01-01T00:00:0{i}Z")
    return s


@pytest.fixture
def web(store):
    return TestClient(create_app(store, lambda: {"connected": True}))


def test_list_newest_first_and_filters(web):
    assert [e["id"] for e in web.get("/api/events").json()] == [3, 2, 1]
    assert [e["id"] for e in web.get("/api/events?missing=vest").json()] == [2]
    assert len(web.get("/api/events?limit=1").json()) == 1
    assert web.get("/api/events?verdict=maybe").status_code == 422


def test_confirm_reject_and_take_back(web):
    assert web.post("/api/events/1/review", json={"verdict": "confirmed"}).json() == {"open": 2, "confirmed": 1, "false_alarm": 0}
    web.post("/api/events/2/review", json={"verdict": "false_alarm", "note": "jacket on a post"})
    assert [e["id"] for e in web.get("/api/events?verdict=open").json()] == [3]
    e = web.get("/api/events?verdict=false_alarm").json()[0]
    assert e["note"] == "jacket on a post" and e["reviewed_utc"]
    web.post("/api/events/1/review", json={"verdict": None})
    assert web.get("/api/status").json()["events"] == {"open": 2, "confirmed": 0, "false_alarm": 1}
    assert web.get("/api/events?verdict=open").json()[1]["reviewed_utc"] is None


def test_bad_reviews(web, store):
    assert web.post("/api/events/99/review", json={"verdict": "confirmed"}).status_code == 404
    assert web.post("/api/events/1/review", json={"verdict": "sure"}).status_code == 422
    assert web.post("/api/events/1/review", json={"verdict": "confirmed"}, headers={"Origin": "http://evil.example"}).status_code == 403
    assert web.get("/api/events", headers={"Host": "evil.example"}).status_code == 400
    with pytest.raises(ValueError):
        store.review(1, "sure")


def test_csv_record(web):
    web.post("/api/events/1/review", json={"verdict": "false_alarm", "note": "=1+1"})
    r = web.get("/api/events.csv")
    assert r.content.startswith(b"\xef\xbb\xbf") and "attachment" in r.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert list(rows[0]) == FIELDS and [x["id"] for x in rows] == ["1", "2", "3"]
    assert rows[0]["verdict"] == "false_alarm" and rows[0]["note"] == "'=1+1" and rows[1]["verdict"] == ""
    assert rows[0]["stream_seconds"] == "10.0" and rows[0]["missing_since_seconds"] == "7.0"
    assert safe_cell("-5") == "'-5" and safe_cell(-5) == -5 and safe_cell("ok") == "ok"


def test_pictures_stay_inside_their_folder(web, store):
    assert web.get("/pictures/event_000001.jpg").content == b"\xff\xd8pic"
    assert web.get("/pictures/..%2Fevents.sqlite").status_code == 404
    assert web.get("/pictures/none.jpg").status_code == 404


def test_page_and_status(web):
    r = web.get("/")
    assert "Site camera checks" in r.text and r.headers["x-frame-options"] == "DENY"
    assert web.get("/api/status").json()["stream"] == {"connected": True}


def test_events_survive_a_restart(store):
    store.close()
    assert len(EventStore(store.folder).list()) == 3

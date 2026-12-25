"""Drawing the frames and pictures of the third version, on made-up input. Nothing is downloaded."""
import json

import numpy as np
import pytest

from sitecam.paths import DATA
from tools import fetch_commons, fetch_openimages as oi
from tools.common import MAIL, manifest, no_address
from tools.draw_frames_3 import FPS, draw_a, draw_b, in_fade, usable_seconds


# ---- fades
def film(kind: str) -> np.ndarray:
    """10 seconds of a small grey film: scene one, a change in the middle, scene two."""
    rng = np.random.default_rng(0)
    one, two = rng.integers(0, 255, (2, 54, 96)).astype(float)
    n, mid = 10 * FPS, 5 * FPS
    share = {"fade": lambda i: np.clip((i - mid + 5) / 10, 0, 1), "cut": lambda i: float(i >= mid), "still": lambda i: 0.0}[kind]
    return np.array([(1 - share(i)) * one + share(i) * two for i in range(n)]).astype(np.uint8)


def test_a_fade_is_found_and_a_hard_cut_or_a_still_picture_is_not():
    f = in_fade(film("fade"))
    assert f[21:29].all() and not f[:16].any() and not f[34:].any()
    assert not in_fade(film("still")).any()
    # around a hard cut one of the two outer pictures equals the middle one: half the change, not a small rest
    assert not in_fade(film("cut")).any()


def test_only_full_seconds_outside_fades_are_used():
    fade = np.zeros(10 * FPS, bool)
    fade[3 * FPS] = True
    assert usable_seconds(fade, 1) == [0, 1, 2, 4, 5, 6, 7, 8, 9] and usable_seconds(fade, 3) == [0, 6, 9]


# ---- frames
def test_draw_a_takes_everything_in_order():
    rows = draw_a({"m2": [0, 3], "m1": [6]})
    assert [r["name"] for r in rows] == ["m1_0006", "m2_0000", "m2_0003"] and not any(r["reserve"] for r in rows)


def test_draw_b_is_random_fixed_and_spread_out():
    pool = {"x": list(range(400)), "y": list(range(300))}
    a = draw_b(pool)
    assert a == draw_b(pool) != draw_b(pool, seed=1) and len(a) == 115
    assert [r["reserve"] for r in a] == [False] * 100 + [True] * 15
    for f in pool:
        s = sorted(r["second"] for r in a if r["film"] == f)
        assert len(s) > 30 and min(y - x for x, y in zip(s, s[1:])) >= 3
    with pytest.raises(ValueError):
        draw_b({"x": list(range(100))})


def test_the_lists_in_the_repository_follow_the_design():
    a, b = manifest("3a"), manifest("3b")
    assert all(r["second"] % 3 == 0 for r in a) and {r["film"] for r in a} == {"malta1", "malta2"}
    assert sum(not r["reserve"] for r in b) == 100 and len(b) == 115 and {r["film"] for r in b} == {"35a", "35b"}
    assert all(len(r["sha256"]) == 64 for r in a + b)


# ---- Open Images
CODES = "LabelName,DisplayName\n" + "".join(f"/m/{i},{n}\n" for i, n in enumerate([*oi.WANTED, "Child"]))


def test_codes_come_from_the_class_file():
    c = oi.class_ids(CODES)
    assert c["hard hat"] == ["/m/0"] and c["child"] == ["/m/6"] and "boy" not in c
    with pytest.raises(SystemExit):
        oi.class_ids("LabelName,DisplayName\n/m/0,Hard hat\n")


def test_only_confirmed_labels_count_and_pieces_may_break_a_line():
    text = b"ImageID,Source,LabelName,Confidence\n" + b"".join(
        b"%016x,verification,%s,%s\n" % r for r in [(1, b"/m/0", b"1.0"), (2, b"/m/0", b"0.0"), (3, b"/m/1", b"1"), (4, b"/m/11", b"1.0")])
    for cut in (10, 60, 95):
        got = oi.positives(iter([text[:cut], text[cut:]]), {"hard hat": ["/m/0"], "turban": ["/m/1"]})
        assert got == {"hard hat": {f"{1:016x}"}, "turban": {f"{3:016x}"}}


def test_children_and_mixed_pictures_are_left_out_of_the_draw():
    found = {n: set() for n in oi.WANTED} | {"hard hat": {"a", "b", "c"}, "turban": {"c", "d", "e"}, "beanie": {"d", "f"}, "child": {"b", "e"}}
    rows = oi.draw(found)
    assert {(r["picture"], r["label"]) for r in rows} == {("a", "hard hat"), ("d", "turban"), ("f", "beanie")}


def test_the_draw_stops_at_the_wanted_number():
    found = {n: {f"{n}{i}" for i in range(1000)} for n in oi.WANTED}
    rows = oi.draw(found)
    assert {n: sum(r["label"] == n for r in rows) for n in oi.WANTED} == oi.WANTED and rows == oi.draw(found) != oi.draw(found, seed=1)


def test_a_picture_without_credit_or_with_another_licence_is_left_out():
    ids = [f"{i:016x}" for i in range(4)]
    line = '{},train,u,https://flickr.example/1,{},https://flickr.example/p,{},"A, title",1,x,t,0.0\n'
    text = "head\n" + line.format(ids[0], oi.LICENCE, "Ann") + line.format(ids[1], "https://creativecommons.org/licenses/by-nc/2.0/", "Bob") + \
        line.format(ids[2], oi.LICENCE, "") + line.format("f" * 16, oi.LICENCE, "Eve")
    rows = oi.credit_rows(iter([text.encode()]), dict.fromkeys(ids, "turban"))
    assert [(r["picture"], r["author"], r["title"], r["label"]) for r in rows] == [(ids[0], "Ann", "A, title", "turban")]


def test_addresses_in_names_and_titles_are_masked():
    pic = f"{7:016x}"
    line = f'{pic},train,u,https://flickr.example/1,{oi.LICENCE},https://flickr.example/p,Ann ann.lee+x@mail.example.org,"write to a_b@example.com, please",1,x,t,0.0\n'
    row = oi.credit_rows(iter([line.encode()]), {pic: "turban"})[0]
    assert row["author"] == "Ann [e-mail address removed]" and row["title"] == "write to [e-mail address removed], please"
    assert fetch_commons.candidate(page(meta={"Artist": "Bo (bo@x.example)"}), "turban")["author"] == "Bo ([e-mail address removed])"
    assert no_address("on Flickr as @bo, 3 @ 5 euros") == "on Flickr as @bo, 3 @ 5 euros"


def test_no_address_is_in_the_data_files():
    for f in [*DATA.glob("*.csv"), *DATA.glob("*.json"), *(DATA / "labels").glob("*.json")]:
        assert not MAIL.search(f.read_text(encoding="utf-8")), f.name


def test_a_broken_download_goes_on_at_the_same_byte():
    import http.server
    import threading
    data, asked = bytes(range(256)) * 40, []

    class Half(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            asked.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:] if start else data[:3000])        # the first answer breaks off early

        def log_message(self, *_):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Half)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert b"".join(oi.stream(f"http://127.0.0.1:{server.server_port}/x", size=1000)) == data
    finally:
        server.shutdown()
        server.server_close()
    assert asked == [0, 3000]


def test_every_drawn_picture_has_a_credit_line():
    import csv
    drawn = json.loads((DATA / "openimages_drawn.json").read_text(encoding="utf-8"))["pictures"]
    rows = list(csv.DictReader((DATA / "openimages_credits.csv").open(encoding="utf-8")))
    assert {r["picture"] for r in rows} == set(drawn) and all(r["author"] and r["licence"] == oi.LICENCE for r in rows)
    count = json.loads((DATA / "rival_pictures.json").read_text(encoding="utf-8"))["open_images_pictures"]
    assert sum(r["used"] == "training" for r in rows) == count


def test_the_credit_list_says_what_was_used():
    rows = oi.usage([{"picture": p} for p in "abc"], {"a", "b"}, {"a"})
    assert [r["used"] for r in rows] == ["training", "no, no usable head", "no, not there any more"]


# ---- Commons
def page(**change):
    info = {"mime": "image/jpeg", "width": 2000, "height": 1500, "user": "u", "descriptionurl": "p", "thumburl": "t",
            "extmetadata": {"Artist": {"value": "<a href='x'>Ann&amp;Co</a>"}, "LicenseShortName": {"value": "CC BY-SA 4.0"}}}
    meta = change.pop("meta", {})
    info["extmetadata"] |= {k: {"value": v} for k, v in meta.items()}
    return {"title": "File:x.jpg", "imageinfo": [info | change]}


def test_only_free_photos_with_a_named_author_are_candidates():
    c = fetch_commons.candidate(page(), "turban")
    assert (c["author"], c["licence"], c["group"]) == ("Ann&Co", "CC BY-SA 4.0", "turban")
    for bad in (page(mime="image/png"), page(height=500), page(meta={"LicenseShortName": "GFDL"}), page(meta={"Artist": ""}),
                page(meta={"LicenseShortName": "CC BY-NC 2.0"}), {"title": "File:gone.jpg"}):
        assert fetch_commons.candidate(bad, "turban") is None


def test_every_uploader_comes_once_before_anyone_comes_twice():
    rows = [{"title": f"{i}", "uploader": "many" if i < 50 else f"u{i}", "group": "turban"} for i in range(70)]
    got = fetch_commons.pick({"turban": rows})
    assert len(got) == 60 and len({r["uploader"] for r in got[:21]}) == 21 and [r["number"] for r in got] == list(range(1, 61))


def test_refused_photos_are_replaced_by_the_next_ones():
    rows = [{"title": f"{g}{i}", "uploader": f"{g}{i}", "group": g} for g in fetch_commons.GROUPS for i in range(29)]
    rows = [r | {"number": n} for n, r in enumerate(rows, 1)]
    got = fetch_commons.choose(rows, {1, 2})
    assert len(got) == 60 and got[0]["number"] == 3 and sum(r["group"] == "turban" for r in got) == 25
    # only 9 turbans left: the other groups fill up
    got = fetch_commons.choose(rows, set(range(1, 21)))
    assert len(got) == 60 and sum(r["group"] == "turban" for r in got) == 9


def test_refused_photos_are_not_listed_and_the_choice_stays_the_same():
    left = json.loads((DATA / "commons_candidates.json").read_text(encoding="utf-8"))["candidates"]
    refused = {int(n) for n in json.loads((DATA / "commons_review.json").read_text(encoding="utf-8"))["refused"]}
    assert not refused & {r["number"] for r in left}
    assert [r["number"] for r in fetch_commons.choose(left, refused)] == [r["second"] for r in manifest("3c")]


def test_a_photo_becomes_a_full_size_frame():
    f = fetch_commons.as_frame(np.zeros((1600, 1200, 3), np.uint8))
    assert f.shape == (1080, 1920, 3) and (f[:, 555:1365] == 0).all() and (f[:, :550] == 114).all()

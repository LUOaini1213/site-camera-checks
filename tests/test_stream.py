"""The reader against a fake camera and a fake clock, so nothing really waits."""
import threading

from sitecam.stream import WAITS, StreamReader


class FakeWorld:
    """script: for each open() either None (refused) or the number of pictures before the stream breaks.
    slow: numbers of the pictures that take 5 seconds although the read reports success."""

    def __init__(self, script, slow=()):
        self.slow = slow
        self.script, self.now, self.slept, self.released, self.n = list(script), 0.0, [], 0, 0
        self.reader = None

    def clock(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s

    def open(self, url):
        self.now += 1.0                       # an attempt takes one second
        if not self.script:
            self.reader._stop.set()
            return None
        n = self.script.pop(0)
        return None if n is None else FakeCapture(self, n)


class FakeCapture:
    def __init__(self, world, n):
        self.w, self.n = world, n

    def read(self):
        self.w.now += 0.25
        if self.n == 0:
            return False, None
        self.n -= 1
        self.w.n += 1
        if self.w.n in self.w.slow:
            self.w.now += 5
        return True, self.w.n

    def release(self):
        self.w.released += 1


def play(script, slow=()):
    w = FakeWorld(script, slow)
    r = w.reader = StreamReader("rtsp://x", opener=w.open, clock=w.clock, sleep=w.sleep)
    r.run()
    return w, r


def test_reconnects_after_a_drop_and_times_it():
    w, r = play([2, None, None, 3])
    # opened at 1.0; pictures at 1.25, 1.5; break noticed at 1.75; attempts end at 2.75 (refused, wait .5),
    # 4.25 (refused, wait 1.0) and 6.25 (works); first new picture at 6.5
    o = r.outages[0]
    assert (o.last_frame, o.noticed, o.back, o.attempts) == (1.5, 1.75, 6.5, 3)
    assert r.report()[0]["seconds_without_picture"] == 5.0
    assert r.session == 1 and w.slept[:2] == [0.5, 1.0]


def test_pause_grows_and_then_stays():
    w, r = play([1] + [None] * 6 + [1])
    assert w.slept[:6] == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]
    assert WAITS[-1] == 4.0


def test_stream_that_opens_but_gives_no_picture_is_one_drop():
    w, r = play([1, 0, 0, 2])
    assert len(r.outages) == 2                # the second one is the end of the script
    assert r.outages[0].attempts == 3 and r.session == 1


def test_every_capture_is_released_and_state_shows_the_loss():
    w, r = play([1, 1, 1])
    assert w.released == 3 and r.connected is False and r.session == 2


def test_a_read_that_hangs_and_then_reports_success_is_a_drop():
    # OpenCV does this when the picture freezes: 5 s of nothing, then an old picture and "success"
    w, r = play([10, 2], slow=[3])
    o = r.outages[0]
    assert (o.last_frame, o.noticed) == (1.5, 6.75) and o.back == 8.0 and r.session == 1
    assert w.released == 2


def test_connected_follows_the_age_of_the_last_picture():
    now = [0.0]
    r = StreamReader("rtsp://x", clock=lambda: now[0])
    assert not r.connected
    r._last_ok = 0.0
    now[0] = 1.9
    assert r.connected
    now[0] = 2.0
    assert not r.connected


def test_camera_not_there_at_the_start_is_not_a_drop():
    w, r = play([None, None, 1])
    assert r.session == 0 and len(r.outages) == 1 and r.outages[0].last_frame > 0


def test_frames_gives_the_newest_picture_once_and_not_too_often():
    r = StreamReader("rtsp://x", fps=5)
    got = []

    def take():
        for t, frame, session in r.frames(wait_s=0.01):
            got.append((t, frame))
            if len(got) == 3:
                r._stop.set()

    th = threading.Thread(target=take)
    th.start()
    for i in range(2000):                     # 25 pictures per second, in clock units of the pictures
        if r._stop.is_set():
            break
        with r._new:
            r._slot = (i * 0.04, i, 0)
            r._new.notify_all()
        r._sleep(0.04)
    th.join(5)
    t = [a for a, _ in got]
    assert len(got) == 3 and all(b - a >= 0.19 for a, b in zip(t, t[1:]))   # at most 5 per second

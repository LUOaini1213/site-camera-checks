from sitecam.associate import MISSING, OK, UNKNOWN
from sitecam.rules import HoldRule, TimerRule


def play(rule, states, start=0.0, step=0.5, track="a"):
    """states: one letter per half second; m missing, o wearing it, ? unknown. Returns alert times."""
    code = {"m": MISSING, "o": OK, "?": UNKNOWN}
    out = []
    for i, s in enumerate(states):
        a = rule.update(start + i * step, track, "helmet", code[s])
        if a:
            out.append((a.ts, a.start, a.frames))
    return out


def test_alerts_once_after_three_seconds():
    assert play(HoldRule(), "mmmmmm") == []                       # 0.0 to 2.5 s
    assert play(HoldRule(), "mmmmmmm") == [(3.0, 0.0, 7)]         # exactly 3.0 s
    assert len(play(HoldRule(), "m" * 200)) == 1                  # stays silent afterwards


def test_seeing_the_helmet_once_starts_over():
    assert play(HoldRule(), "mmmmmommmmmm") == []                 # new run starts at 3.0, ends at 5.5
    assert play(HoldRule(), "mmmmmommmmmmm") == [(6.0, 3.0, 7)]


def test_unknown_frames_bridge_one_second_but_not_more():
    assert play(HoldRule(), "mmm?mmm") == [(3.0, 0.0, 6)]         # gap of 1.0 s between sightings
    assert play(HoldRule(), "mmm??mm") == []                      # gap of 1.5 s: new run at 2.5
    assert play(HoldRule(), "??????????") == []


def test_same_person_can_alert_again_only_after_ten_seconds_with_it():
    r = HoldRule()
    # alert at 3.0; helmet on from 3.5 to 13.5 (21 frames, 10.0 s); then missing again
    assert [t for t, *_ in play(r, "m" * 7 + "o" * 21 + "m" * 7)] == [3.0, 17.0]
    r = HoldRule()
    assert [t for t, *_ in play(r, "m" * 7 + "o" * 20 + "m" * 9)] == [3.0]   # 9.5 s is not enough


def test_people_and_items_are_separate():
    r = HoldRule()
    for i in range(7):
        a = r.update(i * .5, "a", "helmet", MISSING)
        b = r.update(i * .5, "b", "helmet", MISSING if i > 0 else UNKNOWN)
        c = r.update(i * .5, "a", "vest", OK)
    assert a and a.track == "a" and not b and not c


def test_reset_forgets_everybody():
    r = HoldRule()
    play(r, "mmmmmm")
    r.reset()
    assert play(r, "m", start=3.0) == []


def test_timer_rule():
    r = TimerRule(10)
    t = [i for i in range(25) if r.update(float(i), i >= 2)]
    assert t == [2, 12, 22]
    assert TimerRule().update(0.0, False) is False

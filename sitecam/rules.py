"""When does a missing helmet or vest become an alert?

HoldRule  the rule the system uses: one alert per tracked person after several seconds in a row
VoteRule  the same for the second look at heads: the majority of a few judgements
TimerRule the simple method it is compared with: no tracking, at most one alert per camera per period
"""
from __future__ import annotations

from dataclasses import dataclass

from .associate import MISSING, OK
from .config import HOLD_S, JUDGE_EVERY_S, MAX_GAP_S, MIN_VOTES, REARM_S, TIMER_S

EPS = 1e-6


@dataclass
class Alert:
    track: str
    kind: str
    start: float
    ts: float
    frames: int


@dataclass
class _Run:
    start: float = 0.0
    last: float | None = None      # last time it was seen missing
    frames: int = 0
    ok_since: float | None = None
    alerted: bool = False


class HoldRule:
    """One alert per person and item once it has been missing for hold_s without a break.

    - seeing the item once ends the run;
    - "unknown" frames neither count nor end the run, but more than max_gap_s without a frame that
      shows it missing ends the run;
    - the same person can only alert again after being seen with the item for rearm_s.
    """

    def __init__(self, hold_s=HOLD_S, max_gap_s=MAX_GAP_S, rearm_s=REARM_S):
        self.hold_s, self.max_gap_s, self.rearm_s = hold_s, max_gap_s, rearm_s
        self.runs: dict[tuple[str, str], _Run] = {}

    def update(self, ts: float, track: str, kind: str, status: str) -> Alert | None:
        r = self.runs.setdefault((track, kind), _Run())
        if status == MISSING:
            if r.last is None or ts - r.last > self.max_gap_s + EPS:
                r.start, r.frames = ts, 0
            r.last, r.ok_since = ts, None
            r.frames += 1
            if not r.alerted and ts - r.start >= self.hold_s - EPS:
                r.alerted = True
                return Alert(track, kind, r.start, ts, r.frames)
        elif status == OK:
            r.last = None
            if r.ok_since is None:
                r.ok_since = ts
            if r.alerted and ts - r.ok_since >= self.rearm_s - EPS:
                r.alerted = False
        return None

    def reset(self) -> None:
        """Forget everybody (used after the stream was interrupted: track numbers start again)."""
        self.runs.clear()


class VoteRule:
    """For the second look at heads: a few judgements per person, and the majority of the last seconds decides.

    - the first judgement of this person is at least hold_s old;
    - the judgements of the last hold_s seconds number at least min_votes, and more than half of them say "missing";
    - "unknown" is no judgement;
    - the same person can only alert again after rearm_s without such a majority.
    """

    def __init__(self, every_s=JUDGE_EVERY_S, hold_s=HOLD_S, min_votes=MIN_VOTES, rearm_s=REARM_S):
        self.every_s, self.hold_s, self.min_votes, self.rearm_s = every_s, hold_s, min_votes, rearm_s
        self.votes: dict[tuple[str, str], list[tuple[float, str]]] = {}
        self.first: dict[tuple[str, str], float] = {}
        self.majority_at: dict[tuple[str, str], float] = {}      # last time there was a majority, after an alert

    def due(self, ts: float, track: str, kind: str) -> bool:
        """Is it time for the next judgement of this person?"""
        v = self.votes.get((track, kind))
        return not v or ts - v[-1][0] >= self.every_s - EPS

    def update(self, ts: float, track: str, kind: str, status: str) -> Alert | None:
        if status not in (MISSING, OK):
            return None
        key = (track, kind)
        self.first.setdefault(key, ts)
        v = [x for x in self.votes.get(key, []) if ts - x[0] <= self.hold_s + EPS] + [(ts, status)]
        self.votes[key] = v
        missing = [t for t, s in v if s == MISSING]
        if ts - self.first[key] < self.hold_s - EPS or len(v) < self.min_votes or 2 * len(missing) <= len(v):
            return None
        last, self.majority_at[key] = self.majority_at.get(key), ts
        if last is not None and ts - last < self.rearm_s - EPS:
            return None
        return Alert(track, kind, missing[0], ts, len(missing))

    def reset(self) -> None:
        self.votes.clear(), self.first.clear(), self.majority_at.clear()


class TimerRule:
    def __init__(self, period_s=TIMER_S):
        self.period_s, self.last = period_s, None

    def update(self, ts: float, any_missing: bool) -> bool:
        if any_missing and (self.last is None or ts - self.last >= self.period_s - EPS):
            self.last = ts
            return True
        return False

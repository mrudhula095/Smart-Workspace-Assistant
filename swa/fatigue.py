"""Turn a stream of per-frame "probability the eyes are open" into fatigue signals.

Pure Python (no OpenCV / ONNX), so it is unit-tested without a camera or a model.

Signals
  blink         eyes closed for <= 0.5 s, then reopen.
  long closure  eyes closed for > 0.5 s (slow blink / micro-nap).
  microsleep    eyes still closed after 1.5 s -> immediate alert.
  PERCLOS       fraction of the last 60 s spent with eyes closed. It is the classic
                drowsiness measure in driver-monitoring research.
  blink rate    blinks per minute over the last 60 s (about 15-20 is typical; very
                low = staring at the screen, very high = tired eyes).
  fatigue score 0-100 heuristic mix of the above. It is NOT clinically validated.
  reminders     "look_away_20_20_20" every 20 min of continuous presence;
                "take_break" if the score stays drowsy for 5 s; "microsleep".
  away          no face for 20 s counts as a break: the session timer restarts.

Hysteresis: the state flips to "closed" only when p_open < 0.4 and back to "open" only
when p_open > 0.6. Between 0.4 and 0.6 the previous state is kept, so a noisy
classifier hovering around 0.5 does not create fake blinks.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Status:
    present: bool
    eyes_closed: Optional[bool]
    blinks_total: int
    blink_rate_per_min: float
    perclos: float
    long_closures: int
    closed_for_s: float
    fatigue_score: int
    level: str
    session_minutes: float
    reminders: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class FatigueMonitor:
    def __init__(self, window_s=60.0, close_thr=0.4, open_thr=0.6, blink_max_s=0.5,
                 microsleep_s=1.5, away_s=20.0, eye_break_interval_s=1200.0,
                 drowsy_score=65, drowsy_hold_s=5.0, break_cooldown_s=120.0, max_gap_s=0.5):
        self.window_s, self.close_thr, self.open_thr = window_s, close_thr, open_thr
        self.blink_max_s, self.microsleep_s, self.away_s = blink_max_s, microsleep_s, away_s
        self.eye_break_interval_s = eye_break_interval_s
        self.drowsy_score, self.drowsy_hold_s = drowsy_score, drowsy_hold_s
        self.break_cooldown_s, self.max_gap_s = break_cooldown_s, max_gap_s
        self._reset_window()
        self.blinks_total = 0
        self._last_seen: Optional[float] = None
        self._on_break = False
        self._session_start: Optional[float] = None
        self._next_eye_break: Optional[float] = None
        self._last_break_reminder: Optional[float] = None

    # ---- state helpers -------------------------------------------------------
    def _reset_window(self) -> None:
        self._samples: deque = deque()   # (time, 1 if closed else 0)
        self._blinks: deque = deque()    # times of completed blinks
        self._long: deque = deque()      # times of completed long closures
        self._closed: Optional[bool] = None
        self._closed_since: Optional[float] = None
        self._microsleep_alerted = False
        self._drowsy_since: Optional[float] = None

    def _prune(self, t: float) -> None:
        cutoff = t - self.window_s
        for dq in (self._blinks, self._long):
            while dq and dq[0] < cutoff:
                dq.popleft()
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    def _perclos(self) -> float:
        closed_t = total = 0.0
        prev = None
        for t, c in self._samples:
            if prev is not None:
                dt = min(t - prev[0], self.max_gap_s)  # cap gaps (network hiccups)
                total += dt
                closed_t += dt * prev[1]
            prev = (t, c)
        return closed_t / total if total > 0 else 0.0

    def _score(self, t: float, perclos: float, rate: float, span: float) -> int:
        score = min(perclos / 0.20, 1.0) * 50          # up to 50 pts: time spent closed
        long_pts = min(len(self._long) * 15, 30)       # up to 30 pts: long closures
        if self._closed and self._closed_since is not None:
            long_pts = min(long_pts + min((t - self._closed_since) / self.microsleep_s, 1.0) * 30, 30)
        score += long_pts
        if span >= 20:                                 # up to 20 pts: abnormal blink rate
            if rate < 8:
                score += (8 - rate) / 8 * 20
            elif rate > 30:
                score += min((rate - 30) / 15, 1.0) * 20
        return int(round(min(score, 100)))

    def _snapshot(self, t: float, present: bool, reminders: list) -> Status:
        self._prune(t)
        span = (t - self._samples[0][0]) if self._samples else 0.0
        span = min(span, self.window_s)
        rate = len(self._blinks) / span * 60 if span >= 10 else 0.0
        perclos = self._perclos()
        score = self._score(t, perclos, rate, span)
        closed_for = (t - self._closed_since) if (present and self._closed and self._closed_since is not None) else 0.0
        session = (t - self._session_start) / 60 if self._session_start is not None else 0.0
        return Status(present=present, eyes_closed=(self._closed if present else None),
                      blinks_total=self.blinks_total, blink_rate_per_min=round(rate, 1),
                      perclos=round(perclos, 3), long_closures=len(self._long),
                      closed_for_s=round(closed_for, 2), fatigue_score=score,
                      level="alert" if score < 35 else "tired" if score < 65 else "drowsy",
                      session_minutes=round(session, 2), reminders=reminders)

    # ---- public API ----------------------------------------------------------
    def update(self, t: float, p_open: Optional[float]) -> Status:
        """Feed one frame. `t` in seconds (any monotonic clock); `p_open` None = no face."""
        if self._last_seen is not None and not self._on_break and t - self._last_seen >= self.away_s:
            self._on_break = True            # user walked away: that counts as a rest
            self._reset_window()
            self.blinks_total = 0
        if p_open is None:
            return self._snapshot(t, present=False, reminders=[])

        if self._last_seen is None or self._on_break:   # first frame ever, or back from a break
            self._session_start = t
            self._next_eye_break = t + self.eye_break_interval_s
            self._on_break = False
        self._last_seen = t

        # Eye-state machine with hysteresis.
        if self._closed is None:
            self._closed = p_open < 0.5
            self._closed_since = t if self._closed else None
        elif self._closed and p_open > self.open_thr:
            duration = t - self._closed_since
            if duration <= self.blink_max_s:
                self._blinks.append(t)
                self.blinks_total += 1
            else:
                self._long.append(t)
            self._closed, self._closed_since, self._microsleep_alerted = False, None, False
        elif not self._closed and p_open < self.close_thr:
            self._closed, self._closed_since = True, t
        self._samples.append((t, 1 if self._closed else 0))

        status = self._snapshot(t, present=True, reminders=[])
        rem = status.reminders
        if (self._closed and self._closed_since is not None and not self._microsleep_alerted
                and t - self._closed_since >= self.microsleep_s):
            rem.append("microsleep")
            self._microsleep_alerted = True
        if status.fatigue_score >= self.drowsy_score:
            if self._drowsy_since is None:
                self._drowsy_since = t
            elif (t - self._drowsy_since >= self.drowsy_hold_s and
                  (self._last_break_reminder is None or t - self._last_break_reminder >= self.break_cooldown_s)):
                rem.append("take_break")
                self._last_break_reminder = t
        else:
            self._drowsy_since = None
        if self._next_eye_break is not None and t >= self._next_eye_break:
            rem.append("look_away_20_20_20")
            self._next_eye_break = t + self.eye_break_interval_s
        return status

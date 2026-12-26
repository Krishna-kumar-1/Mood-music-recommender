"""Steady answers from a jumpy camera: averages the last moments and refuses to flicker."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

from .engine import Reading
from .moods import FACE_MOODS


@dataclass
class State:
    mood: str = ""  # empty while nobody is in the picture
    share: float = 0.0  # averaged probability of the mood, 0..1
    reason: str = ""
    probs: dict[str, float] = field(default_factory=dict)
    measures: dict[str, float] = field(default_factory=dict)
    seen: float = 0.0  # when a face was last seen (monotonic clock)
    frames: int = 0


class MoodTracker:
    """One per viewer. Safe to update from the video thread and read from the page."""

    def __init__(self, memory: float = 0.7, hold: float = 0.45, forget: float = 2.5):
        self.memory, self.hold, self.forget = memory, hold, forget
        self._lock = threading.Lock()
        self._state = State()
        self._avg: dict[str, float] = {}
        self._last = None
        self._candidate, self._since = "", 0.0

    def update(self, reading: Reading | None, now: float | None = None) -> State:
        now = time.monotonic() if now is None else now
        with self._lock:
            if reading is None:
                if self._state.frames and now - self._state.seen > self.forget:
                    self._state, self._avg, self._last = State(), {}, None
                return self._copy()
            keep = 0.0 if self._last is None else math.exp(-max(now - self._last, 0) / self.memory)
            self._last = now
            votes = dict.fromkeys((*FACE_MOODS, reading.mood), 0.0) | reading.probs
            if reading.pose:  # a pose is certain about itself, the face only adds colour
                votes = {k: 0.15 * v for k, v in votes.items()} | {reading.mood: 0.85}
            for k in set(self._avg) | set(votes):
                self._avg[k] = keep * self._avg.get(k, 0.0) + (1 - keep) * votes.get(k, 0.0)
            best = max(self._avg, key=self._avg.get)
            s = self._state
            if best != s.mood:
                if best != self._candidate:
                    self._candidate, self._since = best, now
                if not s.mood or now - self._since >= self.hold:
                    s.mood = best
            else:
                self._candidate = best
            if reading.mood == s.mood:
                s.reason = reading.reason
            s.share = self._avg.get(s.mood, 0.0)
            s.probs = dict(self._avg)
            s.measures, s.seen, s.frames = dict(reading.measures), now, s.frames + 1
            return self._copy()

    def read(self, now: float | None = None) -> State:
        return self.update(None, now)

    def _copy(self) -> State:
        s = self._state
        return State(s.mood, s.share, s.reason, dict(s.probs), dict(s.measures), s.seen, s.frames)

"""Playing a record's messages on a clock: each one when it is due, its ``at`` put on that clock.

The same as the Node-RED pane's ``core/player.ts``: the messages are on the record's own time (from 0, in
milliseconds, in order); played, a message's ``at`` is the time the play started plus its own (over the speed).
"""
from __future__ import annotations

import math

ROUND_WAIT_MS = 100  # a loop of a record with no length waits this long between rounds


def speed_of(v) -> float:
    """A speed from what was given: a number over 0, held to 0.1..10; anything else is 1."""
    if isinstance(v, str) and v.strip():
        try:
            v = float(v)
        except ValueError:
            return 1
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        return 1
    return min(10, max(0.1, v))


def _round(v: float) -> int:
    return math.floor(v + 0.5)  # as JavaScript's Math.round


class Player:
    """``on_message(message, sent)`` is given ``{topic, payload}`` with the payload's ``at`` on the clock, and how
    many were sent so far; ``on_round()`` when a loop starts again; ``on_end()`` when a play that does not loop is
    through."""

    def __init__(self, messages: list, clock, on_message, speed=None, loop: bool = False, on_round=None, on_end=None):
        self._messages, self._clock = messages, clock
        self._on_message, self._on_round, self._on_end = on_message, on_round, on_end
        self._speed, self._loop = speed_of(speed), loop is True
        self._last = messages[-1]["at"] if messages else 0
        self.count = len(messages)
        self.duration = _round(self._last) / 1000
        self._next, self._start, self._timer, self._running, self._run = 0, clock.now(), None, False, 0
        self._paused_at = None  # when it paused (on the clock), or None while not paused

    def _halt(self) -> None:
        if self._timer is not None:
            self._clock.clear_timeout(self._timer)
        self._timer = None

    def _step(self) -> None:
        self._timer = None
        mine = self._run
        due = (self._clock.now() - self._start) * self._speed
        while self._run == mine and self._running and self._next < len(self._messages) and self._messages[self._next]["at"] <= due:
            m = self._messages[self._next]
            self._next += 1
            self._on_message({"topic": m["topic"], "payload": {**m["payload"], "at": self._start + _round(m["at"] / self._speed)}}, self._next)
        if self._run != mine or not self._running:
            return  # stopped, or started again, by on_message
        if self._next >= len(self._messages):
            if not self._loop:
                self._running = False
                if self._on_end:
                    self._on_end()
                return
            self._next, self._start = 0, self._clock.now()
            if self._on_round:
                self._on_round()
            self._timer = self._clock.set_timeout(self._step, 0 if self._last > 0 else ROUND_WAIT_MS)
            return
        wait = max(0, self._start + self._messages[self._next]["at"] / self._speed - self._clock.now())
        self._timer = self._clock.set_timeout(self._step, math.ceil(wait))

    def start(self) -> None:
        self._halt()
        self._run += 1
        self._next, self._start, self._paused_at = 0, self._clock.now(), None
        self._running = len(self._messages) > 0
        if self._running:
            self._step()

    def stop(self) -> None:
        self._halt()
        self._run += 1
        self._running = False
        self._paused_at = None

    def pause(self) -> None:
        """Hold where it is (nothing while not playing or already paused); ``start`` and ``stop`` end it."""
        if not self._running or self._paused_at is not None:
            return
        self._halt()
        self._run += 1  # a step under way (the pause came from on_message) sends nothing more
        self._paused_at = self._clock.now()

    def resume(self) -> None:
        """Go on from where it paused: the messages due after the pause come as late as the pause was long."""
        if self._paused_at is None:
            return
        self._start += self._clock.now() - self._paused_at
        self._paused_at = None
        self._run += 1
        self._step()

    def paused(self) -> bool:
        return self._paused_at is not None

    def sent(self) -> int:
        return self._next

    def t(self) -> float:
        """How far into the record the play is, in seconds."""
        now = self._paused_at if self._paused_at is not None else self._clock.now()
        return _round((now - self._start) * self._speed) / 1000

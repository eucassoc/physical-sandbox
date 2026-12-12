"""What a head is: it is given an order, looks at the field and answers with a chunk of joint targets.

Chunks are in scene units (rad, m), shape (n, joints), in the order of the field's joint table.
``ScriptedHead`` hands out chunks it was given, so the loop can be tested without a policy.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Unreachable(Exception):
    """An order the head cannot carry out: a point the tool cannot reach."""


class Head(Protocol):
    cameras: dict  # camera name -> (height, width) the head wants to see
    state_names: list | None  # the joint keys the head expects, when it says

    def begin(self, order: dict) -> None:
        """A new order starts: ``{"kind": "pick", "item": id}`` or ``{"kind": "place", "xyz": [...]}``.
        May raise ``Unreachable``."""

    def chunk(self, state: np.ndarray, images: dict) -> np.ndarray:
        """Joint targets (n, joints), n >= 1, for the next n frames, from the joints now and the images."""

    def reset(self) -> None:
        """Forget what was planned: a new episode starts."""


class ScriptedHead:
    """Hands out the chunks it was given, one per call, then the last one again."""

    def __init__(self, chunks):
        self._chunks = [np.asarray(c, dtype=float) for c in chunks]
        self.calls: list = []
        self.begins: list = []
        self.cameras: dict = {}
        self.state_names = None
        self.reset_calls = 0

    def begin(self, order: dict) -> None:
        self.begins.append(order)

    def chunk(self, state, images) -> np.ndarray:
        index = min(len(self.calls), len(self._chunks) - 1)
        self.calls.append((np.array(state, dtype=float), set(images)))
        return self._chunks[index]

    def reset(self) -> None:
        self.reset_calls += 1

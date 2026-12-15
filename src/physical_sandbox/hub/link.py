"""How the stage's hub asks an open page for what only a browser has: the page's picture (``frames``) and who is
open at all (``ping``). The Node-RED plugin's ``editor-link.ts``, for the same page: there the editors answer too;
here there are only pages.

A request goes out on the comms as ``ps-editor/request {id, op, args}`` (not kept: a page opened later must not act
on it). Every page subscribed to ``ps-editor/#`` hears it and answers the ops that are its own with ``POST
editor/answer {id, ok, result | error}`` (``frames`` as text with the page's header: several pictures are large).

The first answer that gives the frames wins; the others are then told to stop with ``ps-editor/cancel {id}``, also
when the time runs out. A page that refuses (its switch shows off, it is not shown, the frames were too large) does
not stop another from answering: its words are used only when no frames came, as soon as every page the last ping
counted has refused, else when the time is up. A ``ping`` collects every answer for a short time instead.
"""
from __future__ import annotations

import secrets
import threading
import time

REQUEST_TOPIC = "ps-editor/request"
CANCEL_TOPIC = "ps-editor/cancel"


class NoPane(Exception):
    """No page answered in time."""


class PaneRefused(Exception):
    """A page answered, but could not do it; the message is its words."""


def _refusal_of(body: dict) -> str:
    error = body.get("error")
    return error[:1000] if isinstance(error, str) and error else "refused"


class PaneLink:
    def __init__(self, publish, timeout_s: float = 5, frames_timeout_s: float = 10, ping_s: float = 1, presence_s: float = 10):
        self._publish = publish
        self.timeout_s, self.frames_timeout_s, self.ping_s, self.presence_s = timeout_s, frames_timeout_s, ping_s, presence_s
        self._lock = threading.Lock()
        self._pending: dict = {}   # id -> {op, done (Event), answers?, result, error, refusal, refusals}
        self._counted = None       # (when, panes): the last ping's count
        self._counting = threading.Lock()

    def _cancel(self, request_id: str) -> None:
        self._publish(CANCEL_TOPIC, {"id": request_id}, False)

    def _request(self, op: str, args, wait_s: float, collect: bool):
        request_id = secrets.token_hex(16)
        pending = {"op": op, "done": threading.Event(), "answers": [] if collect else None, "result": None, "error": None,
                   "refusal": None, "refusals": 0}
        with self._lock:
            self._pending[request_id] = pending
        try:
            self._publish(REQUEST_TOPIC, {"id": request_id, "op": op, "args": args if args is not None else {}}, False)
        except BaseException:
            with self._lock:
                self._pending.pop(request_id, None)
            raise
        pending["done"].wait(wait_s)
        with self._lock:
            still = self._pending.pop(request_id, None) is not None
        if collect:
            return list(pending["answers"])
        if still:  # the time ran out: the others are told to stop
            self._cancel(request_id)
            if pending["refusal"] is not None:
                raise PaneRefused(pending["refusal"])
            raise NoPane()
        if pending["error"] is not None:
            raise PaneRefused(pending["error"])
        return pending["result"]

    def ask(self, op: str, args=None, timeout_s: float | None = None):
        """The first answer of a page; NoPane after the time, PaneRefused on a refusal."""
        wait = timeout_s if timeout_s is not None else self.frames_timeout_s if op == "frames" else self.timeout_s
        return self._request(op, args, wait, False)

    def answer(self, body: dict) -> dict:
        """What the answer route does with a page's answer: ``{taken}``."""
        request_id = body.get("id")
        with self._lock:
            pending = self._pending.get(request_id)
            if pending is None:
                return {"taken": False}
            if pending["answers"] is not None:
                if body.get("ok") is True:
                    pending["answers"].append(body.get("result"))
                return {"taken": True}
            if pending["op"] == "frames" and body.get("ok") is not True:
                pending["refusal"] = _refusal_of(body)
                pending["refusals"] += 1
                # Every page the last ping counted has refused: no frames are coming, so no need to wait on
                panes = self._counted[1] if self._counted else None
                if panes is None or pending["refusals"] < max(1, panes):
                    return {"taken": True}
            del self._pending[request_id]
            if body.get("ok") is True:
                pending["result"] = body.get("result")
            else:
                pending["error"] = _refusal_of(body)
        self._cancel(request_id)
        pending["done"].set()
        return {"taken": True}

    def presence(self) -> dict:
        """How many pages are open: ``{editors: 0, panes}`` (psbx has no editor), from one ping (answers for
        ``ping_s``), its count kept for ``presence_s``."""
        with self._counting:
            counted = self._counted
            if counted and time.monotonic() - counted[0] < self.presence_s:
                return {"editors": 0, "panes": counted[1]}
            answers = self._request("ping", {}, self.ping_s, True)
            pages = {a["page"] for a in answers if isinstance(a, dict) and a.get("kind") == "pane" and isinstance(a.get("page"), str)}
            self._counted = (time.monotonic(), len(pages))
            return {"editors": 0, "panes": len(pages)}

"""The stage's server: the page, its files, its comms and its calls, on this computer only.

The address carries a random token (``http://127.0.0.1:PORT/TOKEN/physical-sandbox/pane``): the page takes
everything before ``physical-sandbox/pane`` as its root, so every call it makes and its WebSocket carry the token
too. Nothing answers without it. A POST is taken as JSON, or with the page's own ``X-PS-Pane: 1`` (the bytes of a
file): neither can be sent by another site's page without asking first, and one that does ask is refused by its
``Origin``.
"""
from __future__ import annotations

import json
import mimetypes
import os
import secrets
import sys
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .. import stage_page
from .comms import Comms, serve_websocket

P = "physical-sandbox/"
BODY_LIMIT = 4 * 1024 ** 3  # nothing the page sends is larger than a background's file

_TYPES = {".js": "text/javascript; charset=utf-8", ".wasm": "application/wasm", ".html": "text/html; charset=utf-8",
          ".json": "application/json; charset=utf-8", ".css": "text/css; charset=utf-8"}
_PAGE_HEADERS = {"Cache-Control": "no-cache", "Referrer-Policy": "no-referrer", "Content-Security-Policy": "frame-ancestors 'self'",
                 "X-Content-Type-Options": "nosniff"}


class Answer(Exception):
    """What a call refuses with: the HTTP status, a reason (a short key the page knows) and the words to show,
    ``{"ja": ..., "en": ...}`` (the page shows the ones of its language)."""

    def __init__(self, status: int, reason: str, words: dict | None = None, extra: dict | None = None):
        super().__init__(reason)
        self.status, self.reason, self.words, self.extra = status, reason, words or WORDS.get(reason) or {}, extra or {}


# What the server itself refuses with; what a call refuses with stands beside the call.
WORDS = {
    "not-pane": {"ja": "この操作はステージの画面からだけ受け付けます。", "en": "This is taken from the stage's page only."},
    "not-json": {"ja": "送られた内容が JSON として読めません。", "en": "What was sent is not JSON."},
    "too-large": {"ja": "ファイルが大きすぎます。", "en": "The file is too large."},
    "not-found": {"ja": "見つかりません。", "en": "Not found."},
    "failed": {"ja": "できませんでした。", "en": "That did not work."},
}


class Request:
    """What a call is given: its query, its headers, its body (bytes) and, when it came as JSON, ``json``."""

    def __init__(self, query: dict, headers, body: bytes = b"", parsed=None):
        self.query, self.headers, self.body, self.json = query, headers, body, parsed


def content_type_of(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return _TYPES.get(ext) or mimetypes.types_map.get(ext) or "application/octet-stream"


def file_within(root: str, rel: str) -> str | None:
    """The file ``rel`` names under ``root``, or None when it names nothing there (no way out of ``root``, by
    ``..`` or by a link)."""
    parts = rel.split("/")
    if any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in parts):
        return None
    try:
        root_real = os.path.realpath(root, strict=True)
        file = os.path.realpath(os.path.join(root_real, *parts), strict=True)
    except OSError:
        return None
    return file if file.startswith(root_real + os.sep) and os.path.isfile(file) else None


class HubServer:
    def __init__(self, port: int = 0, page_dir: str | None = None):
        self.token = secrets.token_urlsafe(18)
        self.comms = Comms()
        self.page_dir = page_dir or os.path.dirname(os.path.abspath(stage_page.__file__))
        self._exact: dict = {}   # (method, path) -> call
        self._under: list = []   # (method, prefix, call)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), _handler_for(self))
        self._httpd.daemon_threads = True

    # ---- where it is ----

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    @property
    def origin(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def root(self) -> str:
        return f"{self.origin}/{self.token}/"

    @property
    def url(self) -> str:
        return f"{self.root}{P}pane"

    # ---- its calls: ``path`` is what follows ``physical-sandbox/`` ----

    def get(self, path: str, call) -> None:
        self._exact[("GET", path)] = call

    def post(self, path: str, call) -> None:
        self._exact[("POST", path)] = call

    def get_under(self, prefix: str, call) -> None:
        """``call(request, rest)`` for every GET under ``prefix``; it answers ``(status, content type, bytes)``
        (or with a fourth, more headers), or a value to send as JSON."""
        self._under.append(("GET", prefix, call))

    def _call_for(self, method: str, path: str):
        call = self._exact.get((method, path))
        if call is not None:
            return call, None
        for m, prefix, under in self._under:
            if m == method and path.startswith(prefix) and len(path) > len(prefix):
                return under, path[len(prefix):]
        return None, None

    # ---- running ----

    def serve_forever(self) -> None:
        self._httpd.serve_forever(poll_interval=0.05)

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def close(self) -> None:
        self._httpd.server_close()


def _handler_for(server: HubServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        # ---- answering ----

        def _send(self, status: int, kind: str, body: bytes, headers: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, value) -> None:
            self._send(status, "application/json; charset=utf-8", json.dumps(value, ensure_ascii=False).encode(),
                       {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

        def _refuse(self, status: int, reason: str, words: dict | None = None, extra: dict | None = None) -> None:
            """As the Node-RED pane's server answers: ``error`` (the words in Japanese), ``message`` (by language)
            and ``reason``."""
            words = words or WORDS.get(reason) or {}
            self.close_connection = True  # a body not read yet is not read
            self._json(status, {"error": words.get("ja") or reason, "message": words, "reason": reason, **(extra or {})})

        def _file(self, file: str, headers: dict) -> None:
            with open(file, "rb") as f:
                self._send(200, content_type_of(file), f.read(), headers)

        # ---- which call ----

        def _path(self):
            """What follows the token, and the query; None when the token is not there."""
            split = urllib.parse.urlsplit(self.path)
            head = f"/{server.token}/"
            if not split.path.startswith(head):
                return None, {}
            query = {k: v[-1] for k, v in urllib.parse.parse_qs(split.query, keep_blank_values=True).items()}
            return split.path[len(head):], query

        def _run(self, call, rest, request: Request) -> None:
            try:
                out = call(request) if rest is None else call(request, rest)
            except Answer as a:
                self._refuse(a.status, a.reason, a.words, a.extra)
                return
            except Exception as e:  # noqa: BLE001 - whatever a call trips on is told, and the server goes on
                print(f"psbx stage: {self.command} {self.path.split('?')[0].rsplit('/', 1)[-1]}: {traceback.format_exc()}", file=sys.stderr)
                self._refuse(500, "failed", extra={"detail": str(e)})
                return
            if isinstance(out, tuple) and len(out) in (3, 4) and isinstance(out[2], (bytes, bytearray)):
                self._send(out[0], out[1], bytes(out[2]), {"X-Content-Type-Options": "nosniff", **(out[3] if len(out) == 4 else {})})
            else:
                self._json(200, out)

        def do_GET(self):
            path, query = self._path()
            if path is None:
                self._refuse(404, "not-found")
            elif path == "comms":
                serve_websocket(self, server.comms)
            elif path == f"{P}pane":
                self._file(os.path.join(server.page_dir, "index.html"), _PAGE_HEADERS)
            elif path.startswith(f"{P}pane/static/"):
                file = file_within(server.page_dir, urllib.parse.unquote(path[len(f"{P}pane/static/"):]))
                if file is None or os.path.splitext(file)[1].lower() not in (".js", ".wasm"):
                    self._refuse(404, "not-found")
                else:
                    self._file(file, _PAGE_HEADERS)
            elif path.startswith(P):
                call, rest = server._call_for("GET", path[len(P):])
                if call is None:
                    self._refuse(404, "not-found")
                else:
                    self._run(call, None if rest is None else urllib.parse.unquote(rest), Request(query, self.headers))
            else:
                self._refuse(404, "not-found")

        do_HEAD = do_GET

        def do_POST(self):
            path, query = self._path()
            call = server._call_for("POST", path[len(P):])[0] if path is not None and path.startswith(P) else None
            if call is None:
                self._refuse(404, "not-found")
                return
            origin = self.headers.get("Origin")
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if (origin and origin != server.origin) or not (kind == "application/json" or self.headers.get("X-PS-Pane") == "1"):
                self._refuse(403, "not-pane")
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > BODY_LIMIT:
                self._refuse(413, "too-large")
                return
            body = self.rfile.read(length) if length else b""
            parsed = None if body else {}  # a call with nothing sent is given an empty object
            if kind == "application/json":
                try:
                    parsed = json.loads(body) if body.strip() else {}
                except ValueError:
                    parsed = None
                if not isinstance(parsed, dict):  # every call takes an object
                    self._refuse(400, "not-json")
                    return
            self._run(call, None, Request(query, self.headers, body, parsed))

    return Handler

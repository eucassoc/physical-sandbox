"""The stage's comms: a WebSocket the page subscribes on, with the messages kept for whoever subscribes later.

The page opens ``/comms``, sends ``{"subscribe": "ps-pane/#"}`` and is sent ``[{"topic", "data"}, ...]``: at once
what was kept (the scene, the status), then whatever is published. Only what a page needs of the WebSocket
standard (RFC 6455) is here, on the standard library: text frames, ping and pong, close; no extension.
"""
from __future__ import annotations

import base64
import hashlib
import json
import struct
import threading

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_IN = 1 << 20  # a page sends subscriptions only: a frame over this is not one


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + _GUID).encode()).digest()).decode()


def _frame(opcode: int, data: bytes) -> bytes:
    n = len(data)
    if n < 126:
        head = bytes([0x80 | opcode, n])
    elif n < 1 << 16:
        head = bytes([0x80 | opcode, 126]) + struct.pack(">H", n)
    else:
        head = bytes([0x80 | opcode, 127]) + struct.pack(">Q", n)
    return head + data


def _matches(pattern: str, topic: str) -> bool:
    return topic.startswith(pattern[:-1]) if pattern.endswith("#") else topic == pattern


class _Connection:
    def __init__(self, sock):
        self.sock = sock
        self.patterns: list = []
        self._lock = threading.Lock()
        self.open = True

    def send(self, opcode: int, data: bytes) -> None:
        with self._lock:  # frames of two threads must not interleave
            if not self.open:
                return
            try:
                self.sock.sendall(_frame(opcode, data))
            except OSError:
                self.open = False

    def send_json(self, value) -> None:
        self.send(1, json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


class Comms:
    def __init__(self):
        self._lock = threading.Lock()
        self._connections: list = []
        self._kept: dict = {}  # topic -> data, in the order first published

    def publish(self, topic: str, data, retain: bool = False) -> None:
        """Send ``data`` on ``topic`` to every page subscribed to it; with ``retain``, keep it for later ones too."""
        with self._lock:
            if retain:
                self._kept[topic] = data
            there = [c for c in self._connections if c.open and any(_matches(p, topic) for p in c.patterns)]
        for connection in there:
            connection.send_json([{"topic": topic, "data": data}])

    def subscribers(self) -> int:
        with self._lock:
            return sum(1 for c in self._connections if c.open and c.patterns)

    def _subscribe(self, connection: _Connection, pattern: str) -> None:
        with self._lock:
            if pattern not in connection.patterns:
                connection.patterns.append(pattern)
            if connection not in self._connections:
                self._connections.append(connection)
            kept = [{"topic": t, "data": d} for t, d in self._kept.items() if _matches(pattern, t)]
        if kept:
            connection.send_json(kept)

    def _forget(self, connection: _Connection) -> None:
        connection.open = False
        with self._lock:
            if connection in self._connections:
                self._connections.remove(connection)


def serve_websocket(handler, comms: Comms) -> None:
    """Take over ``handler``'s connection (a ``BaseHTTPRequestHandler`` in ``do_GET``) as a WebSocket of ``comms``,
    until the page closes it."""
    key = handler.headers.get("Sec-WebSocket-Key")
    if not key or "websocket" not in (handler.headers.get("Upgrade") or "").lower():
        handler.send_error(400, "a WebSocket is expected here")
        return
    handler.send_response(101, "Switching Protocols")
    handler.send_header("Upgrade", "websocket")
    handler.send_header("Connection", "Upgrade")
    handler.send_header("Sec-WebSocket-Accept", accept_key(key))
    handler.end_headers()
    handler.wfile.flush()
    handler.close_connection = True
    connection = _Connection(handler.connection)
    read = handler.rfile.read

    def exactly(n: int) -> bytes:
        data = read(n)
        if len(data) < n:
            raise ConnectionError("closed")
        return data

    whole = b""
    try:
        while connection.open:
            b0, b1 = exactly(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", exactly(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", exactly(8))[0]
            if n > _MAX_IN:
                break
            mask = exactly(4) if b1 & 0x80 else b""
            data = exactly(n)
            if mask:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 8:  # close
                connection.send(8, b"")
                break
            if opcode == 9:  # ping
                connection.send(10, data)
                continue
            if opcode not in (0, 1):  # a pong, binary: nothing to do with it
                continue
            whole += data
            if not b0 & 0x80:  # more of this message is to come
                continue
            text, whole = whole, b""
            try:
                message = json.loads(text)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if "auth" in message:  # a token another server gave the page: there is no sign-in here
                connection.send_json({"auth": "ok"})
            elif isinstance(message.get("subscribe"), str):
                comms._subscribe(connection, message["subscribe"])
    except (ConnectionError, OSError):
        pass
    finally:
        comms._forget(connection)

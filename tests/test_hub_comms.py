"""The stage's comms: a WebSocket the page subscribes on, and messages kept for whoever subscribes later."""
import base64
import json
import os
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from physical_sandbox.hub.comms import Comms, accept_key, serve_websocket


def test_the_accept_key_is_the_one_the_websocket_standard_gives_for_its_example():
    assert accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


class Client:
    """A WebSocket client small enough to read: what a browser sends and reads."""

    def __init__(self, port, path="/comms"):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.sock.recv(1)
        self.status = head.split(b"\r\n", 1)[0].decode()
        self.accept_ok = accept_key(key).encode() in head

    def send(self, payload, opcode=1):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        mask = os.urandom(4)
        n = len(data)
        head = bytes([0x80 | opcode]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n))
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _exactly(self, n):
        out = b""
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise ConnectionError("closed")
            out += chunk
        return out

    def frame(self):
        b0, b1 = self._exactly(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._exactly(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._exactly(8))[0]
        assert not b1 & 0x80, "a server does not mask"
        return b0 & 0x0F, self._exactly(n)

    def read(self):
        opcode, data = self.frame()
        assert opcode == 1
        return json.loads(data)

    def close(self):
        self.sock.close()


@pytest.fixture
def served():
    comms = Comms()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/comms":
                serve_websocket(self, comms)
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield comms, server.server_port
    server.shutdown()


def _wait(what, seconds=3.0):
    import time
    end = time.time() + seconds
    while not what():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def test_a_subscriber_gets_what_was_kept_at_once_then_what_is_published(served):
    comms, port = served
    comms.publish("ps-pane/scene", {"site": "local"}, retain=True)
    comms.publish("ps-pane/status", {"recorded": 0}, retain=True)
    comms.publish("ps-pane/state", {"topic": "ps/local/arm/state"})   # not kept: nobody was there
    client = Client(port)
    assert client.status.endswith("101 Switching Protocols") and client.accept_ok
    client.send({"subscribe": "ps-pane/#"})
    assert client.read() == [{"topic": "ps-pane/scene", "data": {"site": "local"}}, {"topic": "ps-pane/status", "data": {"recorded": 0}}]
    _wait(lambda: comms.subscribers() == 1)
    comms.publish("ps-pane/state", {"topic": "ps/local/arm/state"})
    assert client.read() == [{"topic": "ps-pane/state", "data": {"topic": "ps/local/arm/state"}}]
    client.close()


def test_only_the_topics_subscribed_to_arrive_and_a_kept_message_is_replaced(served):
    comms, port = served
    client = Client(port)
    client.send({"subscribe": "ps-editor/#"})
    _wait(lambda: comms.subscribers() == 1)
    comms.publish("ps-pane/scene", {"site": "a"}, retain=True)
    comms.publish("ps-pane/scene", {"site": "b"}, retain=True)
    comms.publish("ps-editor/request", {"id": "1", "op": "ping"})
    assert client.read() == [{"topic": "ps-editor/request", "data": {"id": "1", "op": "ping"}}]
    client.send({"subscribe": "ps-pane/#"})
    assert client.read() == [{"topic": "ps-pane/scene", "data": {"site": "b"}}]
    client.close()


def test_a_ping_is_answered_a_long_message_arrives_whole_and_a_closed_client_is_forgotten(served):
    comms, port = served
    client = Client(port)
    client.send(b"hello", opcode=9)
    assert client.frame() == (10, b"hello")
    client.send({"subscribe": "ps-pane/#"})
    _wait(lambda: comms.subscribers() == 1)
    long = {"text": "x" * 70000}
    comms.publish("ps-pane/snapshot", [long])
    assert client.read() == [{"topic": "ps-pane/snapshot", "data": [long]}]
    client.send(b"", opcode=8)
    _wait(lambda: comms.subscribers() == 0)
    comms.publish("ps-pane/state", {"x": 1})   # nobody there: nothing is raised


def test_what_is_no_json_or_no_subscription_is_let_go_and_auth_is_answered_ok(served):
    comms, port = served
    client = Client(port)
    client.send(b"not json")
    client.send({"hello": 1})
    client.send({"auth": "a-token"})     # a page that kept a token of another server sends it first
    assert client.read() == {"auth": "ok"}
    client.close()

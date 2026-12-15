"""A stand-in for the stage's page on the link (``hub/link.py``): it subscribes over the comms WebSocket to
``ps-editor/#`` as the page does, and answers ``ping`` and ``frames`` requests with ``POST editor/answer`` (frames as
text with the page's header), as the page's ``comms-client.ts`` does."""
import base64
import json
import struct
import threading
import time
import urllib.request
import zlib

from test_hub_comms import Client


def png(width, height, rgb=(200, 80, 40)):
    """A real PNG of one colour."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgb) * width
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b""))


class FakePage:
    """``frames(args)`` gives the answer to a frames request: ``{ok, result}`` or ``{ok: False, error}``; None sends
    nothing. Every request heard is kept in ``heard``."""

    def __init__(self, server, page="page-1", frames=None):
        self.server, self.page, self.heard = server, page, []
        self.frames = frames or (lambda args: {"ok": True, "result": {"frames": [
            {"type": "image/png", "data": base64.b64encode(png(64, 48)).decode(), "width": 64, "height": 48} for _ in args["frames"]]}})
        self.client = Client(server.port, f"/{server.token}/comms")
        before = server.comms.subscribers()
        self.client.send({"subscribe": "ps-editor/#"})
        for _ in range(200):  # subscribed before anything is asked
            if server.comms.subscribers() > before:
                break
            time.sleep(0.01)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _post(self, body, as_text):
        head = {"X-PS-Pane": "1", "Content-Type": "text/plain;charset=utf-8"} if as_text else {"Content-Type": "application/json"}
        request = urllib.request.Request(f"{self.server.root}physical-sandbox/editor/answer", data=json.dumps(body).encode(), method="POST", headers=head)
        with urllib.request.urlopen(request, timeout=10) as r:
            return json.loads(r.read())

    def _run(self):
        try:
            while True:
                for m in self.client.read():
                    if m["topic"] != "ps-editor/request":
                        continue
                    request = m["data"]
                    self.heard.append(request)
                    if request["op"] == "ping":
                        self._post({"id": request["id"], "ok": True, "result": {"kind": "pane", "page": self.page}}, False)
                    elif request["op"] == "frames":
                        answer = self.frames(request["args"])
                        if answer is not None:
                            self._post({"id": request["id"], **answer}, True)
        except (ConnectionError, OSError, ValueError):
            pass

    def close(self):
        self.client.close()

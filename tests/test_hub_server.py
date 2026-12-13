"""The stage's server: the page, its files, the comms and the calls, under an address that carries a token."""
import json
import urllib.error
import urllib.request

import pytest

from physical_sandbox.hub.server import Answer, HubServer
from test_hub_comms import Client


@pytest.fixture
def server():
    import threading
    s = HubServer()
    s.get("hello", lambda req: {"hello": req.query.get("name", "")})
    s.post("echo", lambda req: {"got": req.json})
    s.post("upload", lambda req: {"bytes": len(req.body), "name": req.headers.get("X-PS-Name")})
    s.get("refuse", lambda req: (_ for _ in ()).throw(Answer(409, "busy", {"ja": "今は使えません", "en": "Busy now"}, extra={"who": "a"})))
    s.get("broken", lambda req: 1 / 0)
    s.get_under("files/", lambda req, rest: (200, "text/plain; charset=utf-8", rest.encode()))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


def call(server, path, method="GET", body=None, headers=None, root=None):
    request = urllib.request.Request((root or server.root) + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def test_the_address_is_on_this_computer_and_carries_a_token(server):
    assert server.url.startswith("http://127.0.0.1:") and server.url.endswith(f"/{server.token}/physical-sandbox/pane")
    assert len(server.token) >= 16 and server.root == server.url[: -len("physical-sandbox/pane")]


def test_the_page_opens_and_is_not_kept_by_the_browser(server):
    status, headers, body = call(server, "physical-sandbox/pane")
    assert status == 200 and headers["Content-Type"] == "text/html; charset=utf-8" and b"pane/static/main.js" in body
    assert headers["Cache-Control"] == "no-cache" and headers["Referrer-Policy"] == "no-referrer"
    assert headers["Content-Security-Policy"] == "frame-ancestors 'self'"


@pytest.mark.parametrize("rel, kind", [("main.js", "text/javascript; charset=utf-8"), ("draco/draco_decoder.wasm", "application/wasm")])
def test_the_pages_files_are_served_as_what_they_are(server, rel, kind):
    status, headers, body = call(server, f"physical-sandbox/pane/static/{rel}")
    assert status == 200 and headers["Content-Type"] == kind and len(body) > 1000
    assert headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize("rel", ["../__init__.py", "draco/../../__init__.py", "%2e%2e/__init__.py", "nothing.js", "draco", "SOURCE.json/x", ""])
def test_nothing_outside_the_pages_files_is_served(server, rel):
    assert call(server, f"physical-sandbox/pane/static/{rel}")[0] == 404


@pytest.mark.parametrize("path", ["physical-sandbox/pane", "physical-sandbox/hello", "comms"])
def test_without_the_token_nothing_answers(server, path):
    base = server.root[: -len(server.token) - 1]
    assert call(server, path, root=base)[0] == 404
    assert call(server, path, root=base + "wrong-token/")[0] == 404


def test_a_get_answers_json_with_its_query(server):
    status, headers, body = call(server, "physical-sandbox/hello?name=%E5%8F%B0")
    assert status == 200 and headers["Content-Type"] == "application/json; charset=utf-8" and json.loads(body) == {"hello": "台"}
    assert headers["Cache-Control"] == "no-store"


def test_a_post_is_taken_as_json_or_from_the_page_only(server):
    as_json = {"Content-Type": "application/json"}
    assert json.loads(call(server, "physical-sandbox/echo", "POST", b'{"a": 1}', as_json)[2]) == {"got": {"a": 1}}
    # a form another site's page could send without asking: refused
    status, _, body = call(server, "physical-sandbox/echo", "POST", b"a=1", {"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 403 and json.loads(body)["reason"] == "not-pane" and json.loads(body)["message"]["en"]
    assert call(server, "physical-sandbox/echo", "POST", b"{}", {"Content-Type": "text/plain"})[0] == 403
    # bytes (a background's file) come with the page's own header
    status, _, body = call(server, "physical-sandbox/upload", "POST", b"\x00" * 3000, {"Content-Type": "application/octet-stream", "X-PS-Pane": "1", "X-PS-Name": "a.jpg"})
    assert status == 200 and json.loads(body) == {"bytes": 3000, "name": "a.jpg"}
    status, _, body = call(server, "physical-sandbox/echo", "POST", b"{not json", as_json)
    assert status == 400 and json.loads(body)["reason"] == "not-json"
    assert call(server, "physical-sandbox/echo", "POST", b"[1]", as_json)[0] == 400   # every call takes an object
    assert json.loads(call(server, "physical-sandbox/echo", "POST", b"", as_json)[2]) == {"got": {}}


def test_another_sites_page_is_refused_by_its_origin(server):
    headers = {"Content-Type": "application/json", "Origin": "https://example.com"}
    assert call(server, "physical-sandbox/echo", "POST", b"{}", headers)[0] == 403
    own = {"Content-Type": "application/json", "Origin": server.root.split("/" + server.token)[0]}
    assert call(server, "physical-sandbox/echo", "POST", b"{}", own)[0] == 200


def test_what_a_call_refuses_is_told_with_its_reason_and_words(server):
    status, _, body = call(server, "physical-sandbox/refuse")
    assert status == 409 and json.loads(body) == {"error": "今は使えません", "message": {"ja": "今は使えません", "en": "Busy now"}, "reason": "busy", "who": "a"}
    status, _, body = call(server, "physical-sandbox/broken")
    assert status == 500 and json.loads(body)["reason"] == "failed"
    status, _, body = call(server, "physical-sandbox/nothing-here")
    assert status == 404 and json.loads(body)["reason"] == "not-found"
    assert call(server, "physical-sandbox/hello", "POST", b"{}", {"Content-Type": "application/json"})[0] == 404


def test_a_call_under_a_prefix_is_given_the_rest_and_answers_bytes(server):
    status, headers, body = call(server, "physical-sandbox/files/a/b.txt")
    assert (status, headers["Content-Type"], body) == (200, "text/plain; charset=utf-8", b"a/b.txt")


def test_the_comms_are_under_the_token_and_send_what_was_kept(server):
    server.comms.publish("ps-pane/scene", {"placed": []}, retain=True)
    client = Client(server.port, f"/{server.token}/comms")
    assert client.status.startswith("HTTP/1.1 101") and client.accept_ok
    client.send({"subscribe": "ps-pane/#"})
    assert client.read() == [{"topic": "ps-pane/scene", "data": {"placed": []}}]
    client.close()

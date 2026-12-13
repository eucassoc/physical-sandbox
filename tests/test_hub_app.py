"""The stage as the page meets it: its calls over HTTP, and what it is told over the comms."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from physical_sandbox.hub.app import StageApp
from test_hub_comms import Client
from test_hub_machines import BUNDLE, put_bundle


@pytest.fixture
def app(tmp_path, monkeypatch, catalog_server):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", f"http://127.0.0.1:{catalog_server.port}")
    put_bundle(tmp_path / "cache" / "catalog" / "t" / "mini" / "1", manifest={"kind": "machine", "display": {"ja": "ミニ", "en": "Mini arm"}})
    put_bundle(tmp_path / "robots" / "cart", {**BUNDLE, "displayName": "Cart"})
    put_bundle(tmp_path / "robots" / "crate", {"displayName": "Crate", "kind": "object", "dimensions": {"x": 0.4, "y": 0.3, "z": 0.2}, "links": {}})
    a = StageApp(str(tmp_path / "work"), machine_dirs=[str(tmp_path / "robots")])
    threading.Thread(target=a.serve_forever, daemon=True).start()
    yield a
    a.shutdown()


def call(app, path, body=None, headers=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    head = {"Content-Type": "application/json"} if body is not None and not isinstance(body, bytes) else {}
    request = urllib.request.Request(f"{app.server.root}physical-sandbox/{path}", data=data, method="GET" if body is None else "POST", headers={**head, **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def ask(app, path, body=None):
    status, _, raw = call(app, path, body)
    return status, json.loads(raw)


def test_a_page_that_subscribes_is_told_the_scene_the_snapshot_the_drive_and_the_status_in_that_order(app):
    client = Client(app.server.port, f"/{app.server.token}/comms")
    client.send({"subscribe": "ps-pane/#"})
    told = client.read()
    assert [m["topic"] for m in told] == ["ps-pane/scene", "ps-pane/snapshot", "ps-pane/drive", "ps-pane/status"]
    assert told[0]["data"]["site"] == "local" and told[1]["data"] == [] and told[2]["data"] == {} and told[3]["data"]["host"] == "psbx"
    assert ask(app, "scene/place", {"product": "cart", "xyz": [1, 2]})[0] == 200
    assert client.read() == [{"topic": "ps-pane/scene", "data": ask(app, "scene")[1]}]
    client.close()


def test_the_robots_listed_are_the_catalogs_the_caches_and_the_machine_folders(app):
    status, body = ask(app, "machines")
    assert status == 200 and body["offline"] is False
    assert [(r["source"], r["ref"], r["kind"]) for r in body["machines"]] == [("catalog", "t/mini:1", "machine"), ("cache", "t/mini:1", "machine"),
                                                                             ("local", "cart", "machine"), ("local", "crate", "object")]
    assert body["machines"][1]["bundle"] == {"source": "cache", "bundleUrl": "/physical-sandbox/bundles/cache/t/mini/1/bundle.json", "meshBase": "/physical-sandbox/bundles/cache/t/mini/1/"}
    assert body["machines"][2]["bundle"]["bundleUrl"] == "/physical-sandbox/bundles/local/0/cart/bundle.json"


def test_a_products_drawing_is_found_and_its_files_served_as_what_they_are(app):
    assert ask(app, "bundles/resolve?product=cart") == (200, {"source": "local", "bundleUrl": "/physical-sandbox/bundles/local/0/cart/bundle.json", "meshBase": "/physical-sandbox/bundles/local/0/cart/"})
    assert ask(app, "bundles/resolve?product=t%2Fmini%3A1")[1]["source"] == "cache"
    status, body = ask(app, "bundles/resolve?product=nothing")
    assert (status, body["reason"]) == (404, "no-product") and body["message"]["en"] and body["detail"]
    status, kind, raw = call(app, "bundles/local/0/cart/bundle.json")
    assert (status, kind) == (200, "application/json") and json.loads(raw)["displayName"] == "Cart"
    assert call(app, "bundles/cache/t/mini/1/assets/base.bin") == (200, "application/octet-stream", b"\x01\x02")
    assert call(app, "bundles/local/0/cart/assets/skin.png")[:2] == (200, "image/png")
    for path in ("bundles/cache/t/mini/1/manifest.json", "bundles/local/0/cart/../crate/bundle.json", "bundles/local/0/cart/%2e%2e/crate/bundle.json",
                 "bundles/other/0/cart/bundle.json", "bundles/catalog/t/nothing/1/bundle.json", "bundles/local/9/cart/bundle.json"):
        assert call(app, path)[0] == 404, path


def test_placing_moving_and_removing_over_http(app):
    assert ask(app, "machines")[0] == 200                                    # the listing says the crate is a thing
    status, body = ask(app, "scene/place", {"product": "crate", "xyz": [1, 1]})
    assert status == 200 and body["device"]["type"] == "item" and body["device"]["shape"] == {"sizeM": [0.4, 0.3, 0.2]}
    assert ask(app, "scene/place", {"product": "t/mini:1", "xyz": [0, 0, 0.7], "yaw": 1})[1]["device"]["id"] == "mini-1"
    assert ask(app, "scene/place", {"id": "mini-1", "product": "t/mini:1", "xyz": [2, 2]})[1]["device"]["pose"] == {"xyz": [2, 2, 0.7], "rpy": [0, 0, 0]}
    status, body = ask(app, "scene/place", {"product": "t/mini:1"})
    assert (status, body["reason"], body["error"]) == (400, "bad-place", "ロボットと置く位置（x, y）を指定してください")
    assert ask(app, "scene/remove", {"id": "crate-1"}) == (200, {"removed": "crate-1"})
    assert ask(app, "scene/remove", {"id": "crate-1"})[0] == 404
    scene = ask(app, "scene")[1]
    assert [d["id"] for d in scene["devices"]] == ["mini-1"]
    assert json.loads(open(app.hub._scene_file).read()) == scene
    status, body = ask(app, "pane/status")
    assert status == 200 and body["site"] == "local" and body["status"]["recorded"] == 1   # the move by hand is a state kept


def test_the_site_is_set_by_name(app):
    assert ask(app, "scene/site", {"site": "tokyo"})[1]["site"] == "tokyo"
    assert ask(app, "scene/site", {"site": "a/b"})[1]["reason"] == "bad-site"
    assert ask(app, "scene/site", {})[1]["site"] == "local"

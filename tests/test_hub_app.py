"""The stage as the page meets it: its calls over HTTP, and what it is told over the comms."""
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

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


def page_post(app, path):
    """A POST with nothing sent, as the page makes it: its own header alone."""
    status, _, raw = call(app, path, b"", {"X-PS-Pane": "1"})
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


def test_a_placed_robot_is_given_a_colour_and_none_over_http_and_keeps_it_when_moved_written_and_opened(app):
    ask(app, "scene/place", {"product": "cart", "xyz": [1, 1]})
    status, body = ask(app, "scene/render", {"id": "cart-1", "colorHex": "#2FBF71"})
    assert status == 200 and body["device"]["render"] == {"colorHex": "#2fbf71"}
    assert ask(app, "scene")[1]["devices"][0]["render"] == {"colorHex": "#2fbf71"}
    ask(app, "scene/place", {"id": "cart-1", "product": "cart", "xyz": [2, 2], "yaw": 1})
    assert ask(app, "scene")[1]["devices"][0]["render"] == {"colorHex": "#2fbf71"}  # moved: the colour stays
    record = json.loads(open(ask(app, "record/export", {})[1]["file"]).read())
    assert record["equipment"]["devices"][0]["render"] == {"colorHex": "#2fbf71"}
    assert json.loads(open(app.hub._scene_file).read())["devices"][0]["render"] == {"colorHex": "#2fbf71"}
    status, body = ask(app, "scene/render", {"id": "cart-1", "colorHex": None})
    assert status == 200 and "render" not in body["device"] and "render" not in ask(app, "scene")[1]["devices"][0]
    assert ask(app, "stream/play", {"record": record, "file": "coloured.record.json"})[0] == 200
    assert ask(app, "scene")[1]["devices"][0]["render"] == {"colorHex": "#2fbf71"}  # opened again: coloured
    for bad in ({"id": "cart-1", "colorHex": "green"}, {"id": "cart-1", "colorHex": "#12345"}, {"id": "cart-1"}, {"id": "cart-1", "colorHex": 5}):
        status, body = ask(app, "scene/render", bad)
        assert (status, body["reason"], body["error"], body["message"]["en"]) == (
            400, "bad-render", "色は #rrggbb の形（例: #ff8a3d）か、色なし（null）で指定してください",
            "Give the colour as #rrggbb (for example #ff8a3d), or null for no colour"), bad
    status, body = ask(app, "scene/render", {"id": "nobody", "colorHex": "#000000"})
    assert (status, body["reason"]) == (404, "no-device")


def test_a_placed_robot_is_drawn_plain_or_in_its_product_colours_by_kind_over_http_and_plain_is_kept_when_written_and_opened(app):
    ask(app, "scene/place", {"product": "cart", "xyz": [1, 1]})
    assert "render" not in ask(app, "scene")[1]["devices"][0]  # placed: no render, the product colours
    status, body = ask(app, "scene/render", {"id": "cart-1", "kind": "plain"})
    assert status == 200 and body["device"]["render"] == {"kind": "plain"}
    assert ask(app, "scene")[1]["devices"][0]["render"] == {"kind": "plain"}
    record = json.loads(open(ask(app, "record/export", {})[1]["file"]).read())
    assert record["equipment"]["devices"][0]["render"] == {"kind": "plain"}
    assert json.loads(open(app.hub._scene_file).read())["devices"][0]["render"] == {"kind": "plain"}
    assert ask(app, "scene/render", {"id": "cart-1", "colorHex": "#E5484D"})[1]["device"]["render"] == {"colorHex": "#e5484d"}  # a colour replaces the kind
    assert ask(app, "scene/render", {"id": "cart-1", "kind": "plain"})[1]["device"]["render"] == {"kind": "plain"}  # plain replaces the colour
    status, body = ask(app, "scene/render", {"id": "cart-1", "kind": "product"})
    assert status == 200 and "render" not in body["device"] and "render" not in ask(app, "scene")[1]["devices"][0]
    assert ask(app, "stream/play", {"record": record, "file": "plain.record.json"})[0] == 200
    assert ask(app, "scene")[1]["devices"][0]["render"] == {"kind": "plain"}  # opened again: plain
    for bad in ({"id": "cart-1", "kind": "surface"}, {"id": "cart-1", "kind": 5}, {"id": "cart-1", "kind": None},
                {"id": "cart-1", "kind": "plain", "colorHex": "#000000"}):
        status, body = ask(app, "scene/render", bad)
        assert (status, body["reason"], body["error"], body["message"]["en"]) == (
            400, "bad-render-kind", "見た目は kind に \"plain\"（色なし）か \"product\"（色あり）、または colorHex に色を指定してください",
            'Give kind as "plain" (no colour) or "product" (product colours), or a colour in colorHex'), bad
    status, body = ask(app, "scene/render", {"id": "nobody", "kind": "plain"})
    assert (status, body["reason"]) == (404, "no-device")


def test_the_site_is_set_by_name(app):
    assert ask(app, "scene/site", {"site": "tokyo"})[1]["site"] == "tokyo"
    assert ask(app, "scene/site", {"site": "a/b"})[1]["reason"] == "bad-site"
    assert ask(app, "scene/site", {})[1]["site"] == "local"


# ---- backgrounds ----

from test_hub_backgrounds import FRAME, layer, ply, SPLAT_FIELDS  # noqa: E402

JPEG = bytes([0xFF, 0xD8, 0xFF, 0xE0]) + bytes(500)
PAGE = {"X-PS-Pane": "1", "Content-Type": "application/octet-stream"}


def upload(app, body, name="desk.jpg", want=None, path="scene/background"):
    headers = {**PAGE, "X-PS-Name": urllib.parse.quote(name), **({"X-PS-Want": want} if want else {})}
    status, _, raw = call(app, path, body, headers)
    return status, json.loads(raw)


def test_a_picture_becomes_the_background_and_is_given_back_as_what_it_is(app):
    assert upload(app, JPEG, "C:\\photos\\机 の写真.jpg") == (200, {"background": {"kind": "still", "name": "机 の写真.jpg"}})
    assert ask(app, "scene")[1]["background"] == {"kind": "still", "name": "机 の写真.jpg"}
    assert call(app, "scene/background") == (200, "image/jpeg", JPEG)
    webm = bytes([0x1A, 0x45, 0xDF, 0xA3]) + bytes(100)
    assert upload(app, webm, "walk.webm")[1] == {"background": {"kind": "video", "name": "walk.webm"}}
    assert call(app, "scene/background")[:2] == (200, "video/webm")
    import os
    assert sorted(os.listdir(app.hub.dirs["backgrounds"])) == ["walk.webm"]     # only the one in use is kept


def test_what_is_no_background_is_refused_in_the_words_of_what_was_asked_for(app):
    status, body = upload(app, b"<html>hello</html>", "page.html")
    assert (status, body["reason"]) == (415, "not-picture") and "PNG" in body["message"]["en"]
    assert upload(app, b"ply\nnot a splat\nend_header\n", "cloud.ply", want="splat")[1]["message"]["en"] == "Choose a .ply or .spz file for a 3DGS"
    assert upload(app, b"hello", "a.usd", want="usd")[1]["message"]["en"] == "Choose a .usd, .usda, .usdc or .usdz file for a USD"
    status, _, raw = call(app, "scene/background", {"kind": "still"})
    assert (status, json.loads(raw)["reason"]) == (415, "not-picture")              # JSON is not a background
    assert call(app, "scene/background")[0] == 404 and ask(app, "scene")[1]["background"] is None
    import os
    assert not os.path.isdir(app.hub.dirs["backgrounds"]) or os.listdir(app.hub.dirs["backgrounds"]) == []


def test_a_file_over_the_limit_is_refused_before_or_while_it_comes(app):
    app.limits.update(media=2000, scene=5000)
    status, body = upload(app, JPEG + bytes(2000))
    assert (status, body["reason"], body["message"]["en"]) == (413, "too-large", "The background file is too large (50 MB at most)")
    splat = ply(SPLAT_FIELDS) + bytes(6000)
    assert upload(app, splat, "room.ply", want="splat")[1]["message"]["en"] == "A 3DGS or a USD file can be 1 GB at most"
    status, body = upload(app, JPEG + bytes(2000), "big.jpg", want="splat")         # asked for as a 3DGS, a picture by its bytes
    assert (status, body["message"]["en"]) == (413, "The background file is too large (50 MB at most)")
    assert upload(app, ply(SPLAT_FIELDS) + bytes(3000), "room.ply", want="splat")[0] == 200   # a 3DGS has the larger limit
    import os
    assert os.listdir(app.hub.dirs["backgrounds"]) == ["room.ply"]


def test_a_3dgs_is_no_picture_the_camera_goes_and_its_own_frame_gives_its_floor(app):
    import hashlib
    from test_hub_core import CAMERA, FLOOR
    from physical_sandbox.hub import backgrounds
    app.hub.set_scene({"camera": CAMERA, "floor": FLOOR})
    splat = ply(SPLAT_FIELDS) + bytes(100)
    sha = hashlib.sha256(splat).hexdigest()
    assert upload(app, splat, "room.ply", want="splat") == (200, {"background": {"kind": "splat", "name": "room.ply", "sha256": sha, "bytes": len(splat)}})
    scene = ask(app, "scene")[1]
    assert scene["camera"] is None and scene["floor"] is None
    assert call(app, "scene/background") == (200, "application/octet-stream", splat)
    status, _, raw = call(app, "scene/background-frame")
    assert (status, raw) == (204, b"")
    backgrounds.write_frame(app.hub.dirs["backgrounds"], "room.ply", {**FRAME, "sha256": sha, "bytes": len(splat)})
    assert ask(app, "scene/background-frame") == (200, {**FRAME, "sha256": sha, "bytes": len(splat)})
    app.hub.set_scene({"siteFrameId": "f1"})
    assert upload(app, splat, "room.ply", want="splat")[0] == 200                  # the same file again: its frame is its floor
    scene = ask(app, "scene")[1]
    assert scene["floor"] == backgrounds.floor_of_frame(FRAME) and scene["siteFrameId"] is None
    assert upload(app, JPEG)[0] == 200                                             # a picture keeps the floor; the frame stays for next time
    import os
    assert sorted(os.listdir(app.hub.dirs["backgrounds"])) == ["desk.jpg", "room.ply.frame.json"] and ask(app, "scene")[1]["floor"] is not None


def test_a_usd_that_names_other_files_is_refused_naming_them(app):
    refs = layer('def "A" (\n    references = [@a.usd@, @b.usd@, @c.usd@, @d.usd@]\n) {}').encode()
    status, body = upload(app, refs, "scene.usda", want="usd")
    assert (status, body["reason"], body["files"]) == (422, "usd-refs", ["a.usd", "b.usd", "c.usd", "d.usd"])
    assert "a.usd, b.usd, c.usd and 1 more" in body["message"]["en"] and "a.usd、b.usd、c.usd ほか 1 つ" in body["message"]["ja"]
    assert ask(app, "scene")[1]["background"] is None
    flat = layer('def Xform "World" {}').encode()
    assert upload(app, flat, "flat.usda", want="usd")[1]["background"]["kind"] == "usd"


def test_a_3dgs_takes_a_collision_mesh_kept_by_the_files_own_fingerprint(app):
    glb = b"glTF" + (2).to_bytes(4, "little") + bytes(40)
    status, body = upload(app, glb, "room.collision.glb", path="scene/background-collision")
    assert (status, body["reason"]) == (409, "not-splat")
    assert call(app, "scene/background-collision")[0] == 204
    upload(app, ply(SPLAT_FIELDS), "room.ply")
    assert upload(app, b"not a glb at all", "x.glb", path="scene/background-collision")[1]["reason"] == "not-collision-mesh"
    assert upload(app, glb, "room.collision.glb", path="scene/background-collision") == (200, {"bytes": len(glb)})
    assert call(app, "scene/background-collision") == (200, "model/gltf-binary", glb)
    upload(app, JPEG)
    assert call(app, "scene/background-collision")[0] == 204
    upload(app, ply(SPLAT_FIELDS), "room.ply")
    assert call(app, "scene/background-collision")[2] == glb                        # kept while another background was shown


def test_a_place_on_the_map_or_this_computers_camera_as_the_background(app):
    from test_hub_core import CAMERA
    app.hub.set_scene({"camera": CAMERA})
    geo = {"kind": "geo", "lat": 42.65132, "lon": 143.18545, "bearingDeg": 90}
    assert ask(app, "scene/background-geo", {"text": "42.65132, 143.18545"}) == (200, {"background": geo})
    assert ask(app, "scene")[1]["camera"] is None
    assert ask(app, "scene/background-geo", {"lat": 35.0, "lon": 139.0})[1]["background"]["lat"] == 35.0
    for bad in ({"text": "tokyo"}, {"text": "95, 10"}, {"lat": "35", "lon": 139}, {}):
        assert ask(app, "scene/background-geo", bad)[1]["reason"] == "bad-place", bad
    assert ask(app, "scene/background-camera", {"off": True})[1]["background"]["kind"] == "geo"    # off takes its own kind away only
    assert ask(app, "scene/background-geo", {"off": True}) == (200, {"background": None})
    assert ask(app, "scene/background-camera", {"on": True}) == (200, {"background": {"kind": "camera"}})
    assert ask(app, "scene/background-geo", {"off": True})[1]["background"] == {"kind": "camera"}
    assert ask(app, "scene/background-camera", {})[1]["reason"] == "bad-camera"
    assert ask(app, "scene/background-camera", {"off": True}) == (200, {"background": None})


# ---- the floor, the camera, the fixed points ----

DESK = {"pixels": [{"u": 227, "v": 212}, {"u": 405, "v": 207}, {"u": 435, "v": 275}, {"u": 210, "v": 283}], "width": 640, "height": 480}


def test_the_floor_decided_on_a_picture_gives_the_camera_and_the_floor(app):
    status, body = ask(app, "scene/floor", {**DESK, "edgesM": [1, 0.6]})
    assert status == 200 and body["edgesM"] == [1, 0.6] and body["derived"] is False and body["mirrored"] is False
    assert body["camera"]["intr"]["fx"] == pytest.approx(417.12374125911475) and len(body["camera"]["extr"]["R"]) == 9 and body["residualPx"] < 3
    assert body["floor"] == {"corners": [{"x": 0, "y": 0, "z": 0}, {"x": 1, "y": 0, "z": 0}, {"x": 1, "y": 0, "z": 0.6}, {"x": 0, "y": 0, "z": 0.6}], "edgesM": [1, 0.6]}
    scene = ask(app, "scene")[1]
    assert scene["camera"] == body["camera"] and scene["floor"] == body["floor"] and scene["siteFrameId"] is None


@pytest.mark.parametrize("body, status, reason", [
    ({"pixels": DESK["pixels"][:3], "width": 640, "height": 480, "edgesM": [1, 0.6]}, 400, "bad-floor"), ({**DESK, "width": 0, "edgesM": [1, 0.6]}, 400, "bad-floor"),
    ({**DESK, "edgesM": [1]}, 400, "bad-floor"), ({**DESK, "edgesM": [1, -1]}, 400, "bad-floor"), ({**DESK}, 400, "bad-floor"),
    ({**DESK, "pixels": list(reversed(DESK["pixels"])), "edgesM": [1, 0.6]}, 422, "mirrored"),
    ({"pixels": [{"u": 100, "v": 100}, {"u": 300, "v": 100}, {"u": 300, "v": 250}, {"u": 100, "v": 250}], "width": 640, "height": 480, "edgesM": [2, None]}, 400, "bad-floor"),
    ({"points": [{"x": 0, "y": 0, "z": 0}] * 4, "edgesM": [1, 1], "eye": {"x": 0, "y": 2, "z": 0}}, 400, "bad-floor"),
])
def test_a_floor_that_cannot_be_decided_is_refused_with_its_reason(app, body, status, reason):
    got, answer = ask(app, "scene/floor", body)
    assert (got, answer["reason"]) == (status, reason) and answer["message"]["en"] and ask(app, "scene")[1]["floor"] is None


def test_the_floor_decided_on_a_3dgs_writes_where_the_file_stands(app):
    import hashlib
    splat = ply(SPLAT_FIELDS) + bytes(64)
    upload(app, splat, "room.ply", want="splat")
    points = [{"x": 0.3, "y": -1.1, "z": 4}, {"x": 4.3, "y": -1.1, "z": 4}, {"x": 4.3, "y": -1.1000000000000008, "z": -2}, {"x": 0.3, "y": -1.1000000000000008, "z": -2}]
    assert ask(app, "scene/floor", {"points": points, "edgesM": [2, 3], "eye": {"x": 2.3, "y": -4.300000000000002, "z": -6}}) == (200, {"edgesM": [2, 3], "derived": True})
    scene = ask(app, "scene")[1]
    assert scene["floor"] == {"corners": [{"x": 0, "y": 0, "z": 0}, {"x": 2, "y": 0, "z": 0}, {"x": 2, "y": 0, "z": 3}, {"x": 0, "y": 0, "z": 3}], "edgesM": [2, 3]} and scene["camera"] is None
    frame = ask(app, "scene/background-frame")[1]
    assert frame["v"] == 1 and frame["matrix"][0] == 0.5 and frame["points"] == points and frame["edgesM"] == [2, 3]
    assert (frame["sha256"], frame["bytes"]) == (hashlib.sha256(splat).hexdigest(), len(splat))
    status, body = ask(app, "scene/floor", {"points": list(reversed(points)), "edgesM": [2, 3], "eye": {"x": 2.3, "y": -4.3, "z": -6}})
    assert (status, body["reason"]) == (422, "mirrored")
    off = [*points[:3], {"x": 0.3, "y": 1.5, "z": -2}]
    assert ask(app, "scene/floor", {"points": off, "edgesM": [2, 3], "eye": {"x": 2.3, "y": -4.3, "z": -6}})[1]["reason"] == "not-plane"


def test_a_camera_lined_up_by_eye_is_taken_as_it_is_on_a_picture_only(app):
    from test_hub_core import CAMERA, FLOOR
    camera = {"intr": {**CAMERA["intr"]}, "extr": CAMERA["extr"]}
    assert ask(app, "scene/camera", {"camera": camera})[1]["reason"] == "not-picture"
    upload(app, JPEG)
    status, body = ask(app, "scene/camera", {"camera": camera, "floor": FLOOR})
    assert status == 200 and body == {"camera": {"intr": {**CAMERA["intr"], "dist": [0, 0, 0, 0, 0]}, "extr": CAMERA["extr"]}, "floor": FLOOR}
    for bad in ({}, {"camera": {"intr": {**CAMERA["intr"], "fx": 0}, "extr": CAMERA["extr"]}}, {"camera": {"intr": CAMERA["intr"], "extr": {"R": [2, 0, 0, 0, 1, 0, 0, 0, 1], "t": [0, 0, 0]}}},
                {"camera": {"intr": CAMERA["intr"], "extr": {"R": [-1, 0, 0, 0, 1, 0, 0, 0, 1], "t": [0, 0, 0]}}}, {"camera": camera, "floor": {"corners": [], "edgesM": [1, 1]}}):
        assert ask(app, "scene/camera", bad)[1]["reason"] == "bad-camera", bad


def test_the_fixed_points_site_is_kept_with_the_camera_and_never_carries_a_pixel(app):
    from test_hub_core import CAMERA
    site = {"id": "s-1765000000000", "createdAt": 1, "updatedAt": 2, "floor": None, "camera": {"width": 640, "height": 480, "more": 1},
            "fixedPoints": [{"id": "p1", "kind": "floor", "site": {"x": 1, "y": 0, "z": 2}, "note": "door", "extra": 1}],
            "lineups": [{"at": 5, "method": "eye", "residualPx": 1.5}]}
    assert ask(app, "scene/fixed-site", {"site": site})[1]["reason"] == "not-picture"
    upload(app, JPEG)
    ask(app, "scene/camera", {"camera": CAMERA})
    status, body = ask(app, "scene/fixed-site", {"site": site})
    kept = {"id": "s-1765000000000", "createdAt": 1, "updatedAt": 2, "floor": None, "camera": {"width": 640, "height": 480},
            "fixedPoints": [{"id": "p1", "kind": "floor", "site": {"x": 1, "y": 0, "z": 2}, "note": "door"}],
            "lineups": [{"at": 5, "method": "eye", "residualPx": 1.5, "residualM": None, "device": None}]}
    assert (status, body) == (200, {"fixedSite": kept}) and ask(app, "scene")[1]["siteFrameId"] == "s-1765000000000"
    for bad in ({**site, "id": "x"}, {**site, "fixedPoints": [{**site["fixedPoints"][0], "pixel": {"u": 1, "v": 2}}]}, {**site, "fixedPoints": [{**site["fixedPoints"][0], "kind": "other"}]},
                {**site, "lineups": [{"at": 5, "method": "guess"}]}, {**site, "createdAt": "1"}, {**site, "floor": {"source": "other", "corners": []}}, "x"):
        assert ask(app, "scene/fixed-site", {"site": bad})[1]["reason"] == "bad-site", bad
    ask(app, "scene/camera", {"camera": CAMERA})                         # a camera lined up again: the points were not decided on it
    scene = ask(app, "scene")[1]
    assert "fixedSite" not in scene and scene["siteFrameId"] is None
    ask(app, "scene/fixed-site", {"site": site})
    assert ask(app, "scene/fixed-site", {"off": True}) == (200, {"fixedSite": None}) and "fixedSite" not in ask(app, "scene")[1]


# ---- records over the calls: opening, playing, stopping, clearing, exporting, saving ----

from test_record_send import RECORD  # noqa: E402


def test_a_record_file_is_opened_and_played_with_its_position_and_its_motion(app):
    status, body = ask(app, "stream/play", {"record": RECORD, "file": "walk.record.json"})
    assert status == 200 and (body["source"], body["count"], body["duration"], body["unmatched"]) == ("walk.record.json", 5, 2.0, [])
    assert body["status"]["opened"] == {"file": "walk.record.json"} and body["status"]["playing"]["source"] == "walk.record.json"
    assert [d["id"] for d in ask(app, "scene")[1]["devices"]] == ["so101-1", "scout-1"]
    assert page_post(app, "stream/stop")[1]["status"]["playing"] is None
    # its position alone: stood, nothing plays
    status, body = ask(app, "stream/play", {"record": RECORD, "file": "walk.record.json", "position": True, "motion": False})
    assert (body["count"], body["status"]["playing"]) == (0, None)
    # played again from the hub's copy
    assert ask(app, "stream/play", {"replay": True})[1]["count"] == 5
    for bad in ({}, {"record": "x"}, {"record": RECORD, "position": False, "motion": False}):
        assert ask(app, "stream/play", bad)[0] == 400, bad
    assert page_post(app, "stream/clear")[1]["status"]["recorded"] == 0


def test_the_motion_alone_plays_on_what_stands_names_the_robots_with_no_partner_and_is_opened_as_laid(app, tmp_path):
    put_bundle(tmp_path / "cache" / "catalog" / "physical-sandbox" / "scout" / "1", {"kind": "machine", "links": {}})
    ask(app, "scene/place", {"id": "car", "product": "physical-sandbox/scout:1", "xyz": [10, 0], "yaw": 0})
    status, body = ask(app, "stream/play", {"record": {**RECORD, "name": "Walk"}, "file": "walk.record.json", "position": False, "motion": True})
    assert status == 200 and body["unmatched"] == ["left"] and body["count"] == 3
    # 2026-12-16 (the owner): the record laid is the opened one (記録 ▾'s line, 比べる's A, what a save writes)
    assert body["status"]["opened"] == {"file": "walk.record.json", "laid": True}
    scene = ask(app, "scene")[1]
    assert [d["id"] for d in scene["devices"]] == ["car"] and scene["devices"][0]["pose"]["xyz"] == [10, 0, 0]   # it stands where it was put
    opened = ask(app, "record/opened")[1]
    assert opened["source"] == {"file": "walk.record.json"}
    assert [(d["id"], d["pose"]["xyz"]) for d in opened["record"]["equipment"]["devices"]] == [("car", [10, 0, 0])]
    assert [t["deviceId"] for t in opened["record"]["traces"]] == ["car"]
    saved = json.loads(open(ask(app, "record/export", {})[1]["file"]).read())                                    # what a save writes
    assert [d["id"] for d in saved["equipment"]["devices"]] == ["car"] and [t["deviceId"] for t in saved["traces"]] == ["car"]
    assert saved["name"] == "Walk"
    assert ask(app, "stream/play", {"replay": True, "position": False, "motion": True})[1]["count"] == 3
    stood = ask(app, "stream/play", {"replay": True, "position": True, "motion": True})[1]                      # with its position it is stood
    assert stood["status"]["opened"] == {"file": "walk.record.json"} and stood["count"] == 5


def test_a_record_is_laid_on_a_stage_whose_floor_is_smaller_than_a_record_may_bring(app, tmp_path):
    """2026-12-16: the floor fitted on a strip of tape (0.061 m; the article's) stopped a dataset from playing — the
    record laid carried the stage's floor, and was read back as a record, whose floor must be 0.2 m across."""
    put_bundle(tmp_path / "cache" / "catalog" / "physical-sandbox" / "scout" / "1", {"kind": "machine", "links": {}})
    small = [{"x": 0, "y": 0, "z": 0}, {"x": 0.061, "y": 0, "z": 0}, {"x": 0.061, "y": 0, "z": 0.129}, {"x": 0, "y": 0, "z": 0.129}]
    app.hub.set_scene({"floor": {"corners": small, "edgesM": [0.061, 0.129]}})
    ask(app, "scene/place", {"id": "car", "product": "physical-sandbox/scout:1", "xyz": [10, 0], "yaw": 0})
    status, body = ask(app, "stream/play", {"record": RECORD, "file": "walk.record.json", "position": False, "motion": True})
    assert status == 200, body
    assert body["count"] == 3 and body["status"]["opened"] == {"file": "walk.record.json", "laid": True}
    assert ask(app, "stream/play", {"replay": True, "position": False, "motion": True})[1]["count"] == 3
    assert app.hub.status()["playing"]["source"] == "walk.record.json"


def test_a_stage_whose_floor_is_a_strip_of_tape_is_exported_as_a_record_with_that_floor(app):
    """2026-12-16 (the owner): a small floor is a floor — the article's (0.061 m by 0.129 m) is written as a record."""
    small = [{"x": 0, "y": 0, "z": 0}, {"x": 0.061, "y": 0, "z": 0}, {"x": 0.061, "y": 0, "z": 0.129}, {"x": 0, "y": 0, "z": 0.129}]
    app.hub.set_scene({"floor": {"corners": small, "edgesM": [0.061, 0.129]}})
    ask(app, "scene/place", {"product": "cart", "xyz": [0.03, 0.05]})
    status, body = ask(app, "record/export", {})
    assert status == 200, body
    record = json.loads(open(body["file"]).read())
    assert record["floor"]["corners"] == small
    assert [[m["x"], m["y"], m["z"]] for m in record["markers"]] == [[0, 0, 0], [0.061, 0, 0]]


def test_an_export_answers_the_file_it_wrote(app):
    ask(app, "scene/place", {"product": "cart", "xyz": [1, 1]})
    status, body = ask(app, "record/export", {})
    assert status == 200 and body["name"] == "record.record.json" and json.loads(open(body["file"]).read())["schemaVersion"] == 3


def test_a_save_signed_out_is_kept_on_this_computer_and_goes_once_signed_in(app, catalog_server, tmp_path, monkeypatch):
    from physical_sandbox import push
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    put_bundle(tmp_path / "cache" / "catalog" / "physical-sandbox" / "scout" / "1", {"kind": "machine", "links": {}})
    ask(app, "scene/place", {"id": "car", "product": "physical-sandbox/scout:1", "xyz": [1, 1]})
    status, body = ask(app, "record/save", {"mode": "new", "name": "my-walk", "title": "a walk"})
    assert status == 200 and body["saved"] is False and body["unsent"] == "my-walk" and body["skipped"] == []
    assert body["reasonWords"]["en"] and body["reason"] == body["reasonWords"]["ja"]
    row = ask(app, "pane/status")[1]["status"]["unsent"]
    assert row == [{"name": "my-walk", "ref": "my-walk", "mode": "new", "title": "a walk", "file": row[0]["file"]}]
    assert row[0]["file"].endswith("unsent/my-walk.record.json")
    assert page_post(app, "unsent/send")[1]["sent"] == []                         # signed out: none is tried
    push._keep(f"http://127.0.0.1:{catalog_server.port}", "tok-1", 3600, handle="ada")
    status, body = page_post(app, "unsent/send")
    assert [(s["name"], s["ref"], s["version"], s["mode"]) for s in body["sent"]] == [("my-walk", "ada/my-walk", "1", "new")] and body["left"] == []
    assert catalog_server.items[("ada", "my-walk")]["versions"]["1"]["record"]["name"] == "a walk"
    assert ask(app, "pane/status")[1]["status"]["unsent"] == []
    # signed in: saved at once; it is the opened record from then on, and a save over it makes its next version
    status, body = ask(app, "record/save", {"mode": "new", "title": "second"})
    assert status == 200 and body["saved"] is True and body["ref"].startswith("ada/rec-r-") and body["version"] == "1" and body["mode"] == "new"
    opened = ask(app, "pane/status")[1]["status"]["opened"]
    assert opened == {"ref": body["ref"], "version": "1", "own": True}
    ask(app, "scene/place", {"id": "car", "product": "physical-sandbox/scout:1", "xyz": [2, 2]})
    status, over = ask(app, "record/save", {"mode": "over"})
    assert (over["saved"], over["ref"], over["version"]) == (True, body["ref"], "2")
    assert ask(app, "record/save", {"mode": "new", "name": "my-walk"})[1]["reason"] == "taken"
    for bad, reason in (({"mode": "new", "name": "Bad Name"}, "bad-name"), ({"mode": "other"}, "bad-mode")):
        assert ask(app, "record/save", bad)[1]["reason"] == reason


def test_a_save_over_needs_ones_own_opened_record_and_a_kept_copy_can_be_taken_away(app):
    assert ask(app, "record/save", {"mode": "over"}) [1]["reason"] == "not-own"
    ask(app, "scene/place", {"product": "cart", "xyz": [1, 1]})
    kept = ask(app, "record/save", {"mode": "new", "name": "kept-one"})[1]
    assert kept["saved"] is False
    # the line says where it is, and it can be taken out as it would have gone (growth pending 39)
    row = ask(app, "pane/status")[1]["status"]["unsent"][0]
    assert row["name"] == "kept-one" and row["file"].endswith("kept-one.record.json") and row["local"] == ["cart"], row
    status, copy = ask(app, "unsent/record?name=kept-one")
    assert status == 200 and copy["file"] == "kept-one.record.json" and copy["record"] == json.loads(Path(row["file"]).read_text())
    for other in ("nothing", "../scene", "kept-one.record.json"):
        assert ask(app, f"unsent/record?name={other}")[0] == 404
    assert ask(app, "unsent/remove", {"name": "nothing"})[1]["reason"] == "no-unsent"
    status, body = ask(app, "unsent/remove", {"name": "kept-one"})
    assert status == 200 and body["removed"] == "kept-one" and body["status"]["unsent"] == []


def test_a_trials_episode_is_listed_and_opened_from_the_page(app, tmp_path):
    from test_hub_trials import make_trial
    assert ask(app, "trials") == (200, {"episodes": []})
    make_trial(tmp_path / "work")
    status, body = ask(app, "trials")
    assert status == 200 and body["episodes"][1] == {"trial": "pick", "episode": 1, "result": "fail", "reason": "dropped"}
    status, body = ask(app, "stream/play", {"trial": "pick", "episode": 0})
    assert status == 200 and body["source"] == "pick #0" and body["count"] == 5 and body["status"]["opened"] == {"file": "pick #0"}
    assert ask(app, "stream/play", {"trial": "pick", "episode": 7})[1]["reason"] == "no-record"
    assert ask(app, "pane/status")[1]["status"]["can"]["trials"] is True


# ---- records of PS.com, by name ----

def test_a_record_of_ps_com_is_opened_by_its_name_and_ones_own_are_listed(app, catalog_server, tmp_path, monkeypatch):
    from physical_sandbox import push
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    raw = json.dumps({**RECORD, "name": "a walk"}).encode()
    catalog_server.put_record("ada", "walk", "1", raw, "public")
    catalog_server.put_record("ada", "walk", "2", raw, "public")
    catalog_server.put_record("bob", "secret", "1", raw, "private")
    catalog_server.items[("ada", "walk")]["display"] = {"ja": "a walk"}
    assert ask(app, "records/mine") == (200, {"signedIn": False, "rows": []})
    status, body = ask(app, "stream/play", {"ref": "ada/walk"})
    assert status == 200 and (body["source"], body["count"]) == ("ada/walk:2", 5)
    assert body["status"]["opened"] == {"ref": "ada/walk", "version": "2", "own": False}
    assert ask(app, "stream/play", {"ref": "ada/walk:1"})[1]["status"]["opened"]["version"] == "1"
    assert ask(app, "stream/play", {"replay": True})[1]["source"] == "ada/walk:1"
    for ref, status, reason in (("bob/secret", 404, "not-found"), ("ada/nothing", 404, "not-found"), ("t/mini", 400, "not-a-record"), ("not a ref", 400, "bad-ref"), ("", 400, "no-record")):
        got, answer = ask(app, "stream/play", {"ref": ref})
        assert (got, answer["reason"]) == (status, reason) and answer["message"]["en"], ref
    push._keep(f"http://127.0.0.1:{catalog_server.port}", "tok-1", 3600, handle="ada")
    assert ask(app, "records/mine") == (200, {"signedIn": True, "rows": [{"ref": "ada/walk", "version": "2", "title": "a walk"}]})
    assert ask(app, "stream/play", {"ref": "ada/walk"})[1]["status"]["opened"] == {"ref": "ada/walk", "version": "2", "own": True}
    assert ask(app, "pane/status")[1]["status"]["can"]["pscom"] is True


def test_ps_com_public_records_are_found_by_a_name_as_well_as_opened_by_handle_name(app, catalog_server):
    # 2026-12-15 (the owner): PS.com の公開記録, a row of its own, takes a name as well as handle/name
    from physical_sandbox import push
    raw = json.dumps({**RECORD, "name": "a walk"}).encode()
    catalog_server.put_record("physical-sandbox", "rec-a", "1", raw, "public")
    catalog_server.items[("physical-sandbox", "rec-a")].update(display={"ja": "G1_Node-RED_Test"}, updated=1, updated_at="2026-12-10T00:00:00Z")
    catalog_server.put_record("physical-sandbox", "rec-b", "2", raw, "public")
    catalog_server.items[("physical-sandbox", "rec-b")].update(display={"ja": "G1 walk"}, updated=2, updated_at="2026-12-11T00:00:00Z")
    catalog_server.put_record("ada", "g1-private", "1", raw, "private")
    push._keep(f"http://127.0.0.1:{catalog_server.port}", "tok-1", 3600, handle="ada")
    assert ask(app, "records/search?q=g1") == (200, {"rows": [
        {"ref": "physical-sandbox/rec-b", "version": "2", "title": "G1 walk", "updated": "2026-12-11"},
        {"ref": "physical-sandbox/rec-a", "version": "1", "title": "G1_Node-RED_Test", "updated": "2026-12-10"},
    ]})
    assert catalog_server.auth is None                       # asked as anyone: public records alone
    assert "q=g1" in catalog_server.paths[-1] and "limit=20" in catalog_server.paths[-1] and "kind=record" in catalog_server.paths[-1]
    asked = len(catalog_server.paths)
    assert ask(app, "records/search?q=%20") == (200, {"rows": []})
    assert len(catalog_server.paths) == asked                # no words: PS.com is not asked


def test_with_ps_com_away_the_public_records_are_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", "http://127.0.0.1:9")
    a = StageApp(str(tmp_path / "work"))
    threading.Thread(target=a.serve_forever, daemon=True).start()
    try:
        assert ask(a, "records/search?q=g1") == (200, {"rows": [], "offline": True})
    finally:
        a.shutdown()


def test_with_ps_com_away_a_record_not_pulled_before_is_said_to_be_out_of_reach(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", "http://127.0.0.1:9")
    a = StageApp(str(tmp_path / "work"))
    threading.Thread(target=a.serve_forever, daemon=True).start()
    try:
        status, body = ask(a, "stream/play", {"ref": "ada/walk"})
        assert (status, body["reason"]) == (503, "offline")
        assert ask(a, "records/mine") == (200, {"signedIn": False, "rows": []})
    finally:
        a.shutdown()


# ---- compare: the page reads the opened record itself ----

def test_the_opened_record_is_given_to_the_page_for_comparing(app):
    status, kind, raw = call(app, "record/opened")
    assert (status, raw) == (204, b"")                                       # none opened: nothing, and no fault
    ask(app, "stream/play", {"record": RECORD, "file": "walk.record.json", "motion": False})
    status, body = ask(app, "record/opened")
    assert status == 200 and body == {"record": RECORD, "source": {"file": "walk.record.json"}}
    assert ask(app, "pane/status")[1]["status"]["can"]["compare"] is True


def test_an_episode_and_a_ps_com_record_are_given_to_the_page_for_comparing_without_being_opened(app, catalog_server, tmp_path):
    from test_hub_trials import make_trial
    make_trial(tmp_path / "work")
    ask(app, "stream/play", {"record": RECORD, "file": "walk.record.json", "motion": False})
    status, body = ask(app, "trials/record?trial=pick&episode=1")
    assert status == 200 and body["file"] == "pick #1" and body["record"]["name"] == "pick #1"
    assert body["record"]["source"]["episode"] == 1
    for query in ("trial=pick&episode=7", "trial=pick&episode=x", "trial=pick", "trial=..%2Fpick&episode=0", "episode=0", ""):
        got, answer = ask(app, f"trials/record?{query}")
        assert (got, answer["reason"]) == (404, "no-record") and answer["message"]["en"], query
    raw = json.dumps({**RECORD, "name": "a walk"}).encode()
    catalog_server.put_record("ada", "walk", "1", raw, "public")
    catalog_server.put_record("bob", "secret", "1", raw, "private")
    status, body = ask(app, "records/get?ref=ada%2Fwalk")
    assert status == 200 and (body["ref"], body["version"], body["own"]) == ("ada/walk", "1", False)
    assert body["record"]["name"] == "a walk"
    for ref, status, reason in (("bob%2Fsecret", 404, "not-found"), ("not%20a%20ref", 400, "bad-ref"), ("", 400, "bad-ref")):
        got, answer = ask(app, f"records/get?ref={ref}")
        assert (got, answer["reason"]) == (status, reason) and answer["message"]["en"], ref
    # what is opened is still what was opened
    assert ask(app, "record/opened")[1]["source"] == {"file": "walk.record.json"}


def test_the_background_is_taken_away_whatever_it_is(app):
    from test_hub_core import CAMERA
    upload(app, JPEG, "desk.jpg")
    app.hub.set_scene({"camera": CAMERA})
    assert page_post(app, "scene/background-off") == (200, {"background": None})
    scene = ask(app, "scene")[1]
    assert scene["background"] is None and scene["camera"] is None       # a camera solved on the picture has nothing to look at
    assert call(app, "scene/background")[0] == 404
    assert page_post(app, "scene/background-off") == (200, {"background": None})   # nothing to take away: no fault
    for kind, make in (("geo", lambda: ask(app, "scene/background-geo", {"lat": 35.0, "lon": 139.0})), ("camera", lambda: ask(app, "scene/background-camera", {"on": True}))):
        make()
        assert ask(app, "scene")[1]["background"]["kind"] == kind
        assert ask(app, "scene/background-off", {}) == (200, {"background": None})


def test_the_lists_of_ps_com_are_read_through_the_stage_signed_in_and_none_signed_out(app, catalog_server, tmp_path, monkeypatch):
    # 2026-12-14: the pane page's 配置 opens a list first (the same page as Node-RED's; place-lists.ts)
    from physical_sandbox import push
    from physical_sandbox.hub import pscom
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    asked = []

    def fake(method, url, *, token=None, body=None, content_type=None):
        asked.append((method, url.split("/api/", 1)[1], token))
        if url.endswith("/api/lists"):
            return {"lists": [{"id": "a1", "name": "", "default": True}], "auto": [{"id": "auto:own"}]}
        return {"list": {"id": "a1"}, "items": [{"item": "t/mini", "version": "1", "status": "ok", "ref": "t/mini:1"}]}

    monkeypatch.setattr(pscom, "_call", fake)
    assert ask(app, "lists") == (200, {"signedIn": False, "lists": [], "auto": []})
    assert asked == []
    push._keep(f"http://127.0.0.1:{catalog_server.port}", "tok-1", 3600, handle="ada")
    assert ask(app, "lists") == (200, {"signedIn": True, "lists": [{"id": "a1", "name": "", "default": True}], "auto": [{"id": "auto:own"}]})
    status, body = ask(app, "lists/a1")
    assert status == 200 and body["items"][0]["ref"] == "t/mini:1"
    assert asked[-1] == ("GET", "lists/a1", "tok-1")
    assert ask(app, "lists/..%2Fx")[0] == 400


def test_a_datasets_episode_with_both_boxes_goes_onto_a_robot_of_its_product_standing_which_stays_where_it_was_put(app, tmp_path):
    """2026-12-15 (the owner, case A), as PS.com and the Node-RED pane do."""
    from test_record_send import DATASET
    put_bundle(tmp_path / "cache" / "catalog" / "physical-sandbox" / "so101" / "1", {"kind": "machine", "links": {}})
    ask(app, "scene/place", {"id": "arm", "product": "physical-sandbox/so101:1", "xyz": [0.3, 0.4], "yaw": 0.5})
    status, body = ask(app, "stream/play", {"record": DATASET, "file": "lerobot/demo#3", "position": True, "motion": True})
    assert status == 200 and body["unmatched"] == [] and body["count"] == 2 and body["status"]["opened"] == {"file": "lerobot/demo#3", "laid": True}
    scene = ask(app, "scene")[1]
    assert [(d["id"], d["pose"]["xyz"]) for d in scene["devices"]] == [("arm", [0.3, 0.4, 0])]
    ask(app, "scene/remove", {"id": "arm"})
    status, body = ask(app, "stream/play", {"record": DATASET, "file": "lerobot/demo#3"})
    assert body["status"]["opened"] == {"file": "lerobot/demo#3"} and [d["id"] for d in ask(app, "scene")[1]["devices"]] == ["so101-1"]

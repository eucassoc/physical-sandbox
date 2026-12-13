"""The stage's hub: the scene (kept in the work folder), what is placed, the states and what the page is told."""
import json

import pytest

from hub_helpers import FakeClock, make_hub
from physical_sandbox.hub.core import Hub, apply_state, is_topic_name, normalize_scene
from physical_sandbox.hub.server import Answer

EMPTY = {"site": "local", "siteFrameId": None, "background": None, "camera": None, "floor": None, "devices": [], "names": {}}
FLOOR = {"corners": [{"x": 0, "y": 0, "z": 0}, {"x": 2, "y": 0, "z": 0}, {"x": 2, "y": 0, "z": 3}, {"x": 0, "y": 0, "z": 3}], "edgesM": [2, 3]}
CAMERA = {"intr": {"fx": 800, "fy": 800, "cx": 320, "cy": 240, "width": 640, "height": 480}, "extr": {"R": [1, 0, 0, 0, 1, 0, 0, 0, 1], "t": [0, 0, 0]}}


@pytest.mark.parametrize("name, ok", [("arm", True), ("腕-1", True), ("a" * 80, True), ("a" * 81, False), ("", False), ("a/b", False),
                                      ("a+b", False), ("a#", False), ("$sys", False), ("a\nb", False), ("__proto__", False), (3, False)])
def test_a_name_is_one_topic_segment(name, ok):
    assert is_topic_name(name) is ok


def test_a_scene_from_anything_keeps_what_is_right_and_empties_the_rest():
    assert normalize_scene(None, "local") == EMPTY and normalize_scene([1], "here")["site"] == "here"
    raw = {"site": "a/b", "siteFrameId": "", "background": {"kind": "still", "name": "../x.jpg"}, "camera": {"intr": {}},
           "floor": {"corners": FLOOR["corners"][:3], "edgesM": [2, 3]}, "devices": [{"id": "arm"}, {"id": "a/b"}, "x", {"no": 1}],
           "names": {"left": "arm", "a/b": "arm", "n": 3}, "streamNames": {}, "fromRecord": ["floor", "other"], "more": 1}
    assert normalize_scene(raw, "local") == {**EMPTY, "devices": [{"id": "arm"}], "names": {"left": "arm"}, "fromRecord": ["floor"]}
    kept = {"site": "tokyo", "siteFrameId": "f1", "background": {"kind": "splat", "name": "room.ply", "sha256": "a" * 64, "bytes": 10},
            "camera": CAMERA, "floor": {**FLOOR, "more": 1}, "devices": [{"id": "arm", "product": "t/mini:1", "extra": {"k": 1}}],
            "names": {"left": "arm"}, "streamNames": {"s": "arm"}, "fromRecord": ["background", "floor"], "fixedSite": {"id": "f1"}}
    assert normalize_scene(kept, "local") == {**kept, "floor": FLOOR}
    assert normalize_scene({"background": {"kind": "usd", "name": "a.usdz", "sha256": "zz", "bytes": 1}}, "l")["background"] == {"kind": "usd", "name": "a.usdz"}
    assert normalize_scene({"background": {"kind": "geo", "lat": 35.6, "lon": 139.7, "bearingDeg": -90}}, "l")["background"] == {"kind": "geo", "lat": 35.6, "lon": 139.7, "bearingDeg": 270}
    assert normalize_scene({"background": {"kind": "geo", "lat": 95, "lon": 139.7}}, "l")["background"] is None
    assert normalize_scene({"background": {"kind": "camera", "more": 1}}, "l")["background"] == {"kind": "camera"}
    assert "fixedSite" not in normalize_scene({"fixedSite": {"id": "f1"}}, "l")   # only with the camera it was decided on


def test_a_state_says_where_a_robot_is_or_how_its_joints_stand_and_an_older_one_never_wins():
    store = {}
    assert apply_state(store, "t", "mover", {"at": 10, "joints": {"a": 0.5, "b": "x", "c/d": 1}}) and store["t"] == {"at": 10, "joints": {"a": 0.5}}
    assert apply_state(store, "t", "mover", {"at": 20, "position": [1, 2, 0], "yaw": 0.5}) and store["t"] == {"at": 20, "position": [1, 2, 0], "yaw": 0.5, "joints": {"a": 0.5}}
    assert apply_state({}, "t", "mover", {"at": 1, "position": [0, 0, 0]}) and apply_state(store, "u", "mover", {"at": 1, "position": [0, 0, 0]}) and store.pop("u") == {"at": 1, "position": [0, 0, 0], "joints": {}}
    assert apply_state(store, "t", "mover", {"at": 30, "joints": {"b": 1}}) and store["t"] == {"at": 30, "position": [1, 2, 0], "yaw": 0.5, "joints": {"a": 0.5, "b": 1}}
    for bad in ({"at": 5, "joints": {"a": 9}}, {"at": 40}, {"at": 40, "position": [1, 2]}, {"at": 40, "position": [1, 2, None]},
                {"at": 40, "position": [1, 2, 3], "yaw": "x"}, {"at": 40, "joints": {}}, {"at": 40, "yaw": 1}, {"at": 40, "position": [1, 2, float("nan")]}):
        assert not apply_state(store, "t", "mover", bad), bad
    assert store["t"]["at"] == 30
    assert apply_state(store, "i", "item", {"at": 1, "parent": "site", "xyz": [0, 1, 2], "type": "item"}) and store["i"] == {"at": 1, "parent": "site", "xyz": [0, 1, 2]}
    assert not apply_state(store, "i", "item", {"at": 2, "parent": "", "xyz": [0, 1, 2]}) and not apply_state(store, "i", "item", {"at": 2, "parent": "site"})


def test_a_new_hub_tells_the_scene_then_an_empty_snapshot_no_drive_and_its_status(tmp_path):
    hub, said = make_hub(tmp_path)
    assert said.all[:3] == [("ps-pane/scene", EMPTY, True), ("ps-pane/snapshot", [], True), ("ps-pane/drive", {}, True)]
    topic, status, retain = said.all[3]
    assert (topic, retain, len(said.all)) == ("ps-pane/status", True, 4)
    assert status == {"login": {"signedIn": False, "handle": None}, "unsent": [], "playing": None, "agentFrames": False, "recorded": 0,
                      "opened": None, "defaultSite": "local", "full": False, "host": "psbx",
                      "can": {"flows": False, "frames": False, "agent": False, "mqtt": False, "compare": False}}
    assert hub.scene() == EMPTY and hub.status() == status


def test_the_scene_is_kept_in_the_work_folder_and_read_again(tmp_path):
    hub, said = make_hub(tmp_path)
    shown = hub.set_scene({"floor": FLOOR, "background": {"kind": "geo", "lat": 35, "lon": 139, "bearingDeg": 90}})
    assert shown == {**EMPTY, "floor": FLOOR, "background": {"kind": "geo", "lat": 35, "lon": 139, "bearingDeg": 90}} == said.of("scene")[-1]
    assert json.loads((tmp_path / "stage" / "scene.json").read_text()) == shown
    shown["floor"] = None   # what is given out is a copy
    again, _ = make_hub(tmp_path)
    assert again.scene()["floor"] == FLOOR


def test_a_file_background_whose_file_is_gone_is_dropped_when_read_again(tmp_path):
    hub, _ = make_hub(tmp_path)
    (tmp_path / "stage" / "backgrounds").mkdir(parents=True)
    (tmp_path / "stage" / "backgrounds" / "desk.jpg").write_bytes(b"jpg")
    hub.set_scene({"background": {"kind": "still", "name": "desk.jpg"}})
    assert make_hub(tmp_path)[0].scene()["background"] == {"kind": "still", "name": "desk.jpg"}
    (tmp_path / "stage" / "backgrounds" / "desk.jpg").unlink()
    assert make_hub(tmp_path)[0].scene()["background"] is None


def test_a_patch_of_the_scene_merges_and_what_was_the_records_becomes_the_persons(tmp_path):
    hub, _ = make_hub(tmp_path)
    hub.replace_scene({"floor": FLOOR, "camera": CAMERA, "fixedSite": {"id": "f"}, "fromRecord": ["background", "floor"], "streamNames": {"s": "x"}})
    assert hub.set_scene({"floor": FLOOR})["fromRecord"] == ["background"]
    after = hub.set_scene({"streamNames": None, "camera": None})
    assert "streamNames" not in after and "fixedSite" not in after and after["fromRecord"] == ["background"]


def test_placing_names_each_robot_after_its_product_and_stands_it_where_given(tmp_path):
    hub, said = make_hub(tmp_path)
    first = hub.place({"product": "t/mini:1", "xyz": [1, 2], "yaw": 0.5})
    assert first == {"device": {"id": "mini-1", "product": "t/mini:1", "owner": "viewer", "parent": "site", "pose": {"xyz": [1, 2, 0], "rpy": [0, 0, 0.5]}}}
    assert hub.place({"product": "t/mini:1", "xyz": [0, 0, 0.74]})["device"] == {"id": "mini-2", "product": "t/mini:1", "owner": "viewer", "parent": "site",
                                                                               "pose": {"xyz": [0, 0, 0.74], "rpy": [0, 0, 0]}}
    assert hub.place({"id": "left", "product": "cart", "xyz": [3, 3]})["device"]["id"] == "left"
    scene = said.of("scene")[-1]
    assert [d["id"] for d in scene["devices"]] == ["mini-1", "mini-2", "left"] and scene["names"] == {"mini-1": "mini-1", "mini-2": "mini-2", "left": "left"}


def test_a_thing_of_the_catalog_is_placed_as_a_box_of_its_size_standing_on_the_floor(tmp_path):
    hub, _ = make_hub(tmp_path)
    crate = hub.place({"product": "t/crate:1", "xyz": [1, 1]})["device"]
    assert (crate["type"], crate["shape"], crate["pose"]["xyz"]) == ("item", {"sizeM": [0.4, 0.3, 0.2]}, [1, 1, 0.1])
    ball = hub.place({"product": "t/ball:1", "xyz": [0, 0, 0.7]})["device"]
    assert ball["shape"] == {"sizeM": [0.2, 0.2, 0.2]} and ball["pose"]["xyz"] == [0, 0, pytest.approx(0.8)]
    hub.note_listed([{"ref": "t/listed:2", "kind": "object"}, {"ref": "t/robot:1", "kind": "machine"}])
    assert hub.place({"product": "t/listed:2", "xyz": [0, 0]})["device"]["type"] == "item"     # listed, its bundle not to be had
    assert "type" not in hub.place({"product": "t/robot:1", "xyz": [0, 0]})["device"]


@pytest.mark.parametrize("body, status, reason", [
    ({"product": "t/mini:1"}, 400, "bad-place"), ({"product": "t/mini:1", "xyz": [1]}, 400, "bad-place"), ({"product": "t/mini:1", "xyz": [1, "2"]}, 400, "bad-place"),
    ({"product": "t/mini:1", "xyz": [1, 2, "x"]}, 400, "bad-place"), ({"product": "t/mini:1", "xyz": [1, 2], "yaw": "x"}, 400, "bad-place"),
    ({"product": "a:b", "xyz": [1, 2]}, 400, "bad-place"), ({"product": 3, "xyz": [1, 2]}, 400, "bad-place"), ({"id": "a/b", "product": "t/mini:1", "xyz": [1, 2]}, 400, "bad-place"),
    ({"product": "t/nothing:1", "xyz": [1, 2]}, 404, "no-product"), ({"product": "nothing", "xyz": [1, 2]}, 404, "no-product"),
    ({"id": "mini-1", "product": "cart", "xyz": [1, 2], "new": True}, 409, "id-taken"),
])
def test_what_cannot_be_placed_is_refused_with_its_reason(tmp_path, body, status, reason):
    hub, said = make_hub(tmp_path)
    hub.place({"product": "t/mini:1", "xyz": [0, 0]})
    hub.set_scene({"names": {"mini-1": "mini-1", "taken": "mini-1"}})
    if body.pop("new", False):
        body["id"] = "taken"
    scenes = len(said.of("scene"))
    with pytest.raises(Answer) as refused:
        hub.place(body)
    assert (refused.value.status, refused.value.reason) == (status, reason) and refused.value.words["ja"] and refused.value.words["en"]
    assert len(said.of("scene")) == scenes


def test_placing_one_that_stands_moves_it_and_says_where_it_now_is(tmp_path):
    clock = FakeClock(5000)
    hub, said = make_hub(tmp_path, clock)
    hub.place({"product": "t/mini:1", "xyz": [1, 2, 0.74], "yaw": 0.5})
    hub.place({"product": "t/crate:1", "xyz": [0, 0]})
    said.clear()
    moved = hub.place({"id": "mini-1", "product": "t/mini:1", "xyz": [3, 4], "yaw": 7})["device"]
    assert moved["pose"] == {"xyz": [3, 4, 0.74], "rpy": [0, 0, 7]}       # its height is kept
    assert said.topics()[:2] == ["scene", "state"]                          # the scene first: the page draws a state of a robot it holds
    assert said.of("state") == [{"topic": "ps/local/mini-1/state", "payload": {"at": 5000, "type": "mover", "position": [3, 4, 0.74], "yaw": pytest.approx(7 - 6.283185, abs=1e-6)},
                                 "at": 5000, "from": "hand"}]
    assert hub.place({"id": "mini-1", "product": "t/mini:1", "xyz": [3, 4, 0]})["device"]["pose"]["xyz"] == [3, 4, 0]
    said.clear()
    assert hub.place({"id": "crate-1", "product": "t/crate:1", "xyz": [1, 1, 0.5]})["device"]["pose"]["xyz"] == [1, 1, 0.6]   # a box: half its height up
    assert said.of("state") == []                                           # a thing says nothing


def test_removing_takes_the_names_that_stood_for_it(tmp_path):
    hub, said = make_hub(tmp_path)
    hub.place({"product": "t/mini:1", "xyz": [0, 0]})
    hub.place({"product": "t/mini:1", "xyz": [1, 0]})
    hub.set_scene({"streamNames": {"arm": "mini-1"}})
    assert hub.remove({"id": "mini-1"}) == {"removed": "mini-1"}
    scene = said.of("scene")[-1]
    assert [d["id"] for d in scene["devices"]] == ["mini-2"] and scene["names"] == {"mini-2": "mini-2"} and "streamNames" not in scene
    for body in ({"id": "mini-1"}, {"id": 3}, {}):
        with pytest.raises(Answer) as refused:
            hub.remove(body)
        assert (refused.value.status, refused.value.reason) == (404, "no-device")


def test_a_state_goes_to_the_page_at_once_and_into_the_snapshot_every_100_ms(tmp_path):
    clock = FakeClock(10_000)
    hub, said = make_hub(tmp_path, clock)
    hub.place({"product": "t/mini:1", "xyz": [0, 0]})
    said.clear()
    assert hub.push({"topic": "ps/local/mini-1/state", "payload": {"at": 10_000, "joints": {"a": 1}}}, "record") is True
    assert said.topics() == ["state", "snapshot", "status"] and said.of("status")[-1]["recorded"] == 1
    assert said.of("snapshot")[-1] == [{"topic": "ps/local/mini-1/state", "payload": {"at": 10_000, "joints": {"a": 1}}, "at": 10_000}]
    clock.go(30)
    hub.push({"topic": "ps/local/mini-1/state", "payload": {"at": 10_030, "joints": {"a": 2}}}, "record")
    hub.push({"topic": "ps/local/mini-1/state", "payload": {"at": 10_031, "position": [1, 0, 0]}}, "record")
    assert said.topics().count("snapshot") == 1 and len(said.of("state")) == 3      # the snapshot waits
    clock.go(70)
    assert said.of("snapshot")[-1][0]["payload"] == {"at": 10_031, "position": [1, 0, 0], "joints": {"a": 2}}
    assert said.of("status")[-1]["recorded"] == 3


def test_what_is_not_a_state_of_this_site_is_not_taken(tmp_path):
    hub, said = make_hub(tmp_path)
    said.clear()
    for raw in ({"topic": "ps/other/arm/state", "payload": {"at": 1, "joints": {"a": 1}}}, {"topic": "ps/local/arm", "payload": {"at": 1}},
                {"topic": "ps/local/arm/state", "payload": {"joints": {"a": 1}}}, {"topic": "ps/local/arm/state", "payload": {"at": 1}},
                {"topic": "ps/local/arm/state", "payload": "x"}, "x", {"topic": 3}):
        assert hub.push(raw, "record") is False, raw
    assert said.all == [] and hub.status()["recorded"] == 0
    assert hub.push({"topic": "ps/local/arm/event", "payload": {"at": 1, "event": "arrived"}}, "hand") is True
    assert said.topics() == ["state"] and hub.status()["recorded"] == 0             # an event is told, not kept
    assert hub.push({"topic": "ps/local/box/state", "payload": {"at": 2, "type": "item", "parent": "site", "xyz": [0, 0, 0]}}, "record") is True
    assert said.of("snapshot")[-1] == [{"topic": "ps/local/box/state", "payload": {"at": 2, "parent": "site", "xyz": [0, 0, 0], "type": "item"}, "at": 2}]


def test_another_site_empties_what_was_recorded(tmp_path):
    hub, said = make_hub(tmp_path)
    hub.push({"topic": "ps/local/arm/state", "payload": {"at": 1, "joints": {"a": 1}}}, "record")
    said.clear()
    assert hub.set_site("tokyo")["site"] == "tokyo"
    assert said.topics() == ["scene", "snapshot", "status"] and said.of("snapshot") == [[]] and said.of("status")[-1]["recorded"] == 0
    said.clear()
    assert hub.set_site("tokyo")["site"] == "tokyo" and said.all == []
    assert hub.set_site(None)["site"] == "local"
    with pytest.raises(Answer) as refused:
        hub.set_site("a/b")
    assert refused.value.reason == "bad-site"

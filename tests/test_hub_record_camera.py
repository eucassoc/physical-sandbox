"""A record keeps the camera the floor was decided with: written only over a picture, a video or the camera,
only its numbers (intr, extr), and taken back when the record is opened (not over a public background)."""
import copy
import math

import pytest

from hub_helpers import FakeClock, make_hub
from physical_sandbox.hub.stream import messages_to_record, record_to_messages
from test_hub_core import CAMERA, FLOOR, SITE

# As a record keeps it: `dist` is always there, [] when the camera had none (Node-RED's cameraOf, PS.com's record.js)
WRITTEN = {"intr": {**CAMERA["intr"], "dist": []}, "extr": CAMERA["extr"]}
GEO = {"kind": "geo", "lat": 42.65132, "lon": 143.18545, "bearingDeg": 30}
OTHER_CAMERA = {"intr": {"fx": 1000, "fy": 1000, "cx": 960, "cy": 540, "width": 1920, "height": 1080, "dist": [0.1, -0.02, 0, 0, 0]},
                "extr": {"R": [1, 0, 0, 0, 0, -1, 0, 1, 0], "t": [0.5, 1.5, 4]}}


def hub_at(tmp_path):
    hub, said = make_hub(tmp_path, FakeClock(100_000))
    return hub, said


def recorded(hub):
    return hub.record_now()["record"]


# ---- writing ----

@pytest.mark.parametrize("background", [{"kind": "still", "name": "yard.jpg"}, {"kind": "video", "name": "yard.mp4"}, {"kind": "camera"}])
def test_a_camera_over_a_picture_a_video_or_the_camera_is_written_as_its_numbers_only(tmp_path, background):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": background, "floor": FLOOR, "camera": {**CAMERA, "pixels": [1, 2]}, "fixedSite": SITE})
    record = recorded(hub)
    assert record["camera"] == WRITTEN
    assert "yard" not in str(record["camera"]) and "fixedSite" not in record


@pytest.mark.parametrize("background", [{"kind": "splat", "name": "a.splat"}, {"kind": "usd", "name": "a.usdz"}, GEO, None])
def test_no_camera_is_written_over_a_3d_or_public_background_or_none(tmp_path, background):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": background, "floor": FLOOR, "camera": CAMERA})
    assert "camera" not in recorded(hub)


def test_no_camera_is_written_when_the_scene_has_none(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "floor": FLOOR})
    assert "camera" not in recorded(hub)


BAD_CAMERAS = [
    {"intr": {**CAMERA["intr"], "fx": "800"}, "extr": CAMERA["extr"]},
    {"intr": {**CAMERA["intr"], "fy": math.inf}, "extr": CAMERA["extr"]},
    {"intr": {k: v for k, v in CAMERA["intr"].items() if k != "cx"}, "extr": CAMERA["extr"]},
    {"intr": {**CAMERA["intr"], "width": 0}, "extr": CAMERA["extr"]},
    {"intr": {**CAMERA["intr"], "height": -480}, "extr": CAMERA["extr"]},
    {"intr": CAMERA["intr"], "extr": {**CAMERA["extr"], "R": [1, 0, 0, 0, 1, 0, 0, 0]}},
    {"intr": CAMERA["intr"], "extr": {**CAMERA["extr"], "R": [1, 0, 0, 0, 1, 0, 0, 0, math.nan]}},
    {"intr": CAMERA["intr"], "extr": {**CAMERA["extr"], "t": [0, 0]}},
    {"intr": CAMERA["intr"], "extr": {**CAMERA["extr"], "t": [0, True, 0]}},
    {"intr": CAMERA["intr"], "extr": {"R": CAMERA["extr"]["R"]}},
]


@pytest.mark.parametrize("camera", BAD_CAMERAS)
def test_a_camera_not_well_formed_is_not_written(tmp_path, camera):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "camera"}, "floor": FLOOR, "camera": camera})
    assert "camera" not in recorded(hub)


def test_a_camera_with_its_lens_distortion_is_written_with_it(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "camera"}, "floor": FLOOR, "camera": OTHER_CAMERA})
    assert recorded(hub)["camera"] == OTHER_CAMERA


def test_a_save_over_an_opened_record_writes_the_camera_of_now(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "floor": FLOOR, "camera": CAMERA})
    hub.open(recorded(hub), {"file": "a.record.json"})
    hub.set_scene({"camera": OTHER_CAMERA})
    assert recorded(hub)["camera"] == OTHER_CAMERA


# ---- reading and opening ----

def a_record_with(camera, background=None):
    scene = {"site": "local", "siteFrameId": None, "background": background, "camera": camera, "floor": FLOOR, "devices": [], "names": {}}
    record = messages_to_record({**scene, "background": {"kind": "camera"}}, [])["record"]
    if background and background.get("kind") == "geo":
        record["anchor"] = {k: background[k] for k in ("lat", "lon", "bearingDeg")}
    return record


def test_a_record_read_brings_its_camera_into_its_scene():
    assert record_to_messages(a_record_with(CAMERA))["scene"]["camera"] == WRITTEN
    assert record_to_messages(a_record_with(None))["scene"]["camera"] is None


def test_a_record_opened_with_a_camera_makes_it_the_scenes_and_drops_the_fixed_points(tmp_path):
    hub, said = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "camera": OTHER_CAMERA, "fixedSite": SITE})
    shown = hub.open(a_record_with(CAMERA), {"file": "a.record.json"})
    assert shown["camera"] == WRITTEN and "fixedSite" not in shown
    assert shown["background"] == {"kind": "still", "name": "yard.jpg"} and shown["floor"]["edgesM"] == [2, 3]
    assert said.of("scene")[-1]["camera"] == WRITTEN


def test_a_record_opened_on_an_empty_stage_brings_its_camera(tmp_path):
    hub, _ = hub_at(tmp_path)
    shown = hub.open(a_record_with(CAMERA), {"file": "a.record.json"})
    assert shown["camera"] == WRITTEN and shown["background"] is None


def test_a_record_with_a_public_background_does_not_bring_its_camera(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"camera": CAMERA, "fixedSite": SITE})
    shown = hub.open(a_record_with(OTHER_CAMERA, GEO), {"file": "a.record.json"})
    assert shown["background"]["kind"] == "geo" and shown["camera"] is None and "fixedSite" not in shown


@pytest.mark.parametrize("camera", BAD_CAMERAS[:4])
def test_a_record_with_a_camera_not_well_formed_opens_as_one_without(tmp_path, camera):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "camera": OTHER_CAMERA})
    record = a_record_with(None)
    record["camera"] = copy.deepcopy(camera)
    assert hub.open(record, {"file": "a.record.json"})["camera"] is None   # its floor is new: the camera of now goes


def test_a_record_without_a_camera_opens_as_before(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "floor": FLOOR, "camera": OTHER_CAMERA, "fixedSite": SITE})
    shown = hub.open(a_record_with(None), {"file": "a.record.json"})
    assert shown["camera"] == OTHER_CAMERA and shown["fixedSite"] == SITE        # the same floor: what was decided stays
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "camera": OTHER_CAMERA, "fixedSite": SITE})
    shown = hub.open(a_record_with(None), {"file": "b.record.json"})
    assert shown["camera"] is None and "fixedSite" not in shown                  # a new floor: the camera goes, as before


# ---- the camera in the record's site frame ----

# A floor whose first corner is off the world's origin and whose first side is turned: its site frame is not the world
TURN = math.radians(30)
ORIGIN = {"x": 1.5, "y": 0.25, "z": -2.0}
TURNED_FLOOR = {"corners": [dict(ORIGIN),
                            {"x": ORIGIN["x"] + 2 * math.cos(TURN), "y": 0.25, "z": ORIGIN["z"] + 2 * math.sin(TURN)},
                            {"x": ORIGIN["x"] + 2 * math.cos(TURN) - 3 * math.sin(TURN), "y": 0.25, "z": ORIGIN["z"] + 2 * math.sin(TURN) + 3 * math.cos(TURN)},
                            {"x": ORIGIN["x"] - 3 * math.sin(TURN), "y": 0.25, "z": ORIGIN["z"] + 3 * math.cos(TURN)}], "edgesM": [2, 3]}
SITE_POINTS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2.5, -0.5, 3.25), (-1, 2, -4)]


def from_site(p):
    """roundtrip.js fromSite: world = W·site + origin, the yaw turning +x towards +z."""
    x, y, z = p
    c, s = math.cos(TURN), math.sin(TURN)
    return (ORIGIN["x"] + x * c - z * s, ORIGIN["y"] + y, ORIGIN["z"] + x * s + z * c)


def seen(camera, p):
    R, t = camera["extr"]["R"], camera["extr"]["t"]
    return [R[3 * i] * p[0] + R[3 * i + 1] * p[1] + R[3 * i + 2] * p[2] + t[i] for i in range(3)]


def close(a, b):
    return all(abs(x - y) <= 1e-9 for x, y in zip(a, b))


def test_the_camera_written_sees_the_sites_points_as_the_scenes_camera_sees_them_in_the_world(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "floor": TURNED_FLOOR, "camera": OTHER_CAMERA})
    written = recorded(hub)["camera"]
    assert written["intr"] == OTHER_CAMERA["intr"] and written["extr"] != OTHER_CAMERA["extr"]
    for p in SITE_POINTS:
        assert close(seen(written, p), seen(OTHER_CAMERA, from_site(p)))


def test_a_camera_with_no_floor_is_written_as_it_is(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "camera"}, "camera": OTHER_CAMERA})
    assert recorded(hub)["camera"] == OTHER_CAMERA


def test_a_record_saved_and_read_back_gives_the_scene_the_camera_in_the_sites_frame(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "floor": TURNED_FLOOR, "camera": OTHER_CAMERA})
    record = recorded(hub)
    read = record_to_messages(record)["scene"]
    assert read["camera"] == record["camera"]
    shown = hub.open(record, {"file": "a.record.json"})
    assert shown["camera"] == record["camera"]
    for p in SITE_POINTS:                                    # the floor read back is in the site's frame, and so is its camera
        assert close(seen(shown["camera"], p), seen(OTHER_CAMERA, from_site(p)))


def test_a_save_over_an_opened_record_writes_the_camera_of_now_in_the_sites_frame(tmp_path):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "floor": TURNED_FLOOR, "camera": CAMERA})
    hub.open(recorded(hub), {"file": "a.record.json"})
    hub.set_scene({"floor": TURNED_FLOOR, "camera": OTHER_CAMERA})
    written = recorded(hub)["camera"]
    for p in SITE_POINTS:
        assert close(seen(written, p), seen(OTHER_CAMERA, from_site(p)))


@pytest.mark.parametrize("dist", [[0.1, "x"], 0.1])
def test_a_lens_distortion_that_is_not_numbers_is_written_as_none(tmp_path, dist):
    hub, _ = hub_at(tmp_path)
    hub.replace_scene({"background": {"kind": "still", "name": "yard.jpg"}, "camera": {"intr": {**CAMERA["intr"], "dist": dist}, "extr": CAMERA["extr"]}})
    assert recorded(hub)["camera"]["intr"]["dist"] == []

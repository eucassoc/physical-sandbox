"""Opening the stage from the command: over a work folder, with a file as its background, with machine folders."""
import json
import shutil
from pathlib import Path

import pytest

from physical_sandbox.errors import InputError
from physical_sandbox.hub.app import open_stage
from test_hub_app import JPEG, call
from test_hub_backgrounds import SPLAT_FIELDS, ply

MINI = Path(__file__).parent / "fixtures" / "mini-robot"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", "http://127.0.0.1:9")


def test_with_nothing_given_the_folder_one_is_in_is_the_work_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = open_stage()
    try:
        assert Path(app.hub.work) == tmp_path and app.hub.scene()["background"] is None
        app.hub.set_scene({"background": {"kind": "camera"}})
        assert (tmp_path / "stage" / "scene.json").is_file()
    finally:
        app.close()


def test_a_file_given_becomes_the_background_in_a_work_folder_named_after_it(tmp_path):
    (tmp_path / "desk.jpg").write_bytes(JPEG)
    app = open_stage(tmp_path / "desk.jpg")
    try:
        assert Path(app.hub.work) == tmp_path / "desk" and app.hub.scene()["background"] == {"kind": "still", "name": "desk.jpg"}
        assert (tmp_path / "desk" / "stage" / "backgrounds" / "desk.jpg").read_bytes() == JPEG and (tmp_path / "desk.jpg").is_file()
        app.hub.set_scene({"floor": {"corners": [{"x": 0, "y": 0, "z": 0}, {"x": 1, "y": 0, "z": 0}, {"x": 1, "y": 0, "z": 1}, {"x": 0, "y": 0, "z": 1}], "edgesM": [1, 1]}})
    finally:
        app.close()
    again = open_stage(tmp_path / "desk.jpg")           # the same file again: what was decided on it stays
    try:
        assert again.hub.scene()["floor"] is not None
    finally:
        again.close()
    folder = open_stage(tmp_path / "desk")              # or the work folder alone
    try:
        assert folder.hub.scene()["background"] == {"kind": "still", "name": "desk.jpg"}
    finally:
        folder.close()
    (tmp_path / "room.ply").write_bytes(ply(SPLAT_FIELDS))
    other = open_stage(tmp_path / "room.ply", work=tmp_path / "desk")
    try:
        assert other.hub.scene()["background"]["kind"] == "splat" and other.hub.scene()["floor"] is None
    finally:
        other.close()


def test_what_is_no_background_or_is_not_there_is_said(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    for target, words in ((tmp_path / "notes.txt", "not a picture"), (tmp_path / "nothing.jpg", "no such file")):
        with pytest.raises(InputError, match=words):
            open_stage(target)
    assert not (tmp_path / "notes").exists()


def test_a_work_folder_of_the_earlier_stage_opens_with_its_picture(tmp_path):
    work = tmp_path / "old"
    work.mkdir()
    (tmp_path / "photo.jpg").write_bytes(JPEG)
    (work / "stage.json").write_text(json.dumps({"picture": "../photo.jpg"}))
    (work / "scene.json").write_text(json.dumps({"machines": []}))
    app = open_stage(work)
    try:
        assert app.hub.scene()["background"] == {"kind": "still", "name": "photo.jpg"}
        assert json.loads((work / "scene.json").read_text()) == {"machines": []}       # the earlier stage's files are left as they are
    finally:
        app.close()


def test_a_machine_folder_with_a_urdf_is_offered_its_drawing_made_in_the_work_folder(tmp_path):
    import threading
    shutil.copytree(MINI, tmp_path / "robots" / "mini-robot")
    app = open_stage(work=tmp_path / "work", machine_dirs=[tmp_path / "robots" / "mini-robot"])
    threading.Thread(target=app.serve_forever, daemon=True).start()
    try:
        rows = json.loads(call(app, "machines")[2])["machines"]
        assert [(r["source"], r["ref"], r["kind"]) for r in rows] == [("local", "mini-robot", "machine")]
        status, _, raw = call(app, rows[0]["bundle"]["bundleUrl"][len("/physical-sandbox/"):])
        bundle = json.loads(raw)
        assert status == 200 and bundle["links"]
        mesh = next(v["mesh"] for link in bundle["links"].values() for v in link.get("visuals", []) if v.get("mesh"))
        assert call(app, rows[0]["bundle"]["meshBase"][len("/physical-sandbox/"):] + mesh)[0] == 200
        assert app.hub.place({"product": "mini-robot", "xyz": [0, 0]})["device"]["id"] == "mini-robot-1"
        assert not (tmp_path / "robots" / "mini-robot" / "bundle.json").exists()         # nothing is written into the person's folder
    finally:
        app.shutdown()


def test_the_stage_command_opens_the_new_stage_and_serves_until_ctrl_c(tmp_path, monkeypatch, capsys):
    import webbrowser
    from physical_sandbox.cli import main
    from physical_sandbox.hub.app import StageApp
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setattr(StageApp, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
    (tmp_path / "desk.jpg").write_bytes(JPEG)
    assert main(["stage", str(tmp_path / "desk.jpg")]) == 0
    out = capsys.readouterr().out
    assert len(opened) == 1 and opened[0].startswith("http://127.0.0.1:") and opened[0].endswith("/physical-sandbox/pane") and opened[0] in out
    assert str(tmp_path / "desk") in out and (tmp_path / "desk" / "stage" / "backgrounds" / "desk.jpg").is_file()
    assert main(["stage", "--dir", str(tmp_path / "empty"), "--no-browser"]) == 0 and len(opened) == 1
    assert main(["stage", str(tmp_path / "desk.jpg"), "--camera", "side"]) == 2 and "--classic" in capsys.readouterr().err
    assert main(["stage", str(tmp_path / "nothing.jpg")]) == 2


DESK_PX = [[227, 212], [405, 207], [435, 275], [210, 283]]


def earlier_folder(tmp_path, floor):
    work = tmp_path / "old"
    work.mkdir()
    (tmp_path / "photo.jpg").write_bytes(JPEG)
    (work / "stage.json").write_text(json.dumps({"picture": "../photo.jpg"}))
    site = {"format": "physical-sandbox.site/1", "id": "desk", "cameras": {"camera": {"width": 640, "height": 480, "K": [], "dist": [], "R": [], "t": []}}, "floor": floor}
    (work / "site.json").write_text(json.dumps(site))
    return work


@pytest.mark.parametrize("corners", [DESK_PX, list(reversed(DESK_PX))])
def test_the_floor_decided_on_the_earlier_stage_is_decided_again_from_its_corners(tmp_path, corners):
    work = earlier_folder(tmp_path, {"camera": "camera", "corners_px": corners, "edges_m": [1, 0.6], "corners_m": []})
    before = (work / "site.json").read_text()
    app = open_stage(work)
    try:
        scene = app.hub.scene()
        assert scene["floor"]["edgesM"] == [1, 0.6] and scene["camera"]["intr"]["width"] == 640 and scene["background"]["name"] == "photo.jpg"
        assert (work / "site.json").read_text() == before                  # the earlier stage's own file is left as it is
        app.hub.set_scene({"floor": None, "camera": None})
    finally:
        app.close()
    again = open_stage(work)                                               # only the first time: what was decided here since stays
    try:
        assert again.hub.scene()["floor"] is None
    finally:
        again.close()


@pytest.mark.parametrize("floor", [None, {"camera": "other", "corners_px": DESK_PX, "edges_m": [1, 0.6]}, {"camera": "camera", "corners_px": DESK_PX[:3], "edges_m": [1, 0.6]},
                                   {"camera": "camera", "corners_px": [[0, 0], [10, 0], [10, 0], [0, 0]], "edges_m": [1, 0.6]}, "x"])
def test_a_floor_that_cannot_be_carried_over_is_left_and_the_stage_opens(tmp_path, floor):
    app = open_stage(earlier_folder(tmp_path, floor))
    try:
        assert app.hub.scene()["floor"] is None and app.hub.scene()["background"]["name"] == "photo.jpg"
    finally:
        app.close()


def test_a_picture_given_whose_work_folder_has_a_site_fit_for_it_opens_with_that_floor(tmp_path):
    """2026-12-15: `psbx site fit photo.jpg --out photo/site.json`, then `psbx stage photo.jpg`: the floor fitted
    there is decided on the stage from its corners, the first time only (what is decided on the stage stays)."""
    (tmp_path / "photo.jpg").write_bytes(JPEG)
    (tmp_path / "photo").mkdir()
    site = {"format": "physical-sandbox.site/1", "id": "desk", "cameras": {"camera": {"width": 640, "height": 480, "K": [], "dist": [], "R": [], "t": []}},
            "floor": {"camera": "camera", "corners_px": DESK_PX, "edges_m": [1, 0.6], "corners_m": []}}
    (tmp_path / "photo" / "site.json").write_text(json.dumps(site))
    app = open_stage(tmp_path / "photo.jpg")
    try:
        scene = app.hub.scene()
        assert scene["background"]["name"] == "photo.jpg" and scene["floor"]["edgesM"] == [1, 0.6]
        app.hub.set_scene({"floor": None, "camera": None})
    finally:
        app.close()
    again = open_stage(tmp_path / "photo.jpg")
    try:
        assert again.hub.scene()["floor"] is None
    finally:
        again.close()


def test_a_fitted_site_with_its_camera_is_used_as_it_is_not_solved_again(tmp_path):
    """2026-12-15: a site.json that holds the camera `psbx site fit` solved (K, R, t) gives the stage that camera,
    turned into the stage's frame (three's y up: site x, z, -y), so a robot placed at the site's x, y stands where
    `psbx compare` draws it. Solving again from the corners gave another lens on a small floor (an L of tape)."""
    import numpy as np
    site = json.loads((Path(__file__).parent / "fixtures" / "site-fit-so101-side.json").read_text())
    (tmp_path / "side.png").write_bytes(JPEG)
    (tmp_path / "side").mkdir()
    (tmp_path / "side" / "site.json").write_text(json.dumps(site))
    app = open_stage(tmp_path / "side.png")
    try:
        scene = app.hub.scene()
        cam = site["cameras"]["side"]
        K = np.array(cam["K"])
        assert scene["camera"]["intr"]["fx"] == pytest.approx(K[0, 0]) and scene["camera"]["intr"]["width"] == cam["width"]
        R = np.array(scene["camera"]["extr"]["R"]).reshape(3, 3)
        t = np.array(scene["camera"]["extr"]["t"])
        for corner, px in zip(scene["floor"]["corners"], site["floor"]["corners_px"]):
            uv = K @ (R @ np.array([corner["x"], corner["y"], corner["z"]]) + t)
            assert uv[:2] / uv[2] == pytest.approx(px, abs=0.5)
        assert scene["floor"]["edgesM"] == site["floor"]["edges_m"]
    finally:
        app.close()

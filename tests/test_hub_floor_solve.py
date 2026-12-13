"""The floor of the stage: the camera from 4 clicked corners, and a 3D background's floor from 4 clicked points.
The shared cases (tests/conformance/floor-solve.json) are the answers of PS.com's pose-solve.js and
bg3d/floor-points.js, run in Node.js; the Python has to give the same."""
import json
import math
from pathlib import Path

import pytest

from physical_sandbox.hub.floor_solve import (
    floor_from_clicks,
    floor_from_points,
    floor_scale_from_edge,
    pose_from_floor_quad,
)

BUNDLE = json.loads((Path(__file__).parent / "conformance" / "floor-solve.json").read_text())
CASES = BUNDLE["cases"]
FNS = {"floorFromClicks": floor_from_clicks, "floorScaleFromEdge": floor_scale_from_edge,
       "poseFromFloorQuad": pose_from_floor_quad, "floorFromPoints": floor_from_points}


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def differences(got, want, path="answer"):
    """Where `got` is not `want`: the same keys, lengths and kinds exactly, the numbers closely."""
    if is_number(want):
        return [] if is_number(got) and got == pytest.approx(want, rel=1e-7, abs=1e-9) else [f"{path}: {got!r} is not {want!r}"]
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            return [f"{path}: keys {sorted(got) if isinstance(got, dict) else got!r} are not {sorted(want)}"]
        return [d for k in want for d in differences(got[k], want[k], f"{path}.{k}")]
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return [f"{path}: {got!r} is not a list of {len(want)}"]
        return [d for i, w in enumerate(want) for d in differences(got[i], w, f"{path}[{i}]")]
    return [] if type(got) is type(want) and got == want else [f"{path}: {got!r} is not {want!r}"]


def pinhole(fov_deg, width, height, eye, pitch_deg, yaw_deg=0):
    """A camera at `eye` looking along -z, pitched down by `pitch_deg` and turned by `yaw_deg` about y: its lens and its world→camera R, t."""
    f = height / 2 / math.tan(math.radians(fov_deg) / 2)
    c, s = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    rows = [[x * cy + z * sy, y, -x * sy + z * cy] for x, y, z in ([1, 0, 0], [0, -c, s], [0, -s, -c])]  # right, down, forward
    t = [-sum(r[i] * eye[i] for i in range(3)) for r in rows]
    return {"fx": f, "fy": f, "cx": width / 2, "cy": height / 2, "width": width, "height": height}, rows, t


def seen(corners, lens, rows, t):
    out = []
    for p in corners:
        x, y, z = (sum(r[i] * (p["x"], p["y"], p["z"])[i] for i in range(3)) + t[k] for k, r in enumerate(rows))
        out.append({"u": lens["cx"] + lens["fx"] * x / z, "v": lens["cy"] + lens["fy"] * y / z})
    return out


def test_the_bundle_has_unique_names_and_cases_of_every_function():
    assert BUNDLE["format"] == "physical-sandbox.floor-solve-conformance/1"
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names)) and len(names) >= 40
    assert {c["fn"] for c in CASES} == set(FNS)


def test_the_bundle_has_every_refusal():
    def kind(answer):
        return "none" if answer is None else answer.get("reason") or answer.get("refused") or "ok" if isinstance(answer, dict) else "ok"
    said = {(c["fn"], kind(c["expect"])) for c in CASES}
    assert {("floorFromClicks", "none"), ("floorFromClicks", "depth-needed"), ("poseFromFloorQuad", "none"), ("poseFromFloorQuad", "mirrored"),
            ("floorFromPoints", "bad"), ("floorFromPoints", "notPlane"), ("floorFromPoints", "mirrored"), ("floorFromPoints", "reversed")} <= said


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_the_conformance_cases_all_give_the_answer_of_the_javascript(case):
    args = json.loads(json.dumps(case["args"]))
    got = FNS[case["fn"]](*args)
    assert differences(got, case["expect"]) == []
    assert args == case["args"]  # what was given is not changed
    json.dumps(got, allow_nan=False)  # and the answer can be sent as it is


def test_a_camera_looking_down_at_a_2_by_3_floor_gives_back_its_edges_and_where_it_stands():
    floor = floor_scale_from_edge(None, 2, 3)
    assert floor == [{"x": 0, "y": 0, "z": 0}, {"x": 2, "y": 0, "z": 0}, {"x": 2, "y": 0, "z": 3}, {"x": 0, "y": 0, "z": 3}]
    eye = [3.4, 2.5, 6.0]
    lens, rows, t = pinhole(55, 1280, 720, eye, 35, 20)
    clicks = seen(floor, lens, rows, t)
    assert all(0 < p["u"] < 1280 and 0 < p["v"] < 720 for p in clicks)

    found = floor_from_clicks(clicks, 2, {"width": 1280, "height": 720})
    assert found["derived"] is True and found["edge23M"] == pytest.approx(3, abs=1e-6)
    assert found["intr"]["fx"] == pytest.approx(lens["fx"], rel=1e-6) and (found["intr"]["cx"], found["intr"]["cy"]) == (640, 360)

    solved = pose_from_floor_quad(clicks, floor_scale_from_edge(clicks, 2, found["edge23M"]), {"width": 1280, "height": 720, "intr": found["intr"], "allowMirror": False})
    assert solved["mirrored"] is False and solved["residualPx"] < 1e-3 and solved["residualM"] < 1e-4
    R, tt = solved["extr"]["R"], solved["extr"]["t"]
    centre = [-(R[i] * tt[0] + R[3 + i] * tt[1] + R[6 + i] * tt[2]) for i in range(3)]
    assert centre == pytest.approx(eye, abs=1e-4)
    assert [v for c in solved["siteCorners"] for v in (c["x"], c["y"], c["z"])] == pytest.approx([0, 0, 0, 2, 0, 0, 2, 0, 3, 0, 0, 3], abs=1e-6)


def test_corners_clicked_anticlockwise_are_refused_as_mirrored_and_mirrored_only_when_allowed():
    floor = floor_scale_from_edge(None, 2, 3)
    lens, rows, t = pinhole(55, 1280, 720, [3.4, 2.5, 6.0], 35, 20)
    clicks = seen(floor[::-1], lens, rows, t)
    size = {"width": 1280, "height": 720}

    refused = pose_from_floor_quad(clicks, floor, {**size, "allowMirror": False})
    assert (refused["extr"], refused["reason"], refused["residualPx"], refused["residualM"], refused["mirrored"]) == (None, "mirrored", None, None, False)
    assert "siteCorners" not in refused

    mirrored = pose_from_floor_quad(clicks, floor, {**size, "allowMirror": True})
    assert mirrored["mirrored"] is True and "reason" not in mirrored and mirrored["residualPx"] < 1e-3
    assert [(c["x"], c["z"]) for c in mirrored["siteCorners"]] == [(0, 0), (2, 0), (2, -3), (0, -3)]


def test_a_floor_seen_straight_on_asks_for_its_depth():
    square = [{"u": 400, "v": 200}, {"u": 880, "v": 200}, {"u": 880, "v": 520}, {"u": 400, "v": 520}]
    assert floor_from_clicks(square, 2, {"width": 1280, "height": 720}) == {"reason": "depth-needed"}
    assert floor_from_clicks(square, 2, {"width": 1280, "height": 720, "edge23M": 1.5}) is None
    assert pose_from_floor_quad(square, floor_scale_from_edge(square, 2, 1.5), {"width": 1280, "height": 720}) is None


def test_four_points_of_a_file_with_y_down_and_twice_the_size_stand_on_the_site_floor():
    # site (x, y, z) is file (2x, -2y, -2z) + (1, 5, -3): a 2 m × 3 m floor, the eye 1.6 m above it
    def file(x, y, z):
        return {"x": 2 * x + 1, "y": -2 * y + 5, "z": -2 * z - 3}
    points = [file(0, 0, 0), file(2, 0, 0), file(2, 0, 3), file(0, 0, 3)]
    eye = file(1, 1.6, 5)

    found = floor_from_points(points, [2, 99], {"eye": eye})
    assert found["edgesM"] == [2, 3]
    assert [v for c in found["corners"] for v in (c["x"], c["y"], c["z"])] == pytest.approx([0, 0, 0, 2, 0, 0, 2, 0, 3, 0, 0, 3], abs=1e-9)
    m = found["matrix"]
    high = file(1, 1.6, 5)
    assert [m[i] * high["x"] + m[4 + i] * high["y"] + m[8 + i] * high["z"] + m[12 + i] for i in range(3)] == pytest.approx([1, 1.6, 5], abs=1e-9)

    assert floor_from_points(points, [2, 3], {"eye": file(1, -1.6, 5)}) == {"refused": "mirrored"}
    assert floor_from_points(points[:3], [2, 3], {"eye": eye}) == {"refused": "bad"}
    assert floor_from_points([points[0], points[1], points[2], file(0, 0.5, 3)], [2, 3], {"eye": eye}) == {"refused": "notPlane"}
    known = {"corners": floor_scale_from_edge(None, 2, 3)[::-1], "edgesM": [2, 3]}
    assert floor_from_points(points, None, {"eye": eye, "known": known}) == {"refused": "reversed"}

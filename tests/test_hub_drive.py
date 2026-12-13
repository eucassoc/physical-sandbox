"""A robot sent by hand: the way it drives to a point, or turns to face it. The shared cases
(tests/conformance/hand-drive.json) are what PS.com's mover-drive.js and drive-*.js and the Node-RED pane's
hand-drive.ts answered, run in node; the Python must answer the same."""
import json
import math
from pathlib import Path

import pytest

from physical_sandbox.hub.drive import DEFAULTS, drive_spec_of, hand_go, hand_pose, hand_spec_of, plan_drive, pose_at

BUNDLE = json.loads((Path(__file__).parent / "conformance" / "hand-drive.json").read_text())
CASES = BUNDLE["cases"]
NUMBERS = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}


def number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def plain(v):
    """A value of the bundle as Python has it: JSON has no infinity and no NaN, so they are written as {"$number": …}."""
    if isinstance(v, dict):
        return NUMBERS[v["$number"]] if set(v) == {"$number"} else {k: plain(x) for k, x in v.items()}
    return [plain(x) for x in v] if isinstance(v, list) else v


def differences(got, want, where="$"):
    """Where two values differ: the same keys, lengths and kinds exactly, numbers closely."""
    if number(want):
        same = number(got) and got == pytest.approx(want, rel=1e-7, abs=1e-9, nan_ok=True)
        return [] if same else [f"{where}: {got!r} is not {want!r}"]
    if isinstance(want, dict):
        if not isinstance(got, dict) or list(got) != list(want):
            return [f"{where}: keys {list(got) if isinstance(got, dict) else got!r} are not {list(want)}"]
        return [d for k in want for d in differences(got[k], want[k], f"{where}.{k}")]
    if isinstance(want, list):
        if not isinstance(got, (list, tuple)) or len(got) != len(want):
            return [f"{where}: {len(got) if isinstance(got, (list, tuple)) else got!r} items are not {len(want)}"]
        return [d for i, (g, w) in enumerate(zip(got, want)) for d in differences(g, w, f"{where}[{i}]")]
    return [] if type(got) is type(want) and got == want else [f"{where}: {got!r} is not {want!r}"]


def spec_of(args):
    return args["spec"] if "spec" in args else drive_spec_of(args["bundle"])


def answer(fn, args):
    if fn == "driveSpecOf":
        return drive_spec_of(args["bundle"])
    if fn == "handSpecOf":
        return hand_spec_of(args["bundle"])
    if fn == "planDrive":
        return plan_drive(args["from"], args["to"], spec_of(args), hover_m=args.get("hoverM", 0))
    if fn == "poseAt":
        plan = args["plan"] if "plan" in args else plan_drive(args["from"], args["to"], spec_of(args), hover_m=args.get("hoverM", 0))
        return pose_at(plan, args["t"])
    if fn == "handGo":
        return hand_go(args["from"], args["target"], hand_spec_of(args["bundle"]))
    if fn == "handPose":
        run = args["run"] if "run" in args else hand_go(args["from"], args["target"], hand_spec_of(args["bundle"]))
        return hand_pose(run, args["t"])
    raise AssertionError(fn)


def test_the_bundle_has_unique_names_and_covers_every_function_and_every_way_of_moving():
    assert BUNDLE["format"] == "physical-sandbox.hand-drive-conformance/1"
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names)) and len(CASES) >= 40
    assert {c["fn"] for c in CASES} == {"driveSpecOf", "handSpecOf", "planDrive", "poseAt", "handGo", "handPose"}
    said = {c["args"]["bundle"].get("locomotion") for c in CASES if isinstance(c["args"].get("bundle"), dict)}
    assert said >= set(DEFAULTS) | {"Static", None}
    gone = [c["expect"] for c in CASES if c["fn"] == "handGo"]
    assert {g["answer"]["kind"] for g in gone} == {"drive", "face"} and any(g["answer"]["cannot"] for g in gone)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_the_conformance_cases_all_give_what_the_javascript_gave(case):
    args = plain(case["args"])
    before = json.dumps(case["args"])
    found = differences(answer(case["fn"], args), plain(case["expect"]))
    assert found[:5] == []
    assert json.dumps(case["args"]) == before


def test_a_differential_robot_sent_two_metres_ahead_ends_there_facing_the_way_it_went():
    went = hand_go({"position": [1.0, 1.0, 0.0], "yaw": math.pi / 2}, [1.0, 3.0], hand_spec_of({"locomotion": "WheeledDifferential"}))
    assert went["answer"]["kind"] == "drive" and went["answer"]["cannot"] == 0 and went["face"] is None
    assert went["answer"]["defaults"] is True   # the bundle does not say how it steers
    end = hand_pose(went, went["answer"]["durationS"])
    assert end["done"] is True and end["position"] == pytest.approx([1.0, 3.0, 0.0], abs=1e-9) and end["yaw"] == pytest.approx(math.pi / 2)
    start = hand_pose(went, 0)
    assert start["done"] is False and start["position"] == pytest.approx([1.0, 1.0, 0.0], abs=1e-9)
    # 2 m at 0.7 m/s with 1 m/s² at both ends: 0.7 s up, 0.7 s down, the rest at speed
    assert went["answer"]["durationS"] == pytest.approx(2 / 0.7 + 0.7)
    assert went["mark"]["target"] == [1.0, 3.0] and went["mark"]["path"][-1] == pytest.approx([1.0, 3.0], abs=1e-9)


def test_a_robot_that_cannot_move_only_turns_to_face_the_point_at_two_radians_a_second():
    place = {"position": [0.5, 0.0, 0.74], "yaw": 0.0}
    went = hand_go(place, [0.5, 2.0], hand_spec_of({"locomotion": "Static"}))
    assert went["plan"] is None and went["mark"] == {"target": [0.5, 2.0], "path": [], "defaults": False, "cannot": []}
    assert went["answer"] == {"kind": "face", "defaults": False, "durationS": pytest.approx(math.pi / 4), "cannot": 0}
    half = hand_pose(went, math.pi / 8)
    assert half == {"position": [0.5, 0.0, 0.74], "yaw": pytest.approx(math.pi / 4), "done": False}
    assert hand_pose(went, math.pi / 4) == {"position": [0.5, 0.0, 0.74], "yaw": pytest.approx(math.pi / 2), "done": True}


def test_a_car_sent_behind_it_cannot_turn_where_it_stands_and_the_mark_says_where():
    went = hand_go({"position": [2.0, -1.0, 0.0], "yaw": 0.0}, [-1.0, -1.0], hand_spec_of({"locomotion": "WheeledAckermann"}))
    assert went["answer"]["kind"] == "drive" and went["answer"]["cannot"] == 1
    assert went["mark"]["cannot"] == [[2.0, -1.0]] and went["plan"]["corners"] == [{"index": -1, "choice": "cannot", "reason": "cannotPivot"}]

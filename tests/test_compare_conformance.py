"""tests/conformance/compare.json is what ``compare`` gives now: the stage's page (JavaScript) is checked against
the same file, so the page and ``psbx compare`` give the same numbers."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _tool():
    spec = importlib.util.spec_from_file_location("make_compare_conformance", ROOT / "tools" / "make_compare_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same(a, b, where="$"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), where
        for k in a:
            _same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    elif isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
        assert b == pytest.approx(a, rel=1e-6, abs=1e-9), where
    else:
        assert a == b, where


def test_the_file_is_what_compare_gives_now():
    kept = json.loads((ROOT / "tests" / "conformance" / "compare.json").read_text(encoding="utf-8"))
    _same(json.loads(_tool().text()), kept)


def test_the_file_has_what_a_reader_needs():
    kept = json.loads((ROOT / "tests" / "conformance" / "compare.json").read_text(encoding="utf-8"))
    assert kept["format"] == "physical-sandbox.compare-conformance/1" and len(kept["cases"]) >= 7
    assert {j["name"] for j in kept["bundle"]["joints"]} >= {"pan", "lift", "roll", "gripper", "gripper_frame_joint"}
    for case in kept["cases"]:
        assert set(case["a"]["joints"]) == {"pan", "lift", "roll", "gripper"} and case["tool"]["link"] == "tool_link"
        assert len(case["tool"]["position"]) == 5 and set(case["expect"]) >= {"tool_deviation_m", "shape_deviation_m", "joints", "duration_s", "jerk", "grasps", "series"}
    grasped = [c for c in kept["cases"] if c["expect"]["grasps"]]
    assert len(grasped) >= 3 and any("grasps" in c["expect"]["unknown"] for c in kept["cases"])


def test_the_file_has_a_two_arm_robot_with_each_arms_gap_and_the_one_arm_cases_have_none():
    kept = json.loads((ROOT / "tests" / "conformance" / "compare.json").read_text(encoding="utf-8"))
    assert all("chains" not in case["expect"] for case in kept["cases"])
    two = kept["two_arm"]
    assert two["robot"] == "tests/fixtures/arm2x" and len(two["cases"]) >= 3
    assert [(c["name"], c["tipLink"]) for c in two["bundle"]["chains"]] == [("left_arm", "left_tip_link"), ("right_arm", "right_tip_link")]
    for case in two["cases"]:
        expect = case["expect"]
        assert list(expect)[-1] == "chains" and list(expect["chains"]) == ["left_arm", "right_arm"]
        for chain in expect["chains"].values():
            assert len(chain["tool_gap_m"]) == len(expect["series"]["t"]) and chain["max"] == max(chain["tool_gap_m"])
        # where each arm's tip is at a few times of A: the forward kinematics to a link that is not the tool
        assert set(case["tips"]) == {"left_arm", "right_arm"} and len(case["tips"]["left_arm"]["position"]) == 5
    assert any(c["expect"]["chains"]["left_arm"]["max"] > 10 * c["expect"]["chains"]["right_arm"]["max"] for c in two["cases"])
    assert any(c["placed"] != {"x": 0.0, "y": 0.0, "yaw": 0.0} for c in two["cases"])


def test_the_lerobot_map_file_is_what_map_joints_gives_now():
    spec = importlib.util.spec_from_file_location("make_lerobot_conformance", ROOT / "tools" / "make_lerobot_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _same(json.loads(module.text()), json.loads((ROOT / "tests" / "conformance" / "lerobot-map.json").read_text(encoding="utf-8")))

"""Joints from bundle.json: where a chain's tip is (forward) and joint values that put it at a point (inverse).

The same math as the Node-RED pane's ``core/kinematics.ts`` (PS.com's drawing), so ps_ik answers alike on both.
The so101 fixture carries a MuJoCo reference of the tip for four joint sets.
"""
import json
import math
from pathlib import Path

import pytest

from physical_sandbox.kinematics import chain_of, chain_specs_of, forward, solve_position, to_base_frame

SO101 = json.loads((Path(__file__).parent / "fixtures" / "so101-bundle.json").read_text())


def distance(a, b):
    return math.dist(a, b)


def mimic_arm():
    """A small arm: a continuous base, a revolute shoulder, an elbow that follows the shoulder, a prismatic slide."""
    def origin(xyz, rpy=(0, 0, 0)):
        return {"xyz": list(xyz), "rpy": list(rpy)}
    return {
        "rootLink": "base",
        "joints": [
            {"name": "yaw", "type": "continuous", "parent": "base", "child": "l0", "origin": origin([0, 0, 0.05]), "axis": [0, 0, 1], "lower": 0, "upper": 0},
            {"name": "shoulder", "type": "revolute", "parent": "l0", "child": "l1", "origin": origin([0, 0, 0.1], [0.1, 0, 0]), "axis": [0, 1, 0], "lower": -1.5, "upper": 1.5},
            {"name": "elbow", "type": "revolute", "parent": "l1", "child": "l2", "origin": origin([0.2, 0, 0]), "axis": [0, 1, 0], "lower": -2, "upper": 2,
             "mimic": {"joint": "shoulder", "multiplier": 2, "offset": 0.1}},
            {"name": "slide", "type": "prismatic", "parent": "l2", "child": "l3", "origin": origin([0.15, 0, 0]), "axis": [1, 0, 0], "lower": 0, "upper": 0.1},
            {"name": "tool_joint", "type": "fixed", "parent": "l3", "child": "tool", "origin": origin([0.03, 0, 0], [0, 0.3, 0]), "axis": [0, 0, 0], "lower": 0, "upper": 0},
        ],
        "chains": [{"name": "arm", "baseLink": "base", "tipLink": "tool", "joints": ["yaw", "shoulder", "slide"]}],
    }


def within_limits(bundle, joints):
    for name, value in joints.items():
        assert math.isfinite(value), name
        joint = next(j for j in bundle["joints"] if j["name"] == name)
        if joint["type"] in ("revolute", "prismatic"):
            assert joint["lower"] - 1e-12 <= value <= joint["upper"] + 1e-12, (name, value)


def test_chain_of_gives_the_joints_in_order_and_the_path_from_the_root_and_reads_a_profile_s_chains():
    arm = chain_of(SO101, "arm")
    assert [j["name"] for j in arm["joints"]] == ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    assert arm["tipLink"] == "gripper_frame_link"
    assert [j["name"] for j in arm["path"]][-1] == "gripper_frame_joint"
    no_chains = {k: v for k, v in SO101.items() if k != "chains"}
    profile = {"chains": [{"name": "hand", "baseLink": "base_link", "tipLink": "gripper_frame_link", "jointNames": SO101["chains"][0]["joints"]}]}
    assert [c["name"] for c in chain_specs_of({**no_chains, "profile": profile})] == ["hand"]
    assert [j["name"] for j in chain_of({**no_chains, "profile": profile}, "hand")["joints"]] == SO101["chains"][0]["joints"]
    with pytest.raises(ValueError, match="leg"):
        chain_of(SO101, "leg")
    with pytest.raises(ValueError, match="nowhere"):
        chain_of({**SO101, "chains": [{"name": "arm", "baseLink": "base_link", "tipLink": "nowhere", "joints": []}]}, "arm")
    with pytest.raises(ValueError, match="ghost"):
        chain_of({**SO101, "chains": [{"name": "arm", "baseLink": "base_link", "tipLink": "gripper_frame_link", "joints": ["ghost"]}]}, "arm")


def test_forward_matches_the_mujoco_reference_within_a_millimetre():
    arm = chain_of(SO101, "arm")
    assert len(SO101["forwardReference"]) == 4
    for ref in SO101["forwardReference"]:
        tip = forward(SO101, arm, ref["joints"])
        assert distance(tip["xyz"], ref["tip"]) <= 0.001
        assert abs(math.hypot(*tip["quat"]) - 1) < 1e-9


def test_a_joint_that_follows_another_moves_with_its_leader_and_the_solver_answers_it_too():
    bundle = mimic_arm()
    chain = chain_of(bundle, "arm")
    unbent = {**bundle, "joints": [{k: v for k, v in j.items() if k != "mimic"} if j["name"] == "elbow" else j for j in bundle["joints"]]}
    assert distance(forward(bundle, chain, {"shoulder": 0.5})["xyz"], forward(unbent, chain_of(unbent, "arm"), {"shoulder": 0.5})["xyz"]) > 0.05
    assert forward(bundle, chain, {"shoulder": 0.5, "elbow": -1})["xyz"] == forward(bundle, chain, {"shoulder": 0.5})["xyz"]
    target = forward(bundle, chain, {"yaw": 0.4, "shoulder": 0.3, "slide": 0.02})["xyz"]
    solved = solve_position(bundle, chain, target)
    assert solved["reached"] is True
    assert sorted(solved["joints"]) == ["elbow", "shoulder", "slide", "yaw"]
    assert abs(solved["joints"]["elbow"] - (2 * solved["joints"]["shoulder"] + 0.1)) < 1e-12
    within_limits(bundle, solved["joints"])


def test_solve_position_reaches_a_reachable_target_within_2_mm_and_stays_within_the_limits():
    chain = chain_of(SO101, "arm")
    for ref in SO101["forwardReference"][1:3]:
        target = forward(SO101, chain, ref["joints"])["xyz"]
        solved = solve_position(SO101, chain, target)
        assert solved["reached"] is True and solved["errorM"] <= 0.002
        assert distance(forward(SO101, chain, solved["joints"])["xyz"], target) <= 0.002
        assert sorted(solved["joints"]) == sorted(j["name"] for j in chain["joints"])
        within_limits(SO101, solved["joints"])


def test_the_seed_is_where_it_starts_and_one_already_there_is_answered_as_it_is():
    chain = chain_of(SO101, "arm")
    seed = SO101["forwardReference"][3]["joints"]
    solved = solve_position(SO101, chain, forward(SO101, chain, seed)["xyz"], seed=seed, max_iterations=0)
    assert solved["reached"] is True and solved["joints"] == seed


def test_a_target_out_of_reach_answers_the_closest_joints_found_within_the_limits():
    for bundle, name, target in ((SO101, "arm", [3, 2, 1]), (SO101, "arm", [0, 0, -10]), (mimic_arm(), "arm", [1e6, -1e6, 1e6])):
        chain = chain_of(bundle, name)
        solved = solve_position(bundle, chain, target)
        assert solved["reached"] is False and math.isfinite(solved["errorM"]) and solved["errorM"] > 0.002
        within_limits(bundle, solved["joints"])
        assert abs(distance(forward(bundle, chain, solved["joints"])["xyz"], target) - solved["errorM"]) < 1e-9
    chain = chain_of(SO101, "arm")
    far = [0, 1, 0.2]
    assert solve_position(SO101, chain, far)["errorM"] < distance(forward(SO101, chain, {})["xyz"], far) - 0.1


def test_to_base_frame_takes_a_site_point_into_the_frame_of_a_robot_placed_at_xyz_and_turned_by_yaw():
    def near(a, b):
        assert distance(a, b) < 1e-12, (a, b)
    near(to_base_frame([1, 2, 3], {"xyz": [0, 0, 0], "yaw": 0}), [1, 2, 3])
    near(to_base_frame([1, 2, 0.5], {"xyz": [1, 1, 0]}), [0, 1, 0.5])
    near(to_base_frame([2, 3, 0.2], {"xyz": [2, 2, 0], "yaw": math.pi / 2}), [1, 0, 0.2])
    near(to_base_frame([0, 0, 0], {"xyz": [1, 0, 0], "yaw": math.pi}), [1, 0, 0])

"""What of a record goes to the stage: its position, its motion, or both. The same rules and the same numbers as
PS.com's app/src/record-send.js (its tests/app/record-send.test.js), which the Node-RED pane copies."""
import copy
import json
import math

import pytest

from physical_sandbox.record_send import send_plan, send_steps


def r3(v):
    return round(v * 1000) / 1000 + 0.0


def arm(id, xyz, yaw=0, product="physical-sandbox/so101:1", **more):
    return {"id": id, "product": product, "pose": {"xyz": xyz, "rpy": [0, 0, yaw]}, **more}


RECORD = {
    "schemaVersion": 3,
    "floor": {"source": "corners", "corners": []},
    "equipment": {"site": {"id": "local"}, "devices": [arm("so101-1", [0, 0, 0]), arm("scout-1", [1, 0, 0], 0, "physical-sandbox/scout:1")]},
    "names": {"left": "so101-1", "scout-1": "scout-1"},
    "routes": [{"routeId": "r-scout-1", "deviceId": "scout-1", "waypoints": [{"order": 0, "t": 0, "position": [2, 0, 0]}, {"order": 1, "t": 1, "position": [2, 1, 0]}]}],
    "traces": [
        {"deviceId": "so101-1", "samples": [{"t": 0, "joints": {"shoulder": 0}}, {"t": 1, "joints": {"shoulder": 0.5}}]},
        {"deviceId": "scout-1", "samples": [{"t": 0, "position": [1, 0, 0], "yaw": 0}, {"t": 1, "position": [2, 0, 0], "yaw": 0},
                                           {"t": 2, "position": [2, 1, 0.1], "yaw": math.pi / 2}]},
    ],
}
FROZEN = json.dumps(RECORD)


def test_position_and_motion_is_the_record_as_it_is_standing_in_place_of_what_stands():
    plan = send_plan(RECORD, [arm("so101-9", [5, 5, 0.74])], position=True, motion=True)
    assert plan["stand"] is True and plan["record"] == RECORD and (plan["matched"], plan["unmatched"]) == ([], [])


def test_position_alone_stands_the_record_and_nothing_moves():
    plan = send_plan(RECORD, [], position=True, motion=False)
    assert plan["stand"] is True and (plan["record"]["routes"], plan["record"]["traces"]) == ([], [])
    assert plan["record"]["equipment"] == RECORD["equipment"]


def test_neither_sends_nothing():
    assert send_plan(RECORD, [arm("so101-9", [5, 5, 0])], position=False, motion=False) == {"stand": False, "record": None, "matched": [], "unmatched": []}


def test_motion_alone_an_arm_on_a_table_top_keeps_its_place_and_takes_the_records_joints():
    plan = send_plan(RECORD, [arm("so101-9", [5, 5, 0.74], 1, name="so101-9")], position=False, motion=True)
    assert plan["stand"] is False
    assert [(d["id"], d["pose"]["xyz"]) for d in plan["record"]["equipment"]["devices"]] == [("so101-9", [5, 5, 0.74])]
    assert plan["record"]["names"] == {"so101-9": "so101-9"}
    assert plan["record"]["traces"] == [{"deviceId": "so101-9", "samples": RECORD["traces"][0]["samples"]}]
    assert plan["matched"] == [{"from": "left", "to": "so101-9"}] and plan["unmatched"] == ["scout-1"] and plan["record"]["routes"] == []


def test_motion_alone_a_robot_that_drives_sets_out_from_where_it_was_put_facing_as_it_was_put():
    placed = [arm("scout-7", [10, 0, 0.5], math.pi / 2, "physical-sandbox/scout:1", name="car")]
    plan = send_plan(RECORD, placed, position=False, motion=True)
    (trace,) = plan["record"]["traces"]
    assert trace["deviceId"] == "scout-7"
    assert [(s["t"], [r3(v) for v in s["position"]], r3(s["yaw"])) for s in trace["samples"]] == [
        (0, [10, 0, 0.5], r3(math.pi / 2)), (1, [10, 1, 0.5], r3(math.pi / 2)), (2, [9, 1, 0.6], r3(math.pi))]
    assert [(r["deviceId"], [[r3(v) for v in w["position"]] for w in r["waypoints"]]) for r in plan["record"]["routes"]] == [
        ("scout-7", [[10, 1, 0.5], [9, 1, 0.5]])]
    assert plan["matched"] == [{"from": "scout-1", "to": "car"}] and plan["unmatched"] == ["left"]


def test_the_partner_is_of_the_same_product_the_same_name_first_then_the_ones_put_first():
    placed = [arm("so101-2", [1, 1, 0], 0, "physical-sandbox/so101:2", name="right"),
              arm("so101-3", [2, 2, 0], 0, "physical-sandbox/so101", name="left"),
              arm("ur5-1", [3, 3, 0], 0, "physical-sandbox/ur5:1", name="scout-1")]
    plan = send_plan(RECORD, placed, position=False, motion=True)
    assert plan["matched"] == [{"from": "left", "to": "left"}] and plan["unmatched"] == ["scout-1"]
    two = {**RECORD, "equipment": {**RECORD["equipment"], "devices": [arm("a", [0, 0, 0]), arm("b", [1, 0, 0])]}, "names": {"a": "a", "b": "b"},
           "routes": [], "traces": [{"deviceId": "a", "samples": [{"t": 0, "joints": {"j": 1}}]}, {"deviceId": "b", "samples": [{"t": 0, "joints": {"j": 2}}]}]}
    assert send_plan(two, placed, position=False, motion=True)["matched"] == [{"from": "a", "to": "right"}, {"from": "b", "to": "left"}]


def test_the_record_given_is_never_changed():
    send_plan(RECORD, [arm("scout-7", [10, 0, 0.5], 1, "physical-sandbox/scout:1", name="car")], position=False, motion=True)
    assert json.dumps(RECORD) == FROZEN


def test_motion_alone_keeping_the_ones_with_no_partner_sends_their_motion_as_recorded():
    plan = send_plan(RECORD, [arm("so101-9", [5, 5, 0.74], 1, name="desk")], position=False, motion=True, keep_unmatched=True)
    assert plan["unmatched"] == ["scout-1"]
    assert [d["id"] for d in plan["record"]["equipment"]["devices"]] == ["so101-9", "scout-1"]
    assert plan["record"]["names"] == {"desk": "so101-9", "scout-1": "scout-1"}
    assert [t["deviceId"] for t in plan["record"]["traces"]] == ["so101-9", "scout-1"]
    assert plan["record"]["traces"][1] == RECORD["traces"][1] and plan["record"]["routes"] == RECORD["routes"]
    empty = send_plan(RECORD, [], position=False, motion=True, keep_unmatched=True)
    assert (empty["record"]["traces"], empty["record"]["routes"], empty["record"]["names"]) == (RECORD["traces"], RECORD["routes"], RECORD["names"])


def test_motion_alone_a_motion_whose_first_sample_says_no_place_sets_out_from_where_the_record_put_the_robot():
    record = {**copy.deepcopy(RECORD), "routes": [],
              "traces": [{"deviceId": "so101-1", "samples": [{"t": 0, "joints": {"shoulder": 0}}, {"t": 1, "joints": {"shoulder": 0.5}, "position": [0.1, 0, 0]}]}]}
    same = send_plan(record, [arm("so101-1", [0, 0, 0])], position=False, motion=True)
    assert same["record"]["traces"][0]["samples"][1]["position"] == [0.1, 0, 0]
    moved = send_plan(record, [arm("so101-1", [2, 3, 0.74], math.pi / 2)], position=False, motion=True)
    assert [r3(v) for v in moved["record"]["traces"][0]["samples"][1]["position"]] == [2, 3.1, 0.74]


@pytest.mark.parametrize("position, motion, same, steps", [
    (True, True, False, {"stand": True, "replay": "record"}), (True, True, True, {"stand": False, "replay": "record"}),
    (True, False, False, {"stand": True, "replay": None}), (True, False, True, {"stand": True, "replay": None}),
    (False, True, False, {"stand": False, "replay": "standing"}), (False, True, True, {"stand": False, "replay": "standing"}),
    (False, False, False, {"stand": False, "replay": None}),
])
def test_the_steps_a_list_takes_for_the_two_boxes(position, motion, same, steps):
    assert send_steps(position=position, motion=motion, same=same) == steps


# 2026-12-15 (the owner, case A): a record read from a dataset says no place (PS.com's saysNoPlace and boxesFor)
DATASET = {
    "schemaVersion": 3, "name": "lerobot/demo #3", "device": "lerobot", "siteFrameId": "local",
    "equipment": {"site": {"id": "local"}, "devices": [{"id": "so101-1", "product": "physical-sandbox/so101:1", "owner": "external",
                                                        "parent": "site", "pose": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]}}]},
    "names": {"so101-1": "so101-1"},
    "traces": [{"deviceId": "so101-1", "samples": [{"t": 0, "joints": {"shoulder": 0}}, {"t": 1, "joints": {"shoulder": 0.5}}]}],
}


def test_a_dataset_record_says_no_place_and_goes_with_its_motion_alone_onto_a_robot_of_its_product_standing():
    from physical_sandbox.record_send import boxes_for, says_no_place
    assert says_no_place(DATASET) and not says_no_place(RECORD) and not says_no_place(None)
    placed = [arm("so101-9", [0.2, 0.3, 0], 0.5, "physical-sandbox/so101")]
    assert boxes_for(DATASET, placed, position=True, motion=True) == {"position": False, "motion": True}
    assert boxes_for(DATASET, [arm("scout-1", [0, 0, 0], 0, "physical-sandbox/scout:1")], position=True, motion=True) == {"position": True, "motion": True}
    assert boxes_for(DATASET, [], position=True, motion=True) == {"position": True, "motion": True}
    assert boxes_for(DATASET, placed, position=True, motion=False) == {"position": True, "motion": False}
    assert boxes_for(RECORD, placed, position=True, motion=True) == {"position": True, "motion": True}

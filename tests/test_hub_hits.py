"""Hits between robots on the stage: boxes of each robot's size where it stands (PS.com's collision.js rules),
told to the page (red) and to both robots; and the hits the page itself finds in a background's shapes."""
import math

import pytest

from hub_helpers import BUNDLES, FakeClock, make_hub
from physical_sandbox.hub import hits

SIZED = {**BUNDLES,
         "t/box:1": {"kind": "machine", "dimensions": {"lengthM": 1.0, "widthM": 0.5, "heightM": 1.0}, "links": {}},
         "t/tall:1": {"kind": "machine", "dimensions": {"lengthM": 0.4, "widthM": 0.4, "heightM": 2.0}, "links": {}}}


def test_a_size_is_a_bundles_three_lengths_all_over_zero():
    assert hits.size_of(SIZED["t/box:1"]) == {"lengthM": 1.0, "widthM": 0.5, "heightM": 1.0}
    for bad in (None, {}, {"dimensions": [1, 1, 1]}, {"dimensions": {"lengthM": 1, "widthM": 0, "heightM": 1}}, {"dimensions": {"lengthM": 1, "widthM": "1", "heightM": 1}},
                {"dimensions": {"lengthM": 1, "widthM": True, "heightM": 1}}, {"dimensions": {"lengthM": 1, "widthM": float("inf"), "heightM": 1}}):
        assert hits.size_of(bad) is None, bad


def test_boxes_that_only_touch_do_not_hit_and_a_turned_box_is_checked_as_it_stands():
    size = {"lengthM": 1.0, "widthM": 0.5, "heightM": 1.0}
    at = lambda x, y, yaw=0.0, z=0.0: hits.box_of(size, {"position": [x, y, z], "yaw": yaw})  # noqa: E731
    assert hits.boxes_overlap(at(0, 0), at(0.9, 0)) and not hits.boxes_overlap(at(0, 0), at(1.0, 0))       # touching is not hitting
    assert hits.boxes_overlap(at(0, 0), at(0, 0.4)) and not hits.boxes_overlap(at(0, 0), at(0, 0.5))
    assert not hits.boxes_overlap(at(0, 0), at(0, 0.7)) and hits.boxes_overlap(at(0, 0), at(0, 0.7, math.pi / 2))   # turned, its length reaches
    assert not hits.boxes_overlap(at(0, 0), at(0, 0, z=1.0)) and hits.boxes_overlap(at(0, 0), at(0, 0, z=0.9))      # one above the other
    assert hits.box_of(size, {"position": [1, 2, 0], "yaw": float("nan")})["yaw"] == 0
    boxes = {"b": at(0, 0), "a": at(0.5, 0), "c": at(5, 5)}
    assert hits.overlapping_pairs(boxes) == [["a", "b"]] and hits.overlapping_pairs(boxes, lambda a, b: True) == []


def hub_with(tmp_path, *places):
    clock = FakeClock(1000)
    hub, said = make_hub(tmp_path, clock, bundles=SIZED)
    for i, (product, xy) in enumerate(places):
        hub.place({"id": f"r{i}", "product": product, "xyz": list(xy)})
    said.clear()
    return hub, said, clock


def events(said):
    return [(m["topic"].split("/")[2], m["payload"]["event"], m["payload"].get("with"), m["payload"].get("kind")) for m in said.of("state") if m["topic"].endswith("/event")]


def test_two_robots_placed_into_each_other_are_told_and_both_get_the_event(tmp_path):
    hub, said, clock = hub_with(tmp_path, ("t/box:1", (0, 0)))
    assert hub.status()["collision"] == {"mode": "notify", "pairs": [], "stopped": [], "paused": False, "solid": [], "stops": []}
    hub.place({"id": "r1", "product": "t/tall:1", "xyz": [0.5, 0]})
    assert said.of("status")[-1]["collision"]["pairs"] == [["r0", "r1"]]
    assert events(said) == [("r0", "hit", "r1", "robot"), ("r1", "hit", "r0", "robot")]
    said.clear()
    hub.place({"id": "r1", "product": "t/tall:1", "xyz": [3, 0]})          # moved away: cleared
    assert said.of("status")[-1]["collision"]["pairs"] == [] and events(said) == [("r0", "clear", "r1", "robot"), ("r1", "clear", "r0", "robot")]
    assert hub.status()["recorded"] == 1                                    # the events are told, not recorded (the move by hand is)


def test_a_robot_driven_into_another_hits_it_on_the_way_and_clears_once_past(tmp_path):
    hub, said, clock = hub_with(tmp_path, ("t/box:1", (0, 0)), ("t/tall:1", (3, 0)))
    hub.push({"topic": "ps/local/r1/state", "payload": {"at": 2000, "position": [0.6, 0, 0]}}, "mqtt")
    assert hub.status()["collision"]["pairs"] == [["r0", "r1"]] and events(said)[0] == ("r0", "hit", "r1", "robot")
    hub.push({"topic": "ps/local/r1/state", "payload": {"at": 2100, "position": [0.6, 0, 1.5]}}, "mqtt")   # lifted over it
    assert hub.status()["collision"]["pairs"] == []
    hub.push({"topic": "ps/local/r1/state", "payload": {"at": 2200, "joints": {"a": 1}}}, "mqtt")           # its joints alone change no place
    assert len(events(said)) == 4


def test_what_has_no_size_a_thing_and_a_robot_gone_are_not_checked(tmp_path):
    hub, said, _ = hub_with(tmp_path, ("t/box:1", (0, 0)), ("cart", (0, 0)), ("t/crate:1", (0, 0)), ("t/box:1", (0.2, 0)))
    assert hub.status()["collision"]["pairs"] == [["r0", "r3"]]             # the cart has no size, the crate is a thing
    said.clear()
    hub.remove({"id": "r3"})
    assert hub.status()["collision"]["pairs"] == [] and events(said) == [("r0", "clear", "r3", "robot")]
    hub.place({"id": "r3", "product": "t/box:1", "xyz": [0.2, 0]})
    hub.set_site("tokyo")
    assert hub.status()["collision"]["pairs"] == [["r0", "r3"]]             # the same robots stand on the other site


def test_the_page_says_when_a_robot_is_in_a_building_of_the_background(tmp_path):
    hub, said, _ = hub_with(tmp_path, ("t/box:1", (0, 0)), ("cart", (5, 5)))
    assert hub.solid_hit({"name": "r0", "kind": "building", "at": 5}) == {"accepted": True, "held": False}
    assert said.of("status")[-1]["collision"]["solid"] == [{"name": "r0", "kind": "building"}]
    assert events(said) == [("r0", "hit", "building", "building")]
    statuses = len(said.of("status"))
    assert hub.solid_hit({"name": "r0", "kind": "building", "at": 6})["accepted"] is True and len(said.of("status")) == statuses   # said again: nothing new
    hub.solid_hit({"name": "r0", "kind": None, "at": 7})
    assert said.of("status")[-1]["collision"]["solid"] == [] and events(said)[-1] == ("r0", "clear", "building", "building")
    for bad in ({"name": "r1", "kind": "building"}, {"name": "nobody", "kind": "building"}, {"name": "r0", "kind": "sky"}, {"name": 3, "kind": None}, {}):
        assert hub.solid_hit(bad) == {"accepted": False, "held": False}, bad

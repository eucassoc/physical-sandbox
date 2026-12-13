"""The stage's records: one opened stands the stage as it has it, plays on the hub's clock, and what flowed is
written as a record again."""
import copy
import json
import os

import pytest

from hub_helpers import BUNDLES, FakeClock, make_hub
from physical_sandbox.hub.player import Player, speed_of
from physical_sandbox.hub.server import Answer
from test_hub_core import FLOOR
from test_record_send import RECORD

BUNDLES_HERE = {**BUNDLES, "physical-sandbox/so101:1": {"kind": "machine", "links": {}}, "physical-sandbox/scout:1": {"kind": "machine", "locomotion": "WheeledDifferential", "links": {}}}


def hub_at(tmp_path, now=100_000):
    clock = FakeClock(now)
    hub, said = make_hub(tmp_path, clock, bundles=BUNDLES_HERE)
    return hub, said, clock


def states(said):
    return [(m["topic"].split("/")[2], m["at"], m["from"]) for m in said.of("state")]


# ---- the player ----

MESSAGES = [{"topic": "ps/l/a/state", "payload": {"at": 0, "joints": {"j": 0}}, "at": 0}, {"topic": "ps/l/a/state", "payload": {"at": 500, "joints": {"j": 1}}, "at": 500},
            {"topic": "ps/l/a/state", "payload": {"at": 2000, "joints": {"j": 2}}, "at": 2000}]


def test_a_player_sends_each_message_when_it_is_due_on_the_clock_it_is_given():
    clock, sent, ended = FakeClock(10_000), [], []
    player = Player(MESSAGES, clock, on_message=lambda m, n: sent.append((m["payload"]["at"], m["payload"]["joints"]["j"], n)), on_end=lambda: ended.append(clock.now()))
    assert (player.count, player.duration) == (3, 2.0)
    player.start()
    assert sent == [(10_000, 0, 1)]
    clock.go(499)
    assert len(sent) == 1
    clock.go(1)
    assert sent[-1] == (10_500, 1, 2) and not ended
    clock.go(1500)
    assert sent[-1] == (12_000, 2, 3) and ended == [12_000] and MESSAGES[0]["payload"]["at"] == 0   # the messages given are not changed


def test_a_player_goes_at_its_speed_stops_and_loops():
    clock, sent = FakeClock(0), []
    fast = Player(MESSAGES, clock, speed=2, on_message=lambda m, n: sent.append(m["payload"]["at"]))
    fast.start()
    clock.go(1000)
    assert sent == [0, 250, 1000]
    sent.clear()
    rounds = []
    loop = Player(MESSAGES, clock, loop=True, on_message=lambda m, n: sent.append(m["payload"]["at"]), on_round=lambda: rounds.append(clock.now()))
    loop.start()
    clock.go(2100)
    assert sent[:4] == [1000, 1500, 3000, 3000] and rounds == [3000]
    loop.stop()
    count = len(sent)
    clock.go(5000)
    assert len(sent) == count
    assert [speed_of(v) for v in (None, 2, "0.5", 0, -1, 100, 0.01, "x", True)] == [1, 2, 0.5, 1, 1, 10, 0.1, 1, 1]
    assert Player([], clock, on_message=lambda m, n: None).count == 0


# ---- opening and playing ----

def test_a_record_opened_stands_the_stage_as_it_has_it(tmp_path):
    hub, said, _ = hub_at(tmp_path)
    hub.place({"product": "cart", "xyz": [9, 9]})
    hub.push({"topic": "ps/local/cart-1/state", "payload": {"at": 100_000, "joints": {"w": 1}}}, "record")
    said.clear()
    shown = hub.open(RECORD, {"file": "walk.record.json"})
    assert [d["id"] for d in shown["devices"]] == ["so101-1", "scout-1"] and shown["names"] == {"left": "so101-1", "scout-1": "scout-1"}
    assert said.topics() == ["scene", "snapshot", "status"] and said.of("snapshot") == [[]]
    status = said.of("status")[-1]
    assert status["opened"] == {"file": "walk.record.json"} and status["recorded"] == 5 and status["playing"] is None and status["can"]["open"] is True
    assert said.of("state") == []                                         # its states are kept, on its own time, and not told


def test_a_record_played_moves_the_robots_on_the_hubs_clock_and_is_not_recorded_again(tmp_path):
    hub, said, clock = hub_at(tmp_path)
    hub.open(RECORD, {"file": "walk.record.json"})
    said.clear()
    assert hub.play(RECORD, source="walk.record.json") == {"count": 5, "duration": 2.0}
    assert said.of("status")[0]["playing"] == {"source": "walk.record.json", "t": 0, "duration": 2.0}
    assert states(said) == [("left", 100_000, "record"), ("scout-1", 100_000, "record")]
    clock.go(1000)
    assert hub.status()["playing"]["t"] == 1.0
    clock.go(1000)
    assert states(said)[-1] == ("scout-1", 102_000, "record") and len(states(said)) == 5
    assert said.of("state")[-1]["payload"]["position"] == [2, 1, 0.1]
    status = said.of("status")[-1]
    assert status["playing"] is None and status["recorded"] == 5
    assert said.of("snapshot")[-1][1]["payload"]["position"] == [2, 1, 0.1] or said.of("snapshot")[-1][0]["payload"].get("position") == [2, 1, 0.1]


def test_what_plays_can_be_stopped_and_nothing_is_sent_by_hand_meanwhile(tmp_path):
    hub, said, clock = hub_at(tmp_path)
    hub.open(RECORD, {"file": "walk.record.json"})
    hub.play(RECORD, source="walk.record.json", loop=True)
    clock.go(4500)
    assert hub.status()["playing"] is not None                             # it loops
    with pytest.raises(Answer) as refused:
        hub.goto({"id": "scout-1", "to": [5, 5]})
    assert refused.value.reason == "playing"
    said.clear()
    hub.stop()
    assert said.of("status")[-1]["playing"] is None
    clock.go(5000)
    assert said.of("state") == []
    assert hub.goto({"id": "scout-1", "to": [5, 5]})["kind"] == "drive"
    hub.play(RECORD)                                                       # a play starts: the robot on its way by hand stops
    assert said.of("drive")[-1] == {}


def test_a_record_with_a_floor_brings_it_and_the_floor_is_then_known(tmp_path):
    hub, said, _ = hub_at(tmp_path)
    from physical_sandbox.hub.stream import messages_to_record
    with_floor = messages_to_record({**hub.scene(), "floor": FLOOR}, [])["record"]
    hub.set_scene({"background": {"kind": "camera"}})
    assert hub.floor_is_known() is False
    shown = hub.open(with_floor, {"file": "f.json"})
    assert shown["floor"]["edgesM"] == [2, 3] and shown["fromRecord"] == ["floor"] and shown["background"] == {"kind": "camera"}
    assert hub.floor_is_known() is True
    hub.set_scene({"floor": {**FLOOR, "corners": [{**c, "x": c["x"] + 1} for c in FLOOR["corners"]]}})
    assert hub.floor_is_known() is False                                   # another floor decided since
    hub.open(RECORD, {"file": "walk.record.json"})
    assert hub.scene()["floor"] is not None                                # the floor the person decided stays under a record without one
    hub.open(with_floor, {"file": "f.json"})
    hub.open(RECORD, {"file": "walk.record.json"})
    assert hub.scene()["floor"] is None                                    # what the last record brought goes with it


# ---- what flowed, as a record ----

def test_what_was_placed_and_moved_becomes_a_record_that_opens_again(tmp_path):
    hub, said, clock = hub_at(tmp_path)
    hub.place({"id": "cart", "product": "cart", "xyz": [0, 0]})
    answer = hub.goto({"id": "cart", "to": [2, 0]})
    clock.go(answer["durationS"] * 1000 + 200)
    made = hub.record_now(title="a walk")
    record = made["record"]
    assert made["skipped"] == [] and record["schemaVersion"] == 3 and record["name"] == "a walk"
    (trace,) = record["traces"]
    assert trace["deviceId"] == "cart" and trace["samples"][0]["position"] == [0, 0, 0] and trace["samples"][-1]["position"] == pytest.approx([2, 0, 0], abs=1e-3)
    other, _, _ = hub_at(tmp_path / "other")
    assert other.open(record, {"file": "walk.json"})["devices"][0]["id"] == "cart" and other.status()["recorded"] == len(trace["samples"])


def test_clearing_empties_what_was_recorded_and_keeps_what_stands(tmp_path):
    hub, said, clock = hub_at(tmp_path)
    hub.open(RECORD, {"file": "walk.record.json"})
    hub.push({"topic": "ps/local/left/state", "payload": {"at": 100_000, "joints": {"shoulder": 1}}}, "hand")
    assert hub.status()["recorded"] == 4                                   # a live state of a robot drops the record's own for it
    said.clear()
    hub.clear_stream()
    assert said.of("snapshot") == [[]] and said.of("status")[-1]["recorded"] == 0 and len(hub.scene()["devices"]) == 2
    assert hub.record_now()["record"]["traces"] == [] and hub.status()["opened"] == {"file": "walk.record.json"}


def test_a_save_over_an_opened_record_keeps_it_and_adds_what_came_since(tmp_path):
    hub, _, clock = hub_at(tmp_path)
    hub.open(RECORD, {"file": "walk.record.json"})
    assert hub.record_now()["record"]["traces"] == hub.record_now()["record"]["traces"] and len(hub.record_now()["record"]["traces"]) == 2
    hub.push({"topic": "ps/local/left/state", "payload": {"at": 100_000, "joints": {"shoulder": 1}}}, "hand")
    hub.push({"topic": "ps/local/left/state", "payload": {"at": 100_500, "joints": {"shoulder": 2}}}, "hand")
    record = hub.record_now()["record"]
    left = next(t for t in record["traces"] if t["deviceId"] == "so101-1")
    assert [s["joints"]["shoulder"] for s in left["samples"]] == [1, 2] and len(record["traces"]) == 2
    assert json.dumps(RECORD) == json.dumps(copy.deepcopy(RECORD))


def test_an_export_writes_the_record_in_the_work_folder_and_never_over_another(tmp_path):
    hub, _, _ = hub_at(tmp_path)
    hub.place({"id": "cart", "product": "cart", "xyz": [1, 2]})
    first = hub.export({})
    assert first["name"] == "record.record.json" and first["file"] == os.path.join(hub.dirs["exports"], "record.record.json") and first["skipped"] == []
    assert json.loads(open(first["file"]).read())["equipment"]["devices"][0]["id"] == "cart"
    assert hub.export({"name": "my-walk"})["name"] == "my-walk.record.json" and hub.export({"name": "My Walk"})["name"] == "record-2.record.json"

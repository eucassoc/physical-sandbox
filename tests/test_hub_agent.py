"""What the stage's hub does for an agent (the MCP's stage tools), as the Node-RED pane's hub does it: the switch
「エージェントに映像を渡す」 kept in the work folder, the agent's messages sorted and played, the states a saved
record would replay at given times, and when the record's robots overlap."""
import json

from hub_helpers import BUNDLES, FakeClock, make_hub

SIZED = {**BUNDLES,
         "t/box:1": {"kind": "machine", "dimensions": {"lengthM": 1.0, "widthM": 0.5, "heightM": 1.0}, "links": {}}}


def state(name, at, x=0.0, y=0.0, site="local", **more):
    return {"topic": f"ps/{site}/{name}/state", "payload": {"at": at, "position": [x, y, 0], **more}}


def placed(tmp_path, *ids, product="t/box:1"):
    clock = FakeClock(1000)
    hub, said = make_hub(tmp_path, clock, bundles=SIZED)
    for i, device_id in enumerate(ids):
        hub.place({"id": device_id, "product": product, "xyz": [i * 5.0, 0]})
    said.clear()
    return hub, said, clock


# ---- 「エージェントに映像を渡す」 ----

def test_the_status_says_the_agent_and_its_frames_are_offered_and_the_switch_is_off_at_first(tmp_path):
    hub, _ = make_hub(tmp_path)
    status = hub.status()
    assert status["agentFrames"] is False
    assert status["can"]["agent"] is True and status["can"]["frames"] is True and status["can"]["flows"] is False


def test_the_switch_is_kept_in_the_work_folder_told_to_the_page_and_read_again(tmp_path):
    hub, said = make_hub(tmp_path)
    hub.set_agent_frames(True)
    assert hub.agent_frames() is True and said.of("status")[-1]["agentFrames"] is True
    assert json.loads((tmp_path / "stage" / "agent-frames.json").read_text()) == {"on": True}
    assert make_hub(tmp_path)[0].status()["agentFrames"] is True
    hub.set_agent_frames(False)
    assert make_hub(tmp_path)[0].agent_frames() is False


def test_a_switch_file_that_cannot_be_read_is_off(tmp_path):
    (tmp_path / "stage").mkdir()
    for bad in ("", "[]", '{"on": "yes"}', '{"on": 1}'):
        (tmp_path / "stage" / "agent-frames.json").write_text(bad)
        assert make_hub(tmp_path)[0].agent_frames() is False, bad


# ---- the agent's messages ----

def test_messages_are_sorted_as_the_node_red_hub_sorts_them_by_index_with_the_reason(tmp_path):
    hub, _, _ = placed(tmp_path, "arm")
    sorted_ = hub.sort_messages([
        state("arm", 0),
        "rubbish",
        {"topic": "ps/local/a+b/state", "payload": {"at": 0}},
        {"topic": "ps/local/arm/state", "payload": "not json"},
        {"topic": "ps/local/arm/state", "payload": {"x": 1}},
        state("arm", 0, site="elsewhere"),
        {"topic": "ps/local/arm/state", "payload": {"at": 5}},
        {"topic": "ps/local/crate/state", "payload": {"at": 5, "type": "item", "parent": "site"}},
        state("ghost", 10),
        state("ghost", 20),
        {"topic": "ps/local/arm/event", "payload": {"at": 30, "event": "x"}},
    ])
    assert [m["topic"] for m in sorted_["messages"]] == ["ps/local/arm/state", "ps/local/ghost/state", "ps/local/ghost/state", "ps/local/arm/event"]
    assert sorted_["invalid"] == [
        {"index": 1, "reason": "not an object with a topic (a string)"},
        {"index": 2, "reason": "the topic is not ps/<site>/<id>/<kind> (kind state, command or event; site and id without / + #)"},
        {"index": 3, "reason": "the payload is not an object (or the JSON text of one)"},
        {"index": 4, "reason": "payload.at is not a finite number (milliseconds)"},
        {"index": 6, "reason": "a state needs joints ({name: number}) or position ([x, y, z]), with yaw a number if given"},
        {"index": 7, "reason": "an item's state needs parent (a string) and xyz ([x, y, z])"},
    ]
    assert sorted_["otherSite"] == [{"index": 5, "site": "elsewhere"}]
    assert sorted_["unknownNames"] == ["ghost"]


def test_the_agent_s_messages_play_from_now_on_the_hub_s_clock_and_are_kept_at_the_times_written(tmp_path):
    hub, said, clock = placed(tmp_path, "arm")
    played = hub.play_messages([state("arm", 5066, x=2), state("arm", 5000, x=0), state("arm", 5033, x=1)])
    assert {k: played[k] for k in ("count", "duration", "invalid", "otherSite", "unknownNames")} == \
        {"count": 3, "duration": 0.066, "invalid": [], "otherSite": [], "unknownNames": []}
    assert hub.status()["playing"]["source"] == "agent"
    shown = [m for m in said.of("state") if m["topic"] == "ps/local/arm/state"]
    assert [m["payload"]["position"][0] for m in shown] == [0]           # the first at once, from the hub's clock
    assert shown[0]["from"] == "agent" and shown[0]["at"] == 1000
    clock.go(100)
    assert [m["payload"]["position"][0] for m in said.of("state") if m["topic"] == "ps/local/arm/state"] == [0, 1, 2]
    assert hub.status()["playing"] is None
    trace = hub.record_now()["record"]["traces"][0]
    assert [s["t"] for s in trace["samples"]] == [0, 0.033, 0.066]


def test_another_play_takes_the_place_of_the_last_one_s_states_unless_it_appends(tmp_path):
    hub, _, clock = placed(tmp_path, "arm")
    hub.play_messages([state("arm", 0, x=0), state("arm", 33, x=1)])
    clock.go(100)
    hub.play_messages([state("arm", 0, x=5), state("arm", 33, x=6)])
    clock.go(100)
    samples = hub.record_now()["record"]["traces"][0]["samples"]
    assert [s["position"][0] for s in samples] == [5, 6]
    hub.play_messages([state("arm", 0, x=7), state("arm", 33, x=8)], append=True)
    clock.go(100)
    samples = hub.record_now()["record"]["traces"][0]["samples"]
    assert [s["position"][0] for s in samples] == [5, 6, 7, 8]
    assert samples[2]["t"] >= samples[1]["t"] + 0.033                 # after the last one kept, never over it


def test_a_loop_keeps_its_states_once_and_nothing_to_play_plays_nothing(tmp_path):
    hub, _, clock = placed(tmp_path, "arm")
    nothing = hub.play_messages(["x", state("arm", 0, site="other")])
    assert nothing["count"] == 0 and len(nothing["invalid"]) == 1 and len(nothing["otherSite"]) == 1
    assert hub.status()["playing"] is None
    hub.play_messages([state("arm", 0, x=0), state("arm", 50, x=1)], loop=True)
    clock.go(500)
    assert hub.status()["playing"]["source"] == "agent"
    assert len(hub.record_now()["record"]["traces"][0]["samples"]) == 2
    hub.clear_stream()
    assert hub.status()["playing"] is None and hub.status()["recorded"] == 0


# ---- the states at times of the stream ----

def test_the_states_at_times_are_what_the_saved_record_replays_then(tmp_path):
    hub, _, clock = placed(tmp_path, "arm", "cart")
    assert hub.states_at([0]) is None
    hub.play_messages([state("arm", 0, x=0), state("arm", 100, x=1), state("arm", 200, x=2), state("cart", 100, x=9)])
    clock.go(300)
    found = hub.states_at([0.15, 0, 5])
    assert found["duration"] == 0.2
    at = [{m["topic"].split("/")[2]: m["payload"]["position"][0] for m in states} for states in found["states"]]
    # each device counts from its own first state, as a saved record keeps it
    assert at == [{"arm": 1, "cart": 9}, {"arm": 0, "cart": 9}, {"arm": 2, "cart": 9}]


# ---- when the record's robots overlap ----

def test_collisions_now_says_from_when_to_when_each_pair_overlaps_at_a_tenth_of_a_second(tmp_path):
    hub, _, clock = placed(tmp_path, "a", "b")
    assert hub.collisions_now() is None
    msgs = [state("a", 0, x=0), state("b", 0, x=5)]
    msgs += [state("b", t, x=x) for t, x in ((300, 0.5), (600, 5), (900, 0.2))]
    hub.play_messages(msgs)
    clock.go(1000)
    out = hub.collisions_now()
    assert out == {"collisions": [{"a": "a", "b": "b", "from": 0.3, "to": 0.5}, {"a": "a", "b": "b", "from": 0.9, "to": 0.9}],
                   "duration": 0.9, "stepS": 0.1}

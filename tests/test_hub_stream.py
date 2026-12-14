"""A stream of states and a record are the same thing: states on a scene as a version 3 record, a record as its
scene and the states that replay it, and a stream saved over the record it came from. The shared cases
(tests/conformance/stream.json) are what the Node-RED pane's core/stream.ts and PS.com's record-upgrade.js
answered, run in node; the Python must answer the same."""
import copy
import json
import math
from pathlib import Path

import pytest

from physical_sandbox.hub.stream import (
    DEVICE_TRACE_MAX_SAMPLES,
    DEVICE_TRACE_MIN_GAP_MS,
    MarkersTooClose,
    anchor_of_scene,
    as_version3,
    background_of_anchor,
    merge_stream_into,
    messages_to_record,
    record_to_messages,
)

BUNDLE = json.loads((Path(__file__).parent / "conformance" / "stream.json").read_text(encoding="utf-8"))
CASES = BUNDLE["cases"]
NUMBERS = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}


def number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def plain(v):
    """A value of the bundle as Python has it: JSON has no infinity and no NaN, so they are written as {"$number": …}."""
    if isinstance(v, dict):
        return NUMBERS[v["$number"]] if list(v) == ["$number"] else {k: plain(x) for k, x in v.items()}
    return [plain(x) for x in v] if isinstance(v, list) else v


def differences(got, want, where="$"):
    """Where two values differ: the same keys in the same order, the same lengths and kinds exactly, numbers closely."""
    if number(want):
        same = number(got) and got == pytest.approx(want, rel=1e-9, abs=1e-12, nan_ok=True)
        return [] if same else [f"{where}: {got!r} is not {want!r}"]
    if isinstance(want, dict):
        if not isinstance(got, dict) or list(got) != list(want):
            return [f"{where}: keys {list(got) if isinstance(got, dict) else got!r} are not {list(want)}"]
        return [d for k in want for d in differences(got[k], want[k], f"{where}.{k}")]
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return [f"{where}: {len(got) if isinstance(got, list) else got!r} items are not {len(want)}"]
        return [d for i, (g, w) in enumerate(zip(got, want)) for d in differences(g, w, f"{where}[{i}]")]
    return [] if type(got) is type(want) and got == want else [f"{where}: {got!r} is not {want!r}"]


def many_states(n, gap_ms, start_at):
    scene = {"site": "yard", "siteFrameId": None, "background": None, "camera": None, "floor": None,
             "devices": [{"id": "r", "parent": "site"}], "names": {"r": "r"}}
    messages = [{"topic": "ps/yard/r/state", "payload": {"at": start_at + i * gap_ms, "joints": {"j": i}}, "at": start_at + i * gap_ms}
                for i in range(n)]
    samples = messages_to_record(scene, messages)["record"]["traces"][0]["samples"]
    return {"samples": len(samples), "first": samples[0], "last": samples[-1]}


def round_trip(args):
    opened = record_to_messages(args["record"], args.get("opts"))
    again = messages_to_record(opened["scene"], opened["messages"], args.get("recordOpts"))
    return {"opened": opened, "again": again}


def open_and_save(args):
    opened = record_to_messages(args["record"], args.get("opts"))
    scene = {**opened["scene"], **args.get("scenePatch", {})}
    return merge_stream_into(args["record"], scene, opened["messages"] + args["live"] if args.get("replay") else args["live"])


ANSWERS = {
    "constants": lambda a: {"DEVICE_TRACE_MIN_GAP_MS": DEVICE_TRACE_MIN_GAP_MS, "DEVICE_TRACE_MAX_SAMPLES": DEVICE_TRACE_MAX_SAMPLES},
    "anchorOfScene": lambda a: anchor_of_scene(a["scene"]),
    "backgroundOfAnchor": lambda a: background_of_anchor(a["raw"]),
    "messagesToRecord": lambda a: messages_to_record(a["scene"], a["messages"], a.get("opts")),
    "recordToMessages": lambda a: record_to_messages(a["record"], a.get("opts")),
    "mergeStreamInto": lambda a: merge_stream_into(a["base"], a["scene"], a["messages"]),
    "asVersion3": lambda a: as_version3(a["record"]),
    "roundTrip": round_trip,
    "openAndSave": open_and_save,
    "manyStates": lambda a: many_states(a["n"], a["gapMs"], a["startAt"]),
}


def test_the_bundle_has_cases_of_every_function_each_with_its_own_name():
    assert BUNDLE["format"] == "physical-sandbox.stream-conformance/1"
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names)) and len(CASES) >= 60
    assert {c["fn"] for c in CASES} == set(ANSWERS)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_the_python_answers_what_the_javascript_answers(case):
    args = plain(json.loads(case["argsText"]) if "argsText" in case else case["args"])
    before = json.dumps(args)
    want = case["expect"]
    refusal = want.get("$throws") if isinstance(want, dict) else None
    if refusal and "key" in refusal:
        with pytest.raises(MarkersTooClose) as e:
            ANSWERS[case["fn"]](args)
        assert {"key": e.value.key, "params": e.value.params} == refusal
    elif refusal:
        with pytest.raises(TypeError):
            ANSWERS[case["fn"]](args)
    else:
        assert differences(ANSWERS[case["fn"]](args), plain(want)) == []
    assert json.dumps(args) == before  # nothing an answer is made from is changed by asking


# ---- the same, by hand ----

ARM = {"id": "so101-1", "product": "physical-sandbox/so101:1", "owner": "viewer", "parent": "site", "pose": {"xyz": [0.5, -0.25, 0], "rpy": [0, 0, 0.3]}}
ROVER = {"id": "scout-1", "product": "physical-sandbox/scout:1", "owner": "viewer", "parent": "site", "pose": {"xyz": [1, 2, 0], "rpy": [0, 0, 1.5]}}
SCENE = {"site": "yard", "siteFrameId": None, "background": None, "camera": None, "floor": None,
         "devices": [ARM, ROVER], "names": {"left": "so101-1", "scout-1": "scout-1"}}


def state(name, payload, site="yard"):
    return {"topic": f"ps/{site}/{name}/state", "payload": payload, "at": payload["at"]}


def test_a_robot_placed_and_moved_by_hand_becomes_a_version_3_record_that_opens_again_to_the_same_places():
    said = [state("scout-1", {"at": 1_765_000_000_000, "type": "mover", "position": [1, 2, 0], "yaw": 1.5}),
            state("scout-1", {"at": 1_765_000_000_500, "type": "mover", "position": [1.25, 2.5, 0], "yaw": 1.75}),
            state("scout-1", {"at": 1_765_000_001_000, "type": "mover", "position": [1.5, 3, 0], "yaw": 2})]
    made = messages_to_record(SCENE, said, {"title": "a drive"})
    record = made["record"]
    assert made["skipped"] == [] and record["schemaVersion"] == 3 and record["name"] == "a drive"
    assert record["equipment"] == {"site": {"id": "yard"}, "devices": [ARM, ROVER]} and record["names"] == SCENE["names"]
    assert record["traces"] == [{"deviceId": "scout-1", "samples": [
        {"t": 0, "position": [1, 2, 0], "yaw": 1.5}, {"t": 0.5, "position": [1.25, 2.5, 0], "yaw": 1.75}, {"t": 1, "position": [1.5, 3, 0], "yaw": 2}]}]

    opened = record_to_messages(json.loads(json.dumps(record)), {"startAt": 1_765_000_000_000})
    assert opened["scene"] == SCENE
    assert opened["messages"] == [{"topic": m["topic"], "payload": {"at": m["at"], "position": m["payload"]["position"], "yaw": m["payload"]["yaw"]}, "at": m["at"]}
                                  for m in said]


def test_states_faster_than_thirty_a_second_are_thinned_and_a_name_nobody_answers_to_is_said_once():
    said = [state("left", {"at": at, "joints": {"shoulder_pan": at / 1000}}) for at in (0, 10, 20, 33, 40, 66, 100)]
    said += [state("nobody", {"at": 5, "joints": {"a": 1}}), state("nobody", {"at": 50, "joints": {"a": 1}}),
             state("left", {"at": 200, "joints": {"shoulder_pan": 9}}, site="tokyo"),
             {"topic": "ps/yard/left/event", "payload": {"at": 300, "event": "arrived"}, "at": 300}]
    made = messages_to_record(SCENE, said)
    assert made["skipped"] == ["nobody"]
    assert made["record"]["traces"] == [{"deviceId": "so101-1", "samples": [
        {"t": 0, "joints": {"shoulder_pan": 0}}, {"t": 0.033, "joints": {"shoulder_pan": 0.033}},
        {"t": 0.066, "joints": {"shoulder_pan": 0.066}}, {"t": 0.1, "joints": {"shoulder_pan": 0.1}}]}]
    assert DEVICE_TRACE_MIN_GAP_MS == 1000 / 30 and DEVICE_TRACE_MAX_SAMPLES == 100_000


def test_saving_over_an_opened_record_changes_only_the_trace_new_states_came_for_and_the_pose_the_scene_moved():
    base = {"schemaVersion": 3, "name": "take 1", "more": {"kept": True},
            "equipment": {"site": {"id": "yard"}, "devices": [{**ARM, "pose": {"xyz": [0.5, -0.25, 0.72], "rpy": [0.01, 0.02, 0.3]}}, ROVER]},
            "names": {"left": "so101-1", "scout-1": "scout-1"},
            "traces": [{"deviceId": "so101-1", "samples": [{"t": 0, "joints": {"shoulder_pan": 0.123456789}}]},
                       {"deviceId": "scout-1", "samples": [{"t": 0, "position": [1, 2, 0]}]}]}
    kept = copy.deepcopy(base)
    opened = record_to_messages(base)
    # The arm is moved on the floor of the scene and turned; the rover drives
    scene = {**opened["scene"], "devices": [{**ARM, "pose": {"xyz": [0.75, -0.25, 0], "rpy": [0, 0, 1.2]}}, ROVER]}
    merged = merge_stream_into(base, scene, [state("scout-1", {"at": 0, "position": [1, 2, 0]}), state("scout-1", {"at": 400, "position": [1.4, 2, 0]})])
    assert base == kept
    assert merged["equipment"]["devices"][0]["pose"] == {"xyz": [0.75, -0.25, 0.72], "rpy": [0.01, 0.02, 1.2]}  # still up on its table
    assert merged["traces"] == [kept["traces"][0], {"deviceId": "scout-1", "samples": [{"t": 0, "position": [1, 2, 0]}, {"t": 0.4, "position": [1.4, 2, 0]}]}]
    assert {k: v for k, v in merged.items() if k not in ("equipment", "traces")} == {k: v for k, v in kept.items() if k not in ("equipment", "traces")}
    assert merge_stream_into(base, opened["scene"], []) == kept


def test_saving_over_takes_the_colour_the_scene_gives_a_device_and_takes_it_away_when_the_scene_has_none():
    base = {"schemaVersion": 3, "equipment": {"site": {"id": "yard"}, "devices": [ARM, ROVER]}, "names": {"left": "so101-1", "scout-1": "scout-1"},
            "traces": []}
    kept = copy.deepcopy(base)
    opened = record_to_messages(base)
    scene = {**opened["scene"], "devices": [{**ARM, "render": {"colorHex": "#e5484d"}}, ROVER]}
    coloured = merge_stream_into(base, scene, [])
    assert coloured["equipment"]["devices"][0]["render"] == {"colorHex": "#e5484d"} and base == kept
    assert "render" not in merge_stream_into(coloured, opened["scene"], [])["equipment"]["devices"][0]
    assert merge_stream_into(base, opened["scene"], []) == kept


def test_saving_over_keeps_a_device_drawn_plain_and_takes_it_away_when_the_scene_has_no_render():
    base = {"schemaVersion": 3, "equipment": {"site": {"id": "yard"}, "devices": [ARM, ROVER]}, "names": {"left": "so101-1", "scout-1": "scout-1"},
            "traces": []}
    opened = record_to_messages(base)
    plain = merge_stream_into(base, {**opened["scene"], "devices": [{**ARM, "render": {"kind": "plain"}}, ROVER]}, [])
    assert plain["equipment"]["devices"][0]["render"] == {"kind": "plain"}
    assert record_to_messages(plain)["scene"]["devices"][0]["render"] == {"kind": "plain"}
    assert "render" not in merge_stream_into(plain, opened["scene"], [])["equipment"]["devices"][0]


def test_a_version_2_record_opens_with_its_placed_robot_as_a_device_and_a_version_3_record_is_used_as_it_is():
    v2 = {"schemaVersion": 2, "equipment": {"site": {"id": "yard"}, "devices": [{"id": "cam-1", "product": "mycam", "parent": "site"}]},
          "placements": [{"assetId": "a1", "robotId": "mybot", "x": 1, "y": 0, "z": -2, "yaw": 0}],
          "traces": [{"assetId": "a1", "samples": [{"t": 5000, "x": 1, "y": 0, "z": -2}, {"t": 6500, "x": 2, "y": 0, "z": -2}]}]}
    v3 = as_version3(v2)
    assert v3["schemaVersion"] == 3 and "placements" not in v3 and v2["schemaVersion"] == 2
    assert v3["equipment"]["devices"] == [{"id": "cam-1", "product": "mycam", "parent": "site"},  # a bare product stays as written
                                          {"id": "a1", "product": "mybot", "owner": "viewer", "parent": "site",
                                           "pose": {"xyz": [1, 2, 0], "rpy": [0, 0, pytest.approx(math.pi / 2)]}}]
    assert v3["traces"] == [{"deviceId": "a1", "samples": [{"t": 0, "position": [1, 2, 0]}, {"t": 1.5, "position": [2, 2, 0]}]}]
    assert as_version3(v3) is v3 and as_version3(None) is None
    opened = record_to_messages(v2)
    assert [m["payload"] for m in opened["messages"]] == [{"at": 0, "position": [1, 2, 0]}, {"at": 1500, "position": [2, 2, 0]}]
    assert opened["scene"]["names"] == {"cam-1": "cam-1", "a1": "a1"}

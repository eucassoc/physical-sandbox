"""The record reader the task rules use: places, headings and joints of every device, and the frames."""
import json
from pathlib import Path

import numpy as np
import pytest

from physical_sandbox.motion import motion_from_numpy, save_record
from physical_sandbox.tracks import load_tracks

FIXTURE = Path(__file__).parent / "fixtures" / "app-record-v3.json"


def _record(**over):
    base = {
        "schemaVersion": 3,
        "equipment": {"site": {"id": "s"}, "devices": [
            {"id": "r1", "product": "physical-sandbox/scout:1", "pose": {"xyz": [1, 2, 0], "rpy": [0, 0, 0.25]}},
            {"id": "box-1", "type": "item"},
        ]},
        "names": {"lead": "r1"},
        "traces": [
            {"deviceId": "r1", "samples": [{"t": 0, "position": [0, 0, 0], "yaw": 0}, {"t": 0.5, "joints": {"lift": 0.2}},
                                           {"t": 1.0004, "position": [1, 0, 0]}]},
            {"deviceId": "box-1", "samples": [{"t": 0.5, "position": [3, 3, 0.1]}, {"t": 2, "position": [3, 3, 0.4]}]},
        ],
    }
    base.update(over)
    return base


def test_the_app_records_position_only_trace_is_read_with_its_yaw_and_the_arms_joints_too():
    tracks = load_tracks(FIXTURE)
    a1, arm = tracks.names["a1"], tracks.names["so101-1"]
    assert a1.kind == "robot" and a1.position.tolist() == [[0.3, -0.2, 0]] and a1.yaw.tolist() == [0.5]
    assert arm.position is None and arm.at(500).joints == {"turn": 0.6}
    assert a1.pose == {"xyz": [0.3, -0.2, 0.0], "yaw": 0.5} and arm.pose is None


def test_names_map_outside_names_to_device_ids_and_a_device_without_one_answers_to_its_id():
    tracks = load_tracks(_record())
    assert sorted(tracks.names) == ["box-1", "lead"] and tracks.names["lead"].device_id == "r1"
    assert sorted(load_tracks(_record(names=None)).names) == ["box-1", "r1"]


def test_an_item_device_is_a_track_of_kind_item_with_positions_only():
    box = load_tracks(_record()).names["box-1"]
    assert box.kind == "item" and box.position.shape == (2, 3) and box.at(2000).joints == {}


def test_frames_are_the_union_of_every_sample_time_in_whole_milliseconds_without_repeats():
    assert load_tracks(_record()).frames_ms.tolist() == [0, 500, 1000, 2000]


def test_the_state_at_a_time_is_what_the_replay_last_sent_and_none_before_the_first():
    tracks = load_tracks(_record())
    lead, box = tracks.names["lead"], tracks.names["box-1"]
    assert box.at(499) is None and box.at(500).position == (3.0, 3.0, 0.1)
    # each of the place, the heading and a joint stays as last sent: a joints-only sample moves nothing
    at = lead.at(500)
    assert at.position == (0.0, 0.0, 0.0) and at.yaw == 0.0 and at.joints == {"lift": 0.2}
    assert lead.at(1000).position == (1.0, 0.0, 0.0) and lead.at(1000).joints == {"lift": 0.2}
    # the time of the place it holds, and the one before it (for a speed)
    assert lead.at(1000).position_ms == 1000 and lead.at(1000).previous == ((0.0, 0.0, 0.0), 0)
    assert lead.at(500).previous is None


def test_a_trace_of_a_device_not_in_the_equipment_and_a_sample_without_a_time_are_skipped():
    raw = _record()
    raw["traces"].append({"deviceId": "ghost", "samples": [{"t": 9, "position": [0, 0, 0]}]})
    raw["traces"][0]["samples"].append({"t": "x", "position": [5, 5, 5]})
    tracks = load_tracks(raw)
    assert "ghost" not in tracks.names and tracks.frames_ms.tolist() == [0, 500, 1000, 2000]


@pytest.mark.parametrize("anchor, read", [
    ({"lat": 35.0, "lon": 139.0}, {"lat": 35.0, "lon": 139.0, "bearingDeg": 0.0}),
    ({"lat": 35.0, "lon": 139.0, "bearingDeg": -90}, {"lat": 35.0, "lon": 139.0, "bearingDeg": 270.0}),
    ({"lat": 95.0, "lon": 139.0}, None), ({"lat": "35", "lon": 139.0}, None), ([35.0, 139.0], None), (None, None),
])
def test_an_anchor_is_read_as_strictly_as_the_screens_read_it(anchor, read):
    assert load_tracks(_record(anchor=anchor)).anchor == read


def test_a_record_psbx_saves_is_read_with_its_joints_and_no_place(tmp_path):
    path = tmp_path / "demo.record.json"
    save_record([motion_from_numpy(np.linspace(0, 1, 3).reshape(-1, 1), fps=10, joint_names=["turn"], machine="mini")], "site", path)
    (track,) = load_tracks(path).names.values()
    assert track.position is None and track.at(200).joints == {"turn": 1.0} and track.at(200).position is None
    assert load_tracks(json.loads(path.read_text())).frames_ms.tolist() == [0, 100, 200]

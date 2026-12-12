"""The task rules checker: what the shared cases (tests/conformance) do not reach."""
import json

import pytest

from physical_sandbox.task import TaskError, box_of, boxes_overlap, check, geo_to_site, load_task

ONE = {"lengthM": 1.0, "widthM": 1.0, "heightM": 1.0}
LONG = {"lengthM": 2.0, "widthM": 0.5, "heightM": 1.0}


@pytest.mark.parametrize("a, b, hit", [
    ((ONE, (0, 0, 0), 0), (ONE, (0.9, 0, 0), 0), True),
    ((ONE, (0, 0, 0), 0), (ONE, (1.0, 0, 0), 0), False),          # touching is not a hit
    ((ONE, (0, 0, 0), 0), (ONE, (0, 0, 1.0), 0), False),          # one standing on the other
    ((ONE, (0, 0, 0), 0), (ONE, (0, 0, 0.5), 0), True),
    ((LONG, (0, 0, 0), 0), (ONE, (0, 0.8, 0), 0), False),         # beside the long one
    ((LONG, (0, 0, 0), 1.5707963267948966), (ONE, (0, 0.8, 0), 0), True),   # turned across, it reaches
    ((ONE, (0, 0, 0), 0.7853981633974483), (ONE, (1.15, 0, 0), 0), True),   # a corner turned toward it
    ((ONE, (0, 0, 0), 0.7853981633974483), (ONE, (1.25, 0, 0), 0), False),
    ((ONE, (0, 0, 0), None), (ONE, (0.9, 0, 0), float("nan")), True),       # a heading that is no number is 0
])
def test_robot_boxes_overlap_as_the_screens_decide(a, b, hit):
    assert boxes_overlap(box_of(*a), box_of(*b)) is hit
    assert boxes_overlap(box_of(*b), box_of(*a)) is hit


@pytest.mark.parametrize("anchor, lat, lon, site", [
    # the numbers geo-frame.js gives (frameFromEcef, then three's z to -y)
    ({"lat": 35, "lon": 139, "bearingDeg": 0}, 35.0001, 139, (11.094057542737573, 0.0)),
    ({"lat": 35, "lon": 139, "bearingDeg": 90}, 35.0001, 139.0002, (18.257611717563123, 11.094075820408762)),
    ({"lat": 42.65132, "lon": 143.18545, "bearingDeg": 30}, 42.652, 143.187, (128.96893690153956, -72.30152585566975)),
])
def test_a_geo_place_lands_where_the_screens_put_it_to_the_millimetre(anchor, lat, lon, site):
    x, y = geo_to_site(anchor, lat, lon)
    assert abs(x - site[0]) < 1e-3 and abs(y - site[1]) < 1e-3


def _record():
    return {"schemaVersion": 3, "equipment": {"devices": [{"id": "r1", "product": "p"}]}, "traces": [
        {"deviceId": "r1", "samples": [{"t": 0, "position": [0, 0, 0]}, {"t": 1, "position": [3, 0, 0]},
                                       {"t": 2, "position": [0, 0, 0]}, {"t": 3, "position": [3, 0, 0]}]}]}


def test_every_rule_is_checked_to_the_end_and_the_first_failing_frame_is_kept():
    task = {"format": "physical-sandbox.task/1", "places": {"home": {"circle": {"x": 0, "y": 0, "r": 1}}},
            "always": [{"id": "home", "inside": {"robot": "r1", "place": "home"}}, {"id": "slow", "speed": {"robot": "r1", "maxMps": 1}}]}
    result = check(task, _record())
    assert [(r["id"], r["verdict"], r["frame"]) for r in result["rules"]] == [("home", "fail", 1), ("slow", "fail", 1)]
    assert result["frames"] == 4 and result["durationS"] == 3.0


def test_a_task_file_that_is_no_json_is_refused_at_its_root(tmp_path):
    for text, reason in (('{"format": "physical-sandbox.task/1",}', "notJson"), ("[]", "wrongFormat")):
        path = tmp_path / "x.task.json"
        path.write_text(text)
        with pytest.raises(TaskError) as e:
            load_task(path)
        assert (e.value.pointer, e.value.reason) == ("/", reason) and str(e.value) == f"/: {reason}"
    with pytest.raises(TaskError) as e:
        load_task(tmp_path / "none.task.json")
    assert e.value.reason == "cannotRead"


def test_the_ids_of_a_task_are_listed_in_the_order_of_the_file(tmp_path):
    task = {"format": "physical-sandbox.task/1", "goal": [{"id": "g", "speed": {"robot": "*", "maxMps": 1}}],
            "always": [{"id": "a", "yaw": {"robot": "r1", "minDeg": 170, "maxDeg": -170}}]}
    path = tmp_path / "x.task.json"
    path.write_text(json.dumps(task))
    assert load_task(path).ids == ["g", "a"]


def test_a_yaw_range_through_180_and_a_record_with_no_frame():
    rec = {"schemaVersion": 3, "equipment": {"devices": [{"id": "r1", "product": "p"}]},
           "traces": [{"deviceId": "r1", "samples": [{"t": 0, "position": [0, 0, 0], "yaw": 3.1}, {"t": 1, "position": [0, 0, 0], "yaw": -3.1}]}]}
    task = {"format": "physical-sandbox.task/1", "always": [{"id": "back", "yaw": {"robot": "r1", "minDeg": 170, "maxDeg": -170}}]}
    assert check(task, rec)["verdict"] == "pass"
    empty = {"schemaVersion": 3, "equipment": {"devices": [{"id": "r1", "product": "p"}]}, "traces": []}
    assert check(task, empty) == {"format": "physical-sandbox.task-result/1", "verdict": "unknown", "frames": 0, "durationS": 0.0,
                                  "rules": [{"id": "back", "verdict": "unknown", "reason": "neverSeen", "values": {"robot": "r1"}}]}

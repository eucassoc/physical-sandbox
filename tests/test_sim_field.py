"""The field file (physical-sandbox.field/1): a machine, its scene, the joint table and what judges it."""
import json

import numpy as np
import pytest

from physical_sandbox.sim.field import FieldError, load_fields, rows_to_policy, rows_to_scene


def test_the_bundled_cell_field_loads_with_its_joints_rest_pose_cameras_and_items():
    cell = load_fields()["cell"]
    assert cell.engine == "mujoco" and cell.assets == "openarm" and cell.scene == {"mjcf": "cell/demo.xml"}
    assert cell.machine["deviceId"] == "openarm" and len(cell.joints) == 16 and len(cell.rest) == 16
    assert cell.machine["product"] == "physical-sandbox/openarm:1" and cell.machine["pose"]["xyz"] == [0.185, 0.0, 0.6416]
    assert cell.joints[7].mirror == "openarm_right_finger_joint2" and cell.joints[0].actuator == "right_joint1_ctrl"
    assert sorted(cell.cameras) == ["ceiling", "head_left", "head_right", "wrist_left", "wrist_right"]
    assert list(cell.items) == ["box-1", "tray-1", "table-1"] and cell.judge == "tray" and "pick" in cell.commands


def _field(tmp_path, **over):
    base = {"format": "physical-sandbox.field/1", "id": "mine", "kind": "virtual", "engine": "mujoco", "scene": {"mjcf": "x.xml"},
            "machine": {"deviceId": "arm"}, "joints": [{"key": "j.pos", "joint": "j"}]}
    base.update(over)
    (tmp_path / f"{base.get('id', 'x')}.json").write_text(json.dumps({k: v for k, v in base.items() if v is not None}))
    return tmp_path


def test_a_field_in_the_given_folder_is_added_and_replaces_a_bundled_one_of_the_same_id(tmp_path):
    fields = load_fields(_field(tmp_path))
    assert sorted(fields) == ["cell", "mine"]
    assert load_fields(_field(tmp_path, id="cell", title="my cell"))["cell"].title == "my cell"


@pytest.mark.parametrize("over, said", [
    ({"speed": 1}, "speed"),                                            # a key it does not know
    ({"record": "x.json"}, "not included"), ({"bridge": {}}, "not included"), ({"site": "record"}, "not included"),
    ({"scene": {"record": "x.json"}}, "not included"),
    ({"scene": {"mjcf": "$PS" + "_ROOT/cell.xml"}}, "not included"),      # a scene that needs a private checkout
    ({"format": "physical-sandbox.field/2"}, "format"), ({"kind": "real"}, "not included"),
    ({"judge": "distance"}, "not included"), ({"robot": {"deviceId": "arm"}, "machine": None}, "machine"),
    ({"joints": [{"key": "j.pos"}]}, "joint"),
])
def test_a_field_this_does_not_run_is_refused_with_what_is_wrong(tmp_path, over, said):
    with pytest.raises(FieldError, match=said):
        load_fields(_field(tmp_path, **over))


def test_a_file_that_is_no_json_is_refused_by_its_name(tmp_path):
    (tmp_path / "broken.json").write_text("{")
    with pytest.raises(FieldError, match="broken.json"):
        load_fields(tmp_path)


def test_joint_rows_map_policy_values_onto_the_scene_and_back():
    rows = load_fields()["cell"].joints[:2]
    assert rows_to_scene(rows, np.array([0.5, -0.25])).tolist() == [0.5, -0.25]
    from physical_sandbox.sim.field import JointRow
    rows = [JointRow("a", "ja", deg=True), JointRow("b", "jb", from_=(0.0, 100.0), to=(-1.0, 1.0))]
    scene = rows_to_scene(rows, np.array([180.0, 75.0]))
    assert scene.tolist() == pytest.approx([np.pi, 0.5]) and rows_to_policy(rows, scene).tolist() == pytest.approx([180.0, 75.0])

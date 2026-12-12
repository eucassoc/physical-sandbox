"""The fixed-pose head: a pick or a place in, joint targets over time out."""
import numpy as np
import pytest

from physical_sandbox.sim.heads import make_head
from physical_sandbox.sim.heads.base import ScriptedHead, Unreachable
from sim_helpers import make_cell


def test_a_scripted_head_answers_its_chunks_in_order_then_the_last_again():
    head = ScriptedHead([np.zeros((2, 3)), np.ones((1, 3))])
    head.begin({"kind": "pick", "item": "box-1"})
    got = [head.chunk(np.zeros(3), {}) for _ in range(3)]
    assert [g.shape for g in got] == [(2, 3), (1, 3), (1, 3)] and got[2][0, 0] == 1.0
    assert head.begins == [{"kind": "pick", "item": "box-1"}] and len(head.calls) == 3


def test_a_head_that_is_not_included_is_refused_by_name():
    with pytest.raises(ValueError, match="not included"):
        make_head("onnx:policy.onnx", None)


@pytest.fixture(scope="module")
def cell():
    return make_cell()


@pytest.fixture
def field(cell):
    cell.restore()
    return cell


def _run(field, head, order):
    head.begin(order)
    rows = head.chunk(field.joints(), {})
    for row in rows:
        field.set_targets(row)
        field.step()
    return rows


@pytest.mark.sim_assets
def test_a_pick_grips_the_cube_with_both_fingers_and_lifts_it_off_the_table(field):
    z0 = field.item_xyz("box-1")[2]
    head = make_head("pose", field)
    rows = _run(field, head, {"kind": "pick", "item": "box-1"})
    assert rows.shape[1] == 16 and field.touching("box-1") >= 2
    assert field.item_xyz("box-1")[2] - z0 > 0.05
    # the tool point holds the cube
    assert np.linalg.norm(field.fk(field.joints())[0] - field.item_xyz("box-1")) < 0.03


@pytest.mark.sim_assets
def test_the_head_moves_only_the_right_arm(field):
    head = make_head("pose", field)
    start = field.joints()
    rows = _run(field, head, {"kind": "pick", "item": "box-1"})
    left = slice(8, 16)
    assert np.allclose(rows[:, left], start[left], atol=1e-9) and not np.allclose(rows[-1, :7], start[:7], atol=0.05)


@pytest.mark.sim_assets
def test_a_pick_and_a_place_put_the_cube_in_the_tray(field):
    from physical_sandbox.sim import events
    head = make_head("pose", field)
    _run(field, head, {"kind": "pick", "item": "box-1"})
    tray = field.item_xyz("tray-1")
    _run(field, head, {"kind": "place", "item": "box-1", "xyz": tray.tolist()})
    for _ in range(30):
        field.step()
    grasped = events.grasped(field.touching("box-1"))
    assert events.in_tray(field.item_xyz("box-1"), tray, field.item_speed("box-1"), grasped)


@pytest.mark.sim_assets
def test_a_cube_far_out_of_reach_is_unreachable(field):
    field.move_item("box-1", field.item_xyz("box-1") + [0.0, -1.5, 0.0])
    with pytest.raises(Unreachable):
        make_head("pose", field).begin({"kind": "pick", "item": "box-1"})

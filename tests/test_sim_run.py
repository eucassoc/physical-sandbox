"""The loop on the cell: commands in, the physics and a head, states and events out. A fake link and a fake clock."""
import numpy as np
import pytest

from physical_sandbox.sim.constants import SLIDE_MPS
from physical_sandbox.sim.events import make_judge
from physical_sandbox.sim.heads import make_head
from physical_sandbox.sim.heads.base import ScriptedHead
from physical_sandbox.sim.run import Loop
from sim_helpers import make_cell

pytestmark = pytest.mark.sim_assets
ARM, CUBE = "openarm", "box-1"


class FakeLink:
    def __init__(self):
        self.sent = []

    def publish(self, device_id, kind, payload):
        self.sent.append((device_id, kind, payload))

    def events(self):
        return [p["event"] for d, k, p in self.sent if k == "event"]

    def states(self, device_id):
        return [p for d, k, p in self.sent if k == "state" and d == device_id]


@pytest.fixture(scope="module")
def cell():
    return make_cell()


@pytest.fixture
def rig(cell):
    cell.restore()
    clock = {"ms": 1_000_000}
    link, logs = FakeLink(), []

    def build(head=None):
        head = head or ScriptedHead([np.tile(cell.joints(), (100, 1))])
        loop = Loop(cell, head, make_judge("tray"), link, lambda: clock["ms"], log=logs.append)

        def run(seconds):
            for _ in range(round(seconds * 50)):   # the wall clock goes on 20 ms at a time
                clock["ms"] += 20
                loop.advance(clock["ms"])
        return loop, run
    return cell, link, logs, clock, build


def _command(loop, clock, device, body):
    clock["ms"] += 1
    loop.on_message(device, "command", {"at": clock["ms"], **body})


def test_a_pick_by_the_pose_head_answers_states_and_picked_then_placed(rig):
    cell, link, _, clock, build = rig
    loop, run = build(make_head("pose", cell))
    _command(loop, clock, ARM, {"pick": CUBE})
    run(6)
    assert link.events() == ["picked"]
    _command(loop, clock, ARM, {"place": {"parent": "site", "xyz": cell.item_xyz("tray-1").tolist()}})
    run(12)
    assert link.events() == ["picked", "placed"] and loop.holding is None
    arm = link.states(ARM)
    assert len(arm) > 300 and sorted(arm[-1]) == ["at", "joints", "touching"] and len(arm[-1]["joints"]) == 16
    assert link.states(CUBE)[-1]["type"] == "item" and link.states(CUBE)[-1]["parent"] == "site"


def test_the_arm_is_told_at_the_state_rate_and_an_item_only_when_it_moved(rig):
    cell, link, _, _, build = rig
    loop, run = build()
    run(1)
    assert 28 <= len(link.states(ARM)) <= 31 and link.states(CUBE) == []   # nothing moved the cube


def test_put_moves_the_cube_at_once_and_slide_moves_it_over_the_table_at_the_set_speed(rig):
    cell, link, _, clock, build = rig
    loop, run = build()
    start = cell.item_xyz(CUBE)
    _command(loop, clock, CUBE, {"put": {"parent": "site", "xyz": (start + [-0.05, -0.1, 0]).tolist()}})
    run(0.5)
    assert np.allclose(cell.item_xyz(CUBE)[:2], start[:2] + [-0.05, -0.1], atol=3e-3)
    here = cell.item_xyz(CUBE)
    _command(loop, clock, CUBE, {"slide": {"parent": "site", "xyz": (here + [0.05, 0, 0]).tolist()}})
    run(0.5)
    assert abs((cell.item_xyz(CUBE)[0] - here[0]) - SLIDE_MPS * 0.5) < 0.005   # half way
    run(1)
    assert np.allclose(cell.item_xyz(CUBE)[:2], here[:2] + [0.05, 0], atol=3e-3)


def test_a_put_off_the_table_or_into_the_tray_is_refused_with_a_log_line(rig):
    cell, link, logs, clock, build = rig
    loop, run = build()
    start = cell.item_xyz(CUBE).copy()
    _command(loop, clock, CUBE, {"put": {"parent": "site", "xyz": [5.0, 5.0, start[2]]}})
    tray = cell.item_xyz("tray-1")
    _command(loop, clock, CUBE, {"put": {"parent": "site", "xyz": [tray[0], tray[1], start[2]]}})
    run(0.2)
    assert np.allclose(cell.item_xyz(CUBE), start, atol=2e-3)
    assert any("not on the table" in line for line in logs) and any("inside the tray" in line for line in logs)


def test_reset_takes_the_arm_back_to_rest(rig):
    cell, link, _, clock, build = rig
    q = cell.joints()
    q[0] += 0.4
    cell.set_joints(q)
    loop, run = build()
    _command(loop, clock, ARM, {"reset": True})
    run(3)
    assert np.abs(cell.joints() - np.asarray(cell.spec.rest)).max() < 0.05


def test_a_command_the_field_does_not_take_and_an_older_one_are_dropped(rig):
    cell, link, logs, clock, build = rig
    loop, run = build()
    loop.on_message(ARM, "command", {"at": clock["ms"], "dance": True})
    loop.on_message(ARM, "command", {"at": "now", "reset": True})
    loop.on_message(ARM, "state", {"at": clock["ms"], "reset": True})
    _command(loop, clock, ARM, {"reset": True})
    loop.on_message(ARM, "command", {"at": clock["ms"] - 500, "pick": CUBE})   # older than the last one taken
    run(0.1)
    assert loop.order["kind"] == "reset" and link.events() == []


def test_a_second_order_waits_and_a_third_is_dropped_as_busy(rig):
    cell, link, logs, clock, build = rig
    loop, run = build(make_head("pose", cell))
    _command(loop, clock, ARM, {"pick": CUBE})
    there = {"place": {"parent": "site", "xyz": cell.item_xyz("tray-1").tolist()}}
    _command(loop, clock, ARM, there)
    _command(loop, clock, ARM, there)
    assert len(loop.queue) == 1 and any("busy" in line for line in logs)


def test_a_lost_link_holds_the_arm_still_and_a_link_back_tells_everything_again(rig):
    cell, link, logs, clock, build = rig
    loop, run = build(make_head("pose", cell))
    _command(loop, clock, ARM, {"pick": CUBE})
    run(1)
    loop.link_lost()
    held = cell.joints().copy()
    run(1)
    assert loop.order is None and np.allclose(cell.joints(), held, atol=0.05)
    before = len(link.sent)
    loop.link_back()
    told = {d for d, k, p in link.sent[before:] if k == "state"}
    assert told == {ARM, CUBE, "tray-1", "table-1"}

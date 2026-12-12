"""What happens on a field with a tray: grasped, picked, placed, dropped, failed. No mujoco here."""
import pytest

from physical_sandbox.sim import events
from physical_sandbox.sim.events import JudgeView, TrayJudge, make_judge

TRAY = (0.5, 0.0, 0.40)
REST = (0.5, 0.0, 0.43)   # the cube's origin when it rests on the tray's floor


def test_two_fingers_touching_make_a_grasp_and_3_cm_up_is_lifted():
    assert not events.grasped(1) and events.grasped(2)
    assert not events.lifted(0.429, 0.40) and events.lifted(0.43, 0.40)


def test_in_the_tray_is_inside_below_the_rim_at_rest_and_let_go():
    assert events.in_tray(REST, TRAY, 0.0, False)
    assert not events.in_tray(REST, TRAY, 0.0, True)                      # still in the fingers
    assert not events.in_tray(REST, TRAY, 0.5, False)                     # still moving
    assert not events.in_tray((0.55, 0.0, 0.43), TRAY, 0.0, False)        # on the wall
    assert not events.in_tray((0.5, 0.0, 0.47), TRAY, 0.0, False)         # above the floor


def test_on_the_table_and_over_the_trays_footprint():
    table = ((0.4, 0.0, 0.35), (0.6, 0.8, 0.1))
    assert events.on_table((0.5, 0.2, 0.42), *table) and not events.on_table((0.9, 0.2, 0.42), *table)
    assert not events.on_table((0.5, 0.2, 0.6), *table)
    assert events.over_tray_footprint((0.58, 0.0, 0.42), TRAY) and not events.over_tray_footprint((0.6, 0.0, 0.42), TRAY)


def _view(t, order, touching, xyz, holding=None, speed=0.0):
    return JudgeView(sim_s=t, order=order, holding=holding, item_xyz=xyz, item_speed=speed, touching=touching, tray_xyz=TRAY)


def test_a_lift_makes_picked_only_after_it_lasts_half_a_second():
    judge = TrayJudge()
    order = {"kind": "pick", "item": "box-1", "z0": 0.42, "steps": 10}
    up = (0.3, 0.2, 0.46)
    assert judge.tick(_view(1.0, order, 2, up)) == []
    assert judge.tick(_view(1.3, order, 1, up)) == []          # a finger let go: the count starts again
    assert judge.tick(_view(1.4, order, 2, up)) == [] and judge.tick(_view(1.8, order, 2, up)) == []
    assert judge.tick(_view(1.9, order, 2, up)) == ["picked"]


def test_the_cube_resting_in_the_tray_and_let_go_is_placed():
    judge = TrayJudge()
    order = {"kind": "pick", "item": "box-1", "z0": 0.42, "steps": 100}
    assert judge.tick(_view(5.0, order, 0, REST, holding="box-1")) == []
    assert judge.tick(_view(5.5, order, 0, REST, holding="box-1")) == ["placed"]


def test_a_cube_that_leaves_the_hand_away_from_the_tray_is_dropped():
    judge = TrayJudge()
    away = (0.2, 0.3, 0.42)
    assert judge.tick(_view(5.0, None, 0, away, holding="box-1")) == []
    assert judge.tick(_view(5.5, None, 0, away, holding="box-1")) == ["dropped"]
    # let go over the tray is the place itself, not a drop
    judge = TrayJudge()
    over = (0.5, 0.0, 0.5)
    assert judge.tick(_view(5.0, None, 0, over, holding="box-1")) == [] and judge.tick(_view(5.6, None, 0, over, holding="box-1")) == []


def test_a_pick_that_never_places_within_the_step_limit_fails():
    judge = TrayJudge()
    order = {"kind": "pick", "item": "box-1", "z0": 0.42, "steps": 300}
    assert judge.tick(_view(10.0, order, 0, (0.3, 0.2, 0.42))) == ["failed"]


def test_an_unknown_judge_is_refused_and_the_distance_judge_is_not_included():
    assert isinstance(make_judge("tray"), TrayJudge)
    with pytest.raises(ValueError, match="not included"):
        make_judge("distance")
    with pytest.raises(ValueError, match="unknown"):
        make_judge("height")

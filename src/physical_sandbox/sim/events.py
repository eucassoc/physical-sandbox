"""What happens on a field with a tray: picked, placed, dropped, failed. Pure: no mujoco, no clock of its own.

A judge sees only a ``JudgeView`` and answers with the names of the events of this tick. It changes nothing: the
loop keeps what the hand holds and the order, and shows the judge the new values next tick. The numbers are the
OpenArm cell's (a 4 cm cube, an 8 cm tray); a field with other things needs task rules instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import HOLD_S, PICK_MAX_STEPS

GRASP_FINGERS = 2  # fingers touching the cube for it to count as grasped
PICKED_LIFT_M = 0.03  # the item is lifted at this height above its start
BOX_INNER_HALF = 0.04  # half the tray's inner width, in x and y
TRAY_OUTER_HALF = 0.07  # half the tray's outer width, wall included
CUBE_HALF = 0.02  # half the cube's edge
BOX_RIM_HEIGHT = 0.04  # the rim above the tray's floor
BOX_REST_HEIGHT = 0.03  # the cube's origin above the floor when it rests there
BOX_REST_TOL = 0.01
BOX_REST_SPEED = 0.1  # the cube is still below this speed
TABLE_TOP_TOL = 0.05  # how far above or below the table top still counts as on it


def grasped(fingers_touching: int) -> bool:
    return fingers_touching >= GRASP_FINGERS


def lifted(item_z: float, start_z: float) -> bool:
    return item_z - start_z >= PICKED_LIFT_M - 1e-9


def in_tray(cube_xyz, tray_xyz, cube_speed: float, is_grasped: bool) -> bool:
    """``tray_xyz`` is the tray's floor (its body's origin)."""
    dx, dy, dz = (c - t for c, t in zip(cube_xyz, tray_xyz))
    inside = abs(dx) <= BOX_INNER_HALF and abs(dy) <= BOX_INNER_HALF
    resting = abs(dz - BOX_REST_HEIGHT) <= BOX_REST_TOL and cube_speed <= BOX_REST_SPEED
    return bool(inside and dz <= BOX_RIM_HEIGHT and resting and not is_grasped)


def on_table(xyz, table_center, table_size) -> bool:
    """``table_size`` is the full size; the top is ``center z + size z / 2``."""
    inside = all(abs(xyz[i] - table_center[i]) <= table_size[i] / 2 for i in (0, 1))
    return bool(inside and abs(xyz[2] - (table_center[2] + table_size[2] / 2)) <= TABLE_TOP_TOL)


def over_tray_footprint(xyz, tray_floor_xyz) -> bool:
    """Whether a cube at ``xyz`` would overlap the tray, wall included, seen from above."""
    reach = TRAY_OUTER_HALF + CUBE_HALF
    return bool(all(abs(xyz[i] - tray_floor_xyz[i]) <= reach - 1e-9 for i in (0, 1)))


@dataclass
class JudgeView:
    """What a judge may see this tick. ``order`` is the order under way: ``kind`` (pick, place or reset), ``item``,
    ``z0`` (the item's height when the pick began) and ``steps`` (control frames since it began)."""

    sim_s: float = 0.0
    order: dict | None = None
    holding: str | None = None
    item_xyz: object = None
    item_speed: float = 0.0
    touching: int = 0
    tray_xyz: object = None


class TrayJudge:
    """Grasp, lift and tray, by the finger contacts and the tray's floor."""

    ends_pick_on_picked = False  # a pick carries the cube on to the tray

    def __init__(self):
        self.since: dict = {}

    def clear(self) -> None:
        self.since.clear()

    def _lasted(self, name: str, holds: bool, sim_s: float) -> bool:
        """Whether ``holds`` has been true without a break for HOLD_S."""
        if not holds:
            self.since.pop(name, None)
            return False
        return sim_s - self.since.setdefault(name, sim_s) >= HOLD_S - 1e-9

    def tick(self, view: JudgeView) -> list:
        if view.item_xyz is None:
            return []
        item = np.asarray(view.item_xyz, dtype=float)
        tray = None if view.tray_xyz is None else np.asarray(view.tray_xyz, dtype=float)
        order, is_grasped = view.order, grasped(view.touching)
        over = tray is not None and abs(item[0] - tray[0]) <= BOX_INNER_HALF and abs(item[1] - tray[1]) <= BOX_INNER_HALF
        resting = tray is not None and in_tray(item, tray, view.item_speed, is_grasped)
        holding = view.holding is not None
        # out of the fingers for HOLD_S (a contact that flickers is no drop); letting go over the tray is the place itself
        if holding and self._lasted("let go", not is_grasped, view.sim_s) and not over:
            self.since.pop("let go")
            return ["dropped"]
        events = []
        picking = order is not None and order["kind"] == "pick"
        if picking and not holding and self._lasted("picked", is_grasped and lifted(item[2], order["z0"]), view.sim_s):
            self.since.pop("picked")
            events.append("picked")
        # what is carried over the tray lands there whatever the order
        if (picking or holding) and self._lasted("placed", resting, view.sim_s):
            self.since.pop("placed")
            return [*events, "placed"]
        if picking and order["steps"] >= PICK_MAX_STEPS:
            events.append("failed")
        return events


def make_judge(name: str):
    if name == "tray":
        return TrayJudge()
    if name == "distance":
        raise ValueError("the judge 'distance' is not included in this build (only 'tray')")
    raise ValueError(f"unknown judge {name!r}: use 'tray'")

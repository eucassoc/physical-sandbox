"""The fixed-pose head: a pick or a place in, joint targets over time out. No policy, no camera.

The whole path is planned when the order begins. A pick starts back along the jaws from the aim point, goes in
straight, grips and lifts straight up; a place comes down from above to the height the item was picked from and
lets go. The kinematics are the field's ``fk`` alone: damped least squares over the joints the field names for it,
with a numerical Jacobian, so the tool point reaches a target with the jaws along the grasp's direction (straight
down unless the field says otherwise).
"""
from __future__ import annotations

import math

import numpy as np

from ..constants import FPS
from .base import Unreachable

APPROACH_ABOVE_M = 0.07  # the approach starts this far back from the aim point
LIFT_M = 0.08  # how far up the tool goes after the grip
STEP_M = 0.01  # a straight move is solved one pose per this many metres
TOOL_SPEED_MPS = 0.1
GRIP_S = 1.0  # how long the gripper takes to close or open
UNREACHABLE_M = 0.02  # a waypoint the tool point misses by more than this is out of reach
SETTLE_S = 0.3  # a pause between moves
DEFAULT_HALF_Z_M = 0.0125  # half the height of what is placed, when the field has no item
FD_RAD = 1e-4  # the step of the central differences
DQ_MAX_RAD = 0.2  # the largest joint change per iteration
DOWN = np.array([0.0, 0.0, -1.0])


class PoseHead:
    """Plans a pick or a place on ``begin``, then hands the plan out at FPS in one chunk."""

    plans_each_order = True  # a pick ends lifted: the place into the tray is an order of its own

    def __init__(self, field, pace: float = 1.0):
        """``pace``: how many times faster than the numbers above the plan runs (moves, pauses and the grip alike)."""
        self.field = field
        self.pace = float(pace)
        self.cameras: dict = {}
        self.state_names = None
        grasp = field.grasp or {}
        shift = grasp.get("aimShiftM", {})
        self.open = float(grasp.get("open", 0.0))
        self.closed = float(grasp.get("closed", 0.0))
        self.along_m = float(shift.get("alongJawM", 0.0))
        self.down_m = float(shift.get("downM", 0.0))
        self.origin = np.asarray(grasp.get("origin", np.zeros(3)), dtype=np.float64)
        aim = np.asarray(grasp.get("approachDir", DOWN), dtype=np.float64)
        self.approach = aim / np.linalg.norm(aim)  # the way the jaws point while they reach and grip
        names = list(field.joint_names)
        self.gripper = names.index(grasp["gripperJoint"]) if "gripperJoint" in grasp else len(names) - 1
        ik_joints = field.spec.machine.get("ikJoints")
        self.ik = [names.index(n) for n in ik_joints] if ik_joints is not None else [i for i in range(len(names)) if i != self.gripper]
        self.lower, self.upper = (np.asarray(v, dtype=np.float64) for v in field.joint_limits)
        self._others = [i for i in range(len(names)) if i not in self.ik and i != self.gripper]
        self._rows = None
        self._last = None
        self._held_z = None  # the height of the item at the last pick
        self._still = None  # the joints at the first order: what the head does not move keeps that target

    # ---- kinematics

    def _jacobian(self, q: np.ndarray) -> tuple:
        jp, jr = np.zeros((3, len(self.ik))), np.zeros((3, len(self.ik)))
        for col, j in enumerate(self.ik):
            plus, minus = q.copy(), q.copy()
            plus[j] += FD_RAD
            minus[j] -= FD_RAD
            (tcp_p, app_p), (tcp_m, app_m) = self.field.fk(plus), self.field.fk(minus)
            jp[:, col] = (tcp_p - tcp_m) / (2 * FD_RAD)
            jr[:, col] = (app_p - app_m) / (2 * FD_RAD)
        return jp, jr

    def _solve(self, target, q_start, iters: int = 300, damping: float = 1e-3) -> tuple:
        """Joint values that put the tool point at ``target`` with the jaws along the approach, and how far it misses."""
        target = np.asarray(target, dtype=np.float64)
        q = np.array(q_start, dtype=np.float64)
        for _ in range(iters):
            tcp, approach = self.field.fk(q)
            e_pos, e_dir = target - tcp, self.approach - approach
            if np.linalg.norm(e_pos) < 1e-4 and np.linalg.norm(e_dir) < 1e-3:
                break
            jp, jr = self._jacobian(q)
            jac = np.vstack([jp, jr])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), np.concatenate([e_pos, e_dir]))
            q[self.ik] = np.clip(q[self.ik] + np.clip(dq, -DQ_MAX_RAD, DQ_MAX_RAD), self.lower[self.ik], self.upper[self.ik])
        return q, float(np.linalg.norm(target - self.field.fk(q)[0]))

    def _reach(self, target, q_start) -> np.ndarray:
        q, miss = self._solve(target, q_start)
        if miss > UNREACHABLE_M:
            raise Unreachable(f"the tool point misses {np.round(target, 3).tolist()} by {miss:.3f} m")
        return q

    def aim_point(self, item_xyz) -> np.ndarray:
        """Where the tool point goes to grasp an item at ``item_xyz``: shifted along the jaws' closing direction
        (level, away from the arm's base) and down, as the grasp says."""
        p = np.asarray(item_xyz, dtype=np.float64)
        radial = np.array([p[0] - self.origin[0], p[1] - self.origin[1], 0.0])
        n = np.linalg.norm(radial)
        radial = radial / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
        return p + radial * self.along_m + DOWN * self.down_m

    def _straight(self, p0, p1, q_start) -> list:
        n = max(1, int(math.ceil(float(np.linalg.norm(p1 - p0)) / STEP_M)))
        out, q = [], np.array(q_start, dtype=np.float64)
        for i in range(1, n + 1):
            q = self._reach(p0 + (p1 - p0) * i / n, q)
            out.append(q.copy())
        return out

    # ---- planning

    def _half_height(self, item_id) -> float:
        item_id = item_id or next(iter(self.field.item_ids), None)
        return DEFAULT_HALF_Z_M if item_id is None else float(self.field.item_box(item_id)[1][2]) / 2.0

    def begin(self, order: dict) -> None:
        """Plan the whole path of ``order`` from where the arm is now. Raises ``Unreachable``."""
        q0 = self.field.joints()
        if self._still is None:
            self._still = q0.copy()
        q0[self._others] = self._still[self._others]  # a joint that sags under its load keeps its first target
        if order["kind"] == "pick":
            item_xyz = self.field.item_xyz(order["item"])
            self._held_z = float(item_xyz[2])
            at = self.aim_point(item_xyz)
            grip_start, grip_end = self.open, self.closed
            above = at - self.approach * APPROACH_ABOVE_M
        elif order["kind"] == "place":
            x, y = float(order["xyz"][0]), float(order["xyz"][1])
            z = self._held_z if self._held_z is not None else self._half_height(order.get("item"))
            at = self.aim_point(np.array([x, y, z]))
            grip_start, grip_end = self.closed, self.open
            above = at + np.array([0.0, 0.0, APPROACH_ABOVE_M])  # what is held comes down from above, over any rim
        else:
            raise ValueError(f"unknown order {order!r}")
        lifted = at + np.array([0.0, 0.0, LIFT_M])
        rows, t = [], 0.0

        def add(q, dt: float, grip: float) -> None:
            nonlocal t
            t += dt / self.pace
            row = np.array(q, dtype=np.float64)
            row[self.gripper] = grip
            rows.append((t, row))

        q_above = self._reach(above, q0)
        tcp_now, _ = self.field.fk(q0)
        add(q_above, max(0.5, float(np.linalg.norm(above - tcp_now)) / TOOL_SPEED_MPS), grip_start)
        add(q_above, SETTLE_S, grip_start)
        q = q_above
        for q in self._straight(above, at, q_above):
            add(q, STEP_M / TOOL_SPEED_MPS, grip_start)
        add(q, SETTLE_S, grip_start)
        add(q, GRIP_S, grip_end)
        add(q, SETTLE_S, grip_end)
        for q in self._straight(at, lifted, q):
            add(q, STEP_M / TOOL_SPEED_MPS, grip_end)
        add(q, SETTLE_S, grip_end)
        self._rows, self._last = rows, None

    def chunk(self, state, images) -> np.ndarray:
        """The first call after ``begin``: the plan from ``state``, one row per frame. Later: its last row."""
        state = np.asarray(state, dtype=np.float64)
        if self._rows is None:
            return state[None, :].copy()
        if self._last is not None:
            return self._last[None, :].copy()
        ts = np.array([0.0] + [t for t, _ in self._rows])
        start = state.copy()
        start[self._others] = self._still[self._others]
        qs = np.vstack([start] + [q for _, q in self._rows])
        samples = np.arange(int(math.ceil(ts[-1] * FPS)) + 1) / FPS
        out = np.column_stack([np.interp(samples, ts, qs[:, j]) for j in range(qs.shape[1])])
        self._last = out[-1].copy()
        return out

    def reset(self) -> None:
        self._rows = self._last = self._still = None

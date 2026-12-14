"""A field on MuJoCo: a scene (MJCF) read and written by the names its field file gives.

Every index (joints, actuators, the fingers that follow, items, finger bodies) is found once, when the field is
built. Joint vectors are in scene units (rad, m) and in the order of the field's joint table; positions are the
scene's own (x forward, y left, z up).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .. import constants
from ..field import FieldError, FieldSpec

HOME_KEYFRAME = "home"  # the keyframe a scene starts at, when it has one


@dataclass
class _Item:
    body: int | None  # a body item's body
    geom: int | None  # a geom item's geom
    geoms: np.ndarray  # the geoms that make it up
    qpos: int | None = None  # the first qpos and dof of the body's free joint, when it has one
    dof: int | None = None
    contype: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    conaffinity: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))


class MujocoField:
    def __init__(self, spec: FieldSpec, scene: Path):
        self.spec = spec
        self.model = model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = data = mujoco.MjData(model)
        self.dt = constants.DT  # one step() is one control frame
        self._substeps = max(1, round(constants.DT / model.opt.timestep))
        self.joint_names = [row.joint for row in spec.joints]
        self.item_ids = list(spec.items)

        joints = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.joint_names], dtype=np.intp)
        self._qpos = np.array(model.jnt_qposadr[joints], dtype=np.intp)
        limited = np.asarray(model.jnt_limited[joints], dtype=bool)
        self.joint_limits = (np.where(limited, model.jnt_range[joints, 0], -np.inf),
                             np.where(limited, model.jnt_range[joints, 1], np.inf))
        self._act_rows = np.array([i for i, r in enumerate(spec.joints) if r.actuator], dtype=np.intp)
        self._actuators = np.array([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, spec.joints[i].actuator) for i in self._act_rows],
                                   dtype=np.intp)
        self._mirror_rows = np.array([i for i, r in enumerate(spec.joints) if r.mirror], dtype=np.intp)
        self._mirror_qpos = np.array(
            [model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, spec.joints[i].mirror)] for i in self._mirror_rows],
            dtype=np.intp)
        self._items = {item_id: self._find_item(item_id, d) for item_id, d in spec.items.items()}

        suffixes = tuple(spec.fingers)
        self._finger_bodies = {b for b in range(model.nbody) if suffixes
                               and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").endswith(suffixes)}
        if suffixes and not self._finger_bodies:
            raise FieldError(f"field '{spec.id}': no finger body ends with any of {list(suffixes)}")

        tcp = spec.machine.get("tcp")
        self._tcp = None
        if tcp is not None:  # (body, the point in it, the direction the jaws point along in it)
            self._tcp = (self._id(mujoco.mjtObj.mjOBJ_BODY, tcp["link"]), np.asarray(tcp["point"], dtype=np.float64),
                         np.asarray(tcp["approach"], dtype=np.float64))
        self.grasp = dict(spec.machine["grasp"]) if spec.machine.get("grasp") is not None else None
        self._fk_data = None
        self._renderers: dict = {}

        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, HOME_KEYFRAME)
        if key >= 0:
            data.qpos[:] = model.key_qpos[key]
            data.qvel[:] = 0.0
            trnid = model.actuator_trnid[:, 0]
            data.ctrl[:] = np.clip(data.qpos[model.jnt_qposadr[trnid]], model.actuator_ctrlrange[:, 0],
                                   model.actuator_ctrlrange[:, 1])
        mujoco.mj_forward(model, data)
        if spec.rest is not None:
            self.set_joints(np.asarray(spec.rest, dtype=np.float64))
        self.settle()
        # the settled start, to come back to (an episode of a trial starts here)
        self._start = np.empty(mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(model, data, self._start, mujoco.mjtState.mjSTATE_INTEGRATION)

    # ---- names

    def _id(self, kind, name: str) -> int:
        found = mujoco.mj_name2id(self.model, kind, name)
        if found < 0:
            raise FieldError(f"field '{self.spec.id}': the scene has no {kind.name[6:].lower()} '{name}'")
        return found

    def _find_item(self, item_id: str, d: dict) -> _Item:
        model = self.model
        if "body" in d:
            body = self._id(mujoco.mjtObj.mjOBJ_BODY, d["body"])
            item = _Item(body=body, geom=None, geoms=np.flatnonzero(model.geom_bodyid == body).astype(np.intp))
            joint = int(model.body_jntadr[body])
            if joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                item.qpos, item.dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        elif "geom" in d:
            geom = self._id(mujoco.mjtObj.mjOBJ_GEOM, d["geom"])
            item = _Item(body=None, geom=geom, geoms=np.array([geom], dtype=np.intp))
        else:
            raise FieldError(f"field '{self.spec.id}': item '{item_id}' names neither a body nor a geom")
        item.contype = np.array(model.geom_contype[item.geoms])
        item.conaffinity = np.array(model.geom_conaffinity[item.geoms])
        return item

    def _item(self, item_id: str) -> _Item:
        try:
            return self._items[item_id]
        except KeyError:
            raise FieldError(f"field '{self.spec.id}' has no item '{item_id}'") from None

    def _free(self, item_id: str) -> _Item:
        item = self._item(item_id)
        if item.qpos is None:
            raise ValueError(f"item '{item_id}' is fixed: it cannot be moved")
        return item

    # ---- stepping

    def step(self) -> None:
        """One control frame: ``dt`` of physics."""
        mujoco.mj_step(self.model, self.data, nstep=self._substeps)

    def settle(self, steps: int = constants.SETTLE_STEPS) -> None:
        """Let the physics run ``steps`` substeps, e.g. for an item to come to rest where it was put."""
        mujoco.mj_step(self.model, self.data, nstep=steps)

    def restore(self) -> None:
        """Back to the settled start: the arm at rest, every item at home, nothing moving."""
        for item in self._items.values():  # contacts switched off by a slide come back
            self.model.geom_contype[item.geoms] = item.contype
            self.model.geom_conaffinity[item.geoms] = item.conaffinity
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_setState(self.model, self.data, self._start, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)

    # ---- joints

    def joints(self) -> np.ndarray:
        return np.array(self.data.qpos[self._qpos], dtype=np.float64)

    def joint_values(self) -> dict:
        """Every joint by name: those of the joint table, each followed by the joint that follows it (the other
        finger). What a screen needs to draw the whole machine."""
        q = self.joints()
        out = {}
        for i, row in enumerate(self.spec.joints):
            out[row.joint] = float(q[i])
            if row.mirror:
                out[row.mirror] = float(q[i])
        return out

    def set_joints(self, q) -> None:
        """Put the joints (and those that follow them) at ``q`` at once, and aim the actuators there."""
        q = np.asarray(q, dtype=np.float64)
        self.data.qpos[self._qpos] = q
        self.data.qpos[self._mirror_qpos] = q[self._mirror_rows]
        self.data.ctrl[self._actuators] = q[self._act_rows]
        mujoco.mj_forward(self.model, self.data)

    def set_targets(self, q) -> None:
        """Aim the actuators at ``q``; the joints follow as the physics steps."""
        self.data.ctrl[self._actuators] = np.asarray(q, dtype=np.float64)[self._act_rows]

    def fk(self, q) -> tuple:
        """``(tool point, the unit direction the jaws point along)`` at joint values ``q``, both (3,). Worked out on
        a scratch copy of the state: the field itself is not moved."""
        if self._tcp is None:
            raise NotImplementedError(f"field '{self.spec.id}' has no tool point")
        body, point, approach = self._tcp
        if self._fk_data is None:
            self._fk_data = mujoco.MjData(self.model)
        d = self._fk_data
        q = np.asarray(q, dtype=np.float64)
        d.qpos[:] = self.data.qpos
        d.qpos[self._qpos] = q
        d.qpos[self._mirror_qpos] = q[self._mirror_rows]
        mujoco.mj_kinematics(self.model, d)
        xmat = d.xmat[body].reshape(3, 3)
        return np.array(d.xpos[body] + xmat @ point), np.array(xmat @ approach)

    # ---- items

    def item_xyz(self, item_id: str) -> np.ndarray:
        """A body item's origin (a tray's is at its floor), or a geom item's centre."""
        item = self._item(item_id)
        return np.array(self.data.xpos[item.body] if item.body is not None else self.data.geom_xpos[item.geom])

    def item_quat(self, item_id: str) -> np.ndarray:
        """A body item's orientation (w, x, y, z)."""
        item = self._item(item_id)
        if item.body is None:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return np.array(self.data.xquat[item.body])

    def item_speed(self, item_id: str) -> float:
        item = self._free(item_id)
        return float(np.linalg.norm(self.data.qvel[item.dof:item.dof + 6]))

    def move_item(self, item_id: str, xyz) -> None:
        """Put a free item at ``xyz``, upright and still."""
        item = self._free(item_id)
        self.data.qpos[item.qpos:item.qpos + 3] = np.asarray(xyz, dtype=np.float64)
        self.data.qpos[item.qpos + 3:item.qpos + 7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qvel[item.dof:item.dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def place_item(self, item_id: str, dx: float, dy: float, yaw_deg: float) -> None:
        """Put a free item at its home pose (the scene's own) moved by ``(dx, dy)`` and turned by ``yaw_deg`` about
        the vertical, still."""
        item = self._free(item_id)
        home = self.model.qpos0[item.qpos:item.qpos + 7]
        half = np.radians(yaw_deg) / 2.0
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, np.array([np.cos(half), 0.0, 0.0, np.sin(half)]), home[3:7])
        self.data.qpos[item.qpos:item.qpos + 3] = home[:3] + np.array([dx, dy, 0.0])
        self.data.qpos[item.qpos + 3:item.qpos + 7] = quat
        self.data.qvel[item.dof:item.dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_item_collides(self, item_id: str, on: bool) -> None:
        """Switch a free item's contacts off, holding it up against gravity, or back to the scene's. An item moved
        by hand (a slide) must not be pushed back by what it passes, nor sink while nothing holds it up."""
        item = self._free(item_id)
        if on:
            self.model.geom_contype[item.geoms] = item.contype
            self.model.geom_conaffinity[item.geoms] = item.conaffinity
            self.data.xfrc_applied[item.body] = 0.0
        else:
            self.model.geom_contype[item.geoms] = 0
            self.model.geom_conaffinity[item.geoms] = 0
            weight = -self.model.opt.gravity * self.model.body_subtreemass[item.body]
            self.data.xfrc_applied[item.body] = np.concatenate([weight, np.zeros(3)])

    def item_box(self, item_id: str) -> tuple:
        """``(centre, full size)`` of a box item (of a body item's first geom)."""
        item = self._item(item_id)
        if len(item.geoms) == 0:
            raise ValueError(f"item '{item_id}' has no geom")
        geom = int(item.geoms[0])
        if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError(f"item '{item_id}' is not a box")
        return np.array(self.data.geom_xpos[geom]), np.array(self.model.geom_size[geom], dtype=np.float64) * 2.0

    def item_size(self, item_id: str) -> list:
        """``[x, y, z]`` (m): the box round all of an item's geoms, in the frame of the body they hang on (a body
        item's own body; a geom item's body, the world for a table), so a turned item is no bigger. What a
        recording writes as the item's ``shape.sizeM``."""
        item = self._item(item_id)
        model = self.model
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for geom in item.geoms:
            geom = int(geom)
            centre, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
            turn = np.empty(9)
            mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
            turn = turn.reshape(3, 3)
            middle = model.geom_pos[geom] + turn @ centre
            reach = np.abs(turn) @ half  # the half sizes of the geom's box, turned into the body's frame
            lo, hi = np.minimum(lo, middle - reach), np.maximum(hi, middle + reach)
        if not np.all(np.isfinite(lo)):
            raise ValueError(f"item '{item_id}' has no geom")
        return [float(v) for v in hi - lo]

    def touching(self, item_id: str) -> int:
        """How many finger bodies are in contact with the item."""
        geoms = {int(g) for g in self._item(item_id).geoms}
        bodies = set()
        for contact in self.data.contact[:self.data.ncon]:
            first, second = (int(g) for g in contact.geom)
            if first in geoms:
                bodies.add(int(self.model.geom_bodyid[second]))
            elif second in geoms:
                bodies.add(int(self.model.geom_bodyid[first]))
        return len(bodies & self._finger_bodies)

    # ---- cameras

    def camera_size(self, camera: str) -> tuple:
        """``(height, width)`` of a camera as the scene defines it."""
        cam = self._camera(camera)
        width, height = self.model.cam_resolution[cam]
        return int(height), int(width)

    def _camera(self, camera: str) -> int:
        try:
            name = self.spec.cameras[camera]
        except KeyError:
            raise FieldError(f"field '{self.spec.id}' has no camera '{camera}'") from None
        return self._id(mujoco.mjtObj.mjOBJ_CAMERA, name)

    def render(self, camera: str, hw) -> np.ndarray:
        """An RGB frame ``(height, width, 3)`` of the camera the field calls ``camera``."""
        cam = self._camera(camera)
        hw = (int(hw[0]), int(hw[1]))
        renderer = self._renderers.get(hw)
        if renderer is None:
            vis = self.model.vis.global_  # the offscreen buffer has to hold the largest frame ever asked for
            vis.offheight, vis.offwidth = max(vis.offheight, hw[0]), max(vis.offwidth, hw[1])
            renderer = self._renderers[hw] = mujoco.Renderer(self.model, height=hw[0], width=hw[1])
        renderer.update_scene(self.data, camera=cam)
        return renderer.render()

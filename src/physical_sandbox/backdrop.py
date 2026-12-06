"""One frame at a time: a machine and loose items drawn over a picture of the site, through the site camera.

``render_overlay`` writes a whole video of a recorded motion. This is the other way in: something else runs the
motion (a simulator stepping its physics, a policy being tried) and asks, frame by frame, "what would the site
camera see now?". It hands over the joint values by name and where the loose items are; it gets back the picture
with the machine and the items on it, as an RGB array. A simulator can store that as one more camera of a
dataset, and a trial can feed it to a policy, so both look at the real site instead of a drawn room.

A backdrop file (``physical-sandbox-backdrop/1``, JSON) says where everything is::

    {"format": "physical-sandbox-backdrop/1",
     "picture": "desk.png",                          the site's picture, beside this file
     "camera": {...},                                the site camera (``Camera.to_dict``), sized as the picture
     "machine": {"ref": "handle/name:version",       a catalog machine (or "urdf": a file beside this file)
                 "x": 0, "y": 0, "z": 0, "yaw_deg": 0},    its base in site coordinates
     "items": {"x": 0, "y": 0, "z": 0, "yaw_deg": 0},      the frame item poses are given in (a simulator's world)
     "surface": {"z": 0, "outline_px": [[u, v], ...]}}     optional: the top the machine stands behind

Site coordinates are the camera's: metres, z up, the plane the camera was solved on at z = 0. A machine may reach
below that plane (a robot on the floor behind a desk whose top is z = 0). The picture already shows the desk
there, so inside ``outline_px`` (the desk top's outline in the picture) nothing below ``z`` is drawn.

What is not drawn: anything of the simulator but the named item bodies (its table, stand, walls), shadows, and
textures (an item takes its geoms' colours). The machine takes the colours of its URDF.

Everything is one MuJoCo model, the machine's own with the items added as bodies that are put where they are told,
so what is nearer the camera hides what is behind it. The camera numbers go in as in ``render`` (see there for
the conventions and the rendering notes); a camera with lens distortion gets its drawing warped the same way.
Needs MuJoCo 3.2 or newer (``MjSpec``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import mujoco
import numpy as np

from .camera import Camera
from .machine import _prepare
from .render import _EXTENT, _VISUAL_GROUP, NEAR_M, _distortion_map
from .sources import open_source

FORMAT = "physical-sandbox-backdrop/1"
_PITCH = 1e-5  # metres a pixel on the pretend sensor; only its ratio to the focal length matters
_BELOW = 0.003  # metres under the surface before a pixel counts as below it (the depth picture is not exact)
_HINGE_OR_SLIDE = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))


@dataclass(frozen=True)
class Backdrop:
    """Where the camera, the machine and the items' frame are in the site. Poses are (x, y, z, yaw in degrees)."""
    camera: Camera
    urdf: Path
    machine_pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    items_pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    outline_px: Sequence[Sequence[float]] | None = None
    surface_z: float = 0.0
    picture: Path | None = None
    machine_ref: str | None = None


def _pose(d: dict, what: str) -> tuple[float, float, float, float]:
    try:
        return tuple(float(d.get(k, 0.0)) for k in ("x", "y", "z", "yaw_deg"))
    except (TypeError, ValueError) as e:
        raise ValueError(f"{what}: x, y, z and yaw_deg must be numbers") from e


def load_backdrop(path) -> Backdrop:
    """Read a backdrop file. A catalog machine is fetched (or taken from the cache); files are beside ``path``."""
    path = Path(path).expanduser()
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        got = doc.get("format") if isinstance(doc, dict) else type(doc).__name__
        raise ValueError(f"{path}: format is {got!r}, expected {FORMAT!r}")
    here = path.parent
    machine = doc.get("machine") or {}
    ref = machine.get("ref")
    if ref:
        from . import catalog
        urdf = catalog.urdf_path(catalog.pull(ref))
    elif machine.get("urdf"):
        urdf = here / machine["urdf"]
    else:
        raise ValueError(f"{path}: machine needs a catalog 'ref' (handle/name:version) or a 'urdf' file")
    surface = doc.get("surface") or {}
    outline = surface.get("outline_px")
    if outline is not None and (np.asarray(outline, float).ndim != 2 or np.asarray(outline, float).shape[1] != 2
                                or len(outline) < 3):
        raise ValueError(f"{path}: surface.outline_px must be at least three [u, v] pixels")
    return Backdrop(camera=Camera.from_dict(doc["camera"]), urdf=urdf,
                    machine_pose=_pose(machine, "machine"), items_pose=_pose(doc.get("items") or {}, "items"),
                    outline_px=outline, surface_z=float(surface.get("z", 0.0)),
                    picture=here / doc["picture"] if doc.get("picture") else None, machine_ref=ref)


def _transform(pose) -> np.ndarray:
    x, y, z, yaw = pose
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = (x, y, z)
    return T


def _item_pose(value, name: str) -> np.ndarray:
    v = np.asarray(value, float).reshape(-1)
    if v.shape[0] != 7 or not np.isfinite(v).all() or not np.linalg.norm(v[3:]) > 0:
        raise ValueError(f"the pose of item {name!r} must be x, y, z and a quaternion w, x, y, z (7 numbers)")
    T = np.eye(4)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, v[3:] / np.linalg.norm(v[3:]))
    T[:3, :3] = R.reshape(3, 3)
    T[:3, 3] = v[:3]
    return T


class Overlay:
    """A drawer that is made once and asked for many frames; close it (or use ``with``) when done.

    ``items`` is a MuJoCo model (a simulator's) and ``item_bodies`` the names of the bodies to copy from it: each
    body's own geoms, with their shapes, sizes, meshes and colours. ``picture`` replaces the backdrop's own: a file,
    or a BGR array as OpenCV reads it. Only one MuJoCo renderer may be open at a time on some systems, so close a
    drawer before making the next."""

    def __init__(self, backdrop: Backdrop, *, picture=None, items: mujoco.MjModel | None = None,
                 item_bodies: Sequence[str] = ()):
        self.backdrop = backdrop
        cam = self.camera = backdrop.camera
        W, H = cam.width, cam.height
        if picture is None:
            if backdrop.picture is None:
                raise ValueError("no picture: the backdrop names none and none was given")
            picture = backdrop.picture
        if not isinstance(picture, np.ndarray):
            with open_source(picture) as source:
                picture = source.at(0.0)
        if picture.shape != (H, W, 3):
            raise ValueError(f"the picture is {picture.shape[1]}x{picture.shape[0]} but the site camera is {W}x{H}")
        self._picture = np.ascontiguousarray(picture[..., ::-1])  # RGB
        if item_bodies and items is None:
            raise ValueError("item_bodies needs the model they are in (items=)")

        self._to_machine = np.linalg.inv(_transform(backdrop.machine_pose))  # site -> the machine's base
        self._items_to_machine = self._to_machine @ _transform(backdrop.items_pose)
        Rm = self._to_machine[:3, :3]
        spec = mujoco.MjSpec.from_file(str(_prepare(Path(backdrop.urdf).expanduser().resolve())))
        spec.worldbody.add_camera(
            name="photo", pos=Rm @ cam.position + self._to_machine[:3, 3],
            xyaxes=np.concatenate([Rm @ cam.R[0], Rm @ -cam.R[1]]), resolution=[W, H],
            sensor_size=[W * _PITCH, H * _PITCH], focal_pixel=[cam.K[0, 0], cam.K[1, 1]],
            # MuJoCo takes the principal point offset the other way round: centre minus cx (see render._camera_xml)
            principal_pixel=[W / 2 - cam.K[0, 2], H / 2 - cam.K[1, 2]])
        self._item_rest: dict[str, np.ndarray] = {}
        for name in item_bodies:
            self._copy_item(spec, items, name)
        self.model = spec.compile()
        m = self.model
        # extent scales the clipping planes (see render._Shells): the near plane at NEAR_M, the far one at 1 km
        m.stat.extent = _EXTENT
        m.vis.map.znear = NEAR_M / _EXTENT
        m.vis.map.zfar = 20.0
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
        self._far = 0.5 * 20.0 * _EXTENT  # a depth beyond this is the empty background
        self.data = mujoco.MjData(m)

        self._qadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)
                      if int(m.jnt_type[j]) in _HINGE_OR_SLIDE}
        self._mocap = {name: int(m.body_mocapid[m.body(f"item:{name}").id]) for name in item_bodies}
        # draw the machine's visuals only (group 1); a machine without any is drawn from all its geoms
        item_geoms = np.isin(m.geom_bodyid, [m.body(f"item:{n}").id for n in item_bodies])
        self._option = mujoco.MjvOption()
        if (m.geom_group[~item_geoms] == _VISUAL_GROUP).any():
            m.geom_group[item_geoms] = _VISUAL_GROUP
            self._option.geomgroup[:] = 0
            self._option.geomgroup[_VISUAL_GROUP] = 1
        else:
            self._option.geomgroup[:] = 1

        # per pixel of the picture: where to look in the pinhole drawing, and the site height of a point at depth 1
        remap = _distortion_map(cam)
        self._remap = remap
        if remap is None:
            u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        else:
            u, v = remap[0].astype(float), remap[1].astype(float)
        rays = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1], np.ones_like(u)], -1)
        self._z_per_depth = rays @ cam.R[:, 2]  # z of Rᵀ (ray * depth - t) = depth * (ray . R[:, 2]) + position z
        self._z0 = float(cam.position[2])
        self._inside = None
        if backdrop.outline_px is not None:
            inside = np.zeros((H, W), np.uint8)
            cv2.fillPoly(inside, [np.round(np.asarray(backdrop.outline_px, float)).astype(np.int32)], 1)
            self._inside = inside.astype(bool)

        self.renderer = mujoco.Renderer(m, H, W)
        try:
            for name in item_bodies:
                self._place(name, self._item_rest[name])
            mujoco.mj_forward(m, self.data)
            self.renderer.update_scene(self.data, camera="photo", scene_option=self._option)
            self.renderer.render()  # the first frame of a fresh renderer can be black: draw once and drop it
        except BaseException:
            self.renderer.close()
            raise

    def _copy_item(self, spec, src: mujoco.MjModel, name: str) -> None:
        bid = mujoco.mj_name2id(src, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"the items' model has no body {name!r}")
        body = spec.worldbody.add_body(name=f"item:{name}", mocap=True)
        n = 0
        for g in range(src.ngeom):
            if src.geom_bodyid[g] != bid:
                continue
            t = int(src.geom_type[g])
            mat = int(src.geom_matid[g])
            rgba = src.mat_rgba[mat] if mat >= 0 else src.geom_rgba[g]
            kw = dict(pos=src.geom_pos[g], quat=src.geom_quat[g], rgba=rgba, contype=0, conaffinity=0)
            if t == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(src.geom_dataid[g])
                mesh = f"item:{name}:{mid}"
                if not any(x.name == mesh for x in spec.meshes):
                    v0, vn = int(src.mesh_vertadr[mid]), int(src.mesh_vertnum[mid])
                    f0, fn = int(src.mesh_faceadr[mid]), int(src.mesh_facenum[mid])
                    spec.add_mesh(name=mesh, uservert=src.mesh_vert[v0:v0 + vn].reshape(-1),
                                  userface=src.mesh_face[f0:f0 + fn].reshape(-1))
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, **kw)
            elif t in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                       int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
                       int(mujoco.mjtGeom.mjGEOM_BOX)):
                body.add_geom(type=mujoco.mjtGeom(t), size=src.geom_size[g], **kw)
            else:
                continue  # planes and height fields are not loose items
            n += 1
        if not n:
            raise ValueError(f"the body {name!r} of the items' model has no shape that can be drawn")
        # until it is told otherwise, an item is where its model has it
        rest = np.eye(4)
        rest[:3, :3] = _quat_matrix(src.body_quat[bid])
        rest[:3, 3] = src.body_pos[bid]
        self._item_rest[name] = rest

    def _place(self, name: str, T_items: np.ndarray) -> None:
        T = self._items_to_machine @ T_items
        k = self._mocap[name]
        self.data.mocap_pos[k] = T[:3, 3]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.ascontiguousarray(T[:3, :3]).reshape(-1))
        self.data.mocap_quat[k] = quat

    @property
    def joint_names(self) -> list[str]:
        """The machine's joints a frame can set, in the model's order."""
        return list(self._qadr)

    @property
    def item_names(self) -> list[str]:
        return list(self._mocap)

    def frame(self, joints: Mapping[str, float] | None = None, items: Mapping[str, Sequence[float]] | None = None) -> np.ndarray:
        """The picture with the machine and the items on it: (height, width, 3) RGB, a new array each time.

        ``joints`` maps joint names to values (radians, metres); ``items`` maps item names to x, y, z and a
        quaternion w, x, y, z in the items' frame (a free joint's qpos). What is not named stays as it was."""
        unknown = sorted(set(joints or {}) - set(self._qadr))
        if unknown:
            raise ValueError(f"the machine has no joint {', '.join(map(repr, unknown))} (it has {', '.join(self._qadr)})")
        unknown = sorted(set(items or {}) - set(self._mocap))
        if unknown:
            raise ValueError(f"no item {', '.join(map(repr, unknown))} (the items are {', '.join(self._mocap) or 'none'})")
        for name, value in (joints or {}).items():
            self.data.qpos[self._qadr[name]] = float(value)
        for name, value in (items or {}).items():
            self._place(name, _item_pose(value, name))
        mujoco.mj_forward(self.model, self.data)
        r = self.renderer
        r.update_scene(self.data, camera="photo", scene_option=self._option)
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            r.update_scene(self.data, camera="photo", scene_option=self._option)
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        if self._remap is not None:
            rgb = cv2.remap(np.ascontiguousarray(rgb), *self._remap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            depth = cv2.remap(np.ascontiguousarray(depth), *self._remap, cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=2 * self._far)
        covered = depth < self._far
        if self._inside is not None:
            height = depth * self._z_per_depth + self._z0
            covered &= ~(self._inside & (height < self.backdrop.surface_z - _BELOW))
        out = self._picture.copy()
        out[covered] = rgb[covered]
        return out

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> Overlay:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _quat_matrix(quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    return R.reshape(3, 3)

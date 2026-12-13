"""Demonstrations: the successful episodes of a trial, written with the field's cameras as a LeRobotDataset.

An episode is first run on the physics alone (the trial). One that succeeded is played again from the same start
with the same joint targets, this time with the cameras on, and written frame by frame; if the second play does
not end the same it is left out. Nothing is trained here, and nothing is uploaded: the dataset is a folder.

With a backdrop file (``physical_sandbox.backdrop``: a picture of a real place, its camera, and where the machine
and the items are in it) the dataset gets one more camera, ``site``: that picture with the machine and the items
drawn on it. The physics, the plan and the other cameras are untouched. A camera of another kind (a scene drawn
some other way) can be added the same way: anything with ``hw`` and ``draw() -> (height, width, 3)``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import InputError
from . import constants, events

TASK = "Pick up the cube."
SITE = "site"  # the camera a backdrop adds


def _require_lerobot():
    """LeRobot's dataset class, or an InputError that says how to get it and why it did not load here."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:
        import platform
        raise InputError("writing a dataset needs LeRobot: pip install 'physical-sandbox[lerobot]' (Python 3.12 or newer; "
                         f"this is Python {platform.python_version()}). It did not load: {e}") from None
    return LeRobotDataset


def _create_dataset(**kw):
    return _require_lerobot().create(streaming_encoding=True, **kw)


class SiteView:
    """The camera of a backdrop file looking at a field: the picture with the machine at the field's joint values
    (matched by joint name) and the field's items where they are now."""

    def __init__(self, field, backdrop):
        import mujoco

        from ..backdrop import Overlay, load_backdrop

        model = field.model
        bodies = [d["body"] for d in field.spec.items.values() if "body" in d]
        self._field = field
        self._overlay = Overlay(load_backdrop(backdrop), items=model, item_bodies=bodies)
        self.hw = (self._overlay.camera.height, self._overlay.camera.width)
        self._bodies = {name: model.body(name).id for name in bodies}
        self._qadr = {}
        for name in self._overlay.joint_names:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j >= 0:  # a joint only the backdrop's machine has stays where it is
                self._qadr[name] = int(model.jnt_qposadr[j])

    def draw(self) -> np.ndarray:
        data = self._field.data
        joints = {name: float(data.qpos[a]) for name, a in self._qadr.items()}
        items = {name: (*data.xpos[b], *data.xquat[b]) for name, b in self._bodies.items()}
        return self._overlay.frame(joints, items)

    def close(self) -> None:
        self._overlay.close()


class DatasetWriter:
    """Handed to ``run_trial(dataset=...)``: it is given every successful episode and writes it with its pictures."""

    def __init__(self, out, field_id: str = "cell", fields_dir=None, *, cameras: dict | None = None, backdrop=None,
                 task: str = TASK):
        self.out = Path(out)
        if self.out.exists():
            raise InputError(f"{self.out} is already there: a dataset is written to a new folder")
        _require_lerobot()  # said now, not after the first episode has run
        self.cameras = None if cameras is None else {name: (int(hw[0]), int(hw[1])) for name, hw in cameras.items()}
        self.backdrop, self.task = backdrop, task
        self.kept = 0
        self._data = None
        self._views: dict = {}  # extra cameras: name -> something with hw and draw()

    def _open(self, field) -> None:
        spec = field.spec
        if self.cameras is None:  # every camera of the field, at the scene's own size
            self.cameras = {name: field.camera_size(name) for name in spec.cameras}
        if self.backdrop is not None:
            if SITE in self.cameras:
                raise InputError(f"the field '{spec.id}' already has a camera '{SITE}': a backdrop adds one of that name")
            self._views[SITE] = SiteView(field, self.backdrop)
        names = [row.key for row in spec.joints]
        vector = {"dtype": "float32", "shape": (len(names),), "names": names}
        features = {"action": dict(vector), "observation.state": dict(vector)}
        for name, hw in [*self.cameras.items(), *((n, v.hw) for n, v in self._views.items())]:
            features[f"observation.images.{name}"] = {"dtype": "video", "shape": (hw[0], hw[1], 3),
                                                       "names": ["height", "width", "channels"]}
        self._data = _create_dataset(repo_id=f"local/{self.out.name}", fps=constants.FPS, features=features,
                                     root=self.out, robot_type=spec.machine.get("robotType"))

    def episode(self, field, head, where: dict, rows) -> bool:
        """Play ``rows`` again from ``where`` with the cameras on and write the frames. True when it was kept."""
        from .field import rows_to_policy

        if self._data is None:
            self._open(field)
        spec = field.spec
        cube = next(i for i, d in spec.items.items() if d.get("role") == "cube")
        tray = next(i for i, d in spec.items.items() if d.get("role") == "tray")
        field.restore()
        for item, axes in where.items():
            field.place_item(item, axes["dx"], axes["dy"], axes["yaw_deg"])
        field.settle()
        for row in rows:
            frame = {"observation.state": rows_to_policy(spec.joints, field.joints()).astype(np.float32),
                     "action": rows_to_policy(spec.joints, row).astype(np.float32), "task": self.task}
            for name, hw in self.cameras.items():
                frame[f"observation.images.{name}"] = field.render(name, hw)
            for name, view in self._views.items():
                frame[f"observation.images.{name}"] = view.draw()
            self._data.add_frame(frame)
            field.set_targets(row)
            field.step()
        for _ in range(round(constants.HOLD_S * constants.FPS)):  # what was let go comes to rest
            field.step()
        grasped = events.grasped(field.touching(cube))
        if events.in_tray(field.item_xyz(cube), field.item_xyz(tray), field.item_speed(cube), grasped):
            self._data.save_episode()
            self.kept += 1
            return True
        self._data.clear_episode_buffer()  # the second play is the first again, so this is not expected
        return False

    def close(self) -> None:
        if self._data is not None:
            self._data.finalize()
            self._data = None
        for view in self._views.values():
            view.close()
        self._views = {}

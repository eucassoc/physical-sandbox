"""The engine a field runs on. MuJoCo is the one included."""
from __future__ import annotations

from ..field import FieldError, FieldSpec


def make_field(spec: FieldSpec, say=None):
    """The running field of ``spec``. Its scene's files are downloaded on first use (``say`` is told)."""
    if spec.engine != "mujoco":
        raise FieldError(f"field '{spec.id}': the engine {spec.engine!r} is not included in this build (only 'mujoco')")
    from ..assets import ensure_assets
    from .mujoco import MujocoField

    if spec.assets is not None:
        scene = ensure_assets(spec.assets, say) / spec.scene["mjcf"]
    else:  # a field of one's own (--fields): its scene is beside the field file
        scene = spec.path.parent / spec.scene["mjcf"]
    if not scene.is_file():
        raise FieldError(f"field '{spec.id}': its scene {spec.scene['mjcf']!r} is not there")
    return MujocoField(spec, scene)

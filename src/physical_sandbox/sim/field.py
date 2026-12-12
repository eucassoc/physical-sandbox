"""A field is one JSON file (``physical-sandbox.field/1``): the machine, its scene, the joint table and what
judges it. No mujoco here."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..errors import InputError

FORMAT = "physical-sandbox.field/1"
JUDGES = ("tray", None)
_KEYS = ("format", "id", "title", "kind", "engine", "assets", "scene", "machine", "joints", "rest", "cameras", "items",
         "fingers", "judge", "commands", "policies", "seconds")
# What other builds of a field carried and this one does not run: a scene built from a recording of a private
# checkout, a bridge to a real robot. Said plainly, so the file is not taken for a broken one.
_NOT_INCLUDED = ("record", "bridge", "site")


class FieldError(InputError):
    """A field file that cannot be used."""


@dataclass
class JointRow:
    """One line of the joint table: a policy-side key, a scene joint, and how a value crosses between them."""

    key: str
    joint: str
    actuator: str | None = None
    mirror: str | None = None  # a scene joint that follows this one (the other finger)
    deg: bool = False  # the policy side is in degrees
    from_: tuple | None = None  # a policy-side range ...
    to: tuple | None = None  # ... that maps linearly onto this scene-side range


def _pair(value):
    return None if value is None else (float(value[0]), float(value[1]))


@dataclass
class FieldSpec:
    id: str
    title: str
    engine: str
    assets: str | None  # the name of the asset list the scene's files come from (downloaded on first use)
    scene: dict
    machine: dict
    joints: list
    rest: list | None = None
    cameras: dict = field(default_factory=dict)
    items: dict = field(default_factory=dict)
    fingers: list = field(default_factory=list)
    judge: str | None = None
    commands: list = field(default_factory=list)
    policies: list = field(default_factory=list)
    seconds: float | None = None  # how long one episode of a trial may take
    path: Path = Path()


def _spec(d, path: Path) -> FieldSpec:
    where = path.name
    if not isinstance(d, dict):
        raise FieldError(f"{where}: a field is a JSON object")
    for key in _NOT_INCLUDED:
        if key in d:
            raise FieldError(f"{where}: '{key}' is not included in this build (a field here is a MuJoCo scene of its own)")
    if "robot" in d:
        raise FieldError(f"{where}: 'robot' is called 'machine' here")
    for key in d:
        if key not in _KEYS:
            raise FieldError(f"{where}: unknown key '{key}'")
    if d.get("format") != FORMAT:
        raise FieldError(f"{where}: format must be {FORMAT!r}, not {d.get('format')!r}")
    if d.get("kind") != "virtual":
        raise FieldError(f"{where}: kind {d.get('kind')!r} is not included in this build (only 'virtual')")
    if d.get("judge") not in JUDGES:
        raise FieldError(f"{where}: judge {d.get('judge')!r} is not included in this build (only 'tray')")
    scene = d.get("scene")
    if not isinstance(scene, dict) or list(scene) != ["mjcf"] or not isinstance(scene["mjcf"], str):
        raise FieldError(f"{where}: a scene other than {{'mjcf': <file>}} is not included in this build")
    if "$" in scene["mjcf"] or Path(scene["mjcf"]).is_absolute() or ".." in Path(scene["mjcf"]).parts:
        raise FieldError(f"{where}: this field is not included in this build (its scene {scene['mjcf']!r} is not "
                         "a file of its own asset folder)")
    machine = d.get("machine")
    if not isinstance(machine, dict) or not isinstance(machine.get("deviceId"), str):
        raise FieldError(f"{where}: machine must be an object with a deviceId")
    rows = []
    for row in d.get("joints") or []:
        if not isinstance(row, dict) or not isinstance(row.get("key"), str) or not isinstance(row.get("joint"), str):
            raise FieldError(f"{where}: joint row {row!r} needs a key and a joint")
        rows.append(JointRow(row["key"], row["joint"], row.get("actuator"), row.get("mirror"), bool(row.get("deg", False)),
                             _pair(row.get("from")), _pair(row.get("to"))))
    if not rows:
        raise FieldError(f"{where}: the joint table is empty")
    rest = d.get("rest")
    if rest is not None and len(rest) != len(rows):
        raise FieldError(f"{where}: rest has {len(rest)} values for {len(rows)} joints")
    field_id = d.get("id", path.stem)
    return FieldSpec(
        id=field_id, title=d.get("title", field_id), engine=d.get("engine") or "mujoco", assets=d.get("assets"),
        scene=dict(scene), machine=dict(machine), joints=rows, rest=None if rest is None else [float(v) for v in rest],
        cameras=dict(d.get("cameras") or {}), items={name: dict(item) for name, item in (d.get("items") or {}).items()},
        fingers=list(d.get("fingers") or []), judge=d.get("judge"), commands=list(d.get("commands") or []),
        policies=list(d.get("policies") or []),
        seconds=None if d.get("seconds") is None else float(d["seconds"]), path=path)


def _read_dir(directory: Path) -> dict:
    fields = {}
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith("-assets.json"):
            continue  # an asset list, not a field
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise FieldError(f"{path.name}: not JSON ({e})") from None
        spec = _spec(d, path)
        fields[spec.id] = spec
    return fields


def load_fields(extra_dir=None) -> dict:
    """The bundled fields, with those of ``extra_dir`` (``--fields``) added; one of the same id replaces a bundled one."""
    fields = _read_dir(Path(__file__).parent / "fields")
    if extra_dir is not None:
        if not Path(extra_dir).is_dir():
            raise FieldError(f"{extra_dir}: no such folder of fields")
        fields.update(_read_dir(Path(extra_dir)))
    return fields


def field_named(field_id: str, extra_dir=None) -> FieldSpec:
    fields = load_fields(extra_dir)
    if field_id not in fields:
        raise FieldError(f"no field {field_id!r}: there is {', '.join(sorted(fields))}")
    return fields[field_id]


def rows_to_scene(rows: list, a_policy) -> np.ndarray:
    """Policy-side values to scene joint values, row by row."""
    out = np.array(a_policy, dtype=np.float64)
    for i, row in enumerate(rows):
        if row.deg:
            out[i] = np.deg2rad(out[i])
        elif row.from_ is not None and row.to is not None:
            out[i] = _linear(out[i], row.from_, row.to)
    return out


def rows_to_policy(rows: list, q_scene) -> np.ndarray:
    """Scene joint values to policy-side values, row by row."""
    out = np.array(q_scene, dtype=np.float64)
    for i, row in enumerate(rows):
        if row.deg:
            out[i] = np.rad2deg(out[i])
        elif row.from_ is not None and row.to is not None:
            out[i] = _linear(out[i], row.to, row.from_)
    return out


def _linear(value: float, src, dst) -> float:
    return dst[0] + (value - src[0]) * (dst[1] - dst[0]) / (src[1] - src[0])

"""What a field needs to run here, said line by line: ok, or what is missing and how to get it."""
from __future__ import annotations

import importlib.util
import platform
import socket


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _reach(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=3):
            return True
    except OSError:
        return False


def _scene(spec, say):
    from .engines import make_field
    return make_field(spec, say)


def check(field_id: str = "cell", policy: str = "pose", broker: str | None = None, fields_dir=None, say=None) -> list:
    """``[(ok, what, text)]``. The scene's files are downloaded when they are not here yet (``say`` is told)."""
    from ..errors import InputError
    from .field import field_named

    rows: list = []

    def add(ok: bool, what: str, text: str) -> bool:
        rows.append((ok, what, text))
        return ok

    add(True, "python", f"Python {platform.python_version()}")
    if not add(_has("mujoco"), "mujoco", "mujoco" if _has("mujoco") else "mujoco is not installed: pip install physical-sandbox"):
        return rows
    add(_has("paho"), "paho-mqtt", "paho-mqtt" if _has("paho") else
        "paho-mqtt is not installed (psbx sim run needs it; a trial does not): pip install 'physical-sandbox[sim]'")
    spec = field_named(field_id, fields_dir)  # an unknown field is a bad input, not a line
    add(True, "field", f"field {spec.id} ({spec.engine}), machine {spec.machine['deviceId']}")
    field = None
    try:
        field = _scene(spec, say)
        if field is not None:
            add(True, "scene", f"the scene loads: {len(field.joint_names)} joints, items {', '.join(field.item_ids) or 'none'}, "
                               f"cameras {', '.join(spec.cameras) or 'none'}")
    except (InputError, ValueError) as e:
        add(False, "scene", f"the scene does not load: {e}")
    if policy == "pose":
        if field is not None:
            has_tool = spec.machine.get("tcp") is not None
            add(has_tool, "policy", "pose (fixed poses, no policy)" if has_tool else
                f"pose needs a tool point: field '{spec.id}' has no machine.tcp")
    elif not (_has("lerobot") and _has("torch")):
        add(False, "policy", f"{policy} is a LeRobot policy and LeRobot is not installed: "
                             "pip install 'physical-sandbox[lerobot]' (Python 3.12 or newer)")
    else:
        from .heads.lerobot import policy_requirements
        try:
            need = policy_requirements(policy)
        except Exception as e:  # noqa: BLE001 - no such folder, no network, a config of another shape
            add(False, "policy", f"cannot read {policy}'s config.json ({type(e).__name__}: {e})")
        else:
            missing = [c for c in need.cameras if c not in spec.cameras]
            fits = need.state_dim == len(spec.joints) and not missing
            add(fits, "policy", f"{policy} ({need.policy_type}): {need.state_dim} joint values, cameras "
                                f"{', '.join(need.cameras) or 'none'}" + ("" if fits else
                                f"; the field has {len(spec.joints)} joints" + (f" and no camera {', '.join(missing)}" if missing else "")))
    if broker is not None:
        from .link import parse_broker
        host, port = parse_broker(broker)
        reached = _reach(host, port)
        add(reached, "broker", f"the broker {broker} answers" if reached else
            f"no broker answers at {broker} (start one, e.g. mosquitto, or give its address with --broker)")
    return rows


def doctor() -> list:
    """``[(name, value)]`` of what this computer has."""
    import importlib.metadata

    from . import assets

    def version(dist: str) -> str:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return "no"

    rows = [("Python", platform.python_version()), ("mujoco", version("mujoco")), ("paho-mqtt", version("paho-mqtt")),
            ("lerobot", version("lerobot"))]
    if _has("torch"):
        import torch
        devices = [d for d, there in (("mps", torch.backends.mps.is_available()), ("cuda", torch.cuda.is_available())) if there]
        rows.append(("torch", ", ".join([*devices, "cpu"])))
    else:
        rows.append(("torch", "no"))
    folder = assets.kept("openarm")
    rows.append(("assets", f"the cell's files are kept ({folder.name[:8]})" if folder else
                 "the cell's files are not here yet (downloaded on first use, about 21 MB)"))
    return rows

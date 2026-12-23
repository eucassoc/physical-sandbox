"""A motion: one machine's joint angles over time, from numpy or a LeRobot dataset, saved as a recording.

A recording is written in the 0.4 vocabulary (recording schemaVersion 3): each motion is a device that
names its product (``product`` = the motion's machine) and a ``traces`` entry for that device whose
samples carry ``t`` (seconds from the first sample) and ``joints`` (joint name -> radians).
"""
from __future__ import annotations

import json
import re
import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ._atomic import write_text_atomic

_PRODUCT = re.compile(r"^[a-z0-9][a-z0-9_-]*$")  # device.schema.json's pattern for ``product``


@dataclass(frozen=True)
class Motion:
    """``t`` is seconds, rising, starting at 0 (the motion's first sample); ``q`` is (N, J) radians
    in ``joint_names`` order."""

    machine: str
    joint_names: list
    t: np.ndarray
    q: np.ndarray
    source: str = ""
    label: str = ""
    # Where the recording put the device on the floor, ``(x, y, yaw)`` in the site frame; None when it says none
    placed: tuple | None = None

    def at(self, t: float) -> np.ndarray:
        """Joint angles (J,) at time ``t``: linear between samples, the first/last held outside."""
        t = float(t)
        return np.array([np.interp(t, self.t, self.q[:, j]) for j in range(self.q.shape[1])])


def in_joint_order(m: Motion, joint_names) -> Motion:
    """``m`` with its joints in the order of ``joint_names``, when they are the same names in another order (a
    recording written by something that lists a machine's joints its own way). Anything else is ``m`` itself."""
    names = list(joint_names)
    if list(m.joint_names) == names or sorted(m.joint_names) != sorted(names) or len(set(names)) != len(names):
        return m
    order = [list(m.joint_names).index(n) for n in names]
    return dataclasses.replace(m, joint_names=names, q=m.q[:, order])


def motion_from_numpy(q, *, fps: float | None = None, t=None, joint_names, machine: str,
                      label: str = "") -> Motion:
    """A motion from an (N, J) array of radians; give exactly one of ``fps`` and ``t`` (seconds)."""
    if (fps is None) == (t is None):
        raise ValueError("give exactly one of fps and t")
    q = np.array(q, float)
    joint_names = list(joint_names)
    if q.ndim != 2 or q.shape[0] < 1 or q.shape[1] != len(joint_names):
        raise ValueError(f"q must be (N, {len(joint_names)}) for the joints {joint_names}, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("q must be finite")
    if fps is not None:
        if not fps > 0:
            raise ValueError(f"fps must be positive, got {fps}")
        t = np.arange(q.shape[0]) / float(fps)
    else:
        t = np.array(t, float)
        if t.shape != (q.shape[0],):
            raise ValueError(f"t must have one time per row of q ({q.shape[0]}), got {t.shape[0] if t.ndim else 'a scalar'}")
        if not np.all(np.isfinite(t)):
            raise ValueError("t must be finite")
        if np.any(np.diff(t) <= 0):
            raise ValueError("t must be rising")
        t = t - t[0]
    return Motion(machine=machine, joint_names=joint_names, t=t, q=q, source="numpy", label=label)


def motion_from_lerobot(dataset_dir, episode: int, *, machine, key: str = "observation.state",
                        label: str | None = None, machine_name: str = "so101") -> Motion:
    """One episode of a LeRobot v3 dataset as a motion in radians (see ``lerobot.JOINT_MAP``). A dataset whose
    values are not in the units JOINT_MAP is for (an arm recorded in degrees) is refused (``lerobot.check_units``)."""
    from .lerobot import read_episode

    return read_episode(dataset_dir, episode, machine=machine, key=key, label=label,
                        machine_name=machine_name)


def _device_ids(motions) -> list:
    seen: dict = {}
    ids = []
    for m in motions:
        seen[m.machine] = seen.get(m.machine, 0) + 1
        ids.append(f"{m.machine}-{seen[m.machine]}")
    return ids


def record_floor(corners_m) -> dict | None:
    """A site's floor (four corners; x forward, y left, z up) as a recording's ``floor``: the corners in the
    recording's own frame (+Y up, so (x, y, z) here is (x, z, -y) there), which a headset lines the recording
    up on. None for no floor. The site file stays the place the floor is decided; this is the copy that travels."""
    if corners_m is None:
        return None
    corners = [[float(v) for v in c] for c in corners_m]
    if len(corners) != 4 or any(len(c) != 3 for c in corners):
        raise ValueError("a floor has four corners of three numbers each")
    # `0.0 - y` and `+ 0.0`: a zero stays a zero, so no -0.0 reaches the file
    return {"source": "corners", "corners": [{"x": x + 0.0, "y": z + 0.0, "z": 0.0 - y} for x, y, z in corners]}


def _record_dict(entries, site_id: str, floor=None) -> dict:
    """The recording dict for ``entries``, a list of (motion, product, pose-or-None); the one place that
    knows the shape, shared by ``save_record`` and ``record_edit.new_record``. ``floor``: the site's floor
    corners (``record_floor``), or None."""
    ids, seen = [], {}
    for m, product, _pose in entries:
        base = product.split("/")[-1].split(":")[0] if ("/" in product or ":" in product) else product
        seen[base] = seen.get(base, 0) + 1
        ids.append(f"{base}-{seen[base]}")
    devices, traces = [], []
    for did, (m, product, pose) in zip(ids, entries):
        dev = {"id": did, "product": product, "owner": "external", "parent": "site"}
        if pose is not None:
            dev["pose"] = pose
        if m.label:
            dev["displayName"] = m.label
        if m.source:
            dev["_source"] = m.source
        devices.append(dev)
        traces.append({"deviceId": did, "samples": joint_samples(m)})
    return {
        "schemaVersion": 3,
        "siteFrameId": site_id,
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": "physical-sandbox",
        "frame": {"frameId": "site", "up": "+Y", "unit": "m"},
        "markers": [{"id": "1", "x": 0.0, "y": 0.0, "z": 0.0}, {"id": "2", "x": 1.0, "y": 0.0, "z": 0.0}],
        **({"floor": record_floor(floor)} if floor is not None else {}),
        "equipment": {"site": {"id": site_id}, "devices": devices},
        "names": {d: d for d in ids},
        "traces": traces,
    }


def joint_samples(m: Motion) -> list:
    """The trace samples of a motion: ``t`` and ``joints`` (name -> radians)."""
    return [{"t": float(ti), "joints": {n: float(v) for n, v in zip(m.joint_names, row)}}
            for ti, row in zip(m.t, m.q)]


def save_record(motions, site_id: str, path, *, floor=None) -> None:
    """Write the motions as a 0.4 recording (JSON) on the site frame ``site_id``.

    The site frame's geometry lives in ``sites/<site_id>.json``; the two markers are written as the frame's
    own origin and unit point along +x. ``floor``: that site's floor corners, written as the copy a headset
    lines the recording up on (``record_floor``).
    """
    motions = list(motions)
    if not motions:
        raise ValueError("no motions to save")
    if not site_id:
        raise ValueError("site_id is empty")
    for m in motions:
        if not _PRODUCT.match(m.machine):
            raise ValueError(f"machine {m.machine!r} must be lowercase letters, digits, - or _ (it names the product)")
    record = _record_dict([(m, m.machine, None) for m in motions], site_id, floor)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, json.dumps(record, indent=1) + "\n")  # a failed write leaves the old file whole


def _placed_of(dev: dict):
    """``(x, y, yaw)`` of a device's ``pose`` (``{xyz, rpy}``), or None when it has none of finite numbers."""
    pose = dev.get("pose")
    try:
        x, y, yaw = float(pose["xyz"][0]), float(pose["xyz"][1]), float(pose["rpy"][2])
    except (TypeError, KeyError, IndexError, ValueError):
        return None
    return (x, y, yaw) if all(np.isfinite(v) for v in (x, y, yaw)) else None


def load_record(path) -> list:
    """The motions in a recording: every device that names a product and has a trace of joints.

    Other traces (positions only, a device not in the equipment or without a product) are skipped; a
    recording where no device has joints raises ValueError naming what was skipped.
    """
    rec = json.loads(Path(path).read_text())
    devices = {d["id"]: d for d in ((rec.get("equipment") or {}).get("devices") or [])}
    motions, skipped = [], []
    for tr in rec.get("traces") or []:
        did = tr.get("deviceId")
        samples = tr.get("samples") or []
        product = devices.get(did, {}).get("product")
        if (did not in devices or not isinstance(product, str) or not product or not samples
                or not all(isinstance(s, dict) and isinstance(s.get("joints"), dict) and s["joints"] for s in samples)):
            skipped.append(did)
            continue
        names = list(samples[0]["joints"])
        if any(list(s["joints"]) != names for s in samples):
            raise ValueError(f"trace of device {did!r} changes its joints from sample to sample")
        dev = devices[did]
        motions.append(Motion(
            machine=dev.get("product", ""), joint_names=names,
            t=np.array([s["t"] for s in samples], float),
            q=np.array([[s["joints"][n] for n in names] for s in samples], float),
            source=dev.get("_source", ""), label=dev.get("displayName", "") if isinstance(dev.get("displayName", ""), str) else "",
            placed=_placed_of(dev)))
    if not motions:
        raise ValueError("no device in the recording has a trace of joint angles"
                         + (f" (skipped: {', '.join(repr(d) for d in skipped)})" if skipped else ""))
    return motions

"""A recording read for checking: where every device is, which way it faces and its joints, by the replay's clock.

``motion.load_record`` reads the joint traces of machines only (what the stage plays). The task rules also need the
places of the robots that drive and of the items, so this reads every trace of a version 3 recording as the screens
replay it: every trace starts at the same instant, a sample is sent at ``round(t * 1000)`` milliseconds, and what a
screen shows of a device is what was last sent (its place, its heading and each joint stay until sent again).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class State:
    """What a screen shows of a device at a time. ``position`` and ``yaw`` are None until one was sent.
    ``position_ms`` is when the place it holds was sent; ``previous`` the place before it and its time (for a speed)."""

    position: tuple | None
    yaw: float | None
    joints: dict
    position_ms: int | None = None
    previous: tuple | None = None


@dataclass
class Track:
    name: str
    device_id: str
    kind: str  # "robot" or "item"
    product: str | None
    pose: dict | None  # {"xyz": [x, y, z], "yaw": yaw} of the device's pose, or None
    t_ms: np.ndarray
    position: np.ndarray | None  # (N, 3), the samples that say a place
    yaw: np.ndarray | None  # (N,), the samples that say a heading
    _samples: list = field(default_factory=list, repr=False)  # (ms, position | None, yaw | None, joints)
    _states: list = field(default_factory=list, repr=False)

    def at(self, ms: int) -> State | None:
        """What was last sent at or before ``ms``; None before the first sample."""
        i = int(np.searchsorted(self.t_ms, ms, side="right")) - 1
        return self._states[i] if i >= 0 else None


@dataclass
class Tracks:
    names: dict  # outside name -> Track
    anchor: dict | None  # {lat, lon, bearingDeg} or None
    frames_ms: np.ndarray  # every sample time of every trace, in whole milliseconds, rising, without repeats
    has_routes: bool = False  # the recording drives some device by a route: that motion is not in the traces


def parse_anchor(raw) -> dict | None:
    """A recording's ``anchor`` read strictly: ``{lat, lon, bearingDeg}`` with the bearing in 0..360, or None."""
    if not isinstance(raw, dict):
        return None
    lat, lon, bearing = raw.get("lat"), raw.get("lon"), raw.get("bearingDeg", 0)
    if not (_number(lat) and _number(lon) and _number(bearing)) or abs(lat) > 90 or abs(lon) > 180:
        return None
    return {"lat": float(lat), "lon": float(lon), "bearingDeg": float(bearing) % 360.0}


def _pose_of(dev: dict) -> dict | None:
    pose = dev.get("pose")
    try:
        xyz = [float(v) for v in pose["xyz"][:3]]
        yaw = float(pose["rpy"][2])
    except (TypeError, KeyError, IndexError, ValueError):
        return None
    return {"xyz": xyz, "yaw": yaw} if len(xyz) == 3 and all(math.isfinite(v) for v in (*xyz, yaw)) else None


def load_tracks(record) -> Tracks:
    """``record``: a version 3 recording (a dict) or the path of its file."""
    raw = record if isinstance(record, dict) else json.loads(Path(record).read_text())
    devices = {d["id"]: d for d in ((raw.get("equipment") or {}).get("devices") or []) if isinstance(d, dict) and "id" in d}
    outside = {i: i for i in devices}
    for name, did in (raw.get("names") or {}).items():
        if did in devices:
            outside[did] = name
    names: dict = {}
    frames: set = set()
    for tr in raw.get("traces") or []:
        did = tr.get("deviceId") if isinstance(tr, dict) else None
        if did not in devices:
            continue
        samples = []
        for s in tr.get("samples") or []:
            if not isinstance(s, dict) or not _number(s.get("t")):
                continue
            p, y, j = s.get("position"), s.get("yaw"), s.get("joints")
            position = tuple(float(v) for v in p[:3]) if isinstance(p, list) and len(p) >= 3 and all(_number(v) for v in p[:3]) else None
            joints = {k: float(v) for k, v in j.items() if _number(v)} if isinstance(j, dict) else {}
            samples.append((int(round(s["t"] * 1000)), position, float(y) if _number(y) else None, joints))
        samples.sort(key=lambda s: s[0])  # stable: samples of one time stay in the order they were written
        dev = devices[did]
        states, position, yaw, joints, at_ms, previous = [], None, None, {}, None, None
        for ms, p, y, j in samples:
            if p is not None:
                previous = (position, at_ms) if position is not None else None
                position, at_ms = p, ms
            if y is not None:
                yaw = y
            if j:
                joints = {**joints, **j}
            states.append(State(position, yaw, joints, at_ms, previous))
        placed = [s[1] for s in samples if s[1] is not None]
        turned = [s[2] for s in samples if s[2] is not None]
        product = dev.get("product")
        names[outside[did]] = Track(
            name=outside[did], device_id=did, kind="item" if dev.get("type") == "item" else "robot",
            product=product if isinstance(product, str) and product else None, pose=_pose_of(dev),
            t_ms=np.array([s[0] for s in samples], dtype=np.int64),
            position=np.array(placed, float) if placed else None, yaw=np.array(turned, float) if turned else None,
            _samples=samples, _states=states)
        frames.update(s[0] for s in samples)
    for did, dev in devices.items():  # a device with no trace is there by name, with nothing sent
        if outside[did] not in names:
            product = dev.get("product")
            names[outside[did]] = Track(
                name=outside[did], device_id=did, kind="item" if dev.get("type") == "item" else "robot",
                product=product if isinstance(product, str) and product else None, pose=_pose_of(dev),
                t_ms=np.array([], dtype=np.int64), position=None, yaw=None)
    return Tracks(names=names, anchor=parse_anchor(raw.get("anchor")),
                  frames_ms=np.array(sorted(frames), dtype=np.int64),
                  has_routes=any(isinstance(r, dict) and r.get("waypoints") for r in raw.get("routes") or []))

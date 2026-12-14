"""What a field sends, written as a recording (version 3) the screens replay: the machine's joints, and where the
items are. The same shape a screen writes from the same states: the machine is a device with a product and a pose,
an item is a device of type "item" with its size (``shape.sizeM``, which PS.com needs to open it) and places only,
every trace starts at t = 0."""
from __future__ import annotations

from datetime import datetime, timezone

import math

from .constants import MOVED_M

# An item whose size the field does not give: the box the stage places a thing of unknown size as
DEFAULT_ITEM_SIZE_M = (0.2, 0.2, 0.2)


def _r(v: float, places: int) -> float:
    return round(float(v), places) + 0.0


def _size(given) -> list:
    """An item's size as written: three numbers more than zero (to the tenth of a millimetre), else the default."""
    try:
        size = [_r(v, 4) for v in given]
    except (TypeError, ValueError):
        return list(DEFAULT_ITEM_SIZE_M)
    return size if len(size) == 3 and all(math.isfinite(v) and v > 0 for v in size) else list(DEFAULT_ITEM_SIZE_M)


def item_sizes(field) -> dict:
    """Each item's size (m) as the field knows it (``item_size``), for a writer; none for a field that cannot say."""
    size_of = getattr(field, "item_size", None)
    return {} if size_of is None else {item_id: size_of(item_id) for item_id in field.item_ids}


class RecordWriter:
    def __init__(self, spec, site_id: str = "local", sizes: dict | None = None):
        """``sizes``: each item's ``[x, y, z]`` (m), from the scene the field simulates (``item_sizes``)."""
        self.spec = spec
        self.site_id = site_id
        self.sizes = dict(sizes or {})
        self.machine = spec.machine["deviceId"]
        self._joints: list = []  # (t, {joint: value})
        self._items: dict = {}  # item id -> [(t, xyz)]
        self._told: dict = {}

    def machine_state(self, t: float, joints: dict) -> None:
        self._joints.append((t, {name: _r(v, 5) for name, v in joints.items()}))

    def item_state(self, t: float, item_id: str, xyz, force: bool = False) -> None:
        """An item is written when it has moved a millimetre (or ``force``: the first time, a fixed item)."""
        last = self._told.get(item_id)
        if not force and last is not None and sum((a - b) ** 2 for a, b in zip(xyz, last)) < MOVED_M ** 2:
            return
        self._told[item_id] = [float(v) for v in xyz]
        self._items.setdefault(item_id, []).append((t, [_r(v, 4) for v in xyz]))

    def record(self, name: str | None = None) -> dict:
        def trace(samples, key):
            if not samples:
                return []
            t0 = samples[0][0]  # every trace starts at 0
            return [{"t": _r(t - t0, 3), key: value} for t, value in samples]

        product = self.spec.machine.get("product") or self.machine
        # where the machine's own origin stands in the scene (the field says; a scene built around it: at the origin)
        pose = self.spec.machine.get("pose") or {"xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]}
        devices = [{"id": self.machine, "product": product, "owner": "external", "parent": "site",
                    "pose": {"xyz": [float(v) for v in pose["xyz"]], "rpy": [float(v) for v in pose["rpy"]]}}]
        devices += [{"id": item_id, "type": "item", "parent": "site", "shape": {"sizeM": _size(self.sizes.get(item_id))}}
                    for item_id in self._items]
        return {
            "schemaVersion": 3,
            **({"name": name} if name else {}),
            "siteFrameId": self.site_id,
            "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device": "physical-sandbox-sim",
            "frame": {"frameId": "site", "up": "+Y", "unit": "m"},
            "markers": [{"id": "1", "x": 0.0, "y": 0.0, "z": 0.0}, {"id": "2", "x": 1.0, "y": 0.0, "z": 0.0}],
            "equipment": {"site": {"id": self.site_id}, "devices": devices},
            "names": {d["id"]: d["id"] for d in devices},
            "traces": [{"deviceId": self.machine, "samples": trace(self._joints, "joints")}]
                      + [{"deviceId": item_id, "samples": trace(samples, "position")} for item_id, samples in self._items.items()],
        }

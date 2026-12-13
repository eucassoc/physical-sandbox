"""Whether robots hit each other: a box of each robot's size where it stands, by PS.com's rules (its
``collision.js``). A size is a bundle.json's ``dimensions`` (``lengthM`` along +x at yaw 0, ``widthM``,
``heightM`` up from where it stands); boxes that only touch do not hit."""
from __future__ import annotations

import math

EPS = 1e-9  # overlaps smaller than this (metres) are touching, not hitting
SOLID_KINDS = ("building", "furniture", "object")  # the shapes of a background the page can find a robot in


def size_of(bundle) -> dict | None:
    """A bundle.json's size, or None unless lengthM, widthM and heightM are all finite and over 0."""
    d = bundle.get("dimensions") if isinstance(bundle, dict) else None
    if not isinstance(d, dict):
        return None
    out = {}
    for key in ("lengthM", "widthM", "heightM"):
        v = d.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not v > 0:
            return None
        out[key] = v
    return out


def box_of(size: dict, place: dict) -> dict:
    """The box of a robot of ``size`` standing at ``place`` (``{position, yaw}``; a yaw that is no number is 0)."""
    x, y, z = place["position"][:3]
    yaw = place.get("yaw")
    yaw = yaw if isinstance(yaw, (int, float)) and not isinstance(yaw, bool) and math.isfinite(yaw) else 0
    return {"x": x, "y": y, "yaw": yaw, "halfL": size["lengthM"] / 2, "halfW": size["widthM"] / 2, "z0": z, "z1": z + size["heightM"]}


def boxes_overlap(a: dict, b: dict) -> bool:
    """Whether two boxes overlap by more than 1e-9 m, both on the floor plane (separating axes) and in height."""
    if min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]) <= EPS:
        return False
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]

    def radius(box, ax, ay):  # a box's half sizes projected on an axis
        c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
        return box["halfL"] * abs(ax * c + ay * s) + box["halfW"] * abs(-ax * s + ay * c)

    for box in (a, b):  # the four axes: the two of each box
        c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
        for ax, ay in ((c, s), (-s, c)):
            if abs(dx * ax + dy * ay) >= radius(a, ax, ay) + radius(b, ax, ay) - EPS:
                return False
    return True


def overlapping_pairs(boxes: dict, related=lambda a, b: False) -> list:
    """The overlapping pairs of ``boxes`` (by name), each ``[a, b]`` with a < b, sorted; ``related(a, b)`` pairs
    are left out."""
    names = sorted(boxes)
    return [[a, b] for i, a in enumerate(names) for b in names[i + 1:] if not related(a, b) and boxes_overlap(boxes[a], boxes[b])]

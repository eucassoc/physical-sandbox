"""What the page solved itself and sends as it is, checked before the scene takes it: a camera lined up by eye, and
the fixed points' site (PS.com's site file, which never holds a pixel). Anything that does not hold up is refused,
not repaired. The same rules as the Node-RED pane's ``core/scene-camera.ts`` and PS.com's ``site-registry.js``."""
from __future__ import annotations

import copy
import math
import re

_ROTATION_TOLERANCE = 1e-3  # how far R may be from a rotation (RᵀR = I, det R = 1)
_SITE_ID = re.compile(r"^s-[0-9]{10,16}$")
_KINDS = ("floor", "raised", "scale")
_METHODS = ("eye", "tracked", "cameraInfo")
_PICTURE_KEYS = ("pixel", "patch", "thumb")
_FLOOR_SOURCES = ("planes", "corners", "usd")
_MAX_NOTE = 40


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _numbers(v, n: int) -> bool:
    return isinstance(v, list) and len(v) == n and all(_num(x) for x in v)


def check_camera(raw) -> dict | None:
    """A camera ``{intr, extr}`` as the page draws it, or None when it is not one."""
    if not isinstance(raw, dict) or not isinstance(raw.get("intr"), dict) or not isinstance(raw.get("extr"), dict):
        return None
    intr, extr = raw["intr"], raw["extr"]
    if not all(_num(intr.get(k)) and intr[k] > 0 for k in ("fx", "fy", "width", "height")) or not _num(intr.get("cx")) or not _num(intr.get("cy")):
        return None
    dist = intr["dist"] if "dist" in intr else [0, 0, 0, 0, 0]
    R, t = extr.get("R"), extr.get("t")
    if not _numbers(dist, 5) or not _numbers(R, 9) or not _numbers(t, 3):
        return None
    # A rotation: its rows of length one and at right angles, and not a mirror
    for i in range(3):
        for j in range(3):
            dot = sum(R[i * 3 + k] * R[j * 3 + k] for k in range(3))
            if abs(dot - (1 if i == j else 0)) > _ROTATION_TOLERANCE:
                return None
    det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6])
    if abs(det - 1) > _ROTATION_TOLERANCE:
        return None
    return {"intr": {**{k: intr[k] for k in ("fx", "fy", "cx", "cy", "width", "height")}, "dist": list(dist)}, "extr": {"R": list(R), "t": list(t)}}


def _parse_floor(raw) -> tuple:
    """``(floor, problem)``: a site file's floor rebuilt from the allowed keys only."""
    if raw is None:
        return None, None
    if not isinstance(raw, dict) or raw.get("source") not in _FLOOR_SOURCES:
        return None, "source"
    if not isinstance(raw.get("corners"), list) or len(raw["corners"]) != 4:
        return None, "corners"
    corners = []
    for c in raw["corners"]:
        if not isinstance(c, dict) or not all(_num(c.get(k)) for k in "xyz"):
            return None, "number"
        corner = {k: c[k] for k in "xyz"}
        note = c.get("note")
        if note is not None:
            if not isinstance(note, str) or len(note) > _MAX_NOTE:
                return None, "note"
            if note.strip():
                corner["note"] = note.strip()
        corners.append(corner)
    return {"source": raw["source"], "corners": corners}, None


def _camera_entry(c) -> dict | None:
    if not isinstance(c, dict) or not _num(c.get("width")) or not _num(c.get("height")):
        return None
    return {"width": c["width"], "height": c["height"], **{k: copy.deepcopy(c[k]) for k in ("intr", "extr") if c.get(k)}}


def check_fixed_site(raw) -> dict | None:
    """A site file of fixed points, copied by its named keys only (so no picture gets through by any path), or
    None when it does not hold up: a bad id, a point that carries a pixel, a patch or a thumbnail, an unknown kind."""
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not _SITE_ID.search(raw["id"]):
        return None
    if not _num(raw.get("createdAt")) or not _num(raw.get("updatedAt")):
        return None
    floor, problem = _parse_floor(raw.get("floor"))
    points, lineups = raw.get("fixedPoints"), raw.get("lineups")
    if problem or not isinstance(points, list) or not isinstance(lineups, list):
        return None
    for p in points:
        if not isinstance(p, dict) or not isinstance(p.get("id"), str) or not p["id"] or any(k in p for k in _PICTURE_KEYS):
            return None
        if p.get("kind") not in _KINDS or not isinstance(p.get("site"), dict) or not all(_num(p["site"].get(k)) for k in "xyz"):
            return None
    for line in lineups:
        if not isinstance(line, dict) or line.get("method") not in _METHODS or not _num(line.get("at")):
            return None
    if raw.get("camera") is not None and not _camera_entry(raw["camera"]):
        return None
    return {
        "id": raw["id"], "createdAt": raw["createdAt"], "updatedAt": raw["updatedAt"], "floor": floor,
        "fixedPoints": [{"id": p["id"], "kind": p["kind"], "site": {k: p["site"][k] for k in "xyz"}, "note": p["note"] if isinstance(p.get("note"), str) else "",
                         **({"baseId": p["baseId"]} if isinstance(p.get("baseId"), str) and p["baseId"] else {})} for p in points],
        "lineups": [{"at": line["at"], "method": line["method"], "residualPx": line["residualPx"] if _num(line.get("residualPx")) else None,
                     "residualM": line["residualM"] if _num(line.get("residualM")) else None,
                     "device": line["device"] if isinstance(line.get("device"), str) else None} for line in lineups],
        "camera": _camera_entry(raw.get("camera")),
    }

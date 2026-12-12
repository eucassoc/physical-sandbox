"""Task rules: a small JSON of goals and constraints, checked against a recording frame by frame.

A task file (``physical-sandbox.task/1``) names places and lists rules in four sections: ``goal`` (each becomes true
at some frame), ``always`` (true at every frame), ``never`` (true at no frame) and ``order`` (each becomes true after
the one before it did). ``check`` replays the recording by its own clock (``tracks.load_tracks``) and answers, rule by
rule, pass, fail (the first frame, why, and the numbers then) or unknown (why it cannot be told). It plans nothing and
simulates nothing: it only looks at what the recording says. The format is written down in ``docs/task-rules.md``;
``tests/conformance/task-rules.json`` holds the cases every implementation must answer the same.

Pure: it reads no catalog and no screen. Robot sizes (for ``noHit`` between robots) and the hits a screen saw against
buildings and street furniture are handed in by the caller.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .errors import InputError
from .tracks import Tracks, load_tracks

FORMAT = "physical-sandbox.task/1"
RESULT_FORMAT = "physical-sandbox.task-result/1"
EPS = 1e-9
SECTIONS = ("goal", "always", "never", "order")
HIT_KINDS = ("robot", "building", "furniture", "real")

# WGS84, as the screens' geo-frame.js
_A = 6378137.0
_E2 = 6.69437999014e-3


class TaskError(InputError):
    """A task file that cannot be used: where (a JSON pointer) and why (a key, not a sentence)."""

    def __init__(self, pointer: str, reason: str):
        super().__init__(f"{pointer or '/'}: {reason}")
        self.pointer, self.reason = pointer or "/", reason


class Task:
    def __init__(self, raw: dict):
        self.raw = raw
        self.title = raw.get("title")
        self.places = raw.get("places") or {}
        self.sections = {s: raw.get(s) or [] for s in SECTIONS}

    @property
    def ids(self) -> list:
        return [rule["id"] for s in SECTIONS for rule in self.sections[s]]


# ---------------------------------------------------------------- reading a task file

def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _need_number(v, pointer: str, *, positive=False, optional=False):
    if v is None and optional:
        return
    if not _num(v) or (positive and not v > 0):
        raise TaskError(pointer, "badNumber")


def _only_keys(d: dict, allowed, pointer: str):
    for key in d:
        if key not in allowed:
            raise TaskError(f"{pointer}/{key}", "unknownKey")


def _segments_cross(p, q, r, s) -> bool:
    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2, d3, d4 = side(p, q, r), side(p, q, s), side(r, s, p), side(r, s, q)
    return (d1 > EPS and d2 < -EPS or d1 < -EPS and d2 > EPS) and (d3 > EPS and d4 < -EPS or d3 < -EPS and d4 > EPS)


def _check_points(points, pointer: str, crossing: bool):
    if not isinstance(points, list) or len(points) < 3:
        raise TaskError(pointer, "polygonTooFew")
    for i, p in enumerate(points):
        if not (isinstance(p, list) and len(p) == 2 and all(_num(v) for v in p)):
            raise TaskError(f"{pointer}/{i}", "badNumber")
    if crossing:
        n = len(points)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue  # edges that share a corner
                if _segments_cross(points[i], points[(i + 1) % n], points[j], points[(j + 1) % n]):
                    raise TaskError(pointer, "polygonCrossing")


def _check_place(place, pointer: str):
    if not isinstance(place, dict) or len(place) != 1:
        raise TaskError(pointer, "unknownKey" if isinstance(place, dict) and len(place) > 1 else "emptyCondition")
    (kind, body), = place.items()
    at = f"{pointer}/{kind}"
    if kind in ("circle", "geoCircle"):
        keys = ("x", "y", "r") if kind == "circle" else ("lat", "lon", "r")
        if not isinstance(body, dict):
            raise TaskError(at, "badNumber")
        _only_keys(body, keys, at)
        for key in keys:
            _need_number(body.get(key), f"{at}/{key}", positive=key == "r")
        if kind == "geoCircle" and (abs(body["lat"]) > 90 or abs(body["lon"]) > 180):
            raise TaskError(at, "badNumber")
    elif kind == "polygon":
        _check_points(body, at, crossing=True)
    elif kind == "geoPolygon":
        _check_points(body, at, crossing=False)
        for i, (lat, lon) in enumerate(body):
            if abs(lat) > 90 or abs(lon) > 180:
                raise TaskError(f"{at}/{i}", "badNumber")
    elif kind == "box":
        if not isinstance(body, dict):
            raise TaskError(at, "badNumber")
        _only_keys(body, ("min", "max"), at)
        for key in ("min", "max"):
            v = body.get(key)
            if not (isinstance(v, list) and len(v) == 3 and all(_num(x) for x in v)):
                raise TaskError(f"{at}/{key}", "badNumber")
        if any(body["min"][i] > body["max"][i] for i in range(3)):
            raise TaskError(at, "badNumber")
    else:
        raise TaskError(at, "unknownKey")


_ATOMS = {
    "inside": (("robot", "place"), ()),
    "reach": (("robot", "place"), ("byS",)),
    "distance": (("a", "b"), ("minM", "maxM")),
    "speed": (("robot", "maxMps"), ()),
    "joint": (("robot", "joint"), ("min", "max")),
    "yaw": (("robot", "minDeg", "maxDeg"), ()),
    "noHit": (("robot", "with"), ()),
}
_NAMES = ("robot", "a", "b", "joint", "place")
_COMBOS = ("all", "any", "not")


def _check_condition(cond, pointer: str, places: dict, section: str):
    if not isinstance(cond, dict) or not cond:
        raise TaskError(pointer, "emptyCondition")
    if len(cond) != 1:
        extra = [k for k in cond if k not in _ATOMS and k not in _COMBOS]
        raise TaskError(f"{pointer}/{extra[0]}" if extra else pointer, "unknownKey" if extra else "unknownCondition")
    (kind, body), = cond.items()
    at = f"{pointer}/{kind}"
    if kind in ("all", "any"):
        if not isinstance(body, list) or not body:
            raise TaskError(at, "emptyCondition")
        for i, inner in enumerate(body):
            _check_condition(inner, f"{at}/{i}", places, section)
        return
    if kind == "not":
        _check_condition(body, at, places, section)
        return
    if kind not in _ATOMS:
        raise TaskError(at, "unknownCondition")
    required, optional = _ATOMS[kind]
    if not isinstance(body, dict):
        raise TaskError(at, "emptyCondition")
    _only_keys(body, required + optional, at)
    for key in required:
        if key not in body:
            raise TaskError(f"{at}/{key}", "missingKey")
    for key in _NAMES:
        if key in body and not (isinstance(body[key], str) and body[key]):
            raise TaskError(f"{at}/{key}", "badName")
    if "place" in body and body["place"] not in places:
        raise TaskError(f"{at}/place", "noSuchPlace")
    for key in ("a", "b"):
        if body.get(key) == "*":
            raise TaskError(f"{at}/{key}", "starNotAllowed")
    if body.get("robot") == "*" and section == "order":
        raise TaskError(f"{at}/robot", "starNotAllowed")
    for key in ("byS", "minM", "maxM", "maxMps", "min", "max", "minDeg", "maxDeg"):
        if key in body:
            _need_number(body[key], f"{at}/{key}")
    if kind == "distance" and "minM" not in body and "maxM" not in body:
        raise TaskError(at, "emptyCondition")
    if kind == "joint" and "min" not in body and "max" not in body:
        raise TaskError(at, "emptyCondition")
    if kind == "noHit":
        kinds = body["with"]
        if not isinstance(kinds, list) or not kinds:
            raise TaskError(f"{at}/with", "emptyCondition")
        for i, k in enumerate(kinds):
            if k not in HIT_KINDS:
                raise TaskError(f"{at}/with/{i}", "unknownKey")


def load_task(source) -> Task:
    """``source``: the task as a dict, or the path of its file. Everything about its shape is checked here; a key or
    a condition this does not know is refused rather than skipped (a mistyped rule must not pass by being ignored)."""
    if isinstance(source, dict):
        raw = source
    else:
        try:
            raw = json.loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as e:
            raise TaskError("/", "cannotRead") from e
        except ValueError as e:
            raise TaskError("/", "notJson") from e
    if not isinstance(raw, dict):
        raise TaskError("/", "wrongFormat")
    if raw.get("format") != FORMAT:
        raise TaskError("/format", "wrongFormat")
    _only_keys(raw, ("format", "title", "places", *SECTIONS), "")
    if "title" in raw and not isinstance(raw["title"], str):
        raise TaskError("/title", "badName")
    places = raw.get("places", {})
    if not isinstance(places, dict):
        raise TaskError("/places", "wrongFormat")
    for name, place in places.items():
        _check_place(place, f"/places/{name}")
    seen: set = set()
    for section in SECTIONS:
        rules = raw.get(section, [])
        if not isinstance(rules, list):
            raise TaskError(f"/{section}", "wrongFormat")
        for i, rule in enumerate(rules):
            at = f"/{section}/{i}"
            if not isinstance(rule, dict):
                raise TaskError(at, "emptyCondition")
            if not (isinstance(rule.get("id"), str) and rule["id"]):
                raise TaskError(f"{at}/id", "missingId")
            if rule["id"] in seen:
                raise TaskError(f"{at}/id", "duplicateId")
            seen.add(rule["id"])
            _check_condition({k: v for k, v in rule.items() if k != "id"}, at, places, section)
    return Task(raw)


# ---------------------------------------------------------------- places

def _ecef(lat_deg: float, lon_deg: float, h: float = 0.0):
    p, l = math.radians(lat_deg), math.radians(lon_deg)
    sp, cp = math.sin(p), math.cos(p)
    n = _A / math.sqrt(1 - _E2 * sp * sp)
    return ((n + h) * cp * math.cos(l), (n + h) * cp * math.sin(l), (n * (1 - _E2) + h) * sp)


def geo_to_site(anchor: dict, lat: float, lon: float) -> tuple:
    """A latitude and longitude on the ground → (x, y) in the recording's frame (x along the anchor's bearing, y to
    its left), by the earth-centred frame the screens use (geo-frame.js frameFromEcef, then three's z to -y)."""
    p, l, b = math.radians(anchor["lat"]), math.radians(anchor["lon"]), math.radians(anchor.get("bearingDeg", 0))
    sp, cp, sl, cl = math.sin(p), math.cos(p), math.sin(l), math.cos(l)
    east, north = (-sl, cl, 0.0), (-sp * cl, -sp * sl, cp)
    x_axis = tuple(n * math.cos(b) + e * math.sin(b) for n, e in zip(north, east))
    z_axis = tuple(e * math.cos(b) - n * math.sin(b) for n, e in zip(north, east))
    origin, point = _ecef(anchor["lat"], anchor["lon"]), _ecef(lat, lon)
    d = tuple(point[i] - origin[i] for i in range(3))
    return (sum(x_axis[i] * d[i] for i in range(3)), -sum(z_axis[i] * d[i] for i in range(3)))


def _in_polygon(x: float, y: float, points) -> bool:
    n = len(points)
    for i in range(n):  # on an edge is inside
        (x1, y1), (x2, y2) = points[i], points[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        length2 = dx * dx + dy * dy
        t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / length2))
        if math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)) <= EPS:
            return True
    inside = False
    for i in range(n):
        (x1, y1), (x2, y2) = points[i], points[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _site_places(task: Task, anchor) -> dict:
    """Every place in the recording's own frame: geo places turned by the anchor (refused without one)."""
    out = {}
    for name, place in task.places.items():
        (kind, body), = place.items()
        if kind in ("geoCircle", "geoPolygon"):
            if anchor is None:
                raise TaskError(f"/places/{name}/{kind}", "geoNeedsAnchor")
            if kind == "geoCircle":
                x, y = geo_to_site(anchor, body["lat"], body["lon"])
                out[name] = ("circle", {"x": x, "y": y, "r": body["r"]})
            else:
                out[name] = ("polygon", [list(geo_to_site(anchor, lat, lon)) for lat, lon in body])
        else:
            out[name] = (kind, body)
    return out


def _inside(position, place) -> bool:
    kind, body = place
    x, y, z = position
    if kind == "circle":
        return math.hypot(x - body["x"], y - body["y"]) <= body["r"] + EPS
    if kind == "polygon":
        return _in_polygon(x, y, body)
    lo, hi = body["min"], body["max"]
    return all(lo[i] - EPS <= v <= hi[i] + EPS for i, v in enumerate((x, y, z)))


# ---------------------------------------------------------------- robot boxes (the screens' collision.js)

def size_of(dimensions) -> dict | None:
    """``{lengthM, widthM, heightM}`` when all three are finite and > 0, else None."""
    if not isinstance(dimensions, dict):
        return None
    out = {k: dimensions.get(k) for k in ("lengthM", "widthM", "heightM")}
    return out if all(_num(v) and v > 0 for v in out.values()) else None


def box_of(size: dict, position, yaw) -> dict:
    x, y, z = position
    return {"x": x, "y": y, "yaw": yaw if yaw is not None and math.isfinite(yaw) else 0.0,
            "halfL": size["lengthM"] / 2, "halfW": size["widthM"] / 2, "z0": z, "z1": z + size["heightM"]}


def boxes_overlap(a: dict, b: dict) -> bool:
    """Whether two boxes overlap by more than 1e-9 m on the floor (separating axes) and in height. Touching is not."""
    if min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]) <= EPS:
        return False
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]

    def radius(box, ax, ay):
        c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
        return box["halfL"] * abs(ax * c + ay * s) + box["halfW"] * abs(-ax * s + ay * c)

    for box in (a, b):
        c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
        for ax, ay in ((c, s), (-s, c)):
            if abs(dx * ax + dy * ay) >= radius(a, ax, ay) + radius(b, ax, ay) - EPS:
                return False
    return True


# ---------------------------------------------------------------- checking

def _r3(v: float) -> float:
    return round(float(v), 3) + 0.0


class _Checker:
    def __init__(self, task: Task, tracks: Tracks, sizes, events):
        self.task, self.tracks = task, tracks
        self.places = _site_places(task, tracks.anchor)
        self.sizes = {name: size_of(d) for name, d in (sizes or {}).items()}
        self.frames = [int(ms) for ms in tracks.frames_ms]
        self.robots = sorted(name for name, tr in tracks.names.items() if tr.kind == "robot")
        # the hits a screen saw: (name, kind) -> [(from ms, to ms or None, what was hit)]
        self.solid_hits = None
        if events is not None:
            self.solid_hits = {}
            open_hits: dict = {}
            for e in sorted((e for e in events if isinstance(e, dict) and _num(e.get("t"))), key=lambda e: e["t"]):
                key = (e.get("name"), e.get("kind"), e.get("with"))
                ms = int(round(e["t"] * 1000))
                if e.get("event") == "hit" and key not in open_hits:
                    open_hits[key] = ms
                elif e.get("event") == "clear" and key in open_hits:
                    self.solid_hits.setdefault(key[:2], []).append((open_hits.pop(key), ms, key[2]))
            for key, ms in open_hits.items():
                self.solid_hits.setdefault(key[:2], []).append((ms, None, key[2]))

    # what cannot be told about a name whatever the frame: (reason, values) or None
    def _static(self, name: str, needs: str | None = "position"):
        track = self.tracks.names.get(name)
        if track is None:
            return "noSuchName", {"robot": name}
        if len(track.t_ms) == 0:
            return "neverSeen", {"robot": name}
        if needs == "position" and track.position is None:
            return "noPosition", {"robot": name}
        if needs == "yaw" and track.yaw is None:
            return "noYaw", {"robot": name}
        return None

    def atom(self, kind: str, body: dict, ms: int):
        """(value, reason, values): value is True, False, None (nothing to judge at this frame) or "unknown"."""
        names = self.tracks.names
        if kind in ("inside", "reach"):
            static = self._static(body["robot"])
            if static:
                return "unknown", *static
            state = names[body["robot"]].at(ms)
            if state is None or state.position is None:
                return None, None, None
            values = {"robot": body["robot"], "place": body["place"], "position": [_r3(v) for v in state.position]}
            if not _inside(state.position, self.places[body["place"]]):
                return False, "outsidePlace" if kind == "inside" else "notReached", values
            if kind == "reach" and "byS" in body and ms > int(round(body["byS"] * 1000)):
                return False, "reachedLate", {**values, "t": _r3(ms / 1000), "byS": body["byS"]}
            return True, None, values
        if kind == "distance":
            for name in (body["a"], body["b"]):
                static = self._static(name)
                if static:
                    return "unknown", *static
            a, b = names[body["a"]].at(ms), names[body["b"]].at(ms)
            if a is None or b is None or a.position is None or b.position is None:
                return None, None, None
            m = math.hypot(a.position[0] - b.position[0], a.position[1] - b.position[1])
            values = {"a": body["a"], "b": body["b"], "m": _r3(m)}
            if "minM" in body and m < body["minM"] - EPS:
                return False, "distanceBelow", {**values, "minM": body["minM"]}
            if "maxM" in body and m > body["maxM"] + EPS:
                return False, "distanceAbove", {**values, "maxM": body["maxM"]}
            return True, None, values
        if kind == "speed":
            static = self._static(body["robot"])
            if static:
                return "unknown", *static
            state = names[body["robot"]].at(ms)
            if state is None or state.previous is None or state.position_ms <= state.previous[1]:
                return None, None, None
            before, before_ms = state.previous
            mps = math.hypot(state.position[0] - before[0], state.position[1] - before[1]) / ((state.position_ms - before_ms) / 1000)
            values = {"robot": body["robot"], "mps": _r3(mps), "maxMps": body["maxMps"]}
            return (False, "tooFast", values) if mps > body["maxMps"] + EPS else (True, None, values)
        if kind == "joint":
            static = self._static(body["robot"], None)
            if static:
                return "unknown", *static
            track = names[body["robot"]]
            if not any(body["joint"] in s[3] for s in track._samples):
                return "unknown", "noSuchJoint", {"robot": body["robot"], "joint": body["joint"]}
            state = track.at(ms)
            if state is None or body["joint"] not in state.joints:
                return None, None, None
            rad = state.joints[body["joint"]]
            values = {"robot": body["robot"], "joint": body["joint"], "rad": _r3(rad)}
            if "min" in body and rad < body["min"] - EPS:
                return False, "jointBelow", {**values, "min": body["min"]}
            if "max" in body and rad > body["max"] + EPS:
                return False, "jointAbove", {**values, "max": body["max"]}
            return True, None, values
        if kind == "yaw":
            static = self._static(body["robot"], "yaw")
            if static:
                return "unknown", *static
            state = names[body["robot"]].at(ms)
            if state is None or state.yaw is None:
                return None, None, None
            deg = math.degrees(state.yaw)
            deg = deg - 360.0 * math.ceil((deg - 180.0) / 360.0)  # (-180, 180]
            lo, hi = body["minDeg"], body["maxDeg"]
            ok = lo - EPS <= deg <= hi + EPS if lo <= hi else (deg >= lo - EPS or deg <= hi + EPS)
            values = {"robot": body["robot"], "deg": _r3(deg), "minDeg": lo, "maxDeg": hi}
            return (True, None, values) if ok else (False, "yawOutside", values)
        return self._no_hit(body, ms)

    def _no_hit(self, body: dict, ms: int):
        name = body["robot"]
        static = self._static(name)
        if static:
            return "unknown", *static
        state = self.tracks.names[name].at(ms)
        if state is None or state.position is None:
            return None, None, None
        unknown = None
        for kind in body["with"]:
            if kind == "robot":
                size = self.sizes.get(name)
                if size is None:
                    unknown = unknown or ("sizeNotGiven", {"robot": name})
                    continue
                own = box_of(size, state.position, state.yaw)
                for other in self.robots:
                    if other == name:
                        continue
                    there = self.tracks.names[other].at(ms)
                    if there is None or there.position is None:
                        continue
                    other_size = self.sizes.get(other)
                    if other_size is None:
                        unknown = unknown or ("sizeNotGiven", {"robot": other})
                        continue
                    if boxes_overlap(own, box_of(other_size, there.position, there.yaw)):
                        return False, "hitRobot", {"robot": name, "with": other}
            elif kind == "real":
                unknown = unknown or ("realNotChecked", {"with": "real"})
            elif self.solid_hits is None:
                unknown = unknown or ("solidsNotGiven", {"with": kind})
            else:
                for start, end, what in self.solid_hits.get((name, kind), ()):
                    if start <= ms and (end is None or ms < end):
                        return False, "hitSolid", {"robot": name, "with": what if isinstance(what, str) else kind, "kind": kind}
        return ("unknown", *unknown) if unknown else (True, None, {"robot": name})

    def value(self, cond: dict, ms: int):
        (kind, body), = cond.items()
        if kind == "not":
            value, reason, values = self.value(body, ms)
            if value is True:
                inner = next(iter(body))
                return False, "insidePlace" if inner in ("inside", "reach") else "conditionMet", values or {}
            return (True, None, {}) if value is False else (value, reason, values)
        if kind in ("all", "any"):
            got = [self.value(inner, ms) for inner in body]
            decides = False if kind == "all" else True
            for g in got:
                if g[0] is decides:
                    return g if kind == "all" else (True, None, g[2])
            for g in got:
                if g[0] == "unknown":
                    return g
            if all(g[0] is None for g in got):
                return None, None, None
            return (True, None, {}) if kind == "all" else (False, "conditionNotMet", {})
        return self.atom(kind, body, ms)

    def series(self, cond: dict) -> list:
        return [self.value(cond, ms) for ms in self.frames]

    def _at(self, k: int) -> dict:
        return {"frame": k, "t": _r3(self.frames[k] / 1000)}

    def rule(self, section: str, cond: dict, after: int | None = None):
        """The verdict of one condition in a section: a dict without its id. ``after`` (order): the frame the rule
        before became true at, or -1 when it never did."""
        if not self.frames:  # nothing was ever sent: only what cannot be told whatever the frame
            value, reason, values = self.value(cond, 0)
            if value == "unknown":
                return {"verdict": "unknown", "reason": reason, "values": values}
            return {"verdict": "pass"} if section in ("always", "never") else {"verdict": "fail", "reason": "notReached", "values": {}}
        got = self.series(cond)
        first_true = next((k for k, g in enumerate(got) if g[0] is True), None)
        first_false = next((k for k, g in enumerate(got) if g[0] is False), None)
        first_unknown = next((k for k, g in enumerate(got) if g[0] == "unknown"), None)

        def unknown():
            _, reason, values = got[first_unknown]
            return {"verdict": "unknown", "reason": reason, "values": values}

        if section == "always":
            if first_false is not None:
                _, reason, values = got[first_false]
                return {"verdict": "fail", **self._at(first_false), "reason": reason, "values": values}
            return unknown() if first_unknown is not None else {"verdict": "pass"}
        if section == "never":
            if first_true is not None:
                inner = next(iter(cond))
                reason = "insidePlace" if inner in ("inside", "reach") else "conditionMet"
                return {"verdict": "fail", **self._at(first_true), "reason": reason, "values": got[first_true][2] or {}}
            return unknown() if first_unknown is not None else {"verdict": "pass"}
        if section == "order" and after is not None:
            later = next((k for k, g in enumerate(got) if g[0] is True and k > after), None) if after >= 0 else None
            if later is not None:
                return {"verdict": "pass", **self._at(later)}
            if first_true is not None:
                return {"verdict": "fail", **self._at(first_true), "reason": "outOfOrder", "values": got[first_true][2] or {}}
        elif first_true is not None:
            return {"verdict": "pass", **self._at(first_true)}
        if first_unknown is not None:
            return unknown()
        # never became true: say the lateness when that is what kept it from counting
        late = next((k for k, g in enumerate(got) if g[0] is False and g[1] == "reachedLate"), None)
        if late is not None:
            return {"verdict": "fail", **self._at(late), "reason": "reachedLate", "values": got[late][2]}
        last = next((k for k in range(len(got) - 1, -1, -1) if got[k][0] is False), None)
        out = {"verdict": "fail", "reason": "notReached", "values": (got[last][2] if last is not None else None) or {}}
        if self.frames:
            out.update(self._at(len(self.frames) - 1))
        if got and all(g[0] is None for g in got):
            out["values"] = {}
        return out


def _has_star(cond) -> bool:
    (kind, body), = cond.items()
    if kind in ("all", "any"):
        return any(_has_star(inner) for inner in body)
    return _has_star(body) if kind == "not" else body.get("robot") == "*"


def _for_robot(cond, name: str):
    (kind, body), = cond.items()
    if kind in ("all", "any"):
        return {kind: [_for_robot(inner, name) for inner in body]}
    if kind == "not":
        return {kind: _for_robot(body, name)}
    return {kind: {**body, "robot": name}} if body.get("robot") == "*" else cond


def check(task, record, *, sizes=None, events=None) -> dict:
    """The result (``physical-sandbox.task-result/1``) of ``task`` against ``record``.

    ``task``: a ``Task``, a dict or a path. ``record``: a version 3 recording (dict or path) or ``Tracks``.
    ``sizes``: outside name → ``{lengthM, widthM, heightM}`` for ``noHit`` between robots (a robot without one is
    unknown, ``sizeNotGiven``). ``events``: the hits a screen saw against what stands there,
    ``[{t, name, event: "hit" | "clear", with, kind}]``; None when no screen looked (``solidsNotGiven``)."""
    task = task if isinstance(task, Task) else load_task(task)
    tracks = record if isinstance(record, Tracks) else load_tracks(record)
    checker = _Checker(task, tracks, sizes, events)
    rules = []
    for section in SECTIONS:
        after = None
        for rule in task.sections[section]:
            cond = copy.deepcopy({k: v for k, v in rule.items() if k != "id"})
            if section == "order":
                got = checker.rule(section, cond, after if after is not None else None)
                rules.append({"id": rule["id"], **got})
                after = got["frame"] if got["verdict"] == "pass" else -1
            elif _has_star(cond):
                for name in checker.robots:
                    rules.append({"id": rule["id"], "robot": name, **checker.rule(section, _for_robot(cond, name))})
                if not checker.robots:
                    rules.append({"id": rule["id"], "verdict": "unknown", "reason": "neverSeen", "values": {"robot": "*"}})
            else:
                rules.append({"id": rule["id"], **checker.rule(section, cond)})
    verdicts = {r["verdict"] for r in rules}
    out = {
        "format": RESULT_FORMAT,
        "verdict": "fail" if "fail" in verdicts else "unknown" if "unknown" in verdicts else "pass",
        "frames": len(checker.frames),
        "durationS": _r3(checker.frames[-1] / 1000) if checker.frames else 0.0,
        "rules": rules,
    }
    if tracks.has_routes:
        out["notes"] = ["routesNotChecked"]
    return out

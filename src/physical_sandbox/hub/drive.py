"""A robot sent by hand: the way it drives to a point on the floor, or turns on the spot to face it.

This follows PS.com's ``mover-drive.js`` and ``drive-*.js`` (``drive-path``, ``drive-poses``, ``drive-speed``,
``drive-geometry``, ``drive-defaults``) and the Node-RED pane's ``hand-drive.ts`` step for step, in the same order,
and is checked with numbers produced by them (``tests/conformance/hand-drive.json``).

A robot that drives is driven along a plan (``plan_drive``): it turns to face the way, sets off, rounds each corner
by an arc where one fits and by a turn on the spot where none does, and stops at the point. Where it can do neither
(a car sent behind it) the corner is marked ``cannot`` and the way goes on. One that does not drive (``Static``, an
arm on a bench) only turns to face the point, at ``FACE_RATE``.

Places are in the site's frame as ROS has it (+Z up, yaw about +Z, yaw 0 faces +X). The plan itself is made in the
frame the page draws in (Y up, yaw about +Y, yaw 0 faces -Z), as PS.com makes it. Metres, seconds, radians.

Nothing here keeps time or says anything: ``hand_go`` answers what is to be done, ``hand_pose`` where the robot is
after so many seconds. The caller owns the clock.
"""
from __future__ import annotations

import math
import re

INF = math.inf
NAN = math.nan

# Per locomotion: how it steers and the ceilings it drives under (PS.com drive-defaults.js)
DEFAULTS = {
    "WheeledDifferential": {"steering": "differential", "minTurnRadiusM": 0, "maxLinearVel": 0.7, "maxLinearAcc": 1.0, "maxYawRate": 1.0, "maxYawAcc": 2.0},
    "QuadrupedLegged": {"steering": "differential", "minTurnRadiusM": 0, "maxLinearVel": 0.7, "maxLinearAcc": 1.0, "maxYawRate": 1.0, "maxYawAcc": 2.0},
    "BipedLegged": {"steering": "differential", "minTurnRadiusM": 0, "maxLinearVel": 0.5, "maxLinearAcc": 0.8, "maxYawRate": 0.8, "maxYawAcc": 1.5},
    # A drone yaws on the spot before it sets off, quickly; while flying its heading follows the way it goes
    "Flying": {"steering": "omni", "minTurnRadiusM": 0, "maxLinearVel": 1.0, "maxLinearAcc": 1.0, "maxYawRate": 2.0, "maxYawAcc": 4.0},
    # minTurnRadiusM comes from the footprint (or ACKERMANN_FALLBACK_RADIUS_M); a car cannot turn on the spot
    "WheeledAckermann": {"steering": "ackermann", "minTurnRadiusM": None, "maxLinearVel": 1.0, "maxLinearAcc": 1.0, "maxYawRate": INF, "maxYawAcc": INF},
}
LATERAL_ACC_DEFAULT = 1.0           # sideways acceleration through an arc, unless the profile says
ACKERMANN_RADIUS_PER_LENGTH = 1.2   # a car turns in about 1.2 lengths
ACKERMANN_FALLBACK_RADIUS_M = 2.0   # with no length known
FIELDS = ("steering", "minTurnRadiusM", "maxLinearVel", "maxLinearAcc", "maxYawRate", "maxYawAcc")

SAME_POINT_M = 0.001          # points closer than this are one point
STRAIGHT_RAD = 0.01           # a turn smaller than this is no corner
FLOOR_RADIUS_M = 0.3          # with no footprint, an arc smaller than this is a turn on the spot
RATE_HZ = 10                  # poses a second in a plan
VERTICAL_FALLBACK_MPS = 0.5   # a climb for a spec that names no speed

FACE_RATE = 2.0    # yaw rate a robot that does not drive turns to face a point [rad/s] (PS.com FACE_RATE)
HAND_STEP_MS = 100  # how often a robot sent by hand says where it is (PS.com MOVER_STATE_EVERY_MS)
PATH_EVERY = 5     # the way is drawn through every this many poses, and the last


# --- arithmetic as JavaScript does it: nothing raises, a number that cannot be is NaN ---

def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _nan(*values) -> bool:
    return any(v != v for v in values)


def _min(*values):
    return NAN if _nan(*values) else min(values)


def _max(*values):
    return NAN if _nan(*values) else max(values)


def _div(a, b):
    if b == 0:
        if a == 0 or a != a:
            return NAN
        return INF if (a > 0) == (math.copysign(1.0, b) > 0) else -INF
    return a / b


def _sqrt(v):
    return math.sqrt(v) if v >= 0 else NAN


def _sin(v):
    return math.sin(v) if math.isfinite(v) else NAN


def _cos(v):
    return math.cos(v) if math.isfinite(v) else NAN


def _sign(v):
    """The sign of a turn; a turn of nothing counts as positive (``Math.sign(v) || 1``)."""
    return -1 if v < 0 else 1


def _or(v, other):
    """``v || other`` for numbers: zero and NaN give the other."""
    return other if v == 0 or v != v else v


def _wrap(rad):
    return math.atan2(_sin(rad), _cos(rad))


# --- the spec of a robot (drive-defaults.js) ---

def _override(value, field):
    """A figure of ``motion`` counts only when it is a usable number: above 0 (a turning radius may be 0)."""
    if not _num(value) or not math.isfinite(value):
        return None
    return value if value > 0 or (field == "minTurnRadiusM" and value == 0) else None


def drive_spec_of(bundle):
    """How a robot drives: the row of its ``locomotion`` with what its own ``motion`` gives written over it.
    None for one that does not move."""
    data = bundle if isinstance(bundle, dict) else {}
    kind = data.get("locomotion")
    row = DEFAULTS.get(kind) if isinstance(kind, str) else None
    if not row:
        return None
    motion = data.get("motion") if isinstance(data.get("motion"), dict) else {}
    spec = dict(row)
    for field in FIELDS:
        if field == "steering":
            if motion.get(field) is not None:
                spec[field] = motion[field]
            continue
        value = _override(motion.get(field), field)
        if value is not None:
            spec[field] = value

    size = motion.get("footprint") if isinstance(motion.get("footprint"), dict) else {}
    length, width = size.get("lengthM"), size.get("widthM")
    footprint = {"lengthM": length, "widthM": width} if _num(length) and _num(width) and length > 0 and width > 0 else None
    if spec["minTurnRadiusM"] is None:
        spec["minTurnRadiusM"] = footprint["lengthM"] * ACKERMANN_RADIUS_PER_LENGTH if footprint else ACKERMANN_FALLBACK_RADIUS_M

    lateral = _override(motion.get("maxLateralAcc"), "maxLateralAcc")
    spec["maxLateralAcc"] = LATERAL_ACC_DEFAULT if lateral is None else lateral
    spec["footprint"] = footprint
    # "Registered" means the profile says how it steers. Speeds alone do not make it registered
    spec["defaults"] = motion.get("steering") is None
    return spec


# --- corners (drive-geometry.js), in the frame the page draws in: forward = (-sin yaw, -cos yaw) on x, z ---

def _wrap_angle(rad):
    """An angle folded into (-π, π]."""
    a = math.fmod(rad, 2 * math.pi) if math.isfinite(rad) else NAN
    if a <= -math.pi:
        a += 2 * math.pi
    if a > math.pi:
        a -= 2 * math.pi
    return a


def _heading_of(a, b):
    return math.atan2(-(b["x"] - a["x"]), -(b["z"] - a["z"]))


def _forward_of(yaw):
    return {"x": -_sin(yaw), "z": -_cos(yaw)}


def _positive_side_of(yaw):
    f = _forward_of(yaw)
    return {"x": f["z"], "z": -f["x"]}


def _corner_of(prev, corner, nxt):
    heading_in = _heading_of(prev, corner)
    heading_out = _heading_of(corner, nxt)
    return {
        "headingIn": heading_in,
        "headingOut": heading_out,
        "turnRad": _wrap_angle(heading_out - heading_in),
        "lenIn": math.hypot(corner["x"] - prev["x"], corner["z"] - prev["z"]),
        "lenOut": math.hypot(nxt["x"] - corner["x"], nxt["z"] - corner["z"]),
    }


def _fit_radius(info):
    """The largest radius whose arc stays within half of each leg. A reversal fits nothing."""
    half = abs(info["turnRad"]) / 2
    if half >= math.pi / 2 - 1e-6:
        return 0
    if half < 1e-9:
        return INF
    return _div(_min(info["lenIn"], info["lenOut"]) / 2, math.tan(half))


def _arc_at(info, corner, radius):
    """The arc of this radius that touches both legs of a corner."""
    heading_in, turn = info["headingIn"], info["turnRad"]
    tangent = radius * math.tan(abs(turn) / 2)
    f_in = _forward_of(heading_in)
    f_out = _forward_of(heading_in + turn)
    entry = {"x": corner["x"] - f_in["x"] * tangent, "z": corner["z"] - f_in["z"] * tangent}
    leave = {"x": corner["x"] + f_out["x"] * tangent, "z": corner["z"] + f_out["z"] * tangent}
    side = _positive_side_of(heading_in)
    sign = _sign(turn)
    center = {"x": entry["x"] + side["x"] * radius * sign, "z": entry["z"] + side["z"] * radius * sign}
    return {"entry": entry, "exit": leave, "center": center, "radius": radius, "headingIn": heading_in, "turnRad": turn,
            "lengthM": radius * abs(turn), "tangentM": tangent}


def _point_on_arc(arc, s):
    sign = _sign(arc["turnRad"])
    yaw = arc["headingIn"] + sign * _div(s, arc["radius"])
    side = _positive_side_of(yaw)
    return {"x": arc["center"]["x"] - side["x"] * arc["radius"] * sign, "z": arc["center"]["z"] - side["z"] * arc["radius"] * sign, "yaw": yaw}


# --- speeds (drive-speed.js): a trapezoid under a ceiling and an acceleration ---

def _profile(length, v_in, v_out, v_max, acc):
    if length <= 0:
        return {"length": 0, "vIn": v_in, "vOut": v_out, "vPeak": _max(v_in, v_out), "tAcc": 0, "tCruise": 0, "tDec": 0, "duration": 0}

    # The highest speed a triangle over this length can reach from v_in and still land on v_out
    reachable = _sqrt((2 * acc * length + v_in * v_in + v_out * v_out) / 2)
    v_peak = _min(v_max, reachable)

    if v_peak < _max(v_in, v_out):
        # Cannot change speed enough within the length
        v_peak = _max(v_in, v_out)
        average = _or((v_in + v_out) / 2, v_peak)
        return {"length": length, "vIn": v_in, "vOut": v_out, "vPeak": v_peak, "tAcc": 0, "tCruise": 0, "tDec": 0, "duration": _div(length, average)}

    t_acc = _div(v_peak - v_in, acc)
    t_dec = _div(v_peak - v_out, acc)
    d_acc = (v_in + v_peak) / 2 * t_acc
    d_dec = (v_peak + v_out) / 2 * t_dec
    t_cruise = _div(_max(0, length - d_acc - d_dec), v_peak)
    return {"length": length, "vIn": v_in, "vOut": v_out, "vPeak": v_peak, "tAcc": t_acc, "tCruise": t_cruise, "tDec": t_dec,
            "duration": t_acc + t_cruise + t_dec}


def _distance_at(p, t):
    """How far `t` seconds into a profile, within its length."""
    if t <= 0 or p["length"] <= 0:
        return 0
    if t >= p["duration"]:
        return p["length"]
    if p["tAcc"] == 0 and p["tCruise"] == 0 and p["tDec"] == 0:
        return p["length"] * _div(t, p["duration"])

    acc_a = _div(p["vPeak"] - p["vIn"], p["tAcc"]) if p["tAcc"] > 0 else 0
    if t < p["tAcc"]:
        return p["vIn"] * t + acc_a * t * t / 2
    d_acc = (p["vIn"] + p["vPeak"]) / 2 * p["tAcc"]

    if t < p["tAcc"] + p["tCruise"]:
        return d_acc + p["vPeak"] * (t - p["tAcc"])
    d_cruise = p["vPeak"] * p["tCruise"]

    td = t - p["tAcc"] - p["tCruise"]
    acc_d = _div(p["vPeak"] - p["vOut"], p["tDec"]) if p["tDec"] > 0 else 0
    return _min(p["length"], d_acc + d_cruise + p["vPeak"] * td - acc_d * td * td / 2)


def _arc_speed(radius, spec):
    """The speed an arc is driven at: the tightest of the three ceilings."""
    return _min(spec["maxLinearVel"], radius * spec["maxYawRate"], _sqrt(spec["maxLateralAcc"] * radius))


def _pivot_profile(angle, spec):
    return _profile(abs(angle), 0, 0, spec["maxYawRate"], spec["maxYawAcc"])


def _speed_limits(caps, acc, v_start, v_end):
    """The speeds where the stretches of a run meet: under both ceilings, reachable from before and from after."""
    n = len(caps)
    v = [None] * (n + 1)
    v[0] = _min(v_start, caps[0]["vMax"] if caps else v_start)
    for i in range(1, n + 1):
        cap = _min(caps[i - 1]["vMax"], caps[i]["vMax"] if i < n else INF)
        v[i] = _min(cap, _sqrt(v[i - 1] ** 2 + 2 * acc * caps[i - 1]["length"]))
    v[n] = _min(v[n], v_end)
    for i in range(n - 1, -1, -1):
        v[i] = _min(v[i], _sqrt(v[i + 1] ** 2 + 2 * acc * caps[i]["length"]))
    return v


# --- poses along a path at a fixed rate (drive-poses.js) ---

def _plan_times(segments, start_speed, spec):
    """A start time and a profile for every segment. A run of lines and arcs between turns on the spot shares one
    plan of speeds, and ends at rest."""
    out = []
    clock = 0
    i = 0
    v_start = start_speed
    while i < len(segments):
        seg = segments[i]
        if seg["kind"] == "pivot":
            turn = _wrap_angle(seg["yawTo"] - seg["yawFrom"])
            p = _pivot_profile(turn, spec)
            out.append({"seg": seg, "start": clock, "duration": p["duration"], "prof": p, "turn": turn})
            clock += p["duration"]
            i += 1
            v_start = 0
            continue

        run = []
        while i < len(segments) and segments[i]["kind"] != "pivot":
            run.append(segments[i])
            i += 1
        caps = [{"length": s["lengthM"], "vMax": _arc_speed(s["radius"], spec) if s["kind"] == "arc" else spec["maxLinearVel"]} for s in run]
        v = _speed_limits(caps, spec["maxLinearAcc"], v_start, 0)
        for k, s in enumerate(run):
            p = _profile(s["lengthM"], v[k], v[k + 1], caps[k]["vMax"], spec["maxLinearAcc"])
            out.append({"seg": s, "start": clock, "duration": p["duration"], "prof": p})
            clock += p["duration"]
        v_start = 0
    return out


def _timed_pose(timed, t):
    current = timed[-1]
    for item in timed:
        if t < item["start"] + item["duration"]:
            current = item
            break
    local = _min(_max(0, t - current["start"]), current["duration"])
    seg, prof = current["seg"], current["prof"]

    if seg["kind"] == "pivot":
        turned = _distance_at(prof, local)
        yaw = seg["yawFrom"] + _sign_or_nan(current["turn"]) * turned
        return {"t": t, "x": seg["at"]["x"], "y": seg["y"], "z": seg["at"]["z"], "yaw": seg["yawTo"] if local >= current["duration"] else yaw}

    s = _distance_at(prof, local) if current["duration"] > 0 else seg["lengthM"]
    along = _div(s, seg["lengthM"]) if seg["lengthM"] > 0 else 1
    y = seg["y0"] + (seg["y1"] - seg["y0"]) * along

    if seg["kind"] == "arc":
        p = _point_on_arc(seg, s)
        return {"t": t, "x": p["x"], "y": y, "z": p["z"], "yaw": p["yaw"]}

    f = _forward_of(seg["yaw"])
    return {"t": t, "x": seg["from"]["x"] + f["x"] * s, "y": y, "z": seg["from"]["z"] + f["z"] * s, "yaw": seg["yaw"]}


def _sign_or_nan(v):
    """``Math.sign``: -1, 0 or 1, and NaN for NaN."""
    return NAN if v != v else (v > 0) - (v < 0)


def _sample_poses(segments, start, spec, rate_hz):
    if not segments:
        return [{"t": 0, "x": start["x"], "y": start["y"], "z": start["z"], "yaw": start["yaw"]}]
    timed = _plan_times(segments, start.get("speed", 0), spec)
    total = 0
    for item in timed:
        total += item["duration"]
    dt = 1 / rate_hz

    # The index, not a t that adds up: 110 × 0.1 must not come out as 11.000000000000002
    poses = []
    i = 0
    while i * dt < total - 1e-9:
        poses.append(_timed_pose(timed, i * dt))
        i += 1
    poses.append(_timed_pose(timed, total))
    return poses


# --- the path a robot drives through the points it was shown (drive-path.js) ---

def _line(a, y0, b, y1, yaw):
    return {"kind": "line", "from": {"x": a["x"], "z": a["z"]}, "to": {"x": b["x"], "z": b["z"]}, "yaw": yaw,
            "lengthM": math.hypot(b["x"] - a["x"], b["z"] - a["z"]), "y0": y0, "y1": y1}


def _lerp_y(a, b, distance):
    """The height `distance` metres from `a` along the leg to `b`."""
    length = math.hypot(b["x"] - a["x"], b["z"] - a["z"])
    if length <= 0:
        return b["y"]
    return a["y"] + (b["y"] - a["y"]) * _min(1, _max(0, distance / length))


def _dedupe(start, points):
    """The points with those on top of the one before left out. `index` is the place in `points`, -1 for the start."""
    out = []
    for k, p in enumerate([start, *points]):
        if out and math.hypot(p["x"] - out[-1]["x"], p["z"] - out[-1]["z"]) < SAME_POINT_M:
            continue
        out.append({"x": p["x"], "y": 0 if p.get("y") is None else p["y"], "z": p["z"], "index": k - 1})
    return out


def _preferred_radius(spec):
    """The radius a robot would cruise round at: never tighter than its minimum."""
    from_yaw = _div(spec["maxLinearVel"], spec["maxYawRate"]) if math.isfinite(spec["maxYawRate"]) else INF
    from_lateral = _div(spec["maxLinearVel"] ** 2, spec["maxLateralAcc"])
    return _max(spec["minTurnRadiusM"], _min(from_yaw, from_lateral))


def _decide(info, spec, can_pivot):
    """An arc, a turn on the spot or neither, for one corner."""
    fit = _fit_radius(info)
    floor = spec["footprint"]["lengthM"] / 2 if spec.get("footprint") else FLOOR_RADIUS_M
    radius = _min(_preferred_radius(spec), fit)

    if radius < _max(floor, spec["minTurnRadiusM"]):
        if not can_pivot:
            return {"choice": "cannot", "reason": "noRoom"}
        # Nothing fits at all (a reversal), not merely smaller than the floor
        if radius == 0:
            return {"choice": "pivot", "reason": "noRoom"}
        return {"choice": "pivot", "reason": "footprint" if radius < floor else "noRoom"}
    if not can_pivot or spec["steering"] == "omni":
        return {"choice": "arc", "reason": "time", "radius": radius}

    half = _min(info["lenIn"], info["lenOut"]) / 2
    v = spec["maxLinearVel"]
    a = spec["maxLinearAcc"]

    # Arc: slow to the arc's speed, drive round, speed up again
    v_arc = _arc_speed(radius, spec)
    tangent = radius * math.tan(abs(info["turnRad"]) / 2)
    t_arc = (_profile(half - tangent, v, v_arc, v, a)["duration"]
             + _div(radius * abs(info["turnRad"]), v_arc)
             + _profile(half - tangent, v_arc, v, v, a)["duration"])

    # Turn on the spot: stop at the corner, turn, set off again
    t_pivot = (_profile(half, v, 0, v, a)["duration"]
               + _pivot_profile(info["turnRad"], spec)["duration"]
               + _profile(half, 0, v, v, a)["duration"])

    return {"choice": "arc", "reason": "time", "radius": radius} if t_arc <= t_pivot else {"choice": "pivot", "reason": "time"}


def _drive_path(start, points, spec, rate_hz=10):
    pts = _dedupe({"x": start["x"], "y": start["y"], "z": start["z"]}, points)
    if len(pts) < 2:
        return {"segments": [], "poses": _sample_poses([], start, spec, rate_hz), "corners": [], "durationS": 0, "distanceM": 0,
                "defaults": spec.get("defaults")}

    can_pivot = spec["steering"] != "ackermann"
    segments = []
    corners = []

    # Where the next line starts, and at what height; moved forward as corners are rounded
    cursor = {"x": pts[0]["x"], "z": pts[0]["z"]}
    cursor_y = pts[0]["y"]
    heading = start["yaw"]

    # The start: face the first leg, or say it cannot
    first = _heading_of(pts[0], pts[1])
    away = _wrap_angle(first - heading)
    if abs(away) > STRAIGHT_RAD:
        if can_pivot:
            segments.append({"kind": "pivot", "at": dict(cursor), "y": cursor_y, "yawFrom": heading, "yawTo": first})
            corners.append({"index": -1, "choice": "pivot", "reason": "heading"})
        else:
            corners.append({"index": -1, "choice": "cannot", "reason": "cannotPivot"})
    heading = first

    for i in range(1, len(pts) - 1):
        prev, corner, nxt = pts[i - 1], pts[i], pts[i + 1]
        info = _corner_of(prev, corner, nxt)
        index = corner["index"]   # the caller's index into `points`

        if abs(info["turnRad"]) <= STRAIGHT_RAD:
            segments.append(_line(cursor, cursor_y, corner, corner["y"], heading))
            cursor = {"x": corner["x"], "z": corner["z"]}
            cursor_y = corner["y"]
            corners.append({"index": index, "choice": "arc", "reason": "straight"})
            continue

        decision = _decide(info, spec, can_pivot)

        if decision["choice"] == "arc":
            arc = _arc_at(info, corner, decision["radius"])
            # Heights of the tangent points, partway along their legs
            y_entry = _lerp_y(prev, corner, info["lenIn"] - arc["tangentM"])
            y_exit = _lerp_y(corner, nxt, arc["tangentM"])
            segments.append(_line(cursor, cursor_y, arc["entry"], y_entry, heading))
            segments.append({"kind": "arc", **arc, "y0": y_entry, "y1": y_exit})
            cursor = dict(arc["exit"])
            cursor_y = y_exit
            corners.append({"index": index, "choice": "arc", "reason": decision["reason"], "radius": decision["radius"]})
        elif decision["choice"] == "pivot":
            segments.append(_line(cursor, cursor_y, corner, corner["y"], heading))
            segments.append({"kind": "pivot", "at": {"x": corner["x"], "z": corner["z"]}, "y": corner["y"],
                             "yawFrom": info["headingIn"], "yawTo": info["headingOut"]})
            cursor = {"x": corner["x"], "z": corner["z"]}
            cursor_y = corner["y"]
            corners.append({"index": index, "choice": "pivot", "reason": decision["reason"]})
        else:
            # Cannot: the line goes to the corner and the next one leaves it; the heading jumps
            segments.append(_line(cursor, cursor_y, corner, corner["y"], heading))
            cursor = {"x": corner["x"], "z": corner["z"]}
            cursor_y = corner["y"]
            corners.append({"index": index, "choice": "cannot", "reason": decision["reason"]})
        heading = info["headingOut"]

    last = pts[-1]
    segments.append(_line(cursor, cursor_y, last, last["y"], heading))

    poses = _sample_poses(segments, start, spec, rate_hz)
    distance = 0
    for s in segments:
        distance += s.get("lengthM", 0)
    return {"segments": segments, "poses": poses, "corners": corners, "durationS": poses[-1]["t"] if poses else 0, "distanceM": distance,
            "defaults": spec.get("defaults")}


# --- plans in the site's frame (mover-drive.js) ---

def _site_wrap(angle):
    """An angle in (-π, π] (PS.com record-upgrade.js)."""
    turned = math.atan2(_sin(angle), _cos(angle))
    return math.pi if turned == -math.pi else turned


def _to_drive(position, yaw):
    """A ROS pose in the frame the path is made in: ROS (x, y, z) is (x, z, -y) there, and yaw 0 a quarter turn on."""
    x, y, z = position[0], position[1], position[2] if len(position) > 2 else None
    return {"x": x, "y": z, "z": 0 - y, "yaw": _site_wrap((0 if yaw is None else yaw) - math.pi / 2)}


def _from_drive(p):
    return {"position": [p["x"], 0 - p["z"], p["y"]], "yaw": _site_wrap((0 if p.get("yaw") is None else p["yaw"]) + math.pi / 2)}


def plan_drive(from_, to, spec, hover_m=0):
    """The plan of a drive from a ROS pose ``{position, yaw}`` (and ``speed``, if it is rolling) through the ROS
    targets ``[{position}]``: ``{poses: [{t, position, yaw}], durationS, corners: [{index, choice, reason}]}``.
    None for a robot that does not move (no spec).

    A target below ``hover_m`` is lifted to it: a flyer sent to a spot on the floor flies to it at its height."""
    if not spec:
        return None
    hover_m = 0 if hover_m is None else hover_m
    start = _to_drive(from_["position"], from_.get("yaw"))
    if _num(from_.get("speed")):
        start["speed"] = from_["speed"]
    # Floor targets for a flyer: lifted to its hover height
    targets = []
    for target in to or []:
        x, y, z = (list(target["position"]) + [None])[:3]
        targets.append([x, y, hover_m if z is not None and z < hover_m else z])
    points = []
    for position in targets:
        p = _to_drive(position, 0)
        points.append({"x": p["x"], "y": p["y"], "z": p["z"]})
    path = _drive_path(start, points, spec, RATE_HZ)
    last = targets[-1] if targets else None
    if len(path["poses"]) < 2 and last and last[2] is not None and abs(last[2] - from_["position"][2]) > 1e-6:
        return _vertical_plan(from_, last, spec)
    return {
        "poses": [{"t": p["t"], **_from_drive(p)} for p in path["poses"]],
        "durationS": path["durationS"],
        "corners": path["corners"],
    }


def _vertical_plan(from_, target, spec):
    """A straight climb or descent, yaw held, at the spec's top speed: the path leaves out a move with no ground in it."""
    top = spec.get("maxLinearVel")
    v = top if _num(top) and top > 0 and math.isfinite(top) else VERTICAL_FALLBACK_MPS
    x, y, z0 = from_["position"][:3]
    z1 = target[2]
    duration = abs(z1 - z0) / v
    yaw = _wrap(0 if from_.get("yaw") is None else from_["yaw"])
    poses = []
    # The index, not a t that adds up, as the poses of a path
    i = 0
    while i / RATE_HZ < duration - 1e-9:
        t = i / RATE_HZ
        poses.append({"t": t, "position": [x, y, z0 + (z1 - z0) * _div(t, duration)], "yaw": yaw})
        i += 1
    poses.append({"t": duration, "position": [x, y, z1], "yaw": yaw})
    return {"poses": poses, "durationS": duration, "corners": []}


def _still(p):
    return {"position": list(p["position"]), "yaw": p["yaw"], "forwardMps": 0, "turnRadps": 0}


def pose_at(plan, t_s):
    """The pose `t_s` seconds into a plan, between the two samples around it, held at both ends:
    ``{position, yaw, forwardMps, turnRadps}``. The speeds are those between the two samples (the turn positive
    anticlockwise seen from above), and 0 before the start and from the end on."""
    poses = plan["poses"]
    first, last = poses[0], poses[-1]
    if len(poses) < 2 or t_s < first["t"]:
        return _still(first)
    if t_s >= last["t"]:
        return _still(last)

    # Samples are evenly spaced except the last gap, which may be shorter
    step = _or(poses[1]["t"] - poses[0]["t"], 1)
    i = int(_max(0, _min(len(poses) - 2, math.floor((t_s - first["t"]) / step))))
    while i > 0 and poses[i]["t"] > t_s:
        i -= 1
    while i < len(poses) - 2 and poses[i + 1]["t"] <= t_s:
        i += 1
    a, b = poses[i], poses[i + 1]
    gap = b["t"] - a["t"]
    f = (t_s - a["t"]) / gap if gap > 0 else 0
    dyaw = _wrap(b["yaw"] - a["yaw"])
    position = [v + (b["position"][k] - v) * f for k, v in enumerate(a["position"])]
    ground = math.hypot(b["position"][0] - a["position"][0], b["position"][1] - a["position"][1])
    return {
        "position": position,
        "yaw": _wrap(a["yaw"] + dyaw * f),
        "forwardMps": ground / gap if gap > 0 else 0,
        "turnRadps": dyaw / gap if gap > 0 else 0,
    }


# --- sent by hand (the Node-RED pane's hand-drive.ts) ---

_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def _to_number(v):
    """A value as a number, as JavaScript's ``Number`` reads the ones a bundle may hold. NaN where it is none."""
    if isinstance(v, bool):
        return 1 if v else 0
    if _num(v):
        return v
    if v is None:
        return 0
    if isinstance(v, str):
        text = v.strip()
        if text == "":
            return 0
        if _NUMBER.fullmatch(text):
            return float(text)
        return {"Infinity": INF, "+Infinity": INF, "-Infinity": -INF}.get(text, NAN)
    return NAN


def hand_spec_of(bundle):
    """How a robot of this bundle goes by hand: ``{spec, defaults, hoverM}``. Driven by ``spec``, or only turned to
    face (``spec`` None). A bundle that says nothing of how it moves is driven as a ``WheeledDifferential`` on
    PS.com's default figures, and ``defaults`` says the figures are assumed."""
    data = bundle if isinstance(bundle, dict) else {}
    hover = _to_number(data["hoverHeightM"]) if "hoverHeightM" in data else NAN
    hover_m = hover if math.isfinite(hover) and hover > 0 else 0
    kind = data.get("locomotion")
    if not isinstance(kind, str) or not kind:
        # Nothing said: driven as a wheeled robot, on the figures PS.com assumes
        return {"spec": drive_spec_of({"locomotion": "WheeledDifferential", "motion": {}}), "defaults": True, "hoverM": hover_m}
    if kind not in DEFAULTS:
        return {"spec": None, "defaults": False, "hoverM": hover_m}   # Static and the like
    spec = drive_spec_of(data)
    return {"spec": spec, "defaults": bool(spec and spec.get("defaults")), "hoverM": hover_m}


def hand_go(from_, target, spec):
    """What is to be done to send a robot from ``from_`` (``{position, yaw}``) to ``target`` (ROS x, y), going as
    ``spec`` says (``hand_spec_of``):

    - ``answer``: ``{kind: 'drive' | 'face', defaults, durationS, cannot}``, what the page is answered
      (``cannot``: how many corners of the way it cannot take);
    - ``mark``: ``{target, path, defaults, cannot}``, what the page draws while it is on its way (the way through
      every fifth pose and the last; the corners it cannot take, as points);
    - ``plan``: the drive (``plan_drive``), or None;
    - ``face``: ``{from, to, durationS, position}``, the turn on the spot, or None.

    It is driven when it drives and the way has a length; else it is turned to face the point (a robot that does
    not drive, or one already there)."""
    how = spec
    if how["spec"]:
        plan = plan_drive({"position": from_["position"], "yaw": from_["yaw"]}, [{"position": [target[0], target[1], 0]}],
                          how["spec"], hover_m=how["hoverM"])
        if plan and len(plan["poses"]) >= 2:
            poses = plan["poses"]
            path = [[p["position"][0], p["position"][1]] for i, p in enumerate(poses) if i % PATH_EVERY == 0 or i == len(poses) - 1]
            # The corners it cannot take: -1 is where it sets off, else the point it was sent to
            corners = plan["corners"] if isinstance(plan.get("corners"), list) else []
            cannot = [[from_["position"][0], from_["position"][1]] if c["index"] < 0 else [target[0], target[1]]
                      for c in corners if c and c.get("choice") == "cannot"]
            return {
                "answer": {"kind": "drive", "defaults": how["defaults"], "durationS": plan["durationS"], "cannot": len(cannot)},
                "mark": {"target": target, "path": path, "defaults": how["defaults"], "cannot": cannot},
                "plan": plan,
                "face": None,
            }
    # Facing the point (a robot that does not drive, or one already there)
    dx = target[0] - from_["position"][0]
    dy = target[1] - from_["position"][1]
    to = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-9 else from_["yaw"]
    duration = abs(_wrap(to - from_["yaw"])) / FACE_RATE
    return {
        "answer": {"kind": "face", "defaults": False, "durationS": duration, "cannot": 0},
        "mark": {"target": target, "path": [], "defaults": False, "cannot": []},
        "plan": None,
        "face": {"from": from_["yaw"], "to": to, "durationS": duration, "position": list(from_["position"])},
    }


def hand_pose(run, t_s):
    """Where a robot sent by hand is `t_s` seconds after it set off: ``{position, yaw, done}``. ``run`` is what
    ``hand_go`` answered (its ``plan``, or else its ``face``)."""
    plan = run.get("plan")
    if plan:
        p = pose_at(plan, t_s)
        return {"position": p["position"], "yaw": p["yaw"], "done": t_s >= plan["durationS"]}
    face = run["face"]
    k = _min(1, t_s / face["durationS"]) if face["durationS"] > 0 else 1
    return {"position": face["position"], "yaw": face["from"] + _wrap(face["to"] - face["from"]) * k, "done": k >= 1}

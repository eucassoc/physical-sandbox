"""A robot's joints from its bundle.json, without meshes: where a chain's tip is for given joint values
(``forward``), and joint values that put the tip at a point (``solve_position``).

The same math as the Node-RED pane's ``core/kinematics.ts`` (and PS.com's drawing, robot-build.js), so the agent's
``ps_ik`` answers alike on both: each joint's child frame is origin · motion(q), the origin's rpy is
R = Rz(yaw)·Ry(pitch)·Rx(roll), a revolute or continuous joint turns about its axis by q, a prismatic one slides along
it; revolute and prismatic values are clamped to their limits; a joint with ``mimic`` takes
``multiplier · leader + offset`` (clamped to its own limits) whatever it is given.

Frames: everything is in the robot base frame, the bundle's root link (``rootLink``), the frame a device's pose
places in the site. ROS metres and radians, z up. No numpy: a chain is a few joints.
"""
from __future__ import annotations

import math

IK_DEFAULTS = {"maxIterations": 200, "tolM": 0.002, "lambda": 0.05}
MAX_STEP = 0.3  # the largest change of one joint in one step [rad or m]: big steps overshoot where the arm bends
H = 1e-6  # the finite difference of the numerical Jacobian
_IDENTITY_R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
OTHER_STARTS = [[0.25, 0.75], [0.75, 0.25], [0.1, 0.9]]  # where the later starts put each joint, as a fraction of its range


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---- 3x3 rotations (row-major) and frames (r, t) ----

def _mul3(a, b):
    return [a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j] for i in range(3) for j in range(3)]


def _apply3(r, v):
    return [r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2], r[6] * v[0] + r[7] * v[1] + r[8] * v[2]]


def _compose(a, b):
    moved = _apply3(a[0], b[1])
    return _mul3(a[0], b[0]), [a[1][0] + moved[0], a[1][1] + moved[1], a[1][2] + moved[2]]


def _from_rpy(rpy):
    cr, sr = math.cos(rpy[0]), math.sin(rpy[0])
    cp, sp = math.cos(rpy[1]), math.sin(rpy[1])
    cy, sy = math.cos(rpy[2]), math.sin(rpy[2])
    return [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
            sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
            -sp, cp * sr, cp * cr]


def _about_axis(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = 1 - c
    return [c + x * x * k, x * y * k - z * s, x * z * k + y * s,
            y * x * k + z * s, c + y * y * k, y * z * k - x * s,
            z * x * k - y * s, z * y * k + x * s, c + z * z * k]


def _quat_of(r):
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = r
    trace = m00 + m11 + m22
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1)
        q = [(m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s]
    elif m00 > m11 and m00 > m22:
        s = 2 * math.sqrt(1 + m00 - m11 - m22)
        q = [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    elif m11 > m22:
        s = 2 * math.sqrt(1 + m11 - m00 - m22)
        q = [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    else:
        s = 2 * math.sqrt(1 + m22 - m00 - m11)
        q = [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    n = math.hypot(*q)
    return [v / n for v in q]


def _vec3(v, fallback=(0.0, 0.0, 0.0)):
    return [float(v[0]), float(v[1]), float(v[2])] if isinstance(v, list) and len(v) == 3 and all(_finite(n) for n in v) else list(fallback)


def _unit_axis(joint):
    a = _vec3(joint.get("axis"), (1.0, 0.0, 0.0))
    n = math.hypot(*a)
    return [a[0] / n, a[1] / n, a[2] / n] if n > 0 else [1.0, 0.0, 0.0]


def _limited(joint) -> bool:
    return joint.get("type") in ("revolute", "prismatic") and _finite(joint.get("lower")) and _finite(joint.get("upper"))


def clamp_joint(joint, value: float) -> float:
    """A value within the joint's limits (revolute and prismatic; continuous ones turn freely)."""
    return min(joint["upper"], max(joint["lower"], value)) if _limited(joint) else value


# ---- chains ----

def chain_specs_of(bundle) -> list:
    """The bundle's chains, or its catalog profile's when the bundle has none."""
    own = bundle.get("chains") if isinstance(bundle, dict) else None
    if not (isinstance(own, list) and own):
        profile = bundle.get("profile") if isinstance(bundle, dict) else None
        own = profile.get("chains") if isinstance(profile, dict) else None
    return [c for c in own if isinstance(c, dict) and isinstance(c.get("name"), str)] if isinstance(own, list) else []


def chain_of(bundle, chain_name: str) -> dict:
    """A chain by name: ``{name, baseLink, tipLink, joints, path}`` (``path``: every joint from the root link to the
    tip link, root first). A ValueError when there is no such chain, the tip link does not hang from the root link,
    or the chain names a joint the bundle does not have."""
    specs = chain_specs_of(bundle)
    spec = next((c for c in specs if c.get("name") == chain_name), None)
    if spec is None:
        raise ValueError(f"no chain {chain_name} (chains: {', '.join(c['name'] for c in specs) or 'none'})")
    joints = bundle.get("joints") if isinstance(bundle.get("joints"), list) else []
    by_child = {j.get("child"): j for j in joints}
    path, seen, link = [], set(), spec.get("tipLink")
    while link != bundle.get("rootLink"):
        joint = by_child.get(link)
        if joint is None or link in seen:
            raise ValueError(f"chain {chain_name}: the tip link {spec.get('tipLink')} does not hang from the root link {bundle.get('rootLink')}")
        seen.add(link)
        path.insert(0, joint)
        link = joint.get("parent")
    names = spec.get("joints") if spec.get("joints") is not None else spec.get("jointNames") or []
    chain_joints = []
    for name in names:
        joint = next((j for j in joints if j.get("name") == name), None)
        if joint is None:
            raise ValueError(f"chain {chain_name}: no joint {name}")
        chain_joints.append(joint)
    return {"name": spec["name"], "baseLink": spec.get("baseLink"), "tipLink": spec.get("tipLink"), "joints": chain_joints, "path": path}


def followers_of(bundle, leaders: list) -> list:
    """The joints that follow one of ``leaders`` (mimic), anywhere in the bundle."""
    names = {j["name"] for j in leaders}
    return [j for j in bundle.get("joints") or [] if isinstance(j.get("mimic"), dict) and j["mimic"].get("joint") in names]


# ---- forward ----

def _value_of(bundle, joint, given: dict, clamp: bool) -> float:
    def own(j):
        v = given.get(j["name"])
        v = v if _finite(v) else 0
        return clamp_joint(j, v) if clamp else v
    mimic = joint.get("mimic")
    if not isinstance(mimic, dict):
        return own(joint)
    leader = next((j for j in bundle["joints"] if j.get("name") == mimic.get("joint")), None)
    lead = own(leader) if leader else 0
    multiplier = mimic.get("multiplier") if mimic.get("multiplier") is not None else 1
    offset = mimic.get("offset") if mimic.get("offset") is not None else 0
    v = lead * multiplier + offset
    return clamp_joint(joint, v) if clamp else v


def _tip_frame(bundle, chain, given: dict, clamp: bool):
    frame = (_IDENTITY_R, [0.0, 0.0, 0.0])
    for joint in chain["path"]:
        origin = joint.get("origin") if isinstance(joint.get("origin"), dict) else {}
        frame = _compose(frame, (_from_rpy(_vec3(origin.get("rpy"))), _vec3(origin.get("xyz"))))
        if joint.get("type") in ("fixed", "floating", "planar"):
            continue
        q = _value_of(bundle, joint, given, clamp)
        axis = _unit_axis(joint)
        if joint.get("type") == "prismatic":
            frame = _compose(frame, (_IDENTITY_R, [axis[0] * q, axis[1] * q, axis[2] * q]))
        else:
            frame = _compose(frame, (_about_axis(axis, q), [0.0, 0.0, 0.0]))
    return frame


def forward(bundle, chain, joints: dict | None = None) -> dict:
    """The chain's tip link in the robot base frame for these joint values (missing ones are 0): ``{xyz, quat}``
    (quat as [x, y, z, w])."""
    r, t = _tip_frame(bundle, chain, joints or {}, True)
    return {"xyz": t, "quat": _quat_of(r)}


# ---- inverse, position only ----

def _solve3(a, b):
    """x of A x = b for a 3x3 A (Cramer); None when A is singular."""
    def det(m):
        return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
    d = det(a)
    if not math.isfinite(d) or abs(d) < 1e-300:
        return None

    def column(i):
        return [b[k // 3] if k % 3 == i else v for k, v in enumerate(a)]
    return [det(column(0)) / d, det(column(1)) / d, det(column(2)) / d]


def _middle_of(joint) -> float:
    return (joint["lower"] + joint["upper"]) / 2 if _limited(joint) else 0


def solve_position(bundle, chain, target, seed: dict | None = None, max_iterations: int | None = None, tol_m: float | None = None) -> dict:
    """Joint values that put the chain's tip at ``target`` (robot base frame), position only: damped least squares
    on a numerical Jacobian, each step clamped to the joints' limits; from the seed first (the chain's joints not in
    it at the middle of their limits), then a few other starts when that does not get there, keeping the closest.
    Never raises for a target out of reach: ``{joints, errorM, reached}``."""
    if not (isinstance(target, (list, tuple)) and len(target) == 3 and all(_finite(n) for n in target)):
        raise TypeError("the target must be three finite numbers")
    max_iterations = IK_DEFAULTS["maxIterations"] if max_iterations is None else max_iterations
    tol_m = IK_DEFAULTS["tolM"] if tol_m is None else tol_m
    movers = [j for j in chain["joints"] if j.get("type") != "fixed" and not isinstance(j.get("mimic"), dict)]
    given = {name: float(v) for name, v in (seed or {}).items() if _finite(v)}
    first = dict(given)
    for j in movers:
        first[j["name"]] = clamp_joint(j, given.get(j["name"], _middle_of(j)))
    best = _descend(bundle, chain, movers, list(target), first, max_iterations, tol_m)
    for fractions in OTHER_STARTS:
        if best[1] <= tol_m:
            break
        start = dict(given)
        for i, j in enumerate(movers):
            f = fractions[i % len(fractions)]
            start[j["name"]] = j["lower"] + (j["upper"] - j["lower"]) * f if _limited(j) else (f - 0.5) * 2 * math.pi
        tried = _descend(bundle, chain, movers, list(target), start, max_iterations, tol_m)
        if tried[1] < best[1]:
            best = tried
    joints = {}
    for j in chain["joints"]:
        joints[j["name"]] = _value_of(bundle, j, best[0], True)
    for j in followers_of(bundle, chain["joints"]):
        joints[j["name"]] = _value_of(bundle, j, best[0], True)
    return {"joints": joints, "errorM": best[1], "reached": best[1] <= tol_m}


def _descend(bundle, chain, movers, target, start, max_iterations, tol_m):
    """One descent from ``start``: the closest values it passed, and their error."""
    lambda2 = IK_DEFAULTS["lambda"] ** 2

    def tip_of(v, clamp=True):
        return _tip_frame(bundle, chain, v, clamp)[1]

    values = dict(start)
    tip = tip_of(values)
    best = (dict(values), math.dist(tip, target))
    iteration = 0
    while iteration < max_iterations and best[1] > tol_m:
        iteration += 1
        # J (3 x n) by central differences, on the unclamped map
        columns = []
        for j in movers:
            plus = tip_of({**values, j["name"]: values[j["name"]] + H}, False)
            minus = tip_of({**values, j["name"]: values[j["name"]] - H}, False)
            columns.append([(plus[k] - minus[k]) / (2 * H) for k in range(3)])
        e = [target[k] - tip[k] for k in range(3)]
        # dq = J^T (J J^T + l^2 I)^-1 e over the joints free to move: one held at a limit that the step pushes further
        # out is left out and the step worked out again without it
        free = [True] * len(movers)
        steps: list = []
        for _ in range(len(movers) + 1):
            jjt = [0.0] * 9
            for i, c in enumerate(columns):
                if free[i]:
                    for r in range(3):
                        for s in range(3):
                            jjt[r * 3 + s] += c[r] * c[s]
            for r in range(3):
                jjt[r * 4] += lambda2
            y = _solve3(jjt, e)
            if y is None:
                steps = []
                break
            steps = [c[0] * y[0] + c[1] * y[1] + c[2] * y[2] if free[i] else 0 for i, c in enumerate(columns)]
            blocked = [free[i] and _limited(j) and ((values[j["name"]] <= j["lower"] and steps[i] < 0) or (values[j["name"]] >= j["upper"] and steps[i] > 0))
                       for i, j in enumerate(movers)]
            if not any(blocked):
                break
            free = [f and not b for f, b in zip(free, blocked)]
        largest = max([0.0, *(abs(s) for s in steps)])
        if not steps or not math.isfinite(largest) or largest < 1e-9:
            break  # nowhere left to go
        if largest > MAX_STEP:
            steps = [s * MAX_STEP / largest for s in steps]
        for i, j in enumerate(movers):
            values[j["name"]] = clamp_joint(j, values[j["name"]] + steps[i])
        tip = tip_of(values)
        error = math.dist(tip, target)
        if not math.isfinite(error):
            break
        if error < best[1]:
            best = (dict(values), error)
    return best


# ---- placement ----

def to_base_frame(point, placement: dict) -> list:
    """A point of the site frame in the robot base frame of a device placed at ``xyz`` and turned by ``yaw`` about z."""
    yaw = placement.get("yaw") or 0
    xyz = placement["xyz"]
    d = [point[0] - xyz[0], point[1] - xyz[1], point[2] - xyz[2]]
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]]

"""The stage's floor: where a fixed camera is from 4 floor corners clicked on its picture, and where a 3D background
(a 3DGS or a USD) stands from 4 corners clicked on it as points of the file.

It follows PS.com's ``pose-solve.js`` (with the part of ``camera-model.js`` it uses) and ``bg3d/floor-points.js``
step for step, since the page is the same one and expects the same numbers: the same algorithm, in the same order
of operations, on plain floats. It is checked with numbers produced by them (``tests/conformance/floor-solve.json``).
Nothing here is tuned; a change belongs in PS.com first.

What goes in and what comes out are the JavaScript's plain objects as dicts and lists, with its keys (``intr``,
``extr``, ``residualPx``, ``edge23M``, ``matrix``, …). Its ``null`` is ``None`` (an answer of ``None``, or
``extr``, ``residualPx`` and ``residualM`` of a refusal); a key it leaves out is left out (``reason`` of a solved
pose, ``siteCorners`` of a refused one). The world is three's (y up); a camera is ``intr`` ``{fx, fy, cx, cy, width,
height, dist}`` in pixels and ``extr`` ``{R, t}``, world→camera, R row-major (x right, y down, z forward).

The clicks are taken as checked (4 of ``{u, v}`` with numbers), as the route checks them before it asks.
"""
from __future__ import annotations

import math

MIN_POINTS = 4  # six unknowns need at least four points
OFF_PLANE_RATIO = 0.05  # a corner further than this share of the mean edge from the plane of the other three is not on the floor

_RAD = math.pi / 180
_NAN = float("nan")
_JACOBIAN_STEP = 1e-6
_LAMBDA_START, _LAMBDA_MIN, _LAMBDA_MAX = 1e-3, 1e-12, 1e12
_FOV_RANGE_DEG = (15, 120)  # the field of view a camera on site may have
_CLICK_PX = 1  # how far one click may be off, and how far that may move the field of view
_FOV_SPREAD_DEG = 5
_SLIPS = ((_CLICK_PX, 0), (0, _CLICK_PX))
_UNDISTORT_STEPS = 5
_TOGETHER_RATIO = 0.02  # two corners closer than this share of the mean edge are one
_STRAIGHT_SINE = 0.05  # a corner's turn smaller than this is a straight line


# ---- the JavaScript's arithmetic where Python's differs

def _is_number(v) -> bool:
    """A finite number, as ``typeof v === 'number' && Number.isFinite(v)`` (true and false are not numbers)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _div(a, b):
    """``a / b`` as IEEE 754 has it: a zero divisor gives an infinity or NaN, not an error."""
    try:
        return a / b
    except ZeroDivisionError:
        if math.isnan(a) or a == 0:
            return _NAN
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _hypot(*values):
    """``Math.hypot`` as V8 works it out (the largest taken out, then a compensated sum), so the last digit agrees."""
    largest = 0.0
    nan = False
    for v in values:
        a = abs(v)
        if math.isnan(a):
            nan = True
        elif a > largest:
            largest = a
    if largest == math.inf:
        return math.inf
    if nan:
        return _NAN
    if largest == 0:
        return 0.0
    total = 0.0
    compensation = 0.0
    for v in values:
        n = abs(v) / largest
        summand = n * n - compensation
        preliminary = total + summand
        compensation = (preliminary - total) - summand
        total = preliminary
    return math.sqrt(total) * largest


def _sqrt(x):
    return math.sqrt(x) if x >= 0 else _NAN


def _cos(x):
    return math.cos(x) if math.isfinite(x) else _NAN


def _sin(x):
    return math.sin(x) if math.isfinite(x) else _NAN


def _max(values):
    """``Math.max``: NaN if any of them is."""
    out = -math.inf
    for v in values:
        if math.isnan(v):
            return _NAN
        out = max(out, v)
    return out


def mm(v):
    """A length to the millimetre, as ``Math.round(v * 1000) / 1000`` (a half goes up)."""
    x = v * 1000
    if not math.isfinite(x):
        return x
    whole = math.floor(x)
    return (whole + 1 if x - whole >= 0.5 else whole) / 1000


# ---- camera-model.js: the pinhole with lens distortion

def _intrinsics_from_fov(fov_deg, width, height):
    f = _div(height / 2, math.tan((fov_deg * _RAD) / 2))
    return {"fx": f, "fy": f, "cx": width / 2, "cy": height / 2, "width": width, "height": height, "dist": [0, 0, 0, 0, 0]}


def _apply(m, v):
    return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]


def _apply_transposed(m, v):
    return [m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2], m[2] * v[0] + m[5] * v[1] + m[8] * v[2]]


def _project_point(intr, extr, world):
    """``(u, v)`` in pixels for a world point, or None when it is not in front of the camera."""
    turned = _apply(extr["R"], [world["x"], world["y"], world["z"]])
    x, y, z = (c + extr["t"][i] for i, c in enumerate(turned))
    if not z > 0:
        return None
    k1, k2, p1, p2, k3 = intr["dist"]
    a = x / z
    b = y / z
    r2 = a * a + b * b
    radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)
    yd = b * radial + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b
    return intr["cx"] + intr["fx"] * xd, intr["cy"] + intr["fy"] * yd


def _ray_through_pixel(intr, extr, u, v):
    """The ray from the camera through a pixel, distortion undone: its origin and its unit direction in the world."""
    k1, k2, p1, p2, k3 = intr["dist"]
    xd = _div(u - intr["cx"], intr["fx"])
    yd = _div(v - intr["cy"], intr["fy"])
    a = xd
    b = yd
    for _ in range(_UNDISTORT_STEPS):
        r2 = a * a + b * b
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        a, b = (_div(xd - (2 * p1 * a * b + p2 * (r2 + 2 * a * a)), radial),
                _div(yd - (p1 * (r2 + 2 * b * b) + 2 * p2 * a * b), radial))
    direction = _apply_transposed(extr["R"], [a, b, 1])
    length = _hypot(*direction)
    origin = [-c for c in _apply_transposed(extr["R"], extr["t"])]
    return origin, [_div(c, length) for c in direction]


def _floor_hit(ray, floor_y):
    """Where a ray meets the plane ``y = floor_y`` as (x, z), or None when it runs level or away from it."""
    origin, direction = ray
    s = _div(floor_y - origin[1], direction[1])
    if not math.isfinite(s) or s <= 0:
        return None
    return origin[0] + direction[0] * s, origin[2] + direction[2] * s


# ---- pose-solve.js

def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _scale(a, s):
    return [c * s for c in a]


def _normalise(a):
    return _scale(a, _div(1, _hypot(*a)))


def _mul3(a, b):
    out = [0] * 9
    for i in range(3):
        for j in range(3):
            for k in range(3):
                out[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j]
    return out


def _rodrigues(w):
    """The rotation matrix (row-major) of a rotation vector: about ``w``, by |w| radians."""
    angle = _hypot(*w)
    if angle < 1e-15:
        return [1, 0, 0, 0, 1, 0, 0, 0, 1]
    x, y, z = _scale(w, 1 / angle)
    c = _cos(angle)
    s = _sin(angle)
    v = 1 - c
    return [
        c + x * x * v, x * y * v - z * s, x * z * v + y * s,
        y * x * v + z * s, c + y * y * v, y * z * v - x * s,
        z * x * v - y * s, z * y * v + x * s, c + z * z * v,
    ]


def _solve_linear(A, b):
    """``A·x = b`` by Gaussian elimination with partial pivoting. None when A is singular (or not finite)."""
    n = len(b)
    m = [[*row, b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = col
        for r in range(col + 1, n):
            if abs(m[r][col]) > abs(m[pivot][col]):
                pivot = r
        if not abs(m[pivot][col]) > 1e-300:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for k in range(col, n + 1):
                m[r][k] -= f * m[col][k]
    x = [0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n]
        for k in range(r + 1, n):
            s -= m[r][k] * x[k]
        x[r] = s / m[r][r]
    return x if all(math.isfinite(c) for c in x) else None


def _moved(extr, delta):
    """The pose moved by ``delta``: a rotation vector (applied on the camera's side), then a translation."""
    return {"R": _mul3(_rodrigues(delta[:3]), extr["R"]), "t": [c + delta[3 + i] for i, c in enumerate(extr["t"])]}


def _residuals(intr, points, extr):
    """Pixel residuals (projected − clicked), two per point, or None when a point falls behind the camera."""
    out = []
    for world, pixel in points:
        p = _project_point(intr, extr, world)
        if p is None:
            return None
        out.append(p[0] - pixel["u"])
        out.append(p[1] - pixel["v"])
    return out


def _sum_squares(r):
    s = 0
    for x in r:
        s += x * x
    return s


def _jacobian(intr, points, extr):
    """The columns of the 2N × 6 Jacobian of the residuals, by central differences; None if a nudge loses a point."""
    columns = []
    for k in range(6):
        step = [0] * 6
        step[k] = _JACOBIAN_STEP
        plus = _residuals(intr, points, _moved(extr, step))
        minus = _residuals(intr, points, _moved(extr, [-s for s in step]))
        if plus is None or minus is None:
            return None
        columns.append([(p - minus[i]) / (2 * _JACOBIAN_STEP) for i, p in enumerate(plus)])
    return columns


def _residual_report(intr, points, extr):
    """How far the points land from where they are: the RMS in pixels, and in metres on the plane at each point's
    height (None when no clicked pixel's ray meets its plane)."""
    r = _residuals(intr, points, extr)
    residual_px = math.sqrt(_sum_squares(r) / len(points))
    squares = 0
    count = 0
    for world, pixel in points:
        hit = _floor_hit(_ray_through_pixel(intr, extr, pixel["u"], pixel["v"]), world["y"])
        if hit is None:
            continue
        squares += (hit[0] - world["x"]) * (hit[0] - world["x"]) + (hit[1] - world["z"]) * (hit[1] - world["z"])
        count += 1
    return residual_px, (math.sqrt(squares / count) if count else None)


def _refine_pose(intr, points, init_extr, max_iterations=30, tol_px=1e-3):
    """The pose that puts each of ``points`` (world, pixel) on its pixel, from a start, with the lens held: Gauss–Newton
    damped the Levenberg way on a rotation vector and a translation. ``(extr, residualPx, residualM)``, or None."""
    if len(points) < max(3, MIN_POINTS):
        return None
    extr = {"R": list(init_extr["R"]), "t": list(init_extr["t"])}
    r = _residuals(intr, points, extr)
    if r is None:
        return None
    cost = _sum_squares(r)
    lam = _LAMBDA_START
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        J = _jacobian(intr, points, extr)
        if J is None:
            break
        A = [[sum((x * b[i] for i, x in enumerate(a)), 0) for b in J] for a in J]
        g = [sum((x * r[i] for i, x in enumerate(a)), 0) for a in J]
        floor_diag = 1e-12 * _max(row[i] for i, row in enumerate(A))
        improved = False
        while lam <= _LAMBDA_MAX:
            damped = [[x + lam * (x + floor_diag) if i == j else x for j, x in enumerate(row)] for i, row in enumerate(A)]
            delta = _solve_linear(damped, [-x for x in g])
            trial = _moved(extr, delta) if delta is not None else None
            trial_r = _residuals(intr, points, trial) if trial is not None else None
            trial_cost = _sum_squares(trial_r) if trial_r is not None else math.inf
            if trial_cost < cost:
                gain = math.sqrt(cost / len(points)) - math.sqrt(trial_cost / len(points))
                extr, r, cost = trial, trial_r, trial_cost
                lam = max(lam / 10, _LAMBDA_MIN)
                improved = gain >= tol_px
                break
            lam *= 10
        if not improved:
            break
    return (extr, *_residual_report(intr, points, extr))


def _homography(plane, picture):
    """The plane→picture homography of four floor corners onto four picture points, by DLT with h33 = 1, or None."""
    A = []
    b = []
    for (a, c), (x, y) in zip(plane, picture):
        A.append([a, c, 1, 0, 0, 0, -x * a, -x * c])
        b.append(x)
        A.append([0, 0, 0, a, c, 1, -y * a, -y * c])
        b.append(y)
    h = _solve_linear(A, b)
    return [*h, 1] if h is not None else None


def _column_of(H, j):
    return [H[j], H[3 + j], H[6 + j]]


def _focal_from_homography(H):
    """The focal length (picture heights) that makes the homography's first two columns a rotation's (Zhang's two
    constraints, by least squares), or None."""
    a1, b1, c1 = _column_of(H, 0)
    a2, b2, c2 = _column_of(H, 1)
    A = [a1 * a2 + b1 * b2, a1 * a1 + b1 * b1 - a2 * a2 - b2 * b2]
    B = [c1 * c2, c1 * c1 - c2 * c2]
    w = _div(-(A[0] * B[0] + A[1] * B[1]), A[0] * A[0] + A[1] * A[1])
    return 1 / math.sqrt(w) if math.isfinite(w) and w > 0 else None


def _fov_of_focal(f):
    return (2 * math.atan(_div(0.5, f))) / _RAD


def _fov_of_quad(plane, picture):
    """The vertical field of view (degrees) of the floor clicked as ``picture``, or None."""
    H = _homography(plane, picture)
    f = _focal_from_homography(H) if H is not None else None
    return _fov_of_focal(f) if f else None


def _mean_and_plane(corners):
    mean = []
    for k in ("x", "y", "z"):
        s = 0
        for c in corners:
            s += c[k]
        mean.append(s / 4)
    return mean, [[c["x"] - mean[0], c["z"] - mean[2]] for c in corners]


def _pose_on_quad(pixels4, corners4, lens, height):
    """The pose from four floor corners with the lens in hand: the homography taken apart into a rotation and a
    translation, then refined. ``(extr, residualPx, residualM, above)``, or None."""
    mean, plane = _mean_and_plane(corners4)
    H = _homography(plane, [[_div(p["u"] - lens["cx"], height), _div(p["v"] - lens["cy"], height)] for p in pixels4])
    if H is None:
        return None
    fx = _div(lens["fx"], height)
    fy = _div(lens["fy"], height)
    g = []
    for j in range(3):
        x, y, z = _column_of(H, j)
        g.append([_div(x, fx), _div(y, fy), z])
    # g1 and g2 are R's first and third columns up to scale; the scale is positive, so the floor is in front
    s = _div(2, _hypot(*g[0]) + _hypot(*g[1]))
    c1 = _normalise(g[0])
    along = _dot(g[1], c1)
    c3 = _normalise([x - along * c1[i] for i, x in enumerate(g[1])])
    c2 = _cross(c3, c1)
    R = [c for i in range(3) for c in (c1[i], c2[i], c3[i])]
    centre = _scale(g[2], s)  # R·mean + t
    r_mean = [R[i * 3] * mean[0] + R[i * 3 + 1] * mean[1] + R[i * 3 + 2] * mean[2] for i in range(3)]
    start = {"R": R, "t": [c - r_mean[i] for i, c in enumerate(centre)]}

    refined = _refine_pose(lens, list(zip(corners4, pixels4)), start)
    if refined is None:
        return None
    extr, residual_px, residual_m = refined
    r, t = extr["R"], extr["t"]
    # the camera centre −Rᵀt: a floor clicked the other way round is only met from below
    camera_y = -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2])
    return extr, residual_px, residual_m, camera_y > mean[1]


def _mirrored_corners(corners4):
    """The corners reflected across the line through corners 1 and 2, in the floor plane."""
    a, b = corners4[0], corners4[1]
    length = _hypot(b["x"] - a["x"], b["z"] - a["z"])
    ux = _div(b["x"] - a["x"], length)
    uz = _div(b["z"] - a["z"], length)
    out = []
    for c in corners4:
        along = (c["x"] - a["x"]) * ux + (c["z"] - a["z"]) * uz
        fx = a["x"] + along * ux
        fz = a["z"] + along * uz
        out.append({"x": 2 * fx - c["x"] + 0, "y": c["y"], "z": 2 * fz - c["z"] + 0})
    return out


def _size(opts):
    width, height = opts.get("width"), opts.get("height")
    return (_NAN if width is None else width), (_NAN if height is None else height)


def _is_four(items) -> bool:
    return isinstance(items, (list, tuple)) and len(items) == 4


def _slipped(pixels4, i, du, dv):
    return [{"u": p["u"] + du, "v": p["v"] + dv} if k == i else p for k, p in enumerate(pixels4)]


def pose_from_floor_quad(pixels4, site_corners4, opts=None):
    """Where the camera is from four floor corners clicked on the picture (``pixels4``, ``{u, v}``, in the order of
    ``site_corners4``) and where those corners are (``{x, y, z}``; the floor is the plane at their mean height).

    ``opts``: ``width`` and ``height`` of the picture, ``intr`` (the lens, when it is known; else it comes from the
    corners, principal point at the centre) and ``allowMirror``.

    Solved: ``{intr, extr, residualPx, residualM, mirrored, siteCorners}`` (``residualM`` may be None; ``siteCorners``
    are the corners given, or their mirror image). None when it cannot be solved: a floor seen with too little
    perspective does not fix the lens (a field of view out of 15°–120°, or one that a one-pixel slip of a click
    moves by more than a few degrees).

    The camera has to be above the floor. Corners clicked the other way round fit only from under it: with
    ``allowMirror`` they are mirrored across the line 1→2 and solved again (``mirrored: True``); without,
    ``{intr, extr: None, residualPx: None, residualM: None, mirrored: False, reason: 'mirrored'}``.
    """
    opts = opts or {}
    if not _is_four(pixels4) or not _is_four(site_corners4):
        return None
    width, height = _size(opts)
    _, plane = _mean_and_plane(site_corners4)

    def to_picture(p):  # about the centre and in picture heights, so the DLT is well conditioned
        return [_div(p["u"] - width / 2, height), _div(p["v"] - height / 2, height)]

    lens = opts.get("intr")
    if not lens:
        fov = _fov_of_quad(plane, [to_picture(p) for p in pixels4])
        if not (fov is not None and _FOV_RANGE_DEG[0] <= fov <= _FOV_RANGE_DEG[1]):
            return None
        for i in range(4):
            for du, dv in _SLIPS:
                other = _fov_of_quad(plane, [to_picture(p) for p in _slipped(pixels4, i, du, dv)])
                if not (other is not None and abs(other - fov) <= _FOV_SPREAD_DEG):
                    return None
        lens = _intrinsics_from_fov(fov, width, height)

    def answer(solved, corners, mirrored):
        return {"intr": lens, "extr": solved[0], "residualPx": solved[1], "residualM": solved[2], "mirrored": mirrored, "siteCorners": corners}

    solved = _pose_on_quad(pixels4, site_corners4, lens, height)
    if solved is None:
        return None
    if solved[3]:
        return answer(solved, site_corners4, False)
    if not opts.get("allowMirror"):
        return {"intr": lens, "extr": None, "residualPx": None, "residualM": None, "mirrored": False, "reason": "mirrored"}
    corners = _mirrored_corners(site_corners4)
    again = _pose_on_quad(pixels4, corners, lens, height)
    return answer(again, corners, True) if again is not None and again[3] else None


def floor_from_clicks(pixels4, edge12_m, opts=None):
    """The lens and the depth of a new floor from its four clicked corners and the length of 1→2, so that the four
    clicks are never moved.

    ``opts``: ``width`` and ``height`` of the picture, ``intr`` (a known lens) and ``edge23M`` (the length of 2→3 as
    the person typed it; it is used wherever it gives a steady lens, also where the picture could tell a depth).

    ``{intr, edge23M, derived}`` (``derived``: the depth came from the picture), or ``{reason: 'depth-needed'}``
    (the picture cannot tell: ask for ``edge23M`` and call again), or None (the corners do not fix a lens, or
    ``edge12_m`` is not a length).
    """
    opts = opts or {}
    if not _is_four(pixels4) or not (_is_number(edge12_m) and edge12_m > 0):
        return None
    width, height = _size(opts)
    intr = opts.get("intr")
    edge23_m = opts.get("edge23M")
    plane = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]

    # with a lens, normalised camera coordinates; without, about the centre in picture heights
    if intr:
        def to_picture(p):
            return [_div(p["u"] - intr["cx"], intr["fx"]), _div(p["v"] - intr["cy"], intr["fy"])]
    else:
        def to_picture(p):
            return [_div(p["u"] - width / 2, height), _div(p["v"] - height / 2, height)]

    def columns(pixels):
        H = _homography(plane, [to_picture(p) for p in pixels])
        return (_column_of(H, 0), _column_of(H, 1)) if H is not None else None

    def depth_of(cols, w):
        (a1, b1, c1), (a2, b2, c2) = cols
        return _div(_hypot(a2 * _sqrt(w), b2 * _sqrt(w), c2), _hypot(a1 * _sqrt(w), b1 * _sqrt(w), c1))

    cols = columns(pixels4)
    if cols is None:
        return None

    if intr:
        ratio = depth_of(cols, 1)
        return {"intr": intr, "edge23M": edge12_m * ratio, "derived": True} if math.isfinite(ratio) and ratio > 0 else None

    def answer(w_of, derived):
        """The lens from a way of fixing 1/f², and the depth: the picture's, or the typed one as given."""
        w = w_of(cols)
        ratio = depth_of(cols, w)
        lens = _intrinsics_from_fov(_fov_of_focal(1 / math.sqrt(w)), width, height)
        if not (math.isfinite(ratio) and ratio > 0):
            return None
        return {"intr": lens, "edge23M": edge12_m * ratio if derived else edge23_m, "derived": derived}

    def steady_with(w_of):
        """A way of fixing 1/f², checked as pose_from_floor_quad checks: in range, and steady under a slipped click."""
        w = w_of(cols)
        if not (math.isfinite(w) and w > 0):
            return False
        fov = _fov_of_focal(1 / math.sqrt(w))
        if not _FOV_RANGE_DEG[0] <= fov <= _FOV_RANGE_DEG[1]:
            return False
        for i in range(4):
            for du, dv in _SLIPS:
                slipped = columns(_slipped(pixels4, i, du, dv))
                other = w_of(slipped) if slipped is not None else None
                if not (other is not None and math.isfinite(other) and other > 0
                        and abs(_fov_of_focal(1 / math.sqrt(other)) - fov) <= _FOV_SPREAD_DEG):
                    return False
        return True

    # a typed depth sets the columns' lengths in ratio; it is the person's word, so it comes first
    typed = _is_number(edge23_m) and edge23_m > 0
    ratio23 = edge23_m / edge12_m if typed else 1
    k2 = ratio23 * ratio23 if typed else 1

    def by_depth(cs):
        (a1, b1, c1), (a2, b2, c2) = cs
        return _div(_div(c2 * c2, k2) - c1 * c1, (a1 * a1 + b1 * b1) - _div(a2 * a2 + b2 * b2, k2))

    if typed and steady_with(by_depth):
        return answer(by_depth, False)

    def by_orthogonality(cs):  # from the picture alone: the two columns are orthogonal
        (a1, b1, c1), (a2, b2, c2) = cs
        return _div(-(c1 * c2), a1 * a2 + b1 * b2)

    if steady_with(by_orthogonality):
        return answer(by_orthogonality, True)

    # the picture cannot tell, and no depth was typed: ask for it. Typed and still no lens: None
    return None if typed else {"reason": "depth-needed"}


def floor_scale_from_edge(pixels4, edge12_m, edge23_m):
    """Site corners for a new floor: a rectangle with corner 1 at the origin, 1→2 ``edge12_m`` long along +x and
    2→3 ``edge23_m`` long along +z (y = 0). ``pixels4`` is not looked at (the order of the corners is the clicks')."""
    return [
        {"x": 0, "y": 0, "z": 0},
        {"x": edge12_m, "y": 0, "z": 0},
        {"x": edge12_m, "y": 0, "z": edge23_m},
        {"x": 0, "y": 0, "z": edge23_m},
    ]


# ---- bg3d/floor-points.js

def _sub(a, b):
    return {"x": a["x"] - b["x"], "y": a["y"] - b["y"], "z": a["z"] - b["z"]}


def _add(a, b):
    return {"x": a["x"] + b["x"], "y": a["y"] + b["y"], "z": a["z"] + b["z"]}


def _times(a, k):
    return {"x": a["x"] * k, "y": a["y"] * k, "z": a["z"] * k}


def _dot3(a, b):
    return a["x"] * b["x"] + a["y"] * b["y"] + a["z"] * b["z"]


def _cross3(a, b):
    return {"x": a["y"] * b["z"] - a["z"] * b["y"], "y": a["z"] * b["x"] - a["x"] * b["z"], "z": a["x"] * b["y"] - a["y"] * b["x"]}


def _length(a):
    return _hypot(a["x"], a["y"], a["z"])


def _unit(a):
    return _times(a, _div(1, _length(a)))


def _is_point(p) -> bool:
    return isinstance(p, dict) and all(_is_number(p.get(k)) for k in ("x", "y", "z"))


def _is_length(v) -> bool:
    return _is_number(v) and v > 0


def _is_given(v) -> bool:
    """What the JavaScript takes as given: an empty dict or list is, None, False, 0 and "" are not."""
    return isinstance(v, (dict, list, tuple)) or bool(v)


def _xyz(p):
    return {"x": p["x"], "y": p["y"], "z": p["z"]}


def floor_from_points(points, edges_m, opts=None):
    """The site's floor from 4 clicked points of a 3D background's file (corners 1 to 4, ``{x, y, z}`` in the file's
    own space), the lengths of edges 1→2 and 2→3 in metres, and ``opts['eye']``, where the clicks were made from
    (in the file's coordinates). Up is the side the eye looks from, the corners running clockwise as it sees them;
    the scale is edge 1→2 over the clicked 1→2, and 2→3 is measured with it (the length typed for it is not used).

    With ``opts['known']`` (an opened record's floor, ``{corners, edgesM}`` in the site's coordinates) the points
    are fitted to its corners instead, its lengths are kept, and ``edges_m`` is not looked at.

    ``{matrix, corners, edgesM}``: ``matrix`` takes the file's coordinates to the site's (16 numbers, column-major,
    as three.js keeps them), corner 1 at the origin, 1→2 along +x and the floor on y = 0.
    Refused, as ``{refused: …}``: ``bad`` (a length or a point that is not one), ``notPlane`` (two corners together,
    three in a line, or one off the plane), ``mirrored`` (anticlockwise as the eye sees them), ``reversed`` (the
    other way round from the known floor's corners).
    """
    eye = opts.get("eye") if isinstance(opts, dict) else None
    if not _is_four(points) or not all(_is_point(q) for q in points) or not _is_point(eye):
        return {"refused": "bad"}
    known = opts.get("known")
    has_known = _is_given(known)
    if has_known and not (isinstance(known, dict) and _is_four(known.get("corners")) and all(_is_point(q) for q in known["corners"])):
        return {"refused": "bad"}
    if not has_known and not (isinstance(edges_m, (list, tuple)) and len(edges_m) == 2 and all(_is_length(e) for e in edges_m)):
        return {"refused": "bad"}
    p = [_xyz(q) for q in points]

    # the plane: through the centre, its normal by Newell's sum (it points to the side that sees the corners anticlockwise)
    edges = [_sub(p[(i + 1) % 4], a) for i, a in enumerate(p)]
    total = 0
    for e in edges:
        total += _length(e)
    mean_edge = total / 4
    if not mean_edge > 0:
        return {"refused": "notPlane"}
    for i in range(4):
        for j in range(i + 1, 4):
            if _length(_sub(p[i], p[j])) < _TOGETHER_RATIO * mean_edge:
                return {"refused": "notPlane"}
    for i in range(4):
        a, b = edges[(i + 3) % 4], edges[i]
        if _div(_length(_cross3(a, b)), _length(a) * _length(b)) < _STRAIGHT_SINE:
            return {"refused": "notPlane"}
    newell = {"x": 0, "y": 0, "z": 0}
    for i in range(4):
        newell = _add(newell, _cross3(p[i], p[(i + 1) % 4]))
    if not _length(newell) > 0:
        return {"refused": "notPlane"}
    normal = _unit(newell)
    centre = _times(_add(_add(_add(p[0], p[1]), p[2]), p[3]), 1 / 4)
    # each corner against the plane of the other three: a corner pushed off moves by all of its slip there
    for i in range(4):
        a, b, c = p[(i + 1) % 4], p[(i + 2) % 4], p[(i + 3) % 4]
        n = _cross3(_sub(b, a), _sub(c, a))
        if abs(_dot3(_sub(p[i], a), _unit(n))) > OFF_PLANE_RATIO * mean_edge:
            return {"refused": "notPlane"}
    # clockwise as the eye sees them: the eye is on the side the normal points away from. Up is there
    if _dot3(_sub(eye, centre), normal) >= 0:
        return {"refused": "mirrored"}
    up = _times(normal, -1)

    # the corners on the plane, and the frame of the file's floor: origin corner 1, x along 1→2
    on_plane = [_sub(q, _times(up, _dot3(_sub(q, centre), up))) for q in p]
    x_axis = _unit(_sub(on_plane[1], on_plane[0]))
    z_axis = _cross3(x_axis, up)

    def local(q):  # a file point in the file floor's own frame: x along 1→2, y up, z towards corner 4
        d = _sub(q, on_plane[0])
        return {"x": _dot3(d, x_axis), "y": _dot3(d, up), "z": _dot3(d, z_axis)}

    flat = [local(q) for q in on_plane]
    # file → site, as: site = s · R · (file − origin) + t, with R the rows (rx, ry, rz)
    if not has_known:
        s = _div(edges_m[0], flat[1]["x"])
        rx, ry, rz = x_axis, up, z_axis
        t = {"x": 0, "y": 0, "z": 0}
    else:
        # a 2D fit of the floor's corners (x, z) to the known corners (x, z), with a scale and no mirror
        target = known["corners"]
        cf = {"x": 0, "y": 0, "z": 0}
        for q in flat:
            cf = {"x": cf["x"] + q["x"] / 4, "y": 0, "z": cf["z"] + q["z"] / 4}
        ct = {"x": 0, "y": 0, "z": 0}
        for q in target:
            ct = {"x": ct["x"] + q["x"] / 4, "y": ct["y"] + q["y"] / 4, "z": ct["z"] + q["z"] / 4}
        sxx = sxz = szx = szz = norm = 0
        for i, q in enumerate(flat):
            ax, az = q["x"] - cf["x"], q["z"] - cf["z"]
            bx, bz = target[i]["x"] - ct["x"], target[i]["z"] - ct["z"]
            sxx += ax * bx
            sxz += ax * bz
            szx += az * bx
            szz += az * bz
            norm += ax * ax + az * az
        # the best turn without a mirror, and with one: the mirror fitting better is the other order
        proper = _hypot(sxx + szz, sxz - szx)
        mirror = _hypot(sxx - szz, sxz + szx)
        if mirror > proper:
            return {"refused": "reversed"}
        angle = math.atan2(sxz - szx, sxx + szz)
        s = _div(proper, norm)
        c, sn = _cos(angle), _sin(angle)
        # local (x, z) turned by angle, then moved onto the known centre
        rx = _sub(_times(x_axis, c), _times(z_axis, sn))
        rz = _add(_times(x_axis, sn), _times(z_axis, c))
        ry = up
        cf_file = _add(on_plane[0], _add(_times(x_axis, cf["x"]), _times(z_axis, cf["z"])))
        shift = _sub(on_plane[0], cf_file)
        t = _add(ct, {"x": s * _dot3(rx, shift), "y": s * _dot3(ry, shift), "z": s * _dot3(rz, shift)})
    o = on_plane[0]
    translation = [(t["x"], t["y"], t["z"])[i] - s * _dot3(r, o) for i, r in enumerate((rx, ry, rz))]
    # column-major (three.js Matrix4.elements)
    matrix = [
        s * rx["x"], s * ry["x"], s * rz["x"], 0,
        s * rx["y"], s * ry["y"], s * rz["y"], 0,
        s * rx["z"], s * ry["z"], s * rz["z"], 0,
        translation[0], translation[1], translation[2], 1,
    ]
    if has_known:
        return {"matrix": matrix, "corners": [_xyz(q) for q in known["corners"]], "edgesM": [known["edgesM"][0], known["edgesM"][1]]}

    def to_site(q):
        return {
            "x": matrix[0] * q["x"] + matrix[4] * q["y"] + matrix[8] * q["z"] + matrix[12],
            "y": matrix[1] * q["x"] + matrix[5] * q["y"] + matrix[9] * q["z"] + matrix[13],
            "z": matrix[2] * q["x"] + matrix[6] * q["y"] + matrix[10] * q["z"] + matrix[14],
        }

    corners = [{"x": 0, "y": 0, "z": 0} if i == 0 else {"x": q["x"], "y": 0, "z": q["z"]} for i, q in enumerate(to_site(q) for q in on_plane)]
    return {"matrix": matrix, "corners": corners, "edgesM": [edges_m[0], mm(_length(_sub(corners[2], corners[1])))]}

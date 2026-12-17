"""What a catalog item looks like from outside, for PS.com's lists (2026-12-14): its outside size at
the starting pose in mm (``sizeMm`` in the manifest: length along x, width along y, height up z), and
a small picture of it (``thumbnail.png``, 256 x 256).

Both are worked out from the URDF the push already has (a machine's own, or the one an object is
wrapped in), loaded by MuJoCo as psbx loads any machine, at the joints' zero. A URDF MuJoCo cannot
load (its meshes are GLB, which MuJoCo does not read) is measured and drawn from its display bundle
instead: the same shapes the catalog shows. The picture is drawn
with matplotlib, with no window and no GPU: flat grey faces seen from the front left and above.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

THUMBNAIL_PX = 256
# Enough faces to show the shape; a 300k-face humanoid is thinned to this many
_MAX_FACES = 12000


@dataclass
class Look:
    size_mm: dict | None
    thumbnail: bytes | None
    problems: list[str] = field(default_factory=list)


def _posed(urdf: Path):
    import mujoco

    from .machine import _prepare

    model = mujoco.MjModel.from_xml_path(str(_prepare(Path(urdf))))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return model, data


def _box_corners(center: np.ndarray, half: np.ndarray) -> np.ndarray:
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return center + signs * half


# The 12 triangles of a box, over the corners in _box_corners' order
_BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                       [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def _geoms(model, data):
    """Each geom's points in the world and its triangles: a mesh's own, else its bounding box."""
    import mujoco

    for g in range(model.ngeom):
        rot = data.geom_xmat[g].reshape(3, 3)
        pos = data.geom_xpos[g]
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and model.geom_dataid[g] >= 0:
            m = int(model.geom_dataid[g])
            va, vn = int(model.mesh_vertadr[m]), int(model.mesh_vertnum[m])
            fa, fn = int(model.mesh_faceadr[m]), int(model.mesh_facenum[m])
            verts = model.mesh_vert[va:va + vn] @ rot.T + pos
            faces = model.mesh_face[fa:fa + fn]
        elif int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        else:
            aabb = model.geom_aabb[g]
            verts = _box_corners(aabb[:3], aabb[3:]) @ rot.T + pos
            faces = _BOX_FACES
        yield verts, faces


def _shapes(urdf: Path) -> list:
    """(corners, triangles) of everything drawn at the starting pose: MuJoCo's reading, else the bundle's."""
    try:
        model, data = _posed(urdf)
    except Exception:  # noqa: BLE001 - MuJoCo reads no GLB; whatever else is wrong, the bundle says it too
        from .bundle import shapes_at_rest

        return shapes_at_rest(Path(urdf))
    return list(_geoms(model, data))


def size_m(urdf: Path) -> tuple[float, float, float] | None:
    """The outside size at the starting pose in metres (length x, width y, height z); None with nothing to
    measure."""
    points = [v for v, _ in _shapes(urdf) if len(v)]
    if not points:
        return None
    allp = np.concatenate(points)
    span = allp.max(0) - allp.min(0)
    return None if float(span.min()) <= 0 else tuple(float(s) for s in span)


def size_mm(urdf: Path) -> dict | None:
    """The outside size at the starting pose, in whole mm; None when there is nothing to measure."""
    span = size_m(urdf)
    if span is None:
        return None
    # Whole mm, and at least 1: something too thin to measure is still there
    mm = [max(1, int(round(float(s) * 1000))) for s in span]
    return {"length": mm[0], "width": mm[1], "height": mm[2]}


def thumbnail_png(urdf: Path, px: int = THUMBNAIL_PX) -> bytes:
    """A px x px PNG of the item at its starting pose. The same bytes each time for the same item."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    parts = [(v, f) for v, f in _shapes(urdf) if len(f)]
    if not parts:
        raise ValueError("there is no shape to draw")
    total = sum(len(f) for _, f in parts)
    if total > _MAX_FACES:
        # Each mesh simplified by the same share, so a big shape keeps its outline without holes
        parts = [_simplified(v, f, _MAX_FACES / total) for v, f in parts]
    tris = np.concatenate([v[f] for v, f in parts if len(f)])
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    mid, span = (lo + hi) / 2, np.maximum(hi - lo, 1e-3)

    # Flat shading from one light above the front left: faces turned to it are lighter
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    light = np.array([-0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.6 * np.abs(normals @ light)
    colours = np.stack([shade * 0.55, shade * 0.58, shade * 0.63, np.ones_like(shade)], axis=1)

    fig = plt.figure(figsize=(px / 100, px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.add_collection3d(Poly3DCollection(tris, facecolors=colours, edgecolors="none"))
    for setter, c, w in ((ax.set_xlim, mid[0], span[0]), (ax.set_ylim, mid[1], span[1]), (ax.set_zlim, mid[2], span[2])):
        setter(c - w / 2, c + w / 2)
    # True proportions, drawn large in the square
    ax.set_box_aspect(tuple(span / span.max()), zoom=1.0)
    ax.view_init(elev=22, azim=-55)
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=100, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    return out.getvalue()


def _simplified(verts: np.ndarray, faces: np.ndarray, keep: float):
    """A mesh with about ``keep`` of its faces (fast-simplification); a small one as it is."""
    if len(faces) < 200 or keep >= 1:
        return verts, faces
    import fast_simplification

    v, f = fast_simplification.simplify(np.asarray(verts, np.float32), np.asarray(faces, np.int64),
                                        target_reduction=float(min(0.98, 1 - keep)))
    return np.asarray(v, float), np.asarray(f, np.int64)


def look_of(urdf: Path) -> Look:
    """Both, each on its own: a part that cannot be worked out is None, and why is in ``problems``."""
    look = Look(size_mm=None, thumbnail=None)
    try:
        look.size_mm = size_mm(urdf)
    except Exception as e:  # noqa: BLE001 - a size is a help, never a reason to stop a push
        look.problems.append(f"no size: {e}")
    try:
        look.thumbnail = thumbnail_png(urdf)
    except Exception as e:  # noqa: BLE001 - as above
        look.problems.append(f"no thumbnail: {e}")
    return look

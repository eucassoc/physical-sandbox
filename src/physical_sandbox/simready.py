"""NVIDIA SimReady assets as Physical Sandbox objects: a USD folder in, a GLB with its ``object.json`` out.

A SimReady item is a folder: one root USD that pulls in layers for the shape, the materials and the physics, its
pictures, and ``.metadata/`` with its licence. ``convert`` reads the composed stage with OpenUSD (the ``[usd]``
extra) and writes an object folder ``psbx machine check`` and ``psbx push`` take as they are:

- ``<name>.glb``: the drawn meshes at their authored pose, one part a look (a colour, or a colour picture), thinned;
- ``collision/NN.stl``: the colliding meshes as convex pieces;
- ``object.json``: names, licence and who to credit, and the mass, centre of mass, friction and restitution.

What a USD has and an object has not is said in the item's ``notes``, never dropped in silence: joints (the
moving parts are one piece here), roughness/metal/normal pictures, hollows inside one convex piece.

``import_items`` does many of them, thousands if need be: what is already converted from the same source is
skipped, one that fails is reported and does not stop the rest, and downloads are of what the conversion reads.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ._atomic import write_text_atomic
from .errors import InputError
from .machine import inside

DATASET = "nvidia/simready-assets"
LICENSE = "CC-BY-4.0"  # the only one converted: another is a person's decision
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
CONVERTER = 1  # raised when the same source would come out differently: earlier results are then made again
MAX_FACES = 60_000  # for the whole object; no part is over bundle.MAX_FACES, so a push does not thin it again
MAX_PIECES = 64
DEFAULT_CATEGORY = "fixture"
FILL = "<fill>"
_UDIM = "<UDIM>"
_MIN_THICKNESS = 0.002  # a flat sheet collides as a plate this thick (metres)
_SPECKS = (0.02, 0.05, 0.1, 0.2)  # a loose bit smaller than this share of the whole does not collide on its own


@dataclass
class Converted:
    item: str
    status: str  # done, skipped, failed
    folder: Path | None = None
    reason: str = ""  # why it failed
    notes: list[str] = field(default_factory=list)
    facts: dict = field(default_factory=dict)  # size, mass, triangles, pieces ... for the report


def _pxr():
    try:
        from pxr import Usd  # noqa: F401
    except ImportError:
        raise InputError("reading a USD needs OpenUSD: pip install 'physical-sandbox[usd]'") from None


# ---- the folder ----

def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def root_usd(folder: Path) -> Path:
    """The item's root USD: the one its metadata names, else the only ``.usd`` of ``simready_usd/`` or the folder."""
    folder = Path(folder)
    entries = _json(folder / ".metadata" / "com.nvidia.simready.root_usds.json").get("entries")
    if isinstance(entries, list) and entries and isinstance(entries[0], str):
        path = inside(folder, folder / entries[0], f"{folder.name}: root USD {entries[0]!r}")
        if path.is_file():
            return path
        raise InputError(f"{folder.name}: its root USD {entries[0]} is not in the folder")
    for where in (folder / "simready_usd", folder):
        found = sorted(p for p in where.glob("*.usd*") if p.is_file()) if where.is_dir() else []
        if len(found) == 1:
            return found[0]
        if found:
            raise InputError(f"{folder.name}: {len(found)} USD files in {where.name}/ and nothing says which is the root")
    raise InputError(f"{folder.name}: no USD in it")


def licence_of(folder: Path) -> str:
    """``CC-BY-4.0`` when both the package file and the licence text say so; InputError otherwise."""
    said = _json(folder / "com.nvidia.simready.packaging.json").get("license")
    if said != LICENSE:
        raise InputError(f"licence: the package says {said!r}, not {LICENSE}; it is not converted")
    text = folder / ".metadata" / "LICENSE.txt"
    if not text.is_file():
        raise InputError("licence: there is no .metadata/LICENSE.txt; it is not converted")
    head = " ".join(text.read_text(encoding="utf-8", errors="replace")[:400].split())
    if not head.startswith("Attribution 4.0 International"):
        raise InputError(f"licence: LICENSE.txt is not the text of {LICENSE} (it begins {head[:60]!r}); it is not converted")
    return LICENSE


def catalog_name(item: str) -> str:
    """The item's name as a catalog name (2-39 of a-z 0-9 -). A longer one is cut, with four characters of its hash
    so that two long names do not become one."""
    name = re.sub(r"[^a-z0-9]+", "-", item.lower()).strip("-")
    if len(name) > 39:
        name = name[:34].strip("-") + "-" + hashlib.sha256(item.encode()).hexdigest()[:4]
    return name if len(name) >= 2 else "item"


def _spoken(item: str) -> str:
    """``vehicle_forkLift_blue_c01`` -> ``Vehicle fork lift blue c01``."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", item.replace("_", " ")).lower()
    return words[:1].upper() + words[1:]


# ---- reading the stage ----

@dataclass
class _Look:
    colour: tuple = (0.75, 0.75, 0.75)  # sRGB, 0..1
    opacity: float = 1.0
    picture: Path | None = None  # with <UDIM> in its name: one picture for each whole step of the coordinates
    alpha: bool = False  # the picture's own alpha is what can be seen through
    tint: tuple | None = None  # the picture times this
    uv: str = "st"
    uv_scale: tuple = (1.0, 1.0)
    uv_turn: float = 0.0
    uv_shift: tuple = (0.0, 0.0)

    def key(self) -> tuple:
        if self.picture is not None:
            return (1, str(self.picture), self.alpha, self.tint, round(self.opacity, 3))
        return (2 if self.opacity < 1 else 0, *(round(c, 3) for c in self.colour), round(self.opacity, 2))


def _srgb(linear) -> tuple:
    """A USD colour (linear light) as the sRGB a hex colour is written in, which is how the page draws it."""
    out = []
    for c in list(linear)[:3]:
        c = min(max(float(c), 0.0), 1.0)
        out.append(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)
    return tuple(out)


def _open(path: Path, folder: Path):
    """The stage with a physics variant on (SimReady keeps PhysX, Newton and MuJoCo apart; one is enough)."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise InputError(f"{path.name}: OpenUSD cannot open it")
    root = stage.GetDefaultPrim()
    if not root:
        raise InputError(f"{path.name}: it names no default prim")
    for layer in stage.GetUsedLayers():
        if layer.realPath:
            inside(folder, Path(layer.realPath), f"{path.name}: layer {Path(layer.realPath).name!r}")
    sets = root.GetVariantSets()
    engines = [n for n in ("PhysX", "Newton", "MuJoCo") if n in sets.GetNames()]
    if engines and not any(sets.GetVariantSet(n).GetVariantSelection() == "Enabled" for n in engines):
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            sets.GetVariantSet(engines[0]).SetVariantSelection("Enabled")
    return stage, root


def _to_ros(stage) -> np.ndarray:
    """A 4x4 (row vectors, as USD writes them) from the stage's units and up axis to metres, Z up."""
    from pxr import UsdGeom

    m = np.eye(4)
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
        m[:3, :3] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]  # (x, y, z) -> (x, -z, y)
    m[:3, :3] *= float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    return m


def _source(shader, name: str):
    """What feeds a shader's input: (the shader connected to it, that shader's output name), or (None, None)."""
    from pxr import UsdShade

    port = shader.GetInput(name)
    if not port:
        return None, None
    for attr in port.GetValueProducingAttributes():
        prim = UsdShade.Shader(attr.GetPrim())
        if prim and UsdShade.Utils.GetType(attr.GetName()) == UsdShade.AttributeType.Output:
            return prim, attr.GetName().split(":")[-1]
    return None, None


def _value(shader, name: str, default=None):
    port = shader.GetInput(name) if shader else None
    if not port:
        return default
    for attr in port.GetValueProducingAttributes():
        value = attr.Get()
        if value is not None:
            return value
    return default


def _picture_of(shader, name: str, folder: Path, missing: set) -> Path | None:
    """The picture file a shader's input names, kept inside ``folder``. One that is not there (not downloaded) goes
    to ``missing``, as the absolute path it stands for."""
    from pxr import Sdf

    port = shader.GetInput(name) if shader else None
    for attr in port.GetValueProducingAttributes() if port else []:
        asset = attr.Get()
        if not isinstance(asset, Sdf.AssetPath) or not asset.path:
            continue
        path = asset.resolvedPath
        if not path:  # relative to the layer that says it
            layer = next((spec.layer for spec in attr.GetPropertyStack() if spec.default is not None), None)
            path = Sdf.ComputeAssetPathRelativeToLayer(layer, asset.path) if layer else ""
        if not path or not Path(path).is_absolute():
            return None  # a picture of a library that is not in the folder
        path = inside(folder, Path(path), f"picture {asset.path!r}")
        if path.is_file() or (_UDIM in path.name and any(path.parent.glob(path.name.replace(_UDIM, "[0-9]" * 4)))):
            return path
        missing.add(str(path))
        return None
    return None


def _preview_look(shader, folder: Path, missing: set) -> _Look:
    look = _Look()
    tex, _ = _source(shader, "diffuseColor")
    if tex is not None and tex.GetIdAttr().Get() == "UsdUVTexture":
        look.picture = _picture_of(tex, "file", folder, missing)
        scale = _value(tex, "scale")
        if scale is not None and any(abs(float(c) - 1) > 1e-3 for c in list(scale)[:3]):
            look.tint = tuple(round(float(c), 4) for c in list(scale)[:3])
        if look.picture is None:
            fallback = _value(tex, "fallback")
            if fallback is not None:
                look.colour = _srgb(fallback)
        place, _ = _source(tex, "st")
        if place is not None and place.GetIdAttr().Get() == "UsdTransform2d":
            look.uv_scale = tuple(float(v) for v in _value(place, "scale", (1, 1)))
            look.uv_turn = float(_value(place, "rotation", 0.0))
            look.uv_shift = tuple(float(v) for v in _value(place, "translation", (0, 0)))
            place, _ = _source(place, "in")
        if place is not None and (place.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
            look.uv = str(_value(place, "varname", "st") or "st")
    else:
        colour = _value(shader, "diffuseColor")
        if colour is not None:
            look.colour = _srgb(colour)
    seen, output = _source(shader, "opacity")
    if seen is not None:
        look.alpha = output == "a" and tex is not None and seen.GetPrim() == tex.GetPrim()
    else:
        look.opacity = min(max(float(_value(shader, "opacity", 1.0)), 0.0), 1.0)
    return look


def _mdl_look(shader, folder: Path, missing: set) -> _Look | None:
    """The look of NVIDIA's OmniPBR and OmniGlass by their input names; None for another MDL, or when it says
    neither a picture nor a colour."""
    kind = str(shader.GetPrim().GetAttribute("info:mdl:sourceAsset:subIdentifier").Get() or "")
    if not kind.startswith(("OmniPBR", "OmniGlass")):
        return None
    look = _Look()
    named = _value(shader, "diffuse_texture")
    if named is not None and named.path:
        look.picture = _picture_of(shader, "diffuse_texture", folder, missing)
        tint = _value(shader, "diffuse_tint")
        if tint is not None and any(abs(float(c) - 1) > 1e-3 for c in tint):
            look.tint = tuple(round(float(c), 4) for c in tint)
        look.uv_scale = tuple(float(v) for v in _value(shader, "texture_scale", (1, 1)))
        look.uv_turn = float(_value(shader, "texture_rotate", 0.0) or 0.0)
        look.uv_shift = tuple(float(v) for v in _value(shader, "texture_translate", (0, 0)))
    else:
        colour = _value(shader, "glass_color" if kind.startswith("OmniGlass") else "diffuse_color_constant")
        if colour is None and not kind.startswith("OmniGlass"):
            return None
        look.colour = _srgb(colour if colour is not None else (1, 1, 1))
    if _value(shader, "enable_opacity", False):
        look.opacity = min(max(float(_value(shader, "opacity_constant", 1.0)), 0.0), 1.0)
    if kind.startswith("OmniGlass"):
        look.opacity = 0.35  # the page has no glass: a colour that is mostly seen through
    return look


def _look_of(material, folder: Path, missing: set) -> _Look | None:
    """What a material looks like. SimReady gives each twice, for MDL and as a UsdPreviewSurface; where they differ
    the MDL one is what its own pictures show (a forklift "blue" in MDL is orange in the other)."""
    if not material:
        return None

    def source(context=None):
        found = material.ComputeSurfaceSource(context) if context else material.ComputeSurfaceSource()
        return found[0] if isinstance(found, tuple) else found

    shader = source("mdl")
    look = _mdl_look(shader, folder, missing) if shader else None
    if look is None:
        shader = source()
        if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
            look = _preview_look(shader, folder, missing)
    return look


def _revolved(profile, segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """A solid of revolution about Z from (radius, z) pairs going up, closed at both ends."""
    turn = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    rings = np.array([[(r * math.cos(a), r * math.sin(a), z) for a in turn] for r, z in profile])
    points = np.vstack([rings.reshape(-1, 3), [[0, 0, profile[0][1]], [0, 0, profile[-1][1]]]])
    foot, top, faces = len(points) - 2, len(points) - 1, []
    last = (len(profile) - 1) * segments
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((foot, j, i))
        faces.append((top, last + i, last + j))
        for k in range(len(profile) - 1):
            a, b, c, d = k * segments + i, k * segments + j, (k + 1) * segments + j, (k + 1) * segments + i
            faces += [(a, b, c), (a, c, d)]
    return points, np.array(faces, np.int64)


_CUBE = (np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]),
         np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
                   [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64))


def _round_shape(prim) -> tuple[np.ndarray, np.ndarray] | None:
    """A cube, sphere, cylinder, cone or capsule prim as triangles, in the prim's own frame."""
    from pxr import UsdGeom

    kind = prim.GetTypeName()
    if kind == "Cube":
        return _CUBE[0] * float(UsdGeom.Cube(prim).GetSizeAttr().Get()), _CUBE[1]
    if kind == "Sphere":
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        return _revolved([(r * math.sin(a), -r * math.cos(a)) for a in np.linspace(0, math.pi, 13)])
    if kind not in ("Cylinder", "Cone", "Capsule"):
        return None
    shape = getattr(UsdGeom, kind)(prim)
    r, h = float(shape.GetRadiusAttr().Get()), float(shape.GetHeightAttr().Get())
    if kind == "Cylinder":
        profile = [(r, -h / 2), (r, h / 2)]
    elif kind == "Cone":
        profile = [(r, -h / 2), (0.0, h / 2)]
    else:
        low = np.linspace(0, math.pi / 2, 7)
        profile = [(r * math.sin(a), -h / 2 - r * math.cos(a)) for a in low]
        profile += [(r * math.cos(a), h / 2 + r * math.sin(a)) for a in low]
    points, faces = _revolved(profile)
    axis = shape.GetAxisAttr().Get()
    if axis == "X":
        points = points[:, [2, 0, 1]]
    elif axis == "Y":
        points = points[:, [1, 2, 0]]
    return points, faces


@dataclass
class _Shape:
    """One prim as triangles in the PS frame (metres, Z up)."""
    path: str
    points: np.ndarray
    corners: np.ndarray  # (F, 3) indices into points
    face: np.ndarray  # each triangle's face in the file
    order: np.ndarray  # (F, 3) each corner's place among the file's face corners
    flipped: bool
    double_sided: bool = False


def _shape(prim, matrix: np.ndarray) -> _Shape | None:
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points, counts, index = (mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(),
                                 mesh.GetFaceVertexIndicesAttr().Get())
        if not points or not counts or not index:
            return None
        points, counts, index = np.asarray(points, float), np.asarray(counts, np.int64), np.asarray(index, np.int64)
        if counts.sum() != len(index) or len(index) and (index.min() < 0 or index.max() >= len(points)):
            raise InputError(f"{prim.GetPath()}: its faces do not match its points")
        start = np.cumsum(counts) - counts
        fans = np.maximum(counts - 2, 0)  # each face as a fan of triangles from its first corner
        face = np.repeat(np.arange(len(counts)), fans)
        step = np.arange(len(face)) - np.repeat(np.cumsum(fans) - fans, fans)
        order = np.stack([start[face], start[face] + step + 1, start[face] + step + 2], axis=1)
        corners = index[order]
        flipped = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        double = bool(mesh.GetDoubleSidedAttr().Get())
    else:
        made = _round_shape(prim)
        if made is None:
            return None
        points, corners = made
        face, order, flipped, double = np.arange(len(corners)), np.arange(3 * len(corners)).reshape(-1, 3), False, False
    if flipped != (np.linalg.det(matrix[:3, :3]) < 0):  # one mirror turns the faces round, two leave them
        corners, order = corners[:, [0, 2, 1]], order[:, [0, 2, 1]]
    return _Shape(str(prim.GetPath()), points @ matrix[:3, :3] + matrix[3, :3], corners, face, order, flipped, double)


def _uvs(prim, shape: _Shape, look: _Look) -> np.ndarray | None:
    """The picture coordinates of every triangle corner, (F, 3, 2); None when the prim has none."""
    from pxr import UsdGeom

    api = UsdGeom.PrimvarsAPI(prim)
    var = api.FindPrimvarWithInheritance(look.uv)
    if not var or not var.HasValue():
        var = next((v for v in api.GetPrimvarsWithValues() if str(v.GetTypeName()).startswith("texCoord2")), None)
    if var is None:
        return None
    values = var.ComputeFlattened()
    if values is None or not len(values):
        return None
    values = np.asarray(values, float).reshape(-1, 2)
    how = var.GetInterpolation()
    if how == UsdGeom.Tokens.faceVarying:
        at = shape.order
    elif how in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        at = shape.corners
    elif how == UsdGeom.Tokens.uniform:
        at = np.repeat(shape.face[:, None], 3, axis=1)
    else:
        at = np.zeros_like(shape.corners)
    if at.size and at.max() >= len(values):
        return None
    uv = values[at] * np.asarray(look.uv_scale)
    if look.uv_turn:
        c, s = math.cos(math.radians(look.uv_turn)), math.sin(math.radians(look.uv_turn))
        uv = uv @ np.array([[c, s], [-s, c]])
    return uv + np.asarray(look.uv_shift)


def _tiles(look: _Look, faces: np.ndarray, uv) -> list[tuple]:
    """(look, which triangles, their coordinates): one, or one for each picture of a UDIM set (1001 is the square
    from (0, 0), 1002 the next in u, 1011 the next in v)."""
    if uv is None:
        return [(look, faces, None)]
    if _UDIM not in look.picture.name:
        return [(look, faces, uv[faces])]
    tile = np.floor(uv.mean(axis=1) + 1e-6).astype(np.int64)
    out = []
    for u, v in np.unique(tile[faces], axis=0):
        chosen = faces & (tile == (u, v)).all(axis=1)
        path = look.picture.with_name(look.picture.name.replace(_UDIM, str(1001 + u + 10 * v)))
        if 0 <= u < 10 and v >= 0 and path.is_file():
            out.append((replace(look, picture=path), chosen, uv[chosen] - (u, v)))
        else:
            out.append((_Look(), chosen, None))
    return out


@dataclass
class _Read:
    parts: dict  # look key -> {"look", "tris": [(F, 3, 3)], "uv": [(F, 3, 2)], "double": bool}
    colliders: list  # (path, points, triangles)
    mass: float | None
    centre: np.ndarray | None
    friction: dict | None  # {"static", "dynamic", "restitution"} as far as given
    joints: int
    bodies: int
    label: str
    author: str
    notes: list


def _number(prim, name: str) -> float | None:
    attr = prim.GetAttribute(name)
    value = attr.Get() if attr else None
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _physics_material(prim):
    from pxr import UsdPhysics, UsdShade

    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
    return material.GetPrim() if material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI) else None


def _volume(points, faces) -> float:
    t = points[faces] - points.mean(axis=0)
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def _read_stage(stage, root, folder: Path, missing: set) -> _Read:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    to_ros, cache = _to_ros(stage), UsdGeom.XformCache()
    drawn_for = {UsdGeom.Tokens.default_, UsdGeom.Tokens.render}
    parts: dict = {}
    colliders, bodies, weights, frictions, joints, notes = [], {}, [], [], 0, []
    looks: dict = {}
    unread: dict[str, int] = defaultdict(int)
    unmapped = 0

    def look_for(material):
        path = str(material.GetPath()) if material else ""
        if path not in looks:
            looks[path] = _look_of(material, folder, missing)
        return looks[path]

    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.Joint):
            joints += 0 if prim.IsA(UsdPhysics.FixedJoint) else 1
            continue
        matrix = None
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[str(prim.GetPath())] = prim
        if prim.IsA(UsdGeom.PointInstancer):
            unread["PointInstancer"] += 1
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        collides = prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetAttribute("physics:collisionEnabled").Get() is not False
        drawn = image.ComputePurpose() in drawn_for and image.ComputeVisibility() != UsdGeom.Tokens.invisible
        if not (collides or drawn):
            continue
        matrix = np.array(cache.GetLocalToWorldTransform(prim)) @ to_ros
        shape = _shape(prim, matrix)
        if shape is None:
            if prim.GetTypeName() not in ("Mesh", "BasisCurves"):
                unread[str(prim.GetTypeName())] += 1
            continue
        if not np.isfinite(shape.points).all():
            raise InputError(f"{prim.GetPath()}: a point of it is not a number")
        if drawn and len(shape.corners):
            wanted = [(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0], np.ones(len(shape.face), bool))]
            for subset in UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets():
                chosen = np.isin(shape.face, np.asarray(subset.GetIndicesAttr().Get() or [], np.int64)) & wanted[0][1]
                wanted[0] = (wanted[0][0], wanted[0][1] & ~chosen)
                wanted.append((UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0], chosen))
            for material, faces in wanted:
                if not faces.any():
                    continue
                look = look_for(material)
                if look is None:  # no material: the mesh's own display colour
                    shown = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
                    look = _Look(_srgb(shown[0])) if shown else _Look()
                uv = _uvs(prim, shape, look) if look.picture is not None else None
                if look.picture is not None and uv is None:
                    unmapped += 1
                    look = _Look(_mean_colour(look))
                for look_here, chosen, coords in _tiles(look, faces, uv):
                    part = parts.setdefault(look_here.key(), {"look": look_here, "tris": [], "uv": [], "double": False})
                    part["tris"].append(shape.points[shape.corners[chosen]])
                    part["uv"].append(coords)
                    part["double"] |= shape.double_sided
        if collides:
            colliders.append((shape.path, shape.points, shape.corners))
            material = _physics_material(prim)
            mass = _number(prim, "physics:mass")
            if not mass or mass <= 0:
                density = _number(prim, "physics:density") or (_number(material, "physics:density") if material else None)
                mass = density * abs(_volume(shape.points, shape.corners)) if density else None
                guessed = mass is not None
            else:
                guessed = False
            centre = prim.GetAttribute("physics:centerOfMass").Get()
            centre = (np.array([*centre, 1.0]) @ matrix)[:3] if centre is not None and np.isfinite(list(centre)).all() \
                else shape.points[np.unique(shape.corners)].mean(axis=0)
            weights.append([str(prim.GetPath()), mass, centre, guessed])
            if material:
                frictions.append((mass or 0.0, material))

    # a mass given to a body is the body's, whatever its colliders say
    total, lever, unknown, guessed = 0.0, np.zeros(3), 0, 0
    taken = set()
    for path, prim in bodies.items():
        mine = [w for w in weights if w[0] == path or w[0].startswith(path + "/")]
        given = _number(prim, "physics:mass") if prim.GetTypeName() != "Mesh" else None
        if given and given > 0:
            taken.update(w[0] for w in mine)
            matrix = np.array(cache.GetLocalToWorldTransform(prim)) @ to_ros
            own = prim.GetAttribute("physics:centerOfMass").Get()
            own = (np.array([*own, 1.0]) @ matrix)[:3] if own is not None and np.isfinite(list(own)).all() \
                else (np.mean([w[2] for w in mine], axis=0) if mine else matrix[3, :3])
            total, lever = total + given, lever + given * own
    for path, mass, centre, was_guessed in weights:
        if path in taken:
            continue
        if not mass:
            unknown += 1
            continue
        guessed += was_guessed
        total, lever = total + mass, lever + mass * centre
    if unknown and total:
        notes.append(f"mass: {unknown} of {len(weights)} parts give none, so the sum is too small")
    if guessed:
        notes.append(f"mass: {guessed} parts give a density only; theirs is density x volume")

    friction = None
    if frictions:
        heaviest = max(frictions, key=lambda f: f[0])[1]
        friction = {key: _number(heaviest, f"physics:{name}") for key, name in
                    (("static", "staticFriction"), ("dynamic", "dynamicFriction"), ("restitution", "restitution"))}
        friction = {k: round(v, 4) for k, v in friction.items() if v is not None} or None
        kinds = {tuple(_number(m, f"physics:{n}") for n in ("staticFriction", "dynamicFriction")) for _, m in frictions}
        if len(kinds) > 1:
            notes.append(f"friction: {len(kinds)} different surfaces; the heaviest part's is kept for the whole")
    if joints:
        notes.append(f"joints: {joints} moving joints are lost; the parts stand as they were authored, in one piece")
    for kind, count in sorted(unread.items()):
        notes.append(f"shape: {count} {kind} not read")
    if unmapped:
        notes.append(f"colour: {unmapped} parts have a picture and no coordinates for it; its mean colour is used")
    meta = {}
    for layer in (stage.GetRootLayer(),):
        meta = dict(layer.customLayerData.get("SimReady_Metadata") or {})
    label = root.GetAttribute("semantics:labels:wikidata_class").Get()
    return _Read(parts, colliders, total or None, lever / total if total else None, friction, joints, len(bodies),
                 str(label[0]) if label else "", str(meta.get("author") or "NVIDIA"), notes)


# ---- the drawn parts ----

def _mean_colour(look: _Look) -> tuple:
    from PIL import Image

    path = look.picture
    if _UDIM in path.name:
        path = sorted(path.parent.glob(path.name.replace(_UDIM, "[0-9]" * 4)))[0]
    with Image.open(path) as image:
        small = np.asarray(image.convert("RGB").resize((8, 8)), float).reshape(-1, 3).mean(axis=0) / 255
    return tuple(float(c) for c in small * np.asarray(look.tint or (1, 1, 1)))


def _connected(count: int, faces: np.ndarray) -> np.ndarray:
    """A label for each of ``count`` corners: the same one for corners joined by triangles."""
    parent = np.arange(count)
    a, b = np.concatenate([faces[:, 0], faces[:, 1]]), np.concatenate([faces[:, 1], faces[:, 2]])
    while True:
        pa, pb = parent[a], parent[b]
        apart = pa != pb
        if not apart.any():
            return parent
        a, b, pa, pb = a[apart], b[apart], pa[apart], pb[apart]
        np.minimum.at(parent, np.maximum(pa, pb), np.minimum(pa, pb))
        while True:
            up = parent[parent]
            if np.array_equal(up, parent):
                break
            parent = up


def _welded(points: np.ndarray, digits: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Corners that share a place made one: (the places, each corner's place)."""
    places, index = np.unique(np.round(points, digits), axis=0, return_inverse=True)
    return places, index.reshape(-1)


def _facing(points: np.ndarray, faces: np.ndarray, uv, double: bool):
    """The page draws a triangle from its front only. A closed shell that is inside out is turned; an open one that
    the USD says to draw from both sides gets its back as triangles of their own."""
    places, index = _welded(points)
    f = index[faces]
    label = _connected(len(places), f)[f[:, 0]]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, edge, uses = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    rim = (uses[edge.reshape(-1)] != 2).reshape(3, -1).any(axis=0)
    _, shell = np.unique(label, return_inverse=True)
    shell = shell.reshape(-1)
    is_open = np.bincount(shell, weights=rim) > 0
    t = points[faces] - points.mean(axis=0)
    volume = np.bincount(shell, weights=np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])))
    turned = (~is_open & (volume < 0))[shell]
    faces = np.where(turned[:, None], faces[:, [0, 2, 1]], faces)
    back = faces[is_open[shell]][:, [0, 2, 1]] if double else faces[:0]
    if not len(back):
        return points, faces, uv
    used, again = np.unique(back, return_inverse=True)  # corners of their own, or front and back shade each other out
    return (np.vstack([points, points[used]]), np.vstack([faces, again.reshape(-1, 3) + len(points)]),
            None if uv is None else np.vstack([uv, uv[used]]))


def _normals(corners: np.ndarray) -> np.ndarray:
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def _picture_on(old: np.ndarray, old_uv: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Picture coordinates for the corners of thinned triangles ``new`` (F, 3, 3), from the triangles they stand for.

    A thinned corner keeps one of the coordinates its place had, so a triangle beside a seam of the picture would
    stretch over half of it. Here each new triangle takes the old one nearest its middle and facing the same way,
    and lays that one's piece of the picture on, carried on over its whole face."""
    import cv2

    area = np.linalg.norm(np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0]), axis=1)
    more = np.minimum((area / max(float(area.sum()), 1e-30) * 200_000).astype(np.int64), 2000)  # large ones: more points
    tri = np.concatenate([np.arange(len(old)), np.repeat(np.arange(len(old)), more)])
    w = np.random.default_rng(0).random((len(tri), 2))
    w = np.where((w.sum(axis=1) > 1)[:, None], 1 - w, w)
    w = np.column_stack([1 - w.sum(axis=1), w])
    w[:len(old)] = 1 / 3
    low, span = old.reshape(-1, 3).min(axis=0), float(np.ptp(old.reshape(-1, 3), axis=0).max()) or 1.0
    turn = 0.02  # a face the other way round counts as 4 % of the thing's size farther

    def features(at, normal):
        return np.hstack([(at - low) / span, normal * turn]).astype(np.float32)

    index = cv2.flann_Index(features(np.einsum("ij,ijk->ik", w, old[tri]), _normals(old)[tri]),
                            {"algorithm": 1, "trees": 4, "random_seed": 0})
    found, _ = index.knnSearch(features(new.mean(axis=1), _normals(new)), 1, params={"checks": 64})
    near = tri[np.clip(found[:, 0], 0, len(tri) - 1)]
    a, e1, e2 = old[near, 0], old[near, 1] - old[near, 0], old[near, 2] - old[near, 0]
    d11, d12, d22 = (np.einsum("ij,ij->i", x, y) for x, y in ((e1, e1), (e1, e2), (e2, e2)))
    det = d11 * d22 - d12 * d12
    sliver = det <= 1e-6 * d11 * d22  # too thin to carry anything on from: its first corner's place for all three
    det = np.where(sliver, 1.0, det)
    out = np.empty((len(new), 3, 2))
    for k in range(3):
        p = new[:, k] - a
        p1, p2 = np.einsum("ij,ij->i", p, e1), np.einsum("ij,ij->i", p, e2)
        u, v = np.where(sliver, 0, (d22 * p1 - d12 * p2) / det), np.where(sliver, 0, (d11 * p2 - d12 * p1) / det)
        uv = old_uv[near]
        out[:, k] = uv[:, 0] + u[:, None] * (uv[:, 1] - uv[:, 0]) + v[:, None] * (uv[:, 2] - uv[:, 0])
    return out


def _joined(tris: np.ndarray, uv):
    """Loose triangles as (points, faces, uv), corners alike in place and picture coordinates made one."""
    rows = tris.reshape(-1, 3) if uv is None else np.hstack([tris.reshape(-1, 3), uv.reshape(-1, 2)])
    rows, index = np.unique(rows, axis=0, return_inverse=True)
    return rows[:, :3], index.reshape(-1, 3), None if uv is None else rows[:, 3:]


def _shares(counts: np.ndarray, areas: np.ndarray, most: int, part: int) -> np.ndarray:
    """How many triangles each part may have, ``most`` in all and ``part`` in one: half by how many it has, half by
    how much of the surface it is (or a finely modelled net takes them all from the plain wall beside it). What a
    part does not need goes to the others."""
    want = np.minimum(counts, part)
    if want.sum() <= most:
        return want
    weight = counts / counts.sum() + areas / max(float(areas.sum()), 1e-30)
    out, left = np.zeros(len(counts)), float(most)
    open_ = np.ones(len(counts), bool)
    while open_.any():
        given = left * weight / weight[open_].sum()
        full = open_ & (given >= want)
        if not full.any():
            out[open_] = given[open_]
            break
        out[full] = want[full]
        left -= want[full].sum()
        open_ &= ~full
    return np.maximum(out.astype(np.int64), np.minimum(counts, 60))


def _drawn(read: _Read, max_faces: int, notes: list) -> list[dict]:
    """The parts as (points, faces, uv, look), thinned to ``max_faces`` in all."""
    from .bundle import MAX_FACES as PART
    from .bundle import decimate

    keys = sorted(read.parts)
    soups = [np.concatenate(read.parts[key]["tris"]) for key in keys]
    counts = np.array([len(t) for t in soups])
    areas = np.array([np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() for t in soups])
    total, out = int(counts.sum()), []
    # as many again where the backs of open sheets are to be added: a coarse part is not thinned to make room for them
    needs = np.array([len(t) if len(t) > PART or not read.parts[key]["double"]
                      else len(_facing(*_joined(t, None), True)[1]) for key, t in zip(keys, soups)])
    for key, tris, room in zip(keys, soups, _shares(needs, areas, max_faces, PART)):
        part, room = read.parts[key], int(room)
        uv = np.concatenate(part["uv"]) if part["look"].picture is not None else None
        if len(tris) <= room:
            points, faces, coords = _facing(*_joined(tris, uv), part["double"])
        if len(tris) > room or len(faces) > room:
            points, faces, limit = tris.reshape(-1, 3), np.arange(3 * len(tris)).reshape(-1, 3), room
            for _ in range(5):  # the backs of open sheets come on top: thin on until they fit too
                points, faces, _ = decimate(points, faces, max_faces=limit)
                count = len(_facing(points, faces, None, part["double"])[1]) if len(faces) else 0
                if count <= room:
                    break
                limit = int(len(faces) * room / count * 0.98)
            if not len(faces):
                continue
            coords = None
            if uv is not None:
                points, faces, coords = _joined(points[faces], _picture_on(tris, uv, points[faces]))
            points, faces, coords = _facing(points, faces, coords, part["double"] and count <= room)
        uv = coords
        out.append({"points": points, "faces": faces, "uv": uv, "look": part["look"]})
    kept = sum(len(p["faces"]) for p in out)
    if any(len(p["faces"]) < n for p, n in zip(out, needs)) or len(out) < len(keys):
        notes.append(f"shape: thinned from {total} triangles (now {kept}, with the backs of open sheets)")
    if kept > 1.2 * max_faces:
        notes.append(f"shape: {kept} triangles are more than the {max_faces} asked for: it has too many holes or loose "
                     f"bits to be thinned further")
    return out


def _picture(look: _Look, pixels: int):
    from PIL import Image

    with Image.open(look.picture) as image:
        image.load()
        see_through = look.alpha and "A" in image.getbands()
        image = image.convert("RGBA" if see_through else "RGB")
    if max(image.size) > pixels:
        image.thumbnail((pixels, pixels))
    if look.tint:
        bands = list(image.split())
        for i, by in enumerate(look.tint):
            by = _srgb([by])[0]  # the picture is sRGB, the tint linear: near enough for a tint
            bands[i] = bands[i].point([min(255, int(round(v * by))) for v in range(256)])
        image = Image.merge(image.mode, bands)
    return image


def _glb(parts: list[dict], pixels: int, credit: str) -> bytes:
    """The parts as a GLB: glTF's axes (Y up, +Z front), which ``bundle`` stands up again when it reads it."""
    import trimesh
    from trimesh.exchange.gltf import export_glb

    from .bundle import _GLTF_TO_ROS

    scene = trimesh.Scene()
    for i, part in enumerate(parts):
        look = part["look"]
        if part["uv"] is not None:
            material = trimesh.visual.material.PBRMaterial(name=f"look{i}", baseColorTexture=_picture(look, pixels),
                                                           metallicFactor=0.0, roughnessFactor=0.8)
            visual = trimesh.visual.TextureVisuals(uv=part["uv"], material=material)
        else:
            rgba = [int(round(255 * c)) for c in (*look.colour, look.opacity)]
            material = trimesh.visual.material.PBRMaterial(name=f"look{i}", baseColorFactor=rgba, metallicFactor=0.0,
                                                           roughnessFactor=0.8, alphaMode="BLEND" if rgba[3] < 255 else None)
            visual = trimesh.visual.TextureVisuals(material=material)
        mesh = trimesh.Trimesh(part["points"] @ _GLTF_TO_ROS, part["faces"], visual=visual, process=False)
        scene.add_geometry(mesh, node_name=f"part{i:03d}", geom_name=f"part{i:03d}")

    def sign(tree):
        tree["asset"]["copyright"] = credit

    return export_glb(scene, tree_postprocessor=sign)


# ---- the convex pieces ----

def _directions(count: int = 200) -> np.ndarray:
    """Directions spread evenly over the sphere, and the six axes."""
    i = np.arange(count) + 0.5
    polar, turn = np.arccos(1 - 2 * i / count), math.pi * (1 + 5 ** 0.5) * i
    spread = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], axis=1)
    return np.vstack([spread, np.eye(3), -np.eye(3)])


_WAYS = _directions()


def _plate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The box round points that lie in a plane (or on a line), at least ``_MIN_THICKNESS`` thick."""
    middle = points.mean(axis=0)
    axes = np.linalg.svd(points - middle, full_matrices=True)[2] if len(points) > 2 else np.eye(3)
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    along = (points - middle) @ axes.T
    lo, hi = along.min(axis=0), along.max(axis=0)
    size = np.maximum(hi - lo, _MIN_THICKNESS)
    return (_CUBE[0] * size + (lo + hi) / 2) @ axes + middle, _CUBE[1]


def convex_hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The convex hull of ``points`` as (corners, triangles facing out), made of at most about 200 of them: the
    farthest in each of 206 directions. MuJoCo's qhull does the work, so no other package is needed."""
    import mujoco

    points = np.asarray(points, float)
    far = points[np.unique(np.concatenate([(points @ _WAYS[i:i + 32].T).argmax(axis=0) for i in range(0, len(_WAYS), 32)]))]
    middle = far.mean(axis=0)
    size = float((far.max(axis=0) - far.min(axis=0)).max())
    flat = len(far) < 4 or size <= 0 or np.linalg.svd(far - middle, compute_uv=False)[-1] < 1e-3 * size \
        or np.linalg.svd(far - middle, full_matrices=False)[1][-1] < _MIN_THICKNESS / 4
    if flat:
        return _plate(far)
    unit = (far - middle) / size  # MuJoCo refuses a mesh whose volume is very small: work at the size of one metre
    try:
        spec = mujoco.MjSpec()
        spec.add_mesh(name="m", uservert=unit.reshape(-1).tolist())
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m")
        graph = spec.compile().mesh_graph
    except (ValueError, mujoco.FatalError):
        return _plate(far)
    corners, count = int(graph[0]), int(graph[1])
    faces = np.asarray(graph[2 + 3 * corners + 3 * count:2 + 3 * corners + 6 * count], np.int64).reshape(-1, 3)
    used, faces = np.unique(faces, return_inverse=True)
    hull, faces = far[used], faces.reshape(-1, 3)
    t = hull[faces]
    out = np.einsum("ij,ij->i", np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), t[:, 0] - hull.mean(axis=0))
    return hull, np.where((out < 0)[:, None], faces[:, [0, 2, 1]], faces)


def _within(points: np.ndarray, hull, slack: float) -> bool:
    corners, faces = hull
    if (points.min(axis=0) < corners.min(axis=0) - slack).any() or (points.max(axis=0) > corners.max(axis=0) + slack).any():
        return False
    t = corners[faces]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    length = np.linalg.norm(normal, axis=1)
    normal, foot = normal[length > 0] / length[length > 0][:, None], t[length > 0][:, 0]
    return bool(((points @ normal.T) - np.einsum("ij,ij->i", normal, foot) <= slack).all())


def convex_pieces(colliders: list, notes: list) -> list[tuple[np.ndarray, np.ndarray]]:
    """The colliding shapes as convex pieces, at most ``MAX_PIECES``: one for each connected bit of each mesh (the
    boards of a pallet, the legs of a table); when those are too many, one for each mesh; else one for the whole."""
    if not colliders:
        return []
    every = np.vstack([p[np.unique(f)] for _, p, f in colliders if len(f)])
    span = float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))
    bits = []
    for _, points, faces in colliders:
        if not len(faces):
            continue
        places, index = _welded(points)
        label = _connected(len(places), index[faces])
        used = np.unique(index[faces])
        order = used[np.argsort(label[used], kind="stable")]
        for bit in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
            p = places[bit]
            bits.append((float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))), p))
    bits.sort(key=lambda b: -b[0])
    for speck in _SPECKS:  # the fewer pieces fit, the larger the loose bits left out
        large = [p for reach, p in bits if reach >= speck * span]
        if not large or len(large) > 20 * MAX_PIECES:
            continue
        hulls = [convex_hull(p) for p in large]
        order = np.argsort([-_volume(*h) for h in hulls], kind="stable")
        pieces: list = []
        for i in order:
            if not any(_within(large[i], hull, 1e-3 * span) for hull in pieces):  # else it adds nothing
                pieces.append(hulls[i])
            if len(pieces) > MAX_PIECES:
                break
        if pieces and len(pieces) <= MAX_PIECES:
            if len(large) < len(bits):
                notes.append(f"collision: {len(bits) - len(large)} loose bits under {speck:.0%} of its size do not collide")
            return pieces
    meshes = [p[np.unique(f)] for _, p, f in colliders if len(f)]
    whole = len(meshes) > MAX_PIECES
    notes.append(f"collision: more than {MAX_PIECES} loose bits, so one convex piece "
                 + ("round the whole thing" if whole else f"for each of {len(meshes)} meshes"))
    return [convex_hull(every)] if whole else [convex_hull(p) for p in meshes]


def _stl(points: np.ndarray, faces: np.ndarray) -> bytes:
    t = points[faces]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    rec = np.zeros(len(faces), [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30), t
    return b"psbx convex piece".ljust(80, b"\0") + len(faces).to_bytes(4, "little") + rec.tobytes()


# ---- one item ----

CHANGES = {"ja": "Physical Sandbox 用に変換（一つの形にまとめ、三角形の数と画像の大きさを減らし、衝突用の形を凸形状にした）",
           "en": "Converted for Physical Sandbox: made one piece, triangles and pictures reduced, collision shape made of "
                 "convex pieces"}


def attribution_of(item: str, author: str, revision: str | None) -> dict:
    """What CC BY 4.0 asks to be shown with the item: the work, its maker, where it is, the licence with its address,
    and that it was changed. The fields are docs/machines.md's ``attribution``."""
    out = {"title": item, "author": author, "collection": "SimReady Assets",
           "sourceUrl": f"https://huggingface.co/datasets/{DATASET}/tree/{revision or 'main'}/{item}",
           "licenseId": LICENSE, "licenseUrl": LICENSE_URL, "changes": CHANGES}
    if revision:
        out["revision"] = revision
    return out


def credit_line(a: dict) -> str:
    """The attribution as one line of text (the GLB's copyright, the catalog's description)."""
    return (f'"{a["title"]}" by {a["author"]}, from {a["collection"]}, licensed under CC BY 4.0 ({a["licenseUrl"]}). '
            f'{a["changes"]["en"]}.')


def source_note(a: dict) -> str:
    """The same as SOURCE.md, the file PS.com's item page opens beside the licence's text."""
    return f"""# 出典 / Source

- 作品 / Work: {a["title"]} ({a["collection"]})
- 作者 / Author: {a["author"]}
- 入手先 / From: {a["sourceUrl"]}
- ライセンス / Licence: {a["licenseId"]} ({a["licenseUrl"]})

## 変更点 / Changes

{a["changes"]["ja"]}。

{a["changes"]["en"]}.
"""


def _source_of(folder: Path, revision: str | None) -> dict:
    package = _json(folder / "com.nvidia.simready.packaging.json")
    digest = (package.get("content_hash") or {}).get("sha256")
    if not digest:  # a folder with no package file is told apart by its USD layers
        h = hashlib.sha256()
        for p in sorted(folder.rglob("*.usd*")):
            h.update(p.relative_to(folder).as_posix().encode() + p.read_bytes())
        digest = h.hexdigest()
    out = {"dataset": DATASET, "item": folder.name, "contentSha256": digest}
    if package.get("package_id"):
        out["packageId"] = package["package_id"]
    if revision:
        out["revision"] = revision
    return out


def _settings(max_faces: int, pixels: int) -> dict:
    return {"version": CONVERTER, "faces": max_faces, "pixels": pixels}


def is_done(out: Path, content_sha256: str, settings: dict) -> bool:
    """Whether ``out`` holds this very source converted by this very converter with these settings."""
    obj = _json(out / "object.json")
    return ((obj.get("source") or {}).get("contentSha256") == content_sha256 and obj.get("converter") == settings
            and (out / f"{catalog_name(out.name)}.glb").is_file())


def missing_pictures(folder: Path) -> list[str]:
    """The colour pictures the item's materials name that are not in the folder, relative to it."""
    _pxr()
    folder = Path(folder).resolve()
    stage, root = _open(root_usd(folder), folder)
    from pxr import Usd, UsdShade

    missing: set = set()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdShade.Material):
            _look_of(UsdShade.Material(prim), folder, missing)
    out = []
    for path in sorted(missing):
        try:
            out.append(Path(path).resolve().relative_to(folder).as_posix())
        except ValueError:
            raise InputError(f"picture {path!r} is outside the item's folder") from None
    return out


def convert(folder: Path, out: Path, *, names: dict | None = None, category: str | None = None,
            max_faces: int = MAX_FACES, pixels: int = 1024, revision: str | None = None) -> Converted:
    """One SimReady folder to the object folder ``out`` (named after the item). It is written beside ``out`` and
    put in place whole. Names a person filled in an earlier ``object.json`` there are kept."""
    _pxr()
    from .machine_tools import wrap_object

    folder, out = Path(folder).resolve(), Path(out)
    item, names = folder.name, names or {}
    if not folder.is_dir():
        raise InputError(f"{folder}: no such folder")
    licence_of(folder)
    path = root_usd(folder)
    stage, root = _open(path, folder)
    missing: set = set()
    read = _read_stage(stage, root, folder, missing)
    notes = read.notes
    if missing:
        notes.append(f"colour: {len(missing)} pictures are not in the folder; those parts are plain")
    if not read.parts:
        raise InputError("nothing in it is drawn")
    parts = _drawn(read, max_faces, notes)
    if not parts:
        raise InputError("nothing is left of its shape: every triangle of it is flat")
    pieces = convex_pieces(read.colliders, notes)
    every = np.vstack([p["points"] for p in parts])
    lo, hi = every.min(axis=0), every.max(axis=0)
    size = hi - lo
    name = catalog_name(item)
    earlier = _json(out / "object.json").get("display") or {}
    display = {k: names.get(k) or (earlier.get(k) if earlier.get(k) not in (None, FILL) else None) for k in ("ja", "en")}
    display["ja"] = display["ja"] or FILL
    display["en"] = display["en"] or _spoken(item)
    attribution = attribution_of(item, read.author, revision)
    credit = credit_line(attribution)
    obj = {"name": name, "display": display, "license": LICENSE,
           "category": names.get("category") or category or DEFAULT_CATEGORY, "unit": "m",
           "description": credit, "sourceUrl": attribution["sourceUrl"], "attribution": [attribution]}
    if read.mass:
        obj["massKg"] = float(f"{read.mass:.6g}")
        obj["centerOfMassM"] = [round(float(v), 5) for v in read.centre]
        packed = read.mass / max(float(np.prod(np.maximum(size, 1e-3))), 1e-9)
        if packed > 1000 and float(np.prod(size)) > 0.01:
            notes.append(f"mass: {read.mass:.0f} kg fills its own box at {packed:.0f} kg/m3, heavier than water: check it")
    else:
        notes.append("mass: none given")
    if read.friction:
        rub = {k: read.friction[k] for k in ("static", "dynamic") if k in read.friction}
        if rub:
            obj["friction"] = rub
        if "restitution" in read.friction:
            obj["restitution"] = read.friction["restitution"]
    else:
        notes.append("friction: none given")
    if pieces:
        obj["collision"] = [f"collision/{i:02d}.stl" for i in range(len(pieces))]
    else:
        notes.append("collision: nothing in it collides")
    obj["notes"] = notes
    obj["source"] = _source_of(folder, revision)
    obj["converter"] = _settings(max_faces, pixels)

    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    work.chmod(0o755)  # mkdtemp's folders are for this user alone; this one becomes the object's
    try:
        glb = work / f"{name}.glb"
        glb.write_bytes(_glb(parts, pixels, credit))
        if pieces:
            (work / "collision").mkdir()
            for where, (points, faces) in zip(obj["collision"], pieces):
                (work / where).write_bytes(_stl(points, faces))
        shutil.copyfile(folder / ".metadata" / "LICENSE.txt", work / "LICENSE.txt")
        write_text_atomic(work / "SOURCE.md", source_note(attribution))
        write_text_atomic(work / "object.json", json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
        with tempfile.TemporaryDirectory() as tried:  # what a push makes of it, before it is called done
            wrap_object(glb, unit="m", out_dir=Path(tried), physics=obj, folder=work)
        old = None
        if out.exists():
            if not (out / "object.json").is_file():
                raise InputError(f"{out}: is there and is not a converted item; it is left alone")
            old = Path(tempfile.mkdtemp(prefix=f".{out.name}.old-", dir=out.parent)) / "o"
            out.rename(old)
        work.rename(out)
        if old is not None:
            shutil.rmtree(old.parent, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    facts = {"name": name, "ja": display["ja"], "en": display["en"], "label": read.label,
             "lengthM": round(float(size[0]), 3), "widthM": round(float(size[1]), 3), "heightM": round(float(size[2]), 3),
             "massKg": obj.get("massKg"), "frictionStatic": (obj.get("friction") or {}).get("static"),
             "looks": len(parts), "triangles": sum(len(p["faces"]) for p in parts), "pieces": len(pieces),
             "joints": read.joints, "bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file())}
    return Converted(item, "done", out, notes=notes, facts=facts)


# ---- many ----

def read_list(path: Path) -> dict[str, dict]:
    """A list of items: a CSV with a header (``item`` and, as far as wanted, ``ja``, ``en``, ``category``), or one
    name a line. ``#`` starts a line that is not read. Returns item -> its names."""
    path = Path(path).expanduser()
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.startswith("#")]
    except OSError as e:
        raise InputError(f"{path}: cannot be read ({e.strerror})") from e
    if not lines:
        raise InputError(f"{path}: no item in it")
    if "item" not in [c.strip() for c in lines[0].split(",")]:
        lines.insert(0, "item")
    out = {}
    for row in csv.DictReader(lines, skipinitialspace=True):
        item = (row.get("item") or "").strip()
        if item:
            out[item] = {k: row[k].strip() for k in ("ja", "en", "category") if (row.get(k) or "").strip()}
    return out


def _checked_item(item: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", item):
        raise InputError(f"{item!r} is not the name of an item")
    return item


def fetch(item: str, into: Path, revision: str | None = None) -> tuple[Path, str]:
    """Download what converting ``item`` reads: its USD layers and metadata, then the colour pictures those name
    (not the roughness and normal pictures, the MDL files or the second copy of every picture, which are most of an
    item's bytes). Returns (the folder, the dataset's commit)."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    _checked_item(item)
    commit = api.dataset_info(DATASET, revision=revision).sha if not re.fullmatch(r"[0-9a-f]{40}", revision or "") else revision
    into = Path(into)

    def get(path: str) -> None:
        hf_hub_download(DATASET, path, repo_type="dataset", revision=commit, local_dir=into)

    files = [f.path for f in api.list_repo_tree(DATASET, item, recursive=True, repo_type="dataset", revision=commit)
             if hasattr(f, "size")]
    wanted = [p for p in files if p.endswith((".usd", ".usda", ".usdc")) or "/.metadata/" in p
              or p.endswith("com.nvidia.simready.packaging.json")]
    if not any(".usd" in p for p in wanted):
        raise InputError(f"{item}: the dataset has no USD for it")
    for path in wanted:
        get(path)
    for path in missing_pictures(into / item):
        pattern = re.escape(f"{item}/{path}").replace(re.escape(_UDIM), "[0-9]{4}")
        for there in files:
            if re.fullmatch(pattern, there):
                get(there)
    return into / item, commit


def _one(job: dict) -> Converted:
    """One item, start to end, for a worker process: whatever goes wrong is its result, not the batch's."""
    item, out, work = job["item"], Path(job["out"]), None
    options = {k: job[k] for k in ("names", "category", "max_faces", "pixels")}
    try:
        folder, commit = job["folder"], job["revision"]
        if folder is None:
            keep = job["keep"]
            if keep is None:
                work = Path(tempfile.mkdtemp(prefix="psbx-simready-"))
            folder, commit = fetch(item, Path(keep) if keep else work, job["revision"])
        source = _source_of(Path(folder), commit)["contentSha256"]
        if not job["again"] and is_done(out, source, _settings(job["max_faces"], job["pixels"])):
            _rename_only(out, job["names"])
            return Converted(item, "skipped", out)
        return convert(Path(folder), out, revision=commit, **options)
    except Exception as e:  # noqa: BLE001 - one bad item of thousands is a line in the report
        text = " ".join(str(e).split()) or type(e).__name__
        return Converted(item, "failed", None, text if isinstance(e, InputError) else f"{type(e).__name__}: {text}")
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)


def _rename_only(out: Path, names: dict) -> None:
    """New names in the list for an item that is done: only ``object.json`` changes."""
    obj = _json(out / "object.json")
    display = {**(obj.get("display") or {}), **{k: names[k] for k in ("ja", "en") if names.get(k)}}
    category = names.get("category") or obj.get("category")
    if display != obj.get("display") or category != obj.get("category"):
        obj["display"], obj["category"] = display, category
        write_text_atomic(out / "object.json", json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def import_items(items: dict[str, dict], out_dir: Path, *, folders: dict[str, Path] | None = None,
                 revision: str | None = None, keep: Path | None = None, category: str | None = None,
                 max_faces: int = MAX_FACES, pixels: int = 1024, jobs: int = 1, again: bool = False,
                 log=print) -> list[Converted]:
    """Convert ``items`` (name -> names) into ``out_dir/<item>``; those in ``folders`` are read from there, the
    others are downloaded, converted and their download thrown away (unless ``keep``). Each result is a line of
    ``out_dir/report.jsonl`` as it comes, and ``report.csv`` holds the last of each item."""
    _pxr()
    out_dir, folders = Path(out_dir).expanduser().resolve(), folders or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    by_name: dict[str, str] = {}
    for item in items:
        _checked_item(item)
        other = by_name.setdefault(catalog_name(item), item)
        if other != item:
            raise InputError(f"{other} and {item} would have one catalog name, {catalog_name(item)}")
    if any(item not in folders for item in items) and not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(DATASET, revision=revision).sha  # one commit for the whole run
    settings = _settings(max_faces, pixels)
    results, todo = [], []

    def told(r: Converted) -> None:
        results.append(r)
        with (out_dir / "report.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"item": r.item, "status": r.status, "reason": r.reason, **r.facts, "notes": r.notes},
                               ensure_ascii=False) + "\n")
        log(f"[{len(results)}/{len(items)}] {r.status:<7} {r.item}" + (f": {r.reason}" if r.reason else ""))

    for item, names in items.items():
        out = out_dir / item
        source = _json(out / "object.json")
        if (item not in folders and not again and source.get("converter") == settings
                and (source.get("source") or {}).get("revision") == revision
                and is_done(out, source["source"].get("contentSha256"), settings)):
            _rename_only(out, names)  # the same commit: there is nothing to download
            told(Converted(item, "skipped", out))
            continue
        todo.append({"item": item, "out": str(out), "names": names, "folder": str(folders[item]) if item in folders else None,
                     "revision": revision, "keep": str(keep) if keep else None, "category": category,
                     "max_faces": max_faces, "pixels": pixels, "again": again})
    if len(todo) == 1:
        told(_one(todo[0]))
    else:
        for result in _in_workers(todo, max(1, jobs)):
            told(result)
    _write_csv(out_dir)
    return results


def _in_workers(todo: list[dict], jobs: int):
    """Each job in a worker process. A USD that takes its reader down with it breaks the pool: the jobs that were
    running are then tried again one by one, and the one that does it again is the one that failed."""
    from multiprocessing import get_context

    spawn, at = get_context("spawn"), 0
    while at < len(todo):
        pool = ProcessPoolExecutor(jobs, mp_context=spawn)
        window = todo[at:at + 50 * jobs]  # a new set of processes now and then gives their memory back
        broken, futures = [], {}
        for job in window:
            try:
                futures[pool.submit(_one, job)] = job
            except BrokenProcessPool:  # broken already, while the window was being handed out
                broken.append(job)
        for future in as_completed(futures):
            try:
                yield future.result()
            except BrokenProcessPool:
                broken.append(futures[future])
        pool.shutdown(wait=True)
        for job in broken:
            with ProcessPoolExecutor(1, mp_context=spawn) as alone:
                try:
                    yield alone.submit(_one, job).result()
                except BrokenProcessPool:
                    yield Converted(job["item"], "failed", None, "the USD reader crashed on it")
        at += len(window)


_COLUMNS = ("item", "status", "reason", "name", "ja", "en", "label", "lengthM", "widthM", "heightM", "massKg",
            "frictionStatic", "looks", "triangles", "pieces", "joints", "bytes", "notes")


def _write_csv(out_dir: Path) -> None:
    rows: dict[str, dict] = {}
    for line in (out_dir / "report.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a line cut short when an earlier run was stopped
        before = rows.get(row["item"], {})
        # an item skipped now keeps what was said of it when it was converted
        rows[row["item"]] = {**before, "status": "done"} if row["status"] == "skipped" and before else row
    tmp = out_dir / ".report.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, _COLUMNS, extrasaction="ignore")
        w.writeheader()
        for item in sorted(rows):
            w.writerow({**rows[item], "notes": "; ".join(rows[item].get("notes") or [])})
    tmp.replace(out_dir / "report.csv")

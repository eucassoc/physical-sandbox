"""``psbx machine check`` / ``psbx machine init``, and a mesh-only object wrapped as a one-link URDF.

A machine folder holds the URDF (or MJCF), its meshes, ``product.json`` (what the catalog shows: names, licence,
class) and optionally ``profile.json`` (vendor, mass, locomotion, motion, chains, wheels). An object folder holds
one mesh file and ``object.json``. ``check`` says, line by line, whether such a folder can be pushed; ``init``
writes the templates, with every field a person has to fill in set to ``"<fill>"``. See docs/machines.md.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .errors import InputError

FILL = "<fill>"
MESH_SUFFIXES = (".glb", ".gltf", ".stl", ".obj", ".3mf", ".dae")
OBJECT_SUFFIXES = (".glb", ".stl", ".obj", ".3mf")
CLASSES = ("equipment", "sensor", "mover", "substance", "item")
UNITS = {"m": 1.0, "mm": 0.001}
# object.json may give one real length of the thing; the axis it is measured along once the mesh stands (x front)
SIZE_KEYS = {"lengthM": 0, "widthM": 1, "heightM": 2}

# the SPDX identifiers machines and models are usually published under; LicenseRef-* is accepted too
SPDX = {
    "0BSD", "AFL-3.0", "AGPL-3.0-only", "AGPL-3.0-or-later", "Apache-1.1", "Apache-2.0", "Artistic-2.0",
    "BSD-1-Clause", "BSD-2-Clause", "BSD-3-Clause", "BSD-3-Clause-Clear", "BSD-4-Clause", "BSL-1.0",
    "CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "CC-BY-NC-4.0", "CC-BY-NC-ND-4.0", "CC-BY-NC-SA-4.0", "CC-BY-ND-4.0",
    "CC-BY-SA-3.0", "CC-BY-SA-4.0", "CDDL-1.0", "CERN-OHL-P-2.0", "CERN-OHL-S-2.0", "CERN-OHL-W-2.0",
    "EPL-1.0", "EPL-2.0", "EUPL-1.2", "GPL-2.0-only", "GPL-2.0-or-later", "GPL-3.0-only", "GPL-3.0-or-later",
    "ISC", "LGPL-2.1-only", "LGPL-2.1-or-later", "LGPL-3.0-only", "LGPL-3.0-or-later", "MIT", "MIT-0",
    "MPL-2.0", "MS-PL", "NCSA", "ODbL-1.0", "OFL-1.1", "PDDL-1.0", "Python-2.0", "TAPR-OHL-1.0", "Unlicense",
    "UPL-1.0", "W3C", "WTFPL", "Zlib", "GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0",
}
_SPDX_LOWER = {s.lower() for s in SPDX}


@dataclass
class CheckResult:
    items: list[tuple[bool, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # said, and never a reason not to push

    @property
    def ok(self) -> bool:
        return bool(self.items) and all(ok for ok, _ in self.items)

    def add(self, ok: bool, text: str) -> None:
        self.items.append((bool(ok), text))


def is_spdx(expression) -> bool:
    """An SPDX identifier or expression (``MIT OR Apache-2.0``, ``GPL-2.0-only WITH Classpath-exception-2.0``)."""
    if not isinstance(expression, str) or not expression.strip():
        return False
    tokens = re.split(r"\s+(?:OR|AND)\s+", expression.strip().strip("()"))
    for token in tokens:
        token = token.strip("() ").split(" WITH ")[0].strip().rstrip("+")
        if not (token.lower() in _SPDX_LOWER or re.fullmatch(r"LicenseRef-[A-Za-z0-9.\-]+", token)):
            return False
    return True


def _is_mjcf(path: Path) -> bool:
    try:
        return ET.parse(path).getroot().tag == "mujoco"
    except (ET.ParseError, OSError):
        return False


def _find_model(folder: Path) -> Path | None:
    """The folder's URDF (the one named after the folder when there are several), else its MJCF."""
    urdfs = sorted(folder.glob("*.urdf"))
    if urdfs:
        named = [u for u in urdfs if u.stem == folder.name]
        return (named or urdfs)[0]
    return next((x for x in sorted(folder.glob("*.xml")) if _is_mjcf(x)), None)


def _meshes_in(folder: Path, suffixes=OBJECT_SUFFIXES) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes)


def _read_json(path: Path, result: CheckResult):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        result.add(False, f"{path.name}: does not read as JSON ({e})")
        return None
    if not isinstance(data, dict):
        result.add(False, f"{path.name}: is not a JSON object")
        return None
    return data


def _fills(data, prefix="") -> list[str]:
    """The keys (dotted) still set to "<fill>"."""
    out = []
    if isinstance(data, dict):
        for k, v in data.items():
            out += _fills(v, f"{prefix}{k}.")
    elif isinstance(data, list):
        for i, v in enumerate(data):
            out += _fills(v, f"{prefix}{i}.")
    elif data == FILL:
        out.append(prefix[:-1])
    return out


def _given(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value != FILL


# ---- check ----

def check(path: Path) -> CheckResult:
    """Whether a machine folder (or an object folder / mesh file) can be pushed, as (ok, text) lines."""
    path = Path(path).expanduser()
    result = CheckResult()
    if path.is_file() and path.suffix.lower() in MESH_SUFFIXES:
        return _check_object(path.parent, path, result)
    if path.is_file():
        folder, model = path.parent, path
    elif path.is_dir():
        folder, model = path, _find_model(path)
    else:
        result.add(False, f"{path}: no such file or folder")
        return result
    if model is None:
        if (folder / "object.json").is_file() or len(_meshes_in(folder)) == 1:
            return _check_object(folder, None, result)
        result.add(False, f"{folder}: no URDF (*.urdf) or MJCF here, and no single mesh to be an object")
        return result
    if model.suffix.lower() == ".urdf":
        _check_urdf(model, result)
        if result.ok:  # a URDF that reads: say how large what it draws is
            _say_size(result, model)
    else:
        _check_mjcf(model, result)
    _check_product(folder, result)
    _check_profile(folder, model, result)
    return result


def _check_urdf(urdf: Path, result: CheckResult) -> None:
    from .bundle import _trimesh
    from .errors import OutsideFolder
    from .machine import _find_mesh, load_machine

    result.add(True, f"URDF: {urdf.name}")
    try:
        root = ET.parse(urdf).getroot()
    except ET.ParseError as e:
        result.add(False, f"{urdf.name}: not XML ({e})")
        return
    refs = list(dict.fromkeys(m.get("filename") for m in root.iter("mesh") if m.get("filename")))
    missing = 0
    for ref in refs:
        try:
            found = _find_mesh(urdf.parent, ref)
        except OutsideFolder as e:
            missing += 1
            result.add(False, str(e))
            continue
        except FileNotFoundError:
            missing += 1
            result.add(False, f"mesh {ref!r} not found next to {urdf.name} (nor under meshes/)")
            continue
        if found.suffix.lower() in (".glb", ".gltf", ".3mf") and _trimesh() is None:
            result.add(False, f"mesh {ref!r}: {found.suffix} needs trimesh to be drawn (pip install trimesh)")
    if not missing:
        result.add(True, f"meshes: all {len(refs)} found")
        try:
            m = load_machine(urdf)
            result.add(True, f"reads in MuJoCo: {len(m.joint_names)} moving joints ({', '.join(m.joint_names)})")
        except Exception as e:  # noqa: BLE001 - whatever MuJoCo says is the reason it does not read
            result.add(False, f"does not read in MuJoCo: {' '.join(str(e).split())}")


def _check_mjcf(mjcf: Path, result: CheckResult) -> None:
    import mujoco

    result.add(True, f"MJCF: {mjcf.name}")
    try:
        model = mujoco.MjModel.from_xml_path(str(mjcf))
        result.add(True, f"reads in MuJoCo: {model.njnt} joints, {model.nmesh} meshes")
    except Exception as e:  # noqa: BLE001
        result.add(False, f"does not read in MuJoCo: {' '.join(str(e).split())}")
    result.add(False, "the display bundle is made from a URDF; an MJCF is not converted yet (export a URDF)")


def _check_product(folder: Path, result: CheckResult) -> None:
    path = folder / "product.json"
    if not path.is_file():
        result.add(False, "no product.json (psbx machine init writes a template)")
        return
    product = _read_json(path, result)
    if product is None:
        return
    names = product.get("displayName") if isinstance(product.get("displayName"), dict) else {}
    wanted = {"displayName.ja": names.get("ja"), "displayName.en": names.get("en"),
              "licenseId": product.get("licenseId"), "class": product.get("class")}
    unfilled = [k for k, v in wanted.items() if not _given(v)]
    unfilled += [k for k in _fills(product) if k not in unfilled]
    if unfilled:
        result.add(False, f"product.json: fill in {', '.join(unfilled)}")
    else:
        result.add(True, f"product.json: {names['en']} / {names['ja']}, class {product['class']}")
    if _given(product.get("class")) and product["class"] not in CLASSES:
        result.add(False, f"product.json: class {product['class']!r} is not one of {', '.join(CLASSES)}")
    if _given(product.get("licenseId")):
        if is_spdx(product["licenseId"]):
            result.add(True, f"licence: {product['licenseId']} (SPDX)")
        else:
            result.add(False, f"product.json: licenseId {product['licenseId']!r} is not an SPDX identifier "
                              f"(https://spdx.org/licenses/; LicenseRef-<name> for your own)")


def _check_profile(folder: Path, model: Path, result: CheckResult) -> None:
    path = folder / "profile.json"
    if not path.is_file():
        result.add(True, "no profile.json (optional: vendor, mass, motion, chains, wheels)")
        return
    profile = _read_json(path, result)
    if profile is None:
        return
    joints, links = {}, set()
    if model.suffix.lower() == ".urdf":
        try:
            root = ET.parse(model).getroot()
            joints = {j.get("name"): j.get("type") for j in root.findall("joint")}
            links = {link.get("name") for link in root.findall("link")}
        except ET.ParseError:
            pass
    bad = [f"fill in {k}" for k in _fills(profile)]
    wheels = profile.get("wheels")
    if isinstance(wheels, dict):
        for j in wheels.get("joints") or []:
            jname = j.get("name") if isinstance(j, dict) else None
            if jname not in joints:
                bad.append(f"wheel joint {jname!r} is not a joint of {model.name}")
            elif joints[jname] != "continuous":
                bad.append(f"wheel joint {jname!r} is {joints[jname]} in {model.name}, not continuous")
    for chain in profile.get("chains") or []:
        if not isinstance(chain, dict):
            continue
        for key in ("baseLink", "tipLink"):
            if links and chain.get(key) not in links:
                bad.append(f"chain {chain.get('name')!r}: {key} {chain.get(key)!r} is not a link")
        for jname in chain.get("jointNames") or []:
            if joints and jname not in joints:
                bad.append(f"chain {chain.get('name')!r}: joint {jname!r} is not a joint")
    for b in bad:
        result.add(False, f"profile.json: {b}")
    if not bad:
        result.add(True, "profile.json: " + ("wheels are continuous joints" if isinstance(wheels, dict)
                                             else "reads, its joints and links are in the model"))


# A size outside these is more likely a wrong unit or scale than a real thing
_SIZE_MIN_M, _SIZE_MAX_M = 0.001, 100.0


def _metres(value: float) -> str:
    return f"{value:.2f}" if value >= 0.01 else f"{value:.4f}"


def object_size(obj: dict) -> tuple[str, float] | None:
    """The one length object.json gives (``lengthM``, ``widthM`` or ``heightM``), or None; InputError when there
    are two, or the value is not a number above 0."""
    given = [k for k in SIZE_KEYS if k in obj]
    if not given:
        return None
    if len(given) > 1:
        raise InputError(f"object.json: give one of {', '.join(SIZE_KEYS)}, not {len(given)} (the others follow)")
    value = obj[given[0]]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
        raise InputError(f"object.json: {given[0]} must be a number above 0 (metres), not {value!r}")
    return given[0], float(value)


def _say_size(result: CheckResult, urdf: Path, hint: str = "check the unit and the scale") -> None:
    """The outside size at the starting pose, as a line: who reads the lines sees at once a thing lying on its
    side or a thousand times too large. A size that cannot be measured is a warning."""
    from .look import size_m

    try:
        span = size_m(urdf)
    except Exception as e:  # noqa: BLE001 - the size is a help; what is wrong is said by the other lines
        span = None
        result.warnings.append(f"size: could not be measured ({e})")
        return
    if span is None:
        result.warnings.append("size: nothing to measure")
        return
    text = f"size: {_metres(span[0])} m long, {_metres(span[1])} m wide, {_metres(span[2])} m high"
    if min(span) < _SIZE_MIN_M or max(span) > _SIZE_MAX_M:
        result.warnings.append(f"{text} ({hint})")
    else:
        result.add(True, text)


def _check_object(folder: Path, mesh: Path | None, result: CheckResult) -> CheckResult:
    meshes = [mesh] if mesh is not None else _meshes_in(folder)
    if len(meshes) != 1:
        result.add(False, f"an object folder holds one mesh ({', '.join(OBJECT_SUFFIXES)}), found {len(meshes)}")
    else:
        result.add(True, f"object mesh: {meshes[0].name}")
    path = folder / "object.json"
    if not path.is_file():
        result.add(False, "no object.json (psbx machine init writes a template)")
        return result
    obj = _read_json(path, result)
    if obj is None:
        return result
    display = obj.get("display") if isinstance(obj.get("display"), dict) else {}
    wanted = {"name": obj.get("name"), "display.ja": display.get("ja"), "display.en": display.get("en"),
              "license": obj.get("license"), "category": obj.get("category")}
    unfilled = [k for k, v in wanted.items() if not _given(v)]
    if unfilled:
        result.add(False, f"object.json: fill in {', '.join(unfilled)}")
    if obj.get("unit") not in UNITS:
        result.add(False, f"object.json: unit must be \"m\" or \"mm\" (the mesh's unit), not {obj.get('unit')!r}")
    if _given(obj.get("license")) and not is_spdx(obj["license"]):
        result.add(False, f"object.json: license {obj['license']!r} is not an SPDX identifier")
    if not unfilled and obj.get("unit") in UNITS and is_spdx(obj.get("license")):
        result.add(True, f"object.json: {display['en']}, {obj['license']}, in {obj['unit']}")
    try:
        size = object_size(obj)
    except InputError as e:
        result.add(False, str(e))
        return result
    if len(meshes) == 1 and obj.get("unit") in UNITS:
        import tempfile

        with tempfile.TemporaryDirectory() as work:
            _say_size(result, wrap_object(meshes[0], unit=obj["unit"], size=size, out_dir=Path(work)),
                      hint=f"check unit, or give {', '.join(list(SIZE_KEYS)[:-1])} or heightM in object.json")
    return result


# ---- init ----

def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", text.lower()).strip("-_")
    return s if len(s) >= 2 else (s + "-object" if s else "object")


def _write_new(path: Path, data: dict, written: list[Path]) -> None:
    if path.exists():
        return  # never overwrite what a person filled in
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    written.append(path)


def _urdf_guess(urdf: Path) -> tuple[float, list]:
    """The URDF's mass summed, and a chain from the root to the deepest link through its moving joints."""
    root = ET.parse(urdf).getroot()
    mass = 0.0
    for m in root.iter("mass"):
        try:
            mass += float(m.get("value") or 0)
        except ValueError:
            pass
    joints = root.findall("joint")
    child_of = {}
    for j in joints:
        p, c = j.find("parent"), j.find("child")
        if p is not None and c is not None:
            child_of[c.get("link")] = (p.get("link"), j)
    links = [link.get("name") for link in root.findall("link")]
    parents = {p for p, _ in child_of.values()}
    roots = [n for n in links if n not in child_of and n in parents]
    if len(roots) != 1:
        return round(mass, 6), []

    def path_to(link):
        out = []
        while link in child_of:
            parent, j = child_of[link]
            out.append(j)
            link = parent
        return out[::-1]

    tip = max(links, key=lambda n: (len(path_to(n)), -links.index(n)))
    moving = [j.get("name") for j in path_to(tip) if j.get("type") in ("revolute", "prismatic", "continuous")]
    chains = [{"name": "arm", "baseLink": roots[0], "tipLink": tip, "jointNames": moving}] if moving else []
    return round(mass, 6), chains


def init(path: Path) -> list[Path]:
    """Write the templates a folder lacks; returns the files written (none are overwritten).

    A URDF/MJCF folder gets ``product.json`` and ``profile.json``; a GLB/STL/OBJ/3MF file (or a folder holding
    just one) gets ``object.json`` beside it.
    """
    path = Path(path).expanduser()
    written: list[Path] = []
    if path.is_file() and path.suffix.lower() in OBJECT_SUFFIXES:
        _write_new(path.parent / "object.json", _object_template(path), written)
        return written
    if path.is_file():
        folder, model = path.parent, path
    elif path.is_dir():
        folder, model = path, _find_model(path)
    else:
        raise InputError(f"{path}: no such file or folder")
    if model is None:
        meshes = _meshes_in(folder)
        if len(meshes) == 1:
            _write_new(folder / "object.json", _object_template(meshes[0]), written)
            return written
        raise InputError(f"{folder}: no URDF or MJCF here, and not one single mesh ({', '.join(OBJECT_SUFFIXES)}) "
                         f"to make an object of")
    mass, chains = _urdf_guess(model) if model.suffix.lower() == ".urdf" else (0.0, [])
    _write_new(folder / "product.json", {
        "id": _slug(folder.name),
        "displayName": {"ja": FILL, "en": FILL},
        "licenseId": FILL,
        "maker": FILL,
        "generic": False,
        "class": FILL,
        "category": FILL,
    }, written)
    _write_new(folder / "profile.json", {
        "vendor": "",
        "urdfSourceUrl": "",
        "totalMassKg": mass,
        "locomotion": "Static",
        "chains": chains,
        "motion": {},
    }, written)
    return written


def _object_template(mesh: Path) -> dict:
    return {"name": _slug(mesh.stem), "display": {"ja": FILL, "en": FILL}, "license": FILL,
            "category": "figure", "unit": "<m|mm>"}


# ---- objects as one link ----

def _copy_obj_material(src: Path, out_dir: Path) -> None:
    """An OBJ's mtllib and the images its map_Kd lines name, copied beside the copy (same relative names)."""
    for line in src.read_text(errors="replace").splitlines():
        if line.startswith("mtllib "):
            mtl = src.parent / line.split(None, 1)[1].strip()
            if mtl.is_file():
                (out_dir / mtl.name).write_bytes(mtl.read_bytes())
                for ml in mtl.read_text(errors="replace").splitlines():
                    if ml.strip().startswith("map_Kd "):
                        image = mtl.parent / ml.strip().split(None, 1)[1].strip()
                        if image.is_file():
                            dest = out_dir / image.relative_to(mtl.parent)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(image, dest)
            break


def _fmt(value: float) -> str:
    return f"{value:.9g}"


def wrap_object(mesh_path: Path, *, unit: str, out_dir: Path, size: tuple[str, float] | None = None) -> Path:
    """Write a one-link URDF drawing ``mesh_path`` (copied into ``out_dir``), set on the floor with its middle at
    the origin. ``unit`` "mm" scales it by 0.001; ``size`` (one of SIZE_KEYS and metres, see ``object_size``)
    scales the whole so that length is the given one, whatever the unit. The mesh file itself is not changed."""
    if unit not in UNITS:
        raise InputError(f"unit must be \"m\" or \"mm\" (the mesh's unit), not {unit!r}")
    mesh_path = Path(mesh_path).expanduser().resolve()
    if not mesh_path.is_file():
        raise InputError(f"{mesh_path}: no such mesh file")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / mesh_path.name
    if dest.resolve() != mesh_path:
        shutil.copyfile(mesh_path, dest)
        if mesh_path.suffix.lower() == ".obj":
            _copy_obj_material(mesh_path, out_dir)
    name = _slug(mesh_path.stem)
    scale, offset = UNITS[unit], None
    try:
        from .bundle import read_meshes

        points = [m.positions for m in read_meshes(dest, out_dir)]
        lo, hi = np.min([p.min(axis=0) for p in points], axis=0), np.max([p.max(axis=0) for p in points], axis=0)
    except Exception:  # noqa: BLE001 - a mesh that cannot be read is said by check and by the bundle's warnings
        lo = hi = None
    if lo is not None:
        if size is not None:
            span = float(hi[SIZE_KEYS[size[0]]] - lo[SIZE_KEYS[size[0]]])
            if span <= 0:
                raise InputError(f"{mesh_path.name}: {size[0]} cannot set the size of a shape that is flat that way")
            scale = size[1] / span
        offset = -scale * np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    mesh = ET.Element("mesh", filename=mesh_path.name)
    if scale != 1.0:
        mesh.set("scale", " ".join([_fmt(scale)] * 3))
    robot = ET.Element("robot", name=name)
    link = ET.SubElement(robot, "link", name="base_link")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value="1")
    ET.SubElement(inertial, "inertia", ixx="0.01", iyy="0.01", izz="0.01", ixy="0", ixz="0", iyz="0")
    visual = ET.SubElement(link, "visual")
    if offset is not None and np.any(np.abs(offset) > 1e-12):
        ET.SubElement(visual, "origin", xyz=" ".join(_fmt(v) for v in offset), rpy="0 0 0")
    ET.SubElement(ET.SubElement(visual, "geometry"), "mesh", mesh.attrib)
    ET.indent(robot)
    urdf = out_dir / f"{name}.urdf"
    urdf.write_text('<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n", encoding="utf-8")
    return urdf


def safe_bundle_name(raw: str) -> str:
    """``raw`` made into a catalog name (2-39 of a-z 0-9 and -, not starting or ending with -)."""
    name = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")[:39].strip("-")
    return name if len(name) >= 2 else "machine"


def _is_earlier_bundle(folder: Path) -> bool:
    """An empty folder, or one holding bundle.json and nothing but bundle.json, assets/ and manifest.json.

    assets/ may hold only .bin meshes and image files (no subfolders).
    """
    names = {p.name for p in folder.iterdir()}
    if not names:
        return True
    if "bundle.json" not in names or not names <= {"bundle.json", "assets", "manifest.json"}:
        return False
    assets = folder / "assets"
    if "assets" in names:
        if not assets.is_dir():
            return False
        return all(p.is_file() and p.suffix.lower() in (".bin", ".png", ".jpg", ".jpeg", ".webp")
                   for p in assets.iterdir())
    return True


def bundle_machine(path: Path, out: Path | None = None, name: str | None = None):
    """Write the display bundle of a machine (folder or URDF) to a folder; returns (BundleResult, folder).

    ``out`` defaults to ``./<name>-bundle``. A folder that is not empty and not an earlier bundle is refused;
    an earlier bundle is replaced (its files, not the folder itself) only once the new one is complete.
    """
    from .bundle import make_bundle
    from .push import _read

    path = Path(path).expanduser()
    if path.is_file():
        folder, model, stem = path.parent, path, path.stem
    elif path.is_dir():
        folder, model, stem = path, _find_model(path), path.resolve().name
    else:
        raise InputError(f"{path}: no such file or folder")
    if model is None or model.suffix.lower() != ".urdf":
        raise InputError(f"{path}: no URDF (*.urdf) to make a display bundle from")
    if name is None:
        name = safe_bundle_name(stem)
    else:
        from .catalog import _NAME

        if not re.fullmatch(_NAME, name):
            raise InputError(f"{name!r} is not a bundle name: 2-39 characters of a-z, 0-9 and -, "
                             f"not starting or ending with -")
    out = (Path(out).expanduser() if out is not None else Path(f"{name}-bundle")).resolve()
    machine_dir = folder.resolve()
    if out == machine_dir or out in machine_dir.parents:
        raise InputError(f"{out}: is the machine's folder or one around it; give --out another folder")
    if out.exists() and (not out.is_dir() or not _is_earlier_bundle(out)):
        raise InputError(f"{out}: is not empty and is not an earlier bundle; give --out an empty or new folder")
    product = _read(folder / "product.json") if (folder / "product.json").is_file() else {}
    profile = _read(folder / "profile.json") if (folder / "profile.json").is_file() else None
    existed = out.exists()
    if not existed:
        out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".psbx-bundle-", dir=out if existed else out.parent))
    new, old = work / "new", work / "old"
    moved_in: list[Path] = []
    moved_out: list[Path] = []
    try:
        result = make_bundle(model, product=product, profile=profile, name=name, out_dir=new)
        if not existed:
            new.rename(out)
        else:
            old.mkdir()
            for p in sorted(out.iterdir()):
                if p != work:
                    p.rename(old / p.name)
                    moved_out.append(p)
            for p in sorted(new.iterdir()):
                p.rename(out / p.name)
                moved_in.append(out / p.name)
    except BaseException:
        for p in moved_in:  # put the earlier bundle back before the error goes on
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
        for p in moved_out:
            (old / p.name).rename(p)
        shutil.rmtree(work, ignore_errors=True)
        raise
    shutil.rmtree(work, ignore_errors=True)
    result.bundle_path = out / "bundle.json"
    result.mesh_paths = [out / m.relative_to(new) for m in result.mesh_paths]
    return result, out

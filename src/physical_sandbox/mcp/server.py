"""MCP server (stdio) with the in-chat screens: fix a site, and compare two motions on it.

Fix a site: an AI agent looks at a photo, proposes the floor's four corners and the fixed objects; the screen
shows them over the photo; the person drags a corner if needed and presses 決定 (Decide); the site file is written.

Compare: the agent calls ``ps_compare`` on a site, a scene and two motions; the screen shows the site's picture
with both motions' machines as see-through shells in the records' colours, the tool-tip trails, a slider and the
numbers. The screen holds no kinematics: the server sends each link's shape once (``ps_model_part``) and, per
frame and record, each link's 4x4 pose in the machine's own frame, with the machine's base transform apart
(the data is built by ``screens.screen_data``).

Nothing is kept in memory. The host may answer the screen's calls from a different start of this server, so
what the screen needs later goes to disk: the photo's display copy in the cache directory
(``PS_CACHE_DIR``, default ``~/.cache/physical-sandbox``), and the proposal (the cut-out objects) and the
agent's first corners and lengths under ``<siteDir>/.work/``.

Tool inputs are plain lists, dicts, strings and numbers: no ``$ref`` and no tuples in their schemas (Claude
Desktop hid tools with those).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

try:
    from mcp.server.apps import Apps
    from mcp.server.mcpserver import MCPServer
except ImportError as e:  # pragma: no cover
    raise ImportError("The MCP server needs the [mcp] extra: pip install 'physical-sandbox[mcp]'") from e

from .. import __version__, screens
from ..fit_screen import (BUNDLE_MARKER, CHUNK, MAX_SIDE, THREE_MARKER, cache_dir, check_corners, check_edges,  # noqa: F401
                          default_corners, ext_apps_bundle, floor_grid, photo, photo_part, widget_html,
                          write_atomic)
from ..floor import solve_floor
from ..objects import ground_px, sam_segmenter
from ..site import Floor, ObjectView, Site, SiteObject, load_site, locate_objects, mask_to_rle, save_site
from ..sources import open_source
from .pack import model_part

URI = "ui://physical-sandbox/fit-floor.html"
COMPARE_URI = "ui://physical-sandbox/compare.html"
MAX_OUTLINE_POINTS = 200
CAMERA = "camera"
KINDS = ("fixed", "target")

_HERE = Path(__file__).parent
POSES_BUDGET = screens.POSES_BUDGET  # tests lower it: ps_compare passes the current value on


def make_segmenter():
    """The segmenter used to cut objects out (SAM 2.1). A module-level function so tests can swap it."""
    return sam_segmenter()


_write_atomic = write_atomic  # the proposal and model caches are written the same way


def _resolved(image_path: str) -> str:
    """The picture's resolved path: proposals and the floor state are matched on it, not on the raw string."""
    return str(Path(image_path).expanduser().resolve())


# ---- working files under the site directory ----

def _work(site_dir: str) -> Path:
    return Path(site_dir).expanduser() / ".work"


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, json.dumps(data).encode())


_OBJECT_KEYS = ("name", "kind", "box", "outline", "ground_px", "mask_rle")


def _proposal(site_dir: str, image_path: str, width: int, height: int) -> dict:
    """The stored proposal when it is for this picture (by resolved path and size), else an empty one. Entries
    that lack a field are dropped, so a damaged file never breaks a caller."""
    key = _resolved(image_path)
    d = _read_json(_work(site_dir) / "proposal.json")
    ok = (isinstance(d, dict) and d.get("imageKey") == key and (d.get("width"), d.get("height")) == (width, height)
          and isinstance(d.get("objects"), list))
    objects = [o for o in d["objects"] if isinstance(o, dict) and all(k in o for k in _OBJECT_KEYS)] if ok else []
    return {"imagePath": image_path, "imageKey": key, "width": width, "height": height, "objects": objects}


def _fit(site_dir: str, image_path: str) -> dict:
    """The floor state ``ps_fit_floor`` stored for this picture (by resolved path), or {}."""
    d = _read_json(_work(site_dir) / "fit.json")
    return d if isinstance(d, dict) and d.get("imageKey") == _resolved(image_path) else {}


def _write_fit(site_dir: str, image_path: str, edges, corners: list[dict], camera: str) -> None:
    _write_json(_work(site_dir) / "fit.json", {"imagePath": image_path, "imageKey": _resolved(image_path),
                                               "edgesM": list(edges), "corners": corners, "camera": camera})


def _camera_name(value, fit: dict | None = None) -> str:
    """The site camera's name: ``value`` when given, else the one ``ps_fit_floor`` stored, else ``camera``."""
    if value is None:
        stored = (fit or {}).get("camera")
        value = stored if isinstance(stored, str) and stored else CAMERA
    if not isinstance(value, str) or not value.strip() or len(value) > 64 or not value.isprintable():
        raise ValueError(f"camera must be a short name, got {value!r}")
    return value.strip()


def _model_object(o: dict) -> dict:
    """What the model reads of a stored object: its name, kind and box (the outline goes to the screen only)."""
    return {k: o[k] for k in ("name", "kind", "box")}


def _with_objects(state: dict, objects: list[dict]) -> dict:
    """The state with the objects as the model reads them, and the key to the screen's outlines (or None)."""
    state["objects"] = [_model_object(o) for o in objects]
    if objects:  # outlines are up to 200 points each: they reach the screen through ps_objects_part
        key, parts = screens.store_data({"objects": [{k: o[k] for k in ("name", "outline", "ground_px")} for o in objects]})
    else:
        key, parts = None, 0
    state["objectsKey"], state["objectsParts"] = key, parts
    return state


_corners, _edges, _default_corners = check_corners, check_edges, default_corners


def _json(d: dict) -> str:
    return json.dumps(d)


def _state(image_path: str, img: dict, edges_m, corners, site_dir: str, objects: list[dict]) -> dict:
    w, h = img["width"], img["height"]
    return {"imagePath": image_path, "width": w, "height": h, "parts": -(-len(img["b64"]) // CHUNK),
            "edgesM": list(edges_m), "corners": corners, "siteDir": site_dir, "objects": objects}


def _outline(mask: np.ndarray) -> list[list[float]]:
    """The biggest outer contour of a mask as plain float pairs, simplified to at most 200 points."""
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    eps = 0.5
    pts = contour
    while len(pts) > MAX_OUTLINE_POINTS:
        pts = cv2.approxPolyDP(contour, eps, True)
        eps *= 1.5
    return [[float(x), float(y)] for x, y in pts.reshape(-1, 2)]


# ---- the tools ----

apps = Apps()


def ps_catalog_search(q: str = "", category: str | None = None, kind: str | None = None) -> str:
    from .. import catalog
    from ..push import kept_token

    return _json({"items": catalog.search(q, category=category, kind=kind, token=kept_token(catalog._base()))})


def ps_catalog_pull(ref: str) -> str:
    from .. import catalog
    from ..errors import CatalogError
    from ..push import kept_token

    d = catalog.pull(ref, token=kept_token(catalog._base()))
    try:
        urdf = str(catalog.urdf_path(d))
    except CatalogError:  # an item without a machine (a recording, say)
        urdf = None
    return _json({"dir": str(d), "urdf": urdf})


def ps_catalog_push(ref: str, path: str, private: bool = True, over: bool = False, base: str | None = None) -> str:
    from ..push import PushError, push

    said: list[str] = []
    try:
        # never a login from here: the code to enter would not reach the person
        result = push(ref, Path(path).expanduser(), private=private, log=said.append, interactive=False,
                      over=over, over_base=base)
    except PushError as e:
        if e.code != "signin":
            raise
        return _json({"error": "signin", "message": "not signed in to PS.com: run `psbx login` in a terminal once, "
                                                    "then ask again"})
    return _json({"ref": result.ref, "version": result.version, "unchanged": result.unchanged,
                  "bytes": result.bytes, "companions": result.companions,
                  "private": result.visibility == "private", "visibility": result.visibility,
                  "log": said})


def ps_machine_check(path: str) -> str:
    from ..machine_tools import check

    result = check(Path(path).expanduser())
    return _json({"ok": result.ok, "items": [{"ok": ok, "text": text} for ok, text in result.items],
                  "warnings": result.warnings})


@apps.tool(resource_uri=URI, description=(
    "Open a screen inside the chat to fix the floor on a photo: the photo with four orange corners the person "
    "can drag, and the floor solved from them drawn as a 1 m grid. imagePath is a photo file; edgesM the floor's "
    "two edge lengths in metres (1->2, 2->3); corners optional pixels {u, v}, four, going round; siteDir the "
    "folder where the site file will be written; camera the camera's name in the site (default 'camera'; "
    "ps_compare's camera). Objects already proposed for this photo are drawn too."))
def ps_fit_floor(imagePath: str, edgesM: list[float], siteDir: str, corners: list[dict] | None = None,
                 camera: str | None = None) -> str:
    edges = _edges(edgesM)
    camera = _camera_name(camera)
    img = photo(imagePath)
    w, h = img["width"], img["height"]
    corners = [{"u": u, "v": v} for u, v in _corners(corners)] if corners else _default_corners(w, h)
    _write_fit(siteDir, imagePath, edges, corners, camera)
    objects = _proposal(siteDir, imagePath, w, h)["objects"]
    return _json(_with_objects(_state(imagePath, img, edges, corners, siteDir, []), objects))


@apps.tool(resource_uri=URI, visibility=["app"], description="One part of the photo (screen only).")
def ps_spike_image(imagePath: str, part: int) -> str:
    return _json(photo_part(imagePath, part))


@apps.tool(resource_uri=URI, visibility=["app"], description=(
    "Solve the camera from four floor corners and give a 1 m grid in the photo's pixels (screen only)."))
def ps_floor_solve(width: float, height: float, corners: list[dict], edgesM: list[float]) -> str:
    return _json(floor_grid(width, height, corners, edgesM))


@apps.tool(resource_uri=URI, description=(
    "Cut out fixed objects the agent chose, from rough boxes, and show their outlines and names in the same "
    "screen (the result gives each object's name, kind and box; the outlines go to the screen only). boxes: [{name, kind ('fixed' or 'target'), x0, y0, x1, y1}] in the photo's pixels. The cut-outs "
    "are kept under siteDir/.work; a second call adds to them (the same name is replaced). The floor corners "
    "and lengths come from the earlier ps_fit_floor on this siteDir, or from edgesM and corners given here; so "
    "does camera (the camera's name in the site, default 'camera'). "
    "The result lists the names SAM found no mask for in 'missing'."))
def ps_objects_propose(imagePath: str, boxes: list[dict], siteDir: str, edgesM: list[float] | None = None,
                       corners: list[dict] | None = None, camera: str | None = None) -> str:
    fit = _fit(siteDir, imagePath)
    camera = _camera_name(camera, fit)
    edges_value = edgesM if edgesM is not None else fit.get("edgesM")
    if edges_value is None:
        raise ValueError("the floor's edge lengths are not known: call ps_fit_floor first, or pass edgesM")
    edges = _edges(edges_value)

    asked: dict[str, tuple[str, tuple[int, int, int, int]]] = {}
    for b in boxes:
        try:
            name = str(b["name"]).strip()
            kind = str(b.get("kind", "fixed"))
            box = tuple(int(round(float(b[k]))) for k in ("x0", "y0", "x1", "y1"))
        except (TypeError, KeyError, ValueError) as e:
            raise ValueError("each box needs name, x0, y0, x1, y1 (and kind 'fixed' or 'target')") from e
        if not name or kind not in KINDS or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"bad box {b!r}: a name, kind 'fixed' or 'target', and x1 > x0, y1 > y0")
        if name in asked:
            raise ValueError(f"the name {name!r} is used twice")
        asked[name] = (kind, box)
    if not asked:
        raise ValueError("boxes is empty")

    with open_source(Path(imagePath).expanduser()) as src:
        image = src.frame(0)
    h, w = image.shape[:2]
    img = photo(imagePath, frame=image)  # the display copy from this same frame
    masks = make_segmenter()(image, {n: box for n, (_, box) in asked.items()})

    proposal = _proposal(siteDir, imagePath, w, h)
    kept = {o["name"]: o for o in proposal["objects"]}
    missing = []
    for name, (kind, box) in asked.items():
        mask = masks.get(name)
        if mask is None or not np.asarray(mask, bool).any():
            missing.append(name)
            continue
        mask = np.asarray(mask, bool)
        kept[name] = {"name": name, "kind": kind, "box": list(box), "outline": _outline(mask),
                      "ground_px": [[float(u), float(v)] for u, v in ground_px(mask)],
                      "mask_rle": mask_to_rle(mask)}
    proposal["objects"] = list(kept.values())
    _write_json(_work(siteDir) / "proposal.json", proposal)

    pts = _corners(corners if corners is not None else fit.get("corners") or _default_corners(w, h))
    shown = [{"u": u, "v": v} for u, v in pts]
    _write_fit(siteDir, imagePath, edges, shown, camera)  # so the screen's decide finds the floor, whoever opened it
    state = _with_objects(_state(imagePath, img, edges, shown, siteDir, []), proposal["objects"])
    state["missing"] = missing
    return _json(state)


@apps.tool(resource_uri=URI, visibility=["app"], description=(
    "Keep the decided site: write siteDir/site.json from the floor and the objects the person kept (screen only). "
    "camera is the camera's name in the site (default: the one ps_fit_floor was given, else 'camera')."))
def ps_site_decide(siteDir: str, imagePath: str, corners: list[dict], edgesM: list[float], objects: list[dict],
                   measured: bool = False, camera: str | None = None) -> str:
    try:
        px, edges = _corners(corners), _edges(edgesM)
        fit = _fit(siteDir, imagePath)
        if not fit:
            return _json({"ok": False, "reason": "this picture was not opened for this site: use ps_fit_floor first"})
        cam_name = _camera_name(camera, fit)
        if not isinstance(objects, list) or not all(isinstance(o, dict) for o in objects):
            return _json({"ok": False, "reason": "objects must be a list of {name, kind}"})
        names = [str(o.get("name", "")) for o in objects]
        if len(set(names)) != len(names):
            return _json({"ok": False, "reason": f"an object name is used twice: {sorted(names)}"})
        with open_source(Path(imagePath).expanduser()) as src:
            w, h = src.size
        sol = solve_floor(w, h, px, edges)
        if sol.camera is None:
            return _json({"ok": False, "reason": sol.reason})
        stored = {o["name"]: o for o in _proposal(siteDir, imagePath, w, h)["objects"]}
        site_objects = []
        for o, name in zip(objects, names):
            if name not in stored:
                return _json({"ok": False, "reason": f"no cut-out for {name!r}: run ps_objects_propose for it"})
            s = stored[name]
            kind = str(o.get("kind", s["kind"]))
            if kind not in KINDS:
                return _json({"ok": False, "reason": f"bad kind {kind!r} for {name!r}"})
            view = ObjectView(tuple(int(x) for x in s["box"]), s["mask_rle"],
                              [(float(u), float(v)) for u, v in s["ground_px"]])
            site_objects.append(SiteObject(name, kind, {cam_name: view}))
        floor = Floor(cam_name, px, edges, sol.corners_m)
        site = Site(
            id=Path(siteDir).expanduser().resolve().name or "site",
            cameras={cam_name: sol.camera}, floor=floor, objects=site_objects,
            residual_px={cam_name: float(sol.residual_px)}, confirmed_by_person=True,
            dimensions="measured" if measured else "estimated",
            history=[{"at": datetime.now(timezone.utc).isoformat(), "what": "floor fixed and confirmed by a person",
                      "image": Path(imagePath).name, "mirrored": bool(sol.mirrored), "objects": names}])
        site = locate_objects(site, cam_name)
        path = Path(siteDir).expanduser() / "site.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_site(site, path)
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as e:
        return _json({"ok": False, "reason": f"{type(e).__name__}: {e}"})
    return _json({"ok": True, "sitePath": str(path), "residualPx": round(float(sol.residual_px), 2),
                  "mirrored": bool(sol.mirrored), "camera": cam_name})


def ps_site_status(siteDir: str) -> str:
    """Whether the site in siteDir is decided, with its residual (pixels), object names and how its lengths
    were obtained."""
    path = Path(siteDir).expanduser() / "site.json"
    empty = {"decided": False, "residualPx": None, "objects": [], "dimensions": None, "confirmedByPerson": False}
    if not path.is_file():
        return _json(empty)
    try:
        site = load_site(path)
    except (ValueError, KeyError, OSError) as e:
        return _json({**empty, "error": str(e)})
    cam_name = site.floor.camera if site.floor is not None else next(iter(site.residual_px), CAMERA)
    return _json({"decided": site.confirmed_by_person, "residualPx": site.residual_px.get(cam_name),
                  "objects": [o.name for o in site.objects], "dimensions": site.dimensions,
                  "confirmedByPerson": site.confirmed_by_person})


# ---- place a machine on a site ----

def _finite(name: str, value) -> float:
    """``value`` as a finite number: a bool, text, NaN or infinity is bad input."""
    import math

    from ..errors import InputError

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InputError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _scene_path_in(site_dir: str, scene_path: str | None) -> Path:
    """Where ps_site_place writes: siteDir/scene.json, or the .json file scenePath names inside siteDir (a relative
    one is taken in siteDir). It replaces the file there, so a path anywhere else is refused: what the agent
    passes may come from a page or a file it read, and must not overwrite the person's other files."""
    from ..errors import InputError

    folder = Path(site_dir).expanduser().resolve()
    if not scene_path:
        return folder / "scene.json"
    given = Path(scene_path).expanduser()
    path = (given if given.is_absolute() else folder / given).resolve()
    if not path.is_relative_to(folder) or path.suffix.lower() != ".json":
        raise InputError(f"scenePath {scene_path!r}: the scene file has to be a .json file inside siteDir ({folder})")
    return path


def ps_site_place(siteDir: str, machine: str, x: float, y: float, yaw: float, scenePath: str | None = None,
                  urdf: str | None = None) -> str:
    from .. import catalog
    from ..cli import _reading
    from ..errors import InputError
    from ..machine import load_machine
    from ..push import kept_token
    from ..scene import PlacedMachine, save_placement

    x, y, yaw = _finite("x", x), _finite("y", y), _finite("yaw", yaw)
    site = _reading(f"siteDir {siteDir!r}", load_site, Path(siteDir).expanduser() / "site.json")
    if urdf is not None:  # a machine file on this computer: machine is the id to give it
        mid, path = machine, Path(urdf).expanduser().resolve()
        if not isinstance(mid, str) or not mid.strip() or len(mid) > 64 or not mid.isprintable():
            raise InputError(f"machine must be a short name, got {machine!r}")
        if path.suffix.lower() != ".urdf" or not path.is_file():
            raise InputError(f"urdf {urdf!r}: no such .urdf file")
    else:  # a catalog ref: the folder it was pulled to (no request when it is already here)
        mid = catalog.parse_ref(machine)[1]
        item = catalog.cached(machine) or catalog.pull(machine, token=kept_token(catalog._base()))
        path = catalog.urdf_path(item)  # CatalogError for an item without a machine
    fit = _read_json(_work(siteDir) / "fit.json")
    picture = fit.get("imagePath") if isinstance(fit, dict) else None  # the picture the floor was fixed on
    placed = PlacedMachine(load_machine(path), str(path), x, y, yaw, confirmed_by_person=False)
    scene_path = _scene_path_in(siteDir, scenePath)
    save_placement(scene_path, site.id, {mid: placed}, picture=picture if isinstance(picture, str) else None)
    return _json({"scenePath": str(scene_path), "machine": mid, "x": x, "y": y, "yaw": yaw})


# ---- compare two motions ----

@apps.tool(resource_uri=COMPARE_URI, description=(
    "Open a screen inside the chat to compare two motions of a machine on a site: the site's picture with the "
    "machine of each motion as a see-through shell in its own colour (A blue, B orange), the tool-tip paths, a "
    "slider and a play button, and the table of numbers (the gaps, with the times they happen; click a time to "
    "jump there). Leave b out to look at one motion alone: the same screen without the pair's gaps (it shows "
    "the duration and the grasps). A record made for another stand of the same robot is read onto the "
    "scene's only machine, and 'notes' in the answer says so. siteDir is the folder with site.json; scenePath the "
    "scene file (where the machine stands); "
    "camera the site camera's name; a and b the motions: a recording file[#label] or "
    "lerobot:<dataset_dir>#<episode>. labelA and labelB name them on the screen. video is the picture to draw on "
    "(a still or a recording); without it, A's own recording when A is a LeRobot episode, else the picture the "
    "scene file names, else it asks for one. videoCamera is the camera of A's LeRobot dataset to take that "
    "recording from (default: the same name as camera; a site fixed in the chat screen calls its camera "
    "'camera', so give the dataset's camera name here, such as 'side'). gripThreshold is the gripper joint value "
    "(radians) a grasp closes through (default: the middle of the range the gripper went through in the two "
    "motions). What the numbers cannot tell yet is listed with its reason."))
def ps_compare(siteDir: str, scenePath: str, camera: str, a: str, b: str | None = None,
               labelA: str | None = None, labelB: str | None = None, video: str | None = None,
               videoCamera: str | None = None, gripThreshold: float | None = None) -> str:
    from ..cli import _check_motion, _check_motions, _lerobot_picture, _load_motion, _own_episode_span, _reading
    from ..errors import InputError
    from ..scene import load_scene

    site = _reading(f"siteDir {siteDir!r}", load_site, Path(siteDir).expanduser() / "site.json")
    if camera not in site.cameras:
        raise InputError(f"the site has no camera {camera!r} (it has {', '.join(sorted(site.cameras))})")
    scene = _reading(f"scenePath {scenePath!r}", load_scene, Path(scenePath).expanduser(), site)
    notes: list[str] = []  # what the read-over of a one-device record assumed
    ma, a_lerobot = _load_motion(a, scene, notes)
    if b is None:  # one record alone: no pair to check, only the motion against the placed machine
        mb = None
        _check_motion(scene, ma)
    else:
        mb, _ = _load_motion(b, scene, notes)
        _check_motions(scene, ma, mb)

    start_s = 0.0
    if video:
        spec = video
        if a_lerobot is not None:  # A's own episode file given by name: the still is at A's episode's start
            start_s = (_own_episode_span(a_lerobot, video, videoCamera) or (0.0, None))[0]
    elif a_lerobot is not None:
        spec, start_s, _ = _lerobot_picture(a_lerobot, videoCamera or camera, "videoCamera", bool(videoCamera))
    else:
        spec = screens.scene_picture(scenePath)
        if spec is None:
            raise InputError("give video: the picture to draw on (a still or a recording). The site file keeps no "
                             "picture, A is not a LeRobot episode whose recording could be used, and the scene "
                             "file names none")
    spec = screens.local_video(spec)
    with _reading(f"video {str(spec)!r}", open_source, spec) as source:
        out = screens.screen_data(site, scene, camera, [ma] if mb is None else [ma, mb], source, start_s=start_s,
                                  grip_threshold=gripThreshold,
                                  labels=[labelA] if mb is None else [labelA, labelB],
                                  poses_budget=POSES_BUDGET)
    out["notes"] = notes
    return json.dumps(out, separators=(",", ":"))


def ps_task_check(rulesPath: str | None = None, recordPath: str | None = None, rules: dict | None = None,
                  sizes: dict | None = None) -> str:
    from ..cli import _reading, task_sizes
    from ..errors import InputError
    from ..task import RESULT_FORMAT, TaskError, check, load_task

    try:
        if (rules is None) == (rulesPath is None):
            raise TaskError("/", "noRules")  # one of the two, not both
        task = load_task(rules if rules is not None else Path(rulesPath).expanduser())
        if recordPath is None:
            return _json({"format": RESULT_FORMAT, "verdict": "valid", "rules": task.ids})
        record = _reading(f"recordPath {recordPath!r}", lambda p: json.loads(Path(p).expanduser().read_text()), recordPath)
        if not isinstance(record, dict):
            raise InputError(f"recordPath {recordPath!r} is not a recording")
        return _json(check(task, record, sizes={**task_sizes(record), **(sizes or {})}))
    except TaskError as e:  # in the answer, so the agent can mend the file: where and why
        return _json({"error": {"pointer": e.pointer, "reason": e.reason}})


@apps.tool(resource_uri=COMPARE_URI, visibility=["app"], description=(
    "One part of the comparison's data (poses, times, pixel paths) as JSON text (screen only). key is ps_compare's "
    "dataKey."))
def ps_compare_part(key: str, part: int) -> str:
    return screens.data_part(key, part, "ps_compare")


@apps.tool(resource_uri=URI, visibility=["app"], description=(
    "One part of the proposed objects' outlines and ground points as JSON text (screen only). key is "
    "ps_fit_floor's or ps_objects_propose's objectsKey."))
def ps_objects_part(key: str, part: int) -> str:
    return screens.data_part(key, part, "ps_objects_propose")


@apps.tool(resource_uri=COMPARE_URI, visibility=["app"], description=(
    "One part of a machine's thinned shapes, as base64 text (screen only). key comes from ps_compare's model."))
def ps_model_part(key: str, part: int) -> str:
    return _json({"part": part, "data": model_part(key, part, CHUNK)})


def _widget(name: str, three: bool = False) -> str:
    return widget_html(name, ext_apps_bundle(), three)


def _list_token():
    """The kept PS.com token, or None: never a login from here (the code would not reach the person)."""
    from .. import catalog
    from ..push import kept_token

    return kept_token(catalog._base())


_SIGNIN = {"error": "signin", "message": "not signed in to PS.com: run `psbx login` in a terminal once, then ask again"}


def ps_lists() -> str:
    from .. import catalog, lists

    token = _list_token()
    if token is None:
        return _json(_SIGNIN)
    return _json({"lists": lists.all_lists(catalog._base(), token)})


def _with_list(name: str, work):
    from .. import catalog, lists

    token = _list_token()
    if token is None:
        return _json(_SIGNIN)
    base = catalog._base()
    target = lists.find_list(lists.all_lists(base, token), name)
    return _json(work(base, token, target))


def ps_list_show(list: str) -> str:  # noqa: A002 - the tool's argument is named list
    from .. import lists

    return _with_list(list, lambda base, token, target: {"list": target, **lists.show(base, token, target["id"])})


def ps_list_add(list: str, ref: str) -> str:  # noqa: A002
    from .. import lists

    def work(base, token, target):
        lists.add(base, token, target["id"], ref)
        return {"ok": True, "list": target["id"], "ref": ref}

    return _with_list(list, work)


def ps_list_remove(list: str, item: str) -> str:  # noqa: A002
    from .. import lists

    def work(base, token, target):
        lists.remove(base, token, target["id"], item)
        return {"ok": True, "list": target["id"], "item": item}

    return _with_list(list, work)


def ps_list_pull(list: str) -> str:  # noqa: A002
    from .. import lists

    return _with_list(list, lambda base, token, target: {"list": target["id"], **lists.pull_list(base, token, target["id"])})


def _register_stage_tools(mcp_server) -> None:
    """The stage tools (``stage_tools.py``): the Node-RED plugin's MCP tools on the running ``psbx stage``, with
    its descriptions, said of the stage and its page."""
    from . import stage_tools as t

    stage = ("Works on the running stage (psbx stage, on this computer; started by the person): with none running it says so. ")
    tools = [
        (t.ps_status, "The status of the running Physical Sandbox stage (psbx stage): whether it is signed in to PS.com, the scene (its site and the "
                      "ids of its devices), whether the person lets agents have the page's picture (agentFrames: the button 「エージェントに映像を渡す」, "
                      "Give the agent the picture, on the stage's page), how many saved records are still waiting to reach PS.com (unsent), and how "
                      "many stage pages are open in a browser (panes; editors is 0: there is no Node-RED editor). The stage has one scene: flows is "
                      "[] and shown null (Node-RED's flow tabs). The picture (ps_pane_frames) needs a page open and agentFrames on. "
                      "With no stage running it says to start psbx stage."),
        (t.ps_scene_get, stage + "The scene the stage shows: its site (the <site> of every topic), siteFrameId, floor, camera, background (kind still or "
                         "video: a photo or a video; splat: a 3DGS .ply or .spz; usd: a USD; geo: a public background at a place; camera: this computer's "
                         "camera), the placed devices (id, product, parent, pose: xyz in metres and rpy in radians, site frame, z up) and names (outside "
                         "name in a topic -> device id)."),
        (t.ps_scene_place, stage + "Place a robot (or a catalog object, as a box) on the stage, as its page does: product is a ref from ps_machines_list. "
                           "A new device gets id <name>-<n> unless id is given; giving the id of a placed device moves and turns it instead (keeping its "
                           "height unless a third value is given, and its roll and pitch). xyz is where it stands in the site frame [x, y] or [x, y, z] "
                           "(metres; z the height its feet stand at, as on a table top of a USD background: 0, the floor, when left out), yaw its turn "
                           "about z (radians). Answers the device; its id is the outside name its state messages use (ps/<site>/<id>/state). "
                           "(ps_site_place writes a site folder's scene file instead.)"),
        (t.ps_scene_remove, stage + "Take a placed device off the stage (and its outside names)."),
        (t.ps_scene_background, stage + "Show a public background on the stage, as its page's 「住所や緯度経度で背景を表示」 does: the town round a place in "
                                "Japan, drawn by the page from GSI's aerial photo and MLIT PLATEAU's buildings, street furniture and roads (the page "
                                "shows their credit). The site's origin is at the place, +x to the east and +y to the north (bearingDeg 90). place is "
                                "an address or a place name (searched by GSI's address search, from this computer: the words go to GSI, and the first "
                                "answer is taken; found says what was found) or \"latitude, longitude\" (not searched); or give lat and lon. off: true "
                                "takes a public background away (the person's own photo, video, 3DGS or USD stays). A record saved while it is shown "
                                "keeps the place as its anchor (latitude, longitude, bearing; never the address), and opening that record brings the "
                                "background back. The robots stay; the camera solved on a picture goes. A town PLATEAU has not made shows the photo ground only."),
        (t.ps_scene_collision, stage + "What to do on a hit: the page's 「衝突時」, for every robot: off checks nothing, notify only tells (a hit and a clear "
                               "event ps/<site>/<name>/event for both robots; the default), stopRobot stops the robot that would hit (its state is not "
                               "shown, though the record keeps it), stopAll pauses every play (ps_stream_resume goes on). Moves by hand never stop. "
                               "The setting is kept in the work folder, not in records. Answers mode and the status."),
        (t.ps_collisions, stage + "When robots of the record a save would write overlap, whatever the on-a-hit setting is: the record's own motion is "
                          "checked every 0.1 s. A record longer than 20000 checks is checked at a wider step. Answers collisions (a and b are outside "
                          "names with a < b, from and to the first and last checked time [s] they overlap; a pair that overlaps, parts and overlaps "
                          "again gives two entries) duration [s] and stepS, the step used [s] (0.1 unless the record is long). Robots only: items, "
                          "the parts of one robot and robots whose size is not read are not checked. Buildings and street furniture are not checked "
                          "here (only an open page showing the background has their shapes; its hits come as events with kind building or furniture, "
                          "or object for a thing of a USD background; a 3DGS background is not checked). Nothing is changed or sent. It fails when "
                          "there are no states."),
        (t.ps_machines_list, stage + "The robots and objects that can be placed: from the PS.com catalog (with the account's own when signed in), the psbx "
                             "cache on this computer and the local robot folders given to psbx stage (--machine). Each has a ref (a catalog reference "
                             "handle/name:version, or the bare name of a local robot), a label, its source and its kind (machine or object). q narrows "
                             "the list by ref or label. offline is true when the catalog could not be reached."),
        (t.ps_machine_joints, stage + "A robot's movable joints and chains, from its bundle. ref is a device id of the scene or a product as ps_machines_list "
                              "gives it. joints: name, type, lower and upper limits (radians; metres for a prismatic joint; null for a joint that turns "
                              "freely) and mimic when the joint follows another (it is not set on its own); fixed joints and a floating or planar base "
                              "are not listed. chains: name, baseLink, tipLink and the joints in order; ps_ik works on a chain. For a device of the scene "
                              "its product and pose are answered too. pose is the scene's starting pose: a stream may have moved the device since. "
                              "placement (what ps_ik takes for site-frame targets) is given only for a device standing on the site with roll and pitch "
                              "0, because ps_ik uses the yaw only; a device hanging on another device answers that parent instead (its pose is relative "
                              "to it), and a note says why there is no placement. Site-frame heights assume the robot's root link stands on the floor "
                              "(the page lifts a robot whose meshes reach below its root link, by a few millimetres for the arms in the catalog)."),
        (t.ps_ik, stage + "Joint angles of one chain of a robot that put the chain's tip link at a point: position only in this version (the orientation "
                  "of the tip is not controlled). The target is in the robot base frame (the robot's root link; ROS metres, z up) unless placement "
                  "is given: then the target is in the site frame and placement is where the robot stands in it (xyz and yaw, as ps_machine_joints "
                  "answers for a device standing on the site); roll and pitch are not used, and site-frame heights assume the robot's root link "
                  "stands on the floor. Coordinates and yaw must be within 1000. Answers joints (the chain's, and any joint that follows one of "
                  "them), errorM (how far the tip of those joints is from the target) and reached (errorM within 2 mm). A target out of reach is "
                  "not an error: reached is false and the joints are the closest found, within the limits. seed (joint angles by name, e.g. the "
                  "robot's current ones) is where the search starts; when the tip does not get there from the seed, a few other starts are tried, "
                  "and the answer may then be far from the seed."),
        (t.ps_stream_play, stage + "Play state messages on the stage, from now, as the agent: each message ps/<site>/<id>/state with a payload whose at is "
                           "in milliseconds; at counts from the first (smallest) one, so write at = 0, 33, 66, ... (30 a second is what a record keeps). "
                           "Give every device a state at the same first at: a record starts each device's trace at its own first state. The page shows "
                           "each when it falls due (speed 2 plays in half the time; loop goes round until ps_stream_stop or another play). A play under "
                           "way stops first. Each message is checked as the stage checks one: invalid ones are answered by index with the reason and "
                           "left out, otherSite lists those for another site than the scene's (left out), unknownNames the outside names no placed "
                           "device answers to (they move nothing a record keeps), and the rest play. The states are kept in the stream once (a loop "
                           "does not keep them again), at the times written (whatever the speed), so ps_record_save saves them. Each play takes the "
                           "place of the states the last ps_stream_play kept (a new attempt replaces the last one; live states from MQTT and the opened "
                           "record stay); append: true keeps both. Over a record opened on the stage they take the place of the traces of the devices "
                           "they move. Answers count, duration [s], invalid, otherSite, unknownNames and the status. Where the setting stops robots on "
                           "a hit (ps_scene_collision), a stopped robot's state is not shown, but it stays in the stream."),
        (t.ps_stream_stop, stage + "Stop what the stage is playing (a stream of the agent or a record); what was kept stays."),
        (t.ps_stream_resume, stage + "Go on after a stopAll pause (robots that stopped stay stopped until the play ends, stops or starts again). Nothing "
                             "happens when nothing is paused. Answers the status."),
        (t.ps_stream_clear, stage + "Empty the stream, as the page's 「記録を空にする」 does: every state kept (the agent's, the live ones and the opened "
                            "record's traces) and the latest states are let go, and a play of the agent under way stops. A save afterwards writes only "
                            "what plays after the clear: the record stays open, so mode over still saves its next version (same name), with only those "
                            "traces. The scene stays."),
        (t.ps_record_inline, stage + "State messages (as ps_stream_play takes them) turned into a record on the current scene (its devices, names and "
                             "floor). Nothing is played or kept. unknownNames lists the outside names no device of the scene answers to (their messages "
                             "are left out); otherSite the sites other than the scene's and how many messages were for them (left out); invalid the "
                             "messages that are not ones, by index with the reason. A record keeps at most 30 states a second per device, to the "
                             "millimetre, each device's trace from its own first state: give every device a state at the same first at."),
        (t.ps_record_open, stage + "Open a PS.com record on the stage, as the page's 「PS.com から開く」 does, and play it: its scene (devices, names, floor) "
                           "becomes the scene and its states the stream. A save over (ps_record_save mode over) then goes over it when it is the "
                           "signed-in account's."),
        (t.ps_record_save, stage + "Save the stream as a record on PS.com, as the page's 「新しい記録として保存」 and 「上書き保存」 do: mode new saves it as "
                           "a new record named title (what people read: any letters and spaces; left out, the time and the first robot). Its catalog "
                           "name (the handle/name the answer gives as ref) is made as PS.com makes it (rec-r-…) unless name gives one; based on the "
                           "record open on the stage if any; mode over saves it over the record open on the stage as its next version. The stream "
                           "holds the states of the last ps_stream_play (with append, the ones before it too) and the live ones; ps_stream_clear "
                           "empties it. Over an opened record only the devices the stream moved since get new traces. Once saved, the saved record is "
                           "the open one: the next ps_stream_play adjusts it (mode over writes the next version). Signed out or offline, it is kept in "
                           "the work folder (saved false, unsent) and goes later; one save at a time. note says when it was saved under another name."),
        (t.ps_pane_frames, stage + "Look at the stage's page: its picture (the background photo, video, 3DGS or USD with the robots drawn over it) as PNG "
                           "images, at most 6 per call, at most 1280 px on the longest side (JPEG instead of PNG when a PNG would be too large), with a "
                           "text part giving each frame's time and size and the stream's duration [s] (its longest device trace). Only while the "
                           "person has turned on 「エージェントに映像を渡す」 (Give the agent the picture), a button on the bar of the stage's page (off "
                           "by default; see ps_status agentFrames); otherwise ask the person to turn it on. The pictures are given to this MCP client "
                           "only and never sent to PS.com. Needs the stage's page open in a browser (see ps_status panes) and shown: a page whose "
                           "browser tab is in the background refuses (ask the person to show it). A video background is drawn as it shows now, not "
                           "at the stream time. The robots are drawn at the page's size on screen and scaled to the picture: a narrow window gives a "
                           "blurrier robot."),
    ]
    for fn, description in tools:
        mcp_server.tool(description=description)(fn)


apps.add_html_resource(URI, _widget("fit-floor.html"))
apps.add_html_resource(COMPARE_URI, _widget("compare.html", three=True))
server = MCPServer("physical-sandbox", version=__version__, extensions=[apps])  # the version a client is told (serverInfo)
server.tool(description="Search the PS.com catalog of machines and other items by text, category or kind.")(
    ps_catalog_search)
server.tool(description="Download a catalog item (handle/name[:version]) into the local cache; gives its folder "
                        "and its URDF file.")(ps_catalog_pull)
server.tool(description="Upload a machine folder, an object (one mesh and object.json) or a record (.json) to the "
                        "PS.com catalog as handle/name[:version], private unless private is false. A record's "
                        "machines that the catalog does not have go up with it, privately. A record version is "
                        "never written over: give a ref without a version, and a new record is made; when the "
                        "record is there already, over true saves it over, as the next version (the versions "
                        "before stay; the same contents as the latest make no version and answer unchanged). "
                        "base, only with over, is the version the record was made from: when the latest is "
                        "another one, nothing is saved and the error names the latest.")(ps_catalog_push)
server.tool(description="The signed-in account's PS.com lists of catalog items: id, name, default, count; then the "
                        "automatic list (records: what its records "
                        "name). The stage's Place opens the default list first.")(ps_lists)
server.tool(description="One PS.com list's items: for each, the item (handle/name), the version held (or latest), "
                        "ref (handle/name:version to pull or place), status (ok, missing, private), names, "
                        "sizeMm (length, width, height in mm) when known. list is an id, a name, default or "
                        "records.")(ps_list_show)
server.tool(description="Put a catalog item in a PS.com list: ref is handle/name[:version] (no version: the "
                        "latest as it is now; :latest: always the newest). Only when the person asked for it: "
                        "the list is theirs. records cannot be changed.")(ps_list_add)
server.tool(description="Take an item (handle/name) out of a PS.com list; it stays in the catalog. Only when the "
                        "person asked for it.")(ps_list_remove)
server.tool(description="Download every usable item of a PS.com list into the local cache, at the versions the list "
                        "holds; answers the folders, and the items skipped (missing or private).")(ps_list_pull)
server.tool(description="Check a machine folder (URDF, meshes, product.json, profile.json) or an object (one mesh "
                        "and object.json) before pushing it to the catalog: ok, and one line per check.")(
    ps_machine_check)
server.tool(description="Whether the site in siteDir is decided (confirmed by the person), with its residual in "
                        "pixels, its object names and whether its lengths are measured or estimated.")(ps_site_status)
server.tool(description="Place a machine on a site, in the site's floor frame in metres, and write the scene file "
                        "(default siteDir/scene.json; ps_compare's scenePath; a scenePath has to be a .json file inside siteDir). "
                        "machine is a catalog ref "
                        "(handle/name[:version]; pulled first when it is not on this computer) or, with urdf (a "
                        "machine file on this computer), the id to give that machine. x and y are the base's "
                        "position on the floor in metres, yaw its turn in radians. It replaces any machine the "
                        "scene file already places (one machine per scene). It answers the scene file, "
                        "the machine's id and where it stands. Nobody has looked at the placement yet: say so "
                        "and ask the person to check it in the compare screen or in `psbx stage`, where they "
                        "confirm it. (ps_scene_place places a robot on the running stage instead.)")(ps_site_place)

_register_stage_tools(server)

server.tool(description="Check a recording against task rules (physical-sandbox.task/1: places, and rules under "
                        "goal, always, never and order; conditions inside, reach, distance, speed, joint, yaw, "
                        "noHit, all, any, not). Give the rules as rulesPath (a file) or rules (the JSON itself), "
                        "and the recording as recordPath. It answers, rule by rule, pass, fail (the first frame, "
                        "a reason key and the numbers then) or unknown (why it cannot be told); the whole fails "
                        "when any rule fails. Without recordPath only the rules' shape is checked. Rules that "
                        "cannot be used come back as error {pointer, reason}: mend that place and ask again. "
                        "It checks what the recording replays (every trace starts at the same instant), with no "
                        "physics. noHit against robots needs their sizes: sizes {name: {lengthM, widthM, heightM}}, "
                        "else a pulled machine's own; buildings and street furniture cannot be told here "
                        "(solidsNotGiven). Say what is unknown as unknown, not as passed.")(ps_task_check)


def main() -> None:
    # While serving, the SDK (mcp >= 2.3) keeps the protocol on a private duplicate of fd 1 and points fd 1 at
    # stderr, so what a library prints or logs to stdout (ultralytics does, on its first run) cannot corrupt it.
    # tests/test_mcp_site.py checks this over raw pipes, so an SDK that stops doing it is noticed.
    server.run("stdio")


if __name__ == "__main__":
    main()

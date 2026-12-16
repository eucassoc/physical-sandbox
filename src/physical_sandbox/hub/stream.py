"""A stream of state messages and a record are the same thing.

- ``messages_to_record``: the state messages of a stream, on a scene, written as a version 3 record the way
  PS.com writes one (a millimetre, 30 samples a second, 100000 samples a device).
- ``record_to_messages``: a record (any version; it is upgraded first) as its scene and the state messages that
  replay it.
- ``merge_stream_into``: saving a stream over the record it came from, changing only what the stream and the
  scene changed (the rule of ``record_edit.merge_into``).
- ``as_version3``: a version 1 or 2 record read as version 3.

Only ``state`` messages make a record: commands and events go to the page live and are not kept.

It follows the Node-RED pane's ``core/stream.ts`` and PS.com's ``record-upgrade.js`` (with the parts of
``floor-frame.js``, ``roundtrip.js`` and ``geo-frame.js`` they use) step for step, since the page is the same one
and a record must come out the same from either: the same algorithm, in the same order of operations. It is
checked with numbers produced by them (``tests/conformance/stream.json``). Nothing here is tuned; a change
belongs there first.

What goes in and what comes out are the JavaScript's plain objects as dicts and lists, with its keys. Its ``null``
is ``None``; a key it leaves out (or sets to ``undefined``) is left out. A dict made here has its keys in the order
JavaScript holds them: keys that are whole numbers (``"2"``, ``"10"``) first, in rising order, then the rest as they
came. A number is rounded as ``Math.round`` rounds it (a half goes up). Nothing given is changed. No file and no
clock is read: a replay starts at ``opts["startAt"]``.

The scene is taken as the hub holds it (``core.normalize_scene``: devices are dicts with a text id, the names are
texts, a floor has four corners). A record and the messages may be anything.
"""
from __future__ import annotations

import math
import re
from decimal import ROUND_HALF_UP, Decimal

from ..errors import InputError
from .core import apply_state, finite, is_topic_name, parse_topic

SCHEMA_VERSION = 3

# PS.com's record.js: at most thirty samples a second per device, and at most this many in all
DEVICE_TRACE_MIN_GAP_MS = 1000 / 30
DEVICE_TRACE_MAX_SAMPLES = 100000

# A record keeps its times to the millisecond, so a 30/s trace read back from one has gaps of 33 ms (34 now and
# then), a little under DEVICE_TRACE_MIN_GAP_MS. The gap is compared at the record's millisecond, so such a trace
# goes round without losing every other sample.
_MIN_GAP_ON_RECORD_MS = math.floor(DEVICE_TRACE_MIN_GAP_MS)

# A floor's corners 1 and 2 closer than this [m] cannot say which way the site faces (roundtrip.js MIN_FLOOR_SPAN,
# 2026-12-16: a small floor, a strip of tape on a desk, is a floor; AR's two markers keep 0.2 m, which psbx has none of)
_MIN_FLOOR_SPAN = 0.01
_FLOOR_SOURCES = ("planes", "corners", "usd")
_MAX_NOTE = 40
_OFFICIAL_HANDLE = "physical-sandbox"  # the handle the first machines were registered under, as version 1
_LEGACY_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")
_EMPTY_SITE_NAME = {"ja": "現地", "en": "Site"}  # the site an upgraded record stands on when it carried no equipment
_NUMBER_TEXT = re.compile(r"[+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)")
_INDEX = re.compile(r"0|[1-9][0-9]{0,9}")
_UNDEFINED = object()  # JavaScript's undefined: a key that is not there


class MarkersTooClose(InputError):
    """The floor's first two corners are too close to say which way the site faces. ``key`` and ``params`` are
    PS.com's (``err.markersTooClose``, ``{span, min}``)."""

    def __init__(self, span_m: float):
        self.key = "err.markersTooClose"
        # as toFixed(2): a half goes up
        self.params = {"span": str(Decimal(span_m).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)), "min": _MIN_FLOOR_SPAN}
        super().__init__(f"The floor's first two corners are {self.params['span']} m apart: they must be at least {_MIN_FLOOR_SPAN} m apart")


# ---- JavaScript's ways, where Python's differ ----

def _round(v):
    """``Math.round``: to the nearest whole number, a half going up (Python's ``round`` sends a half to the even one)."""
    if not math.isfinite(v):
        return v
    low = math.floor(v)
    return low + 1 if v - low >= 0.5 else low


def _round3(v):
    """Below a millimetre means nothing (PS.com's record.js)."""
    return _round(v * 1000) / 1000


def _is_object(v) -> bool:
    return isinstance(v, dict)


def _is_number(v) -> bool:
    """``typeof v === 'number'``: also a number that is not finite."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_xyz(v) -> bool:
    return isinstance(v, list) and len(v) == 3 and all(finite(n) for n in v)


def _list(v) -> list:
    return v if isinstance(v, list) else []


def _get(v, key):
    """``v?.[key]``: what a dict has under a key, and undefined of anything else."""
    return v.get(key, _UNDEFINED) if isinstance(v, dict) else _UNDEFINED


def _prop(v, key):
    """``v[key]``: as ``_get``, but nothing can be read of null."""
    if v is None:
        raise TypeError(f"Cannot read {key!r} of null")
    return _get(v, key)


def _truthy(v) -> bool:
    return not (v is None or v is _UNDEFINED or v is False or v == "" or (_is_number(v) and (v == 0 or v != v)))


def _same(a, b) -> bool:
    """``a === b`` for what JSON can hold (a list or a dict is only itself)."""
    if _is_number(a) and _is_number(b):
        return a == b
    if isinstance(a, (str, bool)) and type(a) is type(b):
        return a == b
    return a is b


def _is_index(key: str) -> bool:
    return key[:1] in "0123456789" and key != "" and _INDEX.fullmatch(key) is not None and int(key) < 4294967295


def _ordered(table: dict) -> dict:
    """A dict with its keys in the order JavaScript holds them (the same dict when that is its order)."""
    indices = [k for k in table if _is_index(k)]
    if not indices:
        return table
    indices.sort(key=int)
    out = {k: table[k] for k in indices}
    out.update((k, v) for k, v in table.items() if k not in out)
    return out


def _clone(v):
    """``structuredClone``: a copy all the way down."""
    if isinstance(v, dict):
        return _ordered({k: _clone(x) for k, x in v.items()})
    return [_clone(x) for x in v] if isinstance(v, list) else v


def _held(v):
    """A value as JavaScript holds it once read: every dict's keys in its order. The same object where nothing
    is out of order."""
    if isinstance(v, dict):
        out = _ordered({k: _held(x) for k, x in v.items()})
        return v if list(out) == list(v) and all(out[k] is v[k] for k in v) else out
    if isinstance(v, list):
        out = [_held(x) for x in v]
        return v if all(a is b for a, b in zip(out, v)) else out
    return v


def _spread(v) -> dict:
    """``{ ...v }`` of a dict or a list (a list's keys are its indices)."""
    return dict(v) if isinstance(v, dict) else {str(i): x for i, x in enumerate(v)}


def _text(v) -> str:
    """``String(v)``, as a key or a topic is made of a value that is not a text."""
    if isinstance(v, str):
        return v
    if v is _UNDEFINED:
        return "undefined"
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return ",".join("" if x is None else _text(x) for x in v)
    if isinstance(v, dict):
        return "[object Object]"
    if v != v:
        return "NaN"
    if math.isinf(v):
        return "Infinity" if v > 0 else "-Infinity"
    return str(int(v)) if v == int(v) and abs(v) < 1e21 else repr(v)


def _to_number(v):
    """What JavaScript's arithmetic reads a value as (a list or a dict is read as no number here)."""
    if isinstance(v, bool):
        return int(v)
    if _is_number(v):
        return v
    if v is None:
        return 0
    if isinstance(v, str):
        text = v.strip()
        if text == "":
            return 0
        if _NUMBER_TEXT.fullmatch(text):
            return float(text)
        if re.fullmatch(r"[+-]?Infinity", text):
            return -math.inf if text.startswith("-") else math.inf
        for digits, base in ((r"0[xX][0-9a-fA-F]+", 16), (r"0[oO][0-7]+", 8), (r"0[bB][01]+", 2)):
            if re.fullmatch(digits, text):
                return int(text[2:], base)
    return math.nan


# ---- where a record is on the earth (PS.com's geo-frame.js) ----

def _parse_anchor(raw) -> dict | None:
    """A record's ``anchor`` read strictly: ``{lat, lon, bearingDeg}`` with the bearing in 0..360, or None."""
    if not _is_object(raw):
        return None
    lat, lon, bearing = raw.get("lat"), raw.get("lon"), raw.get("bearingDeg", 0)
    if not finite(lat) or not finite(lon) or not finite(bearing):
        return None
    if abs(lat) > 90 or abs(lon) > 180:
        return None
    # JavaScript's % keeps the sign of what is divided, so it is done twice
    turned = bearing % 360 if isinstance(bearing, int) else math.fmod(math.fmod(bearing, 360) + 360, 360)
    return {"lat": lat, "lon": lon, "bearingDeg": turned}


def anchor_of_scene(scene: dict) -> dict | None:
    """A scene's public background as a record's ``anchor``, or None."""
    bg = _get(scene, "background")
    if not _truthy(bg) or not _same(_get(bg, "kind"), "geo"):
        return None
    return _parse_anchor(bg)


def background_of_anchor(raw) -> dict | None:
    """A record's ``anchor`` as a public background, or None."""
    anchor = _parse_anchor(raw)
    return {"kind": "geo", **anchor} if anchor else None


# ---- the camera the floor was decided with ----

# The backgrounds a camera is decided over: a picture, a video, the camera. A 3D or public background and an
# empty stage are looked at from anywhere, so no camera is kept for them.
_CAMERA_BACKGROUNDS = ("still", "video", "camera")


def _numbers(v, n: int | None = None) -> bool:
    return isinstance(v, list) and (n is None or len(v) == n) and all(finite(x) for x in v)


def parse_camera(raw) -> dict | None:
    """A camera read strictly, ``{intr: {fx, fy, cx, cy, width, height, dist}, extr: {R: [9], t: [3]}}`` (only
    those numbers; width and height above 0), or None. ``dist`` is ``[]`` when it is missing or not numbers, as
    Node-RED's ``cameraOf`` and PS.com's record.js write it."""
    if not _is_object(raw) or not _is_object(raw.get("intr")) or not _is_object(raw.get("extr")):
        return None
    intr, extr = raw["intr"], raw["extr"]
    if not all(finite(intr.get(k)) for k in ("fx", "fy", "cx", "cy", "width", "height")) or intr["width"] <= 0 or intr["height"] <= 0:
        return None
    if not _numbers(extr.get("R"), 9) or not _numbers(extr.get("t"), 3):
        return None
    out_intr = {k: intr[k] for k in ("fx", "fy", "cx", "cy", "width", "height")}
    out_intr["dist"] = list(intr["dist"]) if _numbers(intr.get("dist")) else []
    return {"intr": out_intr, "extr": {"R": list(extr["R"]), "t": list(extr["t"])}}


def camera_of_scene(scene: dict) -> dict | None:
    """A scene's camera as a record's ``camera``: only over a picture, a video or the camera, or None."""
    bg = _get(scene, "background")
    if not _is_object(bg) or _get(bg, "kind") not in _CAMERA_BACKGROUNDS:
        return None
    return parse_camera(_get(scene, "camera"))


def camera_to_site(camera: dict, frame: dict) -> dict:
    """A camera of the stage's world as the record's site sees it (Node-RED's ``cameraToSite``): the world is the
    frame's (``_from_site``: world = W·site + origin, the yaw turning +x towards +z), so site→camera is R·W and
    R·origin + t. The lens stays as it is."""
    c, s = math.cos(frame["yaw"]), math.sin(frame["yaw"])
    w = [c, 0, -s, 0, 1, 0, s, 0, c]
    r = camera["extr"]["R"]
    o = [frame["origin"]["x"], frame["origin"]["y"], frame["origin"]["z"]]
    turned = [r[3 * i] * w[j] + r[3 * i + 1] * w[3 + j] + r[3 * i + 2] * w[6 + j] for i in range(3) for j in range(3)]
    t = [r[3 * i] * o[0] + r[3 * i + 1] * o[1] + r[3 * i + 2] * o[2] + camera["extr"]["t"][i] for i in range(3)]
    return {"intr": _clone(camera["intr"]), "extr": {"R": turned, "t": t}}


# ---- the floor's frame (PS.com's roundtrip.js and floor-frame.js) ----

def _site_frame(a: dict, b: dict) -> dict:
    """The site frame of two points: the origin at the first, +x level towards the second, +y up."""
    dx = b["x"] - a["x"]
    dz = b["z"] - a["z"]
    span = math.hypot(dx, dz)
    if span < _MIN_FLOOR_SPAN:
        raise MarkersTooClose(span)
    return {"origin": {"x": a["x"], "y": a["y"], "z": a["z"]}, "yaw": math.atan2(dz, dx), "spanM": span}


def _to_site(point: dict, frame: dict) -> dict:
    dx = point["x"] - frame["origin"]["x"]
    dz = point["z"] - frame["origin"]["z"]
    c = math.cos(-frame["yaw"])
    s = math.sin(-frame["yaw"])
    return {"x": dx * c - dz * s, "y": point["y"] - frame["origin"]["y"], "z": dx * s + dz * c}


def _from_site(point: dict, frame: dict) -> dict:
    c = math.cos(frame["yaw"])
    s = math.sin(frame["yaw"])
    return {"x": frame["origin"]["x"] + (point["x"] * c - point["z"] * s),
            "y": frame["origin"]["y"] + point["y"],
            "z": frame["origin"]["z"] + (point["x"] * s + point["z"] * c)}


def _mm_point(point: dict) -> dict:
    return {"x": _round3(point["x"]), "y": _round3(point["y"]), "z": _round3(point["z"])}


def _floor_from_world(points4: list) -> tuple[dict, dict]:
    """The site frame from corner 1 → corner 2, and the four corners in it (millimetres), as a floor the page
    decided from clicked corners."""
    frame = _site_frame(points4[0], points4[1])
    return frame, {"source": "corners", "corners": [_mm_point(_to_site(point, frame)) for point in points4]}


def _markers_of_frame(frame: dict) -> list:
    """The two markers a site frame stands for: the site's origin and (spanM, 0, 0)."""
    return [_from_site({"x": 0, "y": 0, "z": 0}, frame), _from_site({"x": frame["spanM"], "y": 0, "z": 0}, frame)]


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2  # as JavaScript counts a text


def _floor_corners(raw) -> list | None:
    """The four corners of a record's floor (``parseFloor``), or None when it is not a floor."""
    if not _is_object(raw) or not any(_same(raw.get("source"), s) for s in _FLOOR_SOURCES):
        return None
    if not isinstance(raw.get("corners"), list) or len(raw["corners"]) != 4:
        return None
    corners = []
    for c in raw["corners"]:
        if not _is_object(c) or not finite(c.get("x")) or not finite(c.get("y")) or not finite(c.get("z")):
            return None
        note = c.get("note")
        if note is not None and (not isinstance(note, str) or _utf16_length(note) > _MAX_NOTE):
            return None
        corners.append({"x": c["x"], "y": c["y"], "z": c["z"]})
    return corners


def _scene_floor(raw) -> dict | None:
    """A record's floor as the scene has it: the corners (notes left out) and the lengths of 1→2 and 2→3."""
    corners = _floor_corners(raw)
    if not corners:
        return None

    def length(a, b):
        return _round3(math.hypot(b["x"] - a["x"], b["y"] - a["y"], b["z"] - a["z"]))

    return {"corners": corners, "edgesM": [length(corners[0], corners[1]), length(corners[1], corners[2])]}


# ---- states → a record ----

def messages_to_record(scene: dict, messages: list, opts: dict | None = None) -> dict:
    """The state messages of a stream as a version 3 record on ``scene``: ``{record, skipped}``.
    ``opts``: ``{title?, basedOn?}``.

    ``skipped`` is each outside name that came with state messages but answers to no device, once, in the order
    first seen: those messages move nothing and are left out. Everything else that is left out (commands, events,
    other sites, rubbish, an older ``at``, a sample inside the 30/s gap) is left out silently, as the page leaves
    it out."""
    opts = opts or {}
    by_id = {d["id"]: d for d in scene["devices"]}
    names = scene["names"]
    stream_names = scene.get("streamNames") or {}
    store: dict = {}
    samples: dict = {}
    skipped: list = []

    for message in messages:
        topic = parse_topic(_text(_get(message, "topic")))
        if not topic or topic["kind"] != "state" or topic["site"] != scene["site"]:
            continue
        payload = message.get("payload")
        if not _is_object(payload) or not finite(payload.get("at")):
            continue

        device_id = names.get(topic["id"])
        if device_id is None:
            device_id = stream_names.get(topic["id"])
        device = by_id.get(device_id) if isinstance(device_id, str) else None
        if not device:
            if topic["id"] not in skipped:
                skipped.append(topic["id"])
            continue

        # Only a mover and an item have samples: a mover's joints, position and yaw, an item's place. An item's
        # parent is not recorded (a record keeps states only): its ``xyz`` becomes a position sample of that device.
        is_item = device.get("type") == "item"
        if not apply_state(store, device["id"], "item" if is_item else "mover", payload):
            continue
        fields = {"position": [_round3(v) for v in payload["xyz"]]} if is_item else _mover_fields(payload)

        trace = samples.setdefault(device["id"], [])
        if len(trace) >= DEVICE_TRACE_MAX_SAMPLES:
            continue
        if trace and _round(payload["at"] - trace[-1]["at"]) < _MIN_GAP_ON_RECORD_MS:
            continue
        trace.append({"at": payload["at"], **fields})

    traces = []
    for d in scene["devices"]:
        if d["id"] not in samples:
            continue
        run = samples[d["id"]]
        first = run[0]["at"]
        traces.append({"deviceId": d["id"],
                       "samples": [{"t": _round3((s["at"] - first) / 1000), **{k: v for k, v in s.items() if k != "at"}} for s in run]})

    markers: list = []
    floor = None
    if scene.get("floor"):
        frame, floor = _floor_from_world(scene["floor"]["corners"])
        markers = [{"id": str(i + 1), **_mm_point(_to_site(point, frame))} for i, point in enumerate(_markers_of_frame(frame))]

    record: dict = {"schemaVersion": SCHEMA_VERSION}
    if _truthy(opts.get("title")):
        record["name"] = opts["title"]
    if _truthy(opts.get("basedOn")):
        record["basedOn"] = opts["basedOn"]
    record["frame"] = {"frameId": "site", "up": "+Y", "unit": "m"}
    record["markers"] = markers
    if floor:
        record["floor"] = floor
    camera = camera_of_scene(scene)
    if camera:
        # In the record's site, as its floor is: through the frame its floor's corners make
        record["camera"] = camera_to_site(camera, frame) if floor else camera
    if _truthy(scene.get("siteFrameId")):
        record["siteFrameId"] = scene["siteFrameId"]
    anchor = anchor_of_scene(scene)
    if anchor:
        record["anchor"] = anchor
    record["equipment"] = {"site": {"id": scene["site"]}, "devices": _clone(scene["devices"])}
    record["names"] = _ordered(dict(names))
    record["traces"] = traces
    record["routes"] = []
    return {"record": record, "skipped": skipped}


def _mover_fields(payload: dict) -> dict:
    """A mover's sample fields from a state that was taken: whatever of position, yaw and joints it carried, rounded."""
    given = payload.get("joints")
    joints = {name: _round3(angle) for name, angle in _ordered(given).items() if is_topic_name(name) and finite(angle)} if _is_object(given) else {}
    fields: dict = {}
    if _is_xyz(payload.get("position")):
        fields["position"] = [_round3(v) for v in payload["position"]]
    if finite(payload.get("yaw")):
        fields["yaw"] = _round3(payload["yaw"])
    if joints:
        fields["joints"] = joints
    return fields


# ---- a record → its scene and states ----

def record_to_messages(record, opts: dict | None = None) -> dict:
    """A record as its scene and the state messages that replay it, ``{scene, messages}``: per sample,
    ``ps/<site>/<outside name>/state`` with ``at = startAt + t·1000`` (to the millisecond), in time order.
    ``opts``: ``{startAt?, site?}``.

    The site is ``opts["site"]``, else the record's ``equipment.site.id``, else ``local``. The names are the
    record's (every device to itself when it has none); a device with a trace but no outside name answers to its
    own id in ``scene["streamNames"]``, so every trace can be streamed without the record that is saved later
    gaining a name it did not have. A record carries no picture; a record with an ``anchor`` brings its public
    background, and one without brings the camera its floor was decided with (its ``camera``, when well formed)."""
    opts = opts or {}
    rec = as_version3(record)
    equipment = _get(rec, "equipment")
    devices = _clone([d for d in _list(_get(equipment, "devices")) if _is_object(d) and isinstance(d.get("id"), str)])
    record_site = _get(_get(equipment, "site"), "id")
    site = opts["site"] if opts.get("site") is not None else (record_site if is_topic_name(record_site) else "local")
    start_at = opts["startAt"] if opts.get("startAt") is not None else 0

    given = _get(rec, "names")
    if _is_object(given):
        names = _ordered({name: device_id for name, device_id in given.items() if isinstance(device_id, str)})
    else:
        names = _ordered({d["id"]: d["id"] for d in devices})
    first_name: dict = {}
    for name, device_id in names.items():
        first_name.setdefault(device_id, name)
    stream_names: dict = {}

    def outside_of(device_id: str):
        if device_id in first_name:
            return first_name[device_id]
        if device_id in names:
            return None  # its id is another device's outside name
        stream_names[device_id] = device_id
        return device_id

    by_id = {d["id"]: d for d in devices}
    messages = []
    for trace in _list(_get(rec, "traces")):
        device_id = _get(trace, "deviceId")
        device = by_id.get(device_id) if isinstance(device_id, str) else None
        if not device:
            continue
        timed = [s for s in _list(trace.get("samples")) if _is_object(s) and finite(s.get("t"))]
        if not timed:
            continue
        outside = outside_of(device["id"])
        if outside is None:
            continue
        topic = f"ps/{_text(site)}/{outside}/state"
        for sample in timed:
            at = start_at + _round(sample["t"] * 1000)
            payload = _item_payload(at, device, sample) if device.get("type") == "item" else _mover_payload(at, sample)
            if payload:
                messages.append({"topic": topic, "payload": payload, "at": at})
    messages.sort(key=lambda m: m["at"])  # stable: devices keep their order at the same time

    frame_id = _get(rec, "siteFrameId")
    background = background_of_anchor(_get(rec, "anchor"))
    scene = {
        "site": site,
        "siteFrameId": frame_id if isinstance(frame_id, str) and frame_id else None,
        "background": background,
        "camera": None if background else parse_camera(_get(rec, "camera")),
        "floor": _scene_floor(_get(rec, "floor")),
        "devices": devices,
        "names": names,
    }
    if stream_names:
        scene["streamNames"] = _ordered(stream_names)
    return {"scene": scene, "messages": messages}


def _item_payload(at, device: dict, sample: dict) -> dict | None:
    if not _is_xyz(sample.get("position")):
        return None
    payload = {"at": at, "type": "item"}
    if "parent" in device:
        payload["parent"] = device["parent"]
    payload["xyz"] = list(sample["position"])
    return payload


def _mover_payload(at, sample: dict) -> dict | None:
    has_joints = _is_object(sample.get("joints"))
    has_position = _is_xyz(sample.get("position"))
    if not has_joints and not has_position:
        return None
    payload = {"at": at}
    if has_joints:
        payload["joints"] = _ordered(dict(sample["joints"]))
    if has_position:
        payload["position"] = list(sample["position"])
    if finite(sample.get("yaw")):
        payload["yaw"] = sample["yaw"]
    return payload


# ---- saving a stream over the record it came from ----

def merge_stream_into(base_record: dict, scene: dict, messages: list) -> dict:
    """Saving a stream over ``base_record``: a copy where

    - each device ``messages`` carry gets its trace replaced (or added) by theirs. The caller passes only what
      came in after the record was opened: a trace nothing new came for is kept exactly as the record has it,
      samples, precision and fields;
    - each device whose pose the scene changed in x, y or yaw gets those three, keeping its roll and pitch; its z
      is the scene's when the scene stands it above the floor (a table top), and the record's when the scene has
      it on the floor (z 0: an arm standing on a table the scene does not show stays up there); a device with no
      pose takes the scene's;
    - each device takes the scene's ``render`` (its colour, 「色…」), or loses it when the scene has none;
    - a device the scene has and the base does not is added, with the outside names the scene gives it;

    and everything else (every other top-level key, device, trace and field) stays as it was. A record older
    than version 3 is upgraded first (``as_version3``); a version 3 record is used exactly as it is."""
    out = _clone(as_version3(base_record))
    if not _is_object(out):
        raise TypeError("The record to save over is not an object")

    if not _is_object(out.get("equipment")):
        out["equipment"] = {}
    if not isinstance(out["equipment"].get("devices"), list):
        out["equipment"]["devices"] = []
    devices = out["equipment"]["devices"]
    for wanted in scene["devices"]:
        wanted_id = _get(wanted, "id")
        held = next((d for d in devices if _is_object(d) and _same(_get(d, "id"), wanted_id)), None)
        if held is None:
            devices.append(_clone(wanted))
            if _is_object(out.get("names")):
                for name, device_id in _ordered(scene["names"]).items():
                    if _same(device_id, wanted_id) and name not in out["names"]:
                        out["names"][name] = device_id
                out["names"] = _ordered(out["names"])
            continue
        # Its colour (「色…」, render) is the scene's: given there, written; taken away there, taken away
        if "render" in wanted:
            held["render"] = _clone(wanted["render"])
        else:
            held.pop("render", None)
        wanted_pose = wanted.get("pose")
        if not _is_object(wanted_pose) or not _is_xyz(wanted_pose.get("xyz")) or not _is_xyz(wanted_pose.get("rpy")):
            continue
        pose = held.get("pose")
        if not (_is_object(pose) and _is_xyz(pose.get("xyz")) and _is_xyz(pose.get("rpy"))):
            held["pose"] = _clone(wanted_pose)
            continue
        x, y, scene_z = wanted_pose["xyz"]
        yaw = wanted_pose["rpy"][2]
        # Above the floor, the scene's height is the one set (a table top); on it, the record's stays
        z = scene_z if scene_z != 0 else pose["xyz"][2]
        if x == pose["xyz"][0] and y == pose["xyz"][1] and z == pose["xyz"][2] and yaw == pose["rpy"][2]:
            continue
        held["pose"] = {**pose, "xyz": [x, y, z], "rpy": [pose["rpy"][0], pose["rpy"][1], yaw]}

    # On a public background the record says where it is now; on a picture its own place is kept
    anchor = anchor_of_scene(scene)
    if anchor:
        out["anchor"] = anchor
    streamed = messages_to_record(scene, messages)["record"]
    # Over a picture, a video or the camera, the camera of now (in the site's frame) is the one kept; else the
    # record's stays
    if "camera" in streamed:
        out["camera"] = streamed["camera"]
    if not isinstance(out.get("traces"), list):
        out["traces"] = []
    for trace in streamed["traces"]:
        at = next((i for i, t in enumerate(out["traces"]) if _is_object(t) and _same(_get(t, "deviceId"), trace["deviceId"])), -1)
        if at < 0:
            out["traces"].append(trace)
        else:
            out["traces"][at] = {**out["traces"][at], "samples": trace["samples"]}
    return out


# ---- reading versions 1 and 2 as version 3 (PS.com's record-upgrade.js) ----

def as_version3(record):
    """A record as version 3, with every device's ``product`` and ``endEffector`` as the record wrote them.

    A version 3 record (and anything that is not a record) comes back as it is, the same object. An older one is
    upgraded as PS.com upgrades it, and then each device gets back the product and end effector it was written
    with (a placement's ``robotId``): here a bare product (``mybot``) names a machine of this computer, found
    before the catalog, so the catalog ref (``physical-sandbox/mybot:1``) that PS.com's readers mend it into
    would point somewhere else. The record given is never changed."""
    if not _is_object(record):
        return record
    version = record.get("schemaVersion")
    if _is_number(version) and version >= SCHEMA_VERSION:
        return record
    record = _held(record)
    written: dict = {}
    for d in _list(_get(_get(record, "equipment"), "devices")):
        if _is_object(d) and isinstance(d.get("id"), str):
            written[d["id"]] = d
    for p in _list(record.get("placements")):
        if _is_object(p) and isinstance(p.get("assetId"), str):
            written[p["assetId"]] = {"product": p.get("robotId", _UNDEFINED)}
    upgraded = _upgrade(record)
    devices = []
    for d in upgraded["equipment"]["devices"]:
        was = written.get(d["id"]) if _is_object(d) and isinstance(d.get("id"), str) else None
        if was is None:
            devices.append(d)
            continue
        kept = dict(d)
        for key in ("product", "endEffector"):
            if key in was:
                if was[key] is _UNDEFINED:
                    kept.pop(key, None)
                else:
                    kept[key] = was[key]
        devices.append(kept)
    return {**upgraded, "equipment": {**upgraded["equipment"], "devices": devices}}


def _upgrade(project: dict) -> dict:
    """A version 1 or 2 record as version 3 (``upgradeProject``):

    - no equipment → an empty site named after ``siteId``, and an empty names table
    - each placement → a device at the end of ``equipment.devices``, answering to its own id
    - routes and a placed robot's trace → by ``deviceId``, positions in ROS, and ``t`` in seconds from the first
      (version 2 wrote the viewer's clock, in milliseconds); a device's trace stays as it was
    - ``equipment.site.places`` is dropped

    Version 1 wrote its turns with the opposite sign and did not keep the frame, so there is nothing to put them
    right with: its turns are read as version 2's."""
    rest = {k: v for k, v in project.items() if k != "placements"}
    placed = [_placement_to_device(p) for p in _list(project.get("placements")) if isinstance(p, (dict, list))]

    given = project.get("equipment")
    if isinstance(given, (dict, list)):
        base = given
    else:
        site_id = project.get("siteId")
        base = {"site": {"id": site_id if site_id is not None else "local", "displayName": dict(_EMPTY_SITE_NAME)}, "devices": []}
    base_devices = _list(_get(base, "devices"))
    equipment = _spread(base)
    if "site" in equipment and _is_object(base):
        equipment["site"] = _site_without_places(base["site"])
    equipment["devices"] = [*base_devices, *placed]

    if _is_object(project.get("names")):
        names = dict(project["names"])
    else:
        names = {d["id"]: d["id"] for d in base_devices if _is_object(d) and isinstance(d.get("id"), str)}
    for device in placed:
        if "id" in device:
            names[_text(device["id"])] = device["id"]

    return _with_catalog_refs({
        **rest,
        "schemaVersion": SCHEMA_VERSION,
        "routes": [_upgrade_route(r) for r in _list(project.get("routes"))],
        "traces": [_upgrade_trace(t) for t in _list(project.get("traces"))],
        "equipment": equipment,
        "names": _ordered(names),
    })


def _site_to_ros(x, y, z) -> list:
    """The site frame (+y up) and ROS (+Z up) are two conventions for one place: ROS (x, y, z) is the site's
    (x, −z, y). ``0 - z``, so a zero stays a zero."""
    return [None if x is _UNDEFINED else x, 0 - _to_number(z), None if y is _UNDEFINED else y]


def _site_yaw_to_ros(yaw):
    """A turn in the site frame (about +y, 0 the model's rest heading) as the ROS yaw of the same heading: a
    quarter turn on, kept in (−π, π]."""
    quarter = math.pi / 2
    angle = _to_number(yaw + repr(quarter)) if isinstance(yaw, str) else _to_number(yaw) + quarter
    if not math.isfinite(angle):
        return math.nan
    turned = math.atan2(math.sin(angle), math.cos(angle))
    return math.pi if turned == -math.pi else turned


def _placement_to_device(p) -> dict:
    """A version 2 placement (site frame) as the device version 3 writes. Its id is the asset id it had (``a1`` …),
    so the routes and traces that named it still do."""
    device = {}
    if _get(p, "assetId") is not _UNDEFINED:
        device["id"] = p["assetId"]
    if _get(p, "robotId") is not _UNDEFINED:
        device["product"] = p["robotId"]
    yaw = _get(p, "yaw")
    device.update(owner="viewer", parent="site",
                  pose={"xyz": _site_to_ros(_get(p, "x"), _get(p, "y"), _get(p, "z")),
                        "rpy": [0, 0, _site_yaw_to_ros(0 if yaw is _UNDEFINED or yaw is None else yaw)]})
    return device


def _site_without_places(site):
    """A site description as version 3 has it: ``places`` is gone."""
    return {k: v for k, v in site.items() if k != "places"} if _is_object(site) and "places" in site else site


def _ref_of(product: str) -> str:
    """A bare id of the first machines as its catalog reference; anything else as it is."""
    return f"{_OFFICIAL_HANDLE}/{product}:1" if _LEGACY_ID.fullmatch(product) else product


def _with_catalog_refs(project: dict) -> dict:
    """A device's ``product`` or ``endEffector`` with no ``/`` (``so101``) becomes the catalog's
    ``physical-sandbox/so101:1``. (``as_version3`` then puts back the ones the record wrote.)"""
    devices = project["equipment"]["devices"]

    def bare(v) -> bool:
        return isinstance(v, str) and "/" not in v

    if not any(_is_object(d) and (bare(d.get("product")) or bare(d.get("endEffector"))) for d in devices):
        return project
    mended_devices = []
    for d in devices:
        if not isinstance(d, (dict, list)):
            mended_devices.append(d)
            continue
        mended = _spread(d)
        for key in ("product", "endEffector"):
            if bare(_get(d, key)):
                mended[key] = _ref_of(d[key])
        mended_devices.append(mended)
    return {**project, "equipment": {**project["equipment"], "devices": mended_devices}}


def _first_t(items: list):
    """The first ``t`` of a run: the first item that has a number."""
    return next((item["t"] for item in items if _is_number(_get(item, "t"))), _UNDEFINED)


def _timed_if_any(items: list) -> list:
    """Only the items with a time, when any has one; a run that never had times is left whole."""
    return items if _first_t(items) is _UNDEFINED else [item for item in items if _is_number(_get(item, "t"))]


def _since(t, first):
    """A time on the viewer's clock [ms] as version 3 has every ``t``: seconds from the first of its run, to the
    millisecond."""
    return t if first is _UNDEFINED else _round(t - first) / 1000


def _upgrade_route(route):
    if not _is_object(route) or "assetId" not in route:
        return route
    waypoints = _timed_if_any(_list(route.get("waypoints")))
    first = _first_t(waypoints)
    out = {}
    if "routeId" in route:
        out["routeId"] = route["routeId"]
    out["deviceId"] = route["assetId"]
    if "note" in route:
        out["note"] = route["note"]
    out["waypoints"] = []
    for w in waypoints:
        point = {}
        if _prop(w, "order") is not _UNDEFINED:
            point["order"] = w["order"]
        if _prop(w, "t") is not _UNDEFINED:
            point["t"] = _since(w["t"], first)
        point["position"] = _site_to_ros(_prop(w, "x"), _prop(w, "y"), _prop(w, "z"))
        out["waypoints"].append(point)
    return out


def _upgrade_trace(trace):
    # A device's trace is already in ROS and in seconds
    if not _is_object(trace) or "assetId" not in trace:
        return trace
    samples = _timed_if_any(_list(trace.get("samples")))
    first = _first_t(samples)
    out = {"deviceId": trace["assetId"], "samples": []}
    for s in samples:
        sample = {}
        if _prop(s, "t") is not _UNDEFINED:
            sample["t"] = _since(s["t"], first)
        sample["position"] = _site_to_ros(_prop(s, "x"), _prop(s, "y"), _prop(s, "z"))
        if _is_number(_prop(s, "yaw")):
            sample["yaw"] = _site_yaw_to_ros(s["yaw"])
        out["samples"].append(sample)
    return out

"""The MCP's stage tools: the agent works on the running stage (``psbx stage``) as the Node-RED plugin's MCP lets
it work on the pane, with the same tools, names, arguments and answers (its ``plugin/mcp.ts`` and
``plugin/tools/*.ts``; its flow tools are Node-RED's alone).

This server is another process: it finds the stage by ``stage.json`` in the cache folder (``hub/whereabouts.py``:
its address and the agent key, readable by this user only) and calls its HTTP calls with that key, the page's own (``scene``,
``scene/place``, ``stream/stop``, ``record/save``, ...) and the ones for an agent (``agent/...``, ``hub/agent.py``).
With no stage running, every tool says, in both languages, to start ``psbx stage``.

The picture (``ps_pane_frames``) comes from the stage's page open in a browser, and only while the person has
turned on 「エージェントに映像を渡す」 on its bar; it goes to this MCP client only, never to PS.com.
"""

import inspect
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Annotated, Literal

from mcp.types import CallToolResult, ImageContent, TextContent
from pydantic import Field

from ..hub import whereabouts

# What the agent is told, to pass on to the person, who may read either language
WORDS = {
    "notRunning": "Physical Sandbox のステージが動いていません。この PC で psbx stage を起動してください"
                  " / The Physical Sandbox stage is not running: ask the person to start psbx stage on this computer "
                  "(these tools work on the running stage, and its page open in a browser)",
    "nothingToPlay": "再生できるメッセージがありません / There is nothing to play",
    "leftOut": "Some messages were left out or move nothing: invalid ones (fix them by the reason), otherSite (the scene takes its own site only) "
               "and unknownNames (no placed device answers to these names: place it with ps_scene_place, or use a device id)",
    "unsent": "Kept on this machine as unsent: it goes to PS.com when the person signs in or PS.com can be reached again (the page shows it in red)",
    "noStates": "There are no states to check: play or open a record first / チェックできる状態がありません",
    "badGeoPlace": "緯度と経度を「42.65132, 143.18545」の形で指定してください",
    "geoNotFound": "この住所は見つかりませんでした。市町村名から入力するか、緯度と経度を入力してください",
    "geoSearchFailed": "住所を検索できませんでした。時間をおいてもう一度お試しいただくか、緯度と経度を入力してください",
}

# The English beside the stage's words for each reason a call is refused (the Node-RED tools' own)
ENGLISH = {
    "bad-place": "give a product and where to place it (xyz: [x, y] in metres)",
    "id-taken": "that id is in use already: choose another",
    "no-product": "no such robot: see ps_machines_list",
    "no-device": "the scene has no device of that id",
    "no-record": "give a PS.com record (handle/name or handle/name:version)",
    "bad-ref": "give a PS.com record (handle/name or handle/name:version)",
    "offline": "PS.com could not be reached",
    "sign-in": "sign in to PS.com (in the pane)",
    "not-found": "the record was not found",
    "bad-name": "name: 2 to 39 lowercase letters, digits or -, starting and ending with a letter or digit",
    "bad-mode": "mode is new or over",
    "not-own": "only a PS.com record of the signed-in account, open in the pane, can be saved over (mode over)",
    "taken": "a record of that name exists already: choose another name",
    "busy": "a save is under way: try again when it has finished",
    "bad-geo-place": "give place (an address in Japan, or \"latitude, longitude\"), lat and lon, or off: true",
    "geo-not-found": "GSI's address search found no place: try from the municipality, or give the latitude and longitude",
    "geo-search-failed": "GSI's address search could not be reached: give the latitude and longitude instead",
}

MODES = ("off", "notify", "stopRobot", "stopAll")
FRAMES_MAX, FRAME_MAX_SIDE = 6, 1280  # as hub/agent.py checks them
REF = "A device id of the scene, or a product (handle/name:version, or a bare name)."
MESSAGES = ("MQTT messages as {topic, payload}: topic ps/<site>/<id>/state (or /command, /event), the site the scene's and the id a device's outside name "
            "(a placed device answers to its own id); payload {at: milliseconds, joints: {name: radians}} for a robot's joints, "
            "{at, position: [x, y, z], yaw} for where it is (site frame, metres and radians), {at, type: \"item\", parent, xyz} for a box.")
TIMES = (f"Seconds into the current stream (the opened record and what came in since) as a saved record would replay it; at most {FRAMES_MAX}. "
         "Each device counts from its own first state, as a saved record keeps it (ps_record_save). "
         "Each frame shows every device at its latest state at that time (a time past the end shows the last states). "
         "Leave out for one frame of what the page shows now.")
ADDRESS_SEARCH = "https://msearch.gsi.go.jp/address-search/AddressSearch"
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the stage is on this computer


class Told(Exception):
    """A refusal, in the words the agent is given."""


def _text(value) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(value, ensure_ascii=False))])


def _failed(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], is_error=True)


def _refusal_words(status: int, body) -> str:
    """A call's refusal as the agent is told it: the stage's words, then the English."""
    if not isinstance(body, dict):
        return f"ステージが答えられませんでした / The stage could not answer (HTTP {status})"
    reason = body.get("reason") if isinstance(body.get("reason"), str) else ""
    words = body.get("message") if isinstance(body.get("message"), dict) else {}
    ja = body.get("error") if isinstance(body.get("error"), str) and body["error"] else words.get("ja") or reason or f"HTTP {status}"
    en = ENGLISH.get(reason) or words.get("en") or f"refused ({reason or status})"
    detail = body.get("detail")
    if ja == en:
        return ja
    return f"{ja} / {en}" + (f" ({detail})" if isinstance(detail, str) and detail and reason not in ENGLISH else "")


def call(method: str, path: str, body=None, timeout: float = 30):
    """One of the running stage's calls: its JSON answer. Told when no stage runs or the call is refused."""
    kept = whereabouts.read()
    if kept is None:
        raise Told(WORDS["notRunning"])
    data = None if body is None else json.dumps(body).encode()
    head = {"Authorization": f"Bearer {kept['agentKey']}", **({"Content-Type": "application/json"} if data is not None else {})}
    request = urllib.request.Request(f"{kept['url']}physical-sandbox/{path}", data=data, method=method, headers=head)
    try:
        with _NO_PROXY.open(request, timeout=timeout) as r:
            raw = r.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        try:
            answer = json.loads(e.read())
        except ValueError:
            answer = None
        raise Told(_refusal_words(e.code, answer)) from None
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise Told(WORDS["notRunning"]) from e


def _tool(fn):
    """Every stage tool: a refusal is answered as an error in the agent's words."""
    def run(*args, **kwargs) -> CallToolResult:
        try:
            return fn(*args, **kwargs)
        except Told as e:
            return _failed(str(e))
    run.__name__, run.__doc__, run.__wrapped__ = fn.__name__, fn.__doc__, fn
    run.__annotations__ = {**fn.__annotations__, "return": CallToolResult}
    run.__signature__ = inspect.signature(fn)
    return run


# ---- the status and the scene ----

@_tool
def ps_status() -> CallToolResult:
    pane = call("GET", "pane/status")
    scene = call("GET", "scene")
    open_ = call("GET", "agent/presence", timeout=10)
    status = pane["status"]
    return _text({
        "login": status["login"],
        "scene": {"site": scene["site"], "devices": [d["id"] for d in scene["devices"]]},
        # the stage has one scene: no tabs (the pane of Node-RED has them, 2026-12-15)
        "agentFrames": status["agentFrames"],
        "unsent": len(status.get("unsent") or []),
        "editors": open_["editors"], "panes": open_["panes"],
    })


@_tool
def ps_scene_get() -> CallToolResult:
    return _text(call("GET", "scene"))


@_tool
def ps_scene_place(
    product: Annotated[str, Field(min_length=1, description="A ref from ps_machines_list (handle/name:version, or a bare local name).")],
    xyz: Annotated[list[float], Field(min_length=2, max_length=3, description="[x, y] or [x, y, z] in metres (z: the height its feet stand at; the floor when left out).")],
    yaw: Annotated[float | None, Field(description="Turn about z [rad] (0 when left out).")] = None,
    id: Annotated[str | None, Field(description="The device id: a new one, or a placed device to move.")] = None,  # noqa: A002
) -> CallToolResult:
    body = {"product": product, "xyz": xyz}
    if yaw is not None:
        body["yaw"] = yaw
    if id is not None:
        body["id"] = id
    return _text(call("POST", "scene/place", body))


@_tool
def ps_scene_remove(id: Annotated[str, Field(min_length=1, description="The device id.")]) -> CallToolResult:  # noqa: A002
    return _text(call("POST", "scene/remove", {"id": id}))


def _gsi_json(url: str):
    """GSI's answer to an address search (tests swap this)."""
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as r:
        return json.loads(r.read())


def find_address(text: str) -> dict:
    """The first place GSI's address search gives: ``{place: {lat, lon, title} | None, problem}``."""
    words = str(text or "").strip()[:100]
    if not words:
        return {"place": None, "problem": "not-found"}
    try:
        answers = _gsi_json(f"{ADDRESS_SEARCH}?q={urllib.parse.quote(words)}")
    except Exception:  # noqa: BLE001 - late, down or not JSON: the search failed
        return {"place": None, "problem": "search-failed"}
    first = answers[0] if isinstance(answers, list) and answers else None
    coordinates = first.get("geometry", {}).get("coordinates") if isinstance(first, dict) and isinstance(first.get("geometry"), dict) else None
    lon, lat = (coordinates[0], coordinates[1]) if isinstance(coordinates, list) and len(coordinates) >= 2 else (None, None)
    is_place = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lat, lon)) and abs(lat) <= 90 and abs(lon) <= 180
    if not is_place:
        return {"place": None, "problem": "not-found"}
    title = first.get("properties", {}).get("title") if isinstance(first.get("properties"), dict) else None
    return {"place": {"lat": lat, "lon": lon, "title": title[:80] if isinstance(title, str) else words}, "problem": None}


def _lat_lon(text) -> dict | None:
    parts = [p for p in re.split(r"[\s,、，]+", str(text or "").strip()) if p]
    if len(parts) != 2 or not all(re.fullmatch(r"[-+]?\d+(\.\d+)?", p) for p in parts):
        return None
    lat, lon = float(parts[0]), float(parts[1])
    return None if abs(lat) > 90 or abs(lon) > 180 else {"lat": lat, "lon": lon}


@_tool
def ps_scene_background(
    place: Annotated[str | None, Field(max_length=100, description='An address or place name in Japan, or "latitude, longitude".')] = None,
    lat: Annotated[float | None, Field(description="Latitude in degrees (with lon, instead of place).")] = None,
    lon: Annotated[float | None, Field(description="Longitude in degrees (with lat, instead of place).")] = None,
    off: Annotated[bool | None, Field(description="true: take the public background away.")] = None,
) -> CallToolResult:
    if off is True:
        return _text(call("POST", "scene/background-geo", {"off": True}))
    if isinstance(place, str):
        at = _lat_lon(place)
    else:
        ok = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lat, lon))
        at = {"lat": lat, "lon": lon} if ok and abs(lat) <= 90 and abs(lon) <= 180 else None
    found = None
    if at is None and isinstance(place, str) and place.strip():
        searched = find_address(place)
        if not searched["place"]:
            if searched["problem"] == "search-failed":
                raise Told(f"{WORDS['geoSearchFailed']} / {ENGLISH['geo-search-failed']}")
            raise Told(f"{WORDS['geoNotFound']} / {ENGLISH['geo-not-found']}")
        at = {"lat": searched["place"]["lat"], "lon": searched["place"]["lon"]}
        found = searched["place"]["title"]
    if at is None:
        raise Told(f"{WORDS['badGeoPlace']} / {ENGLISH['bad-geo-place']}")
    shown = call("POST", "scene/background-geo", at)
    return _text({"background": shown["background"], **({"found": found} if found else {})})


# ---- what to do on a hit, and when the record's robots overlap ----

@_tool
def ps_scene_collision(mode: Annotated[Literal["off", "notify", "stopRobot", "stopAll"], Field(description="What to do on a hit.")]) -> CallToolResult:
    if mode not in MODES:
        raise Told("衝突時は off・notify・stopRobot・stopAll のどれかを指定してください / Give off, notify, stopRobot or stopAll for what to do on a hit")
    status = call("POST", "collision/mode", {"mode": mode})["status"]
    return _text({"mode": status["collision"]["mode"], "status": status})


@_tool
def ps_collisions() -> CallToolResult:
    try:
        return _text(call("GET", "agent/collisions", timeout=120))
    except Told as e:
        if "チェックできる状態がありません" in str(e):
            raise Told(WORDS["noStates"]) from None
        raise


@_tool
def ps_stream_resume() -> CallToolResult:
    return _text(call("POST", "stream/resume", {}))


# ---- robots ----

@_tool
def ps_machines_list(q: Annotated[str | None, Field(description="Words the ref or the label contains (any case).")] = None) -> CallToolResult:
    listed = call("GET", "machines", timeout=60)
    wanted = (q or "").strip().lower()
    rows = [m for m in listed["machines"] if not wanted or wanted in str(m.get("ref", "")).lower() or wanted in str(m.get("label", "")).lower()]
    return _text({"machines": [{k: m.get(k) for k in ("ref", "label", "source", "kind")} for m in rows], "offline": listed["offline"]})


@_tool
def ps_machine_joints(ref: Annotated[str, Field(min_length=1, description=REF)]) -> CallToolResult:
    return _text(call("POST", "agent/joints", {"ref": ref}, timeout=60))


@_tool
def ps_ik(
    ref: Annotated[str, Field(min_length=1, description=REF)],
    chain: Annotated[str, Field(min_length=1, description="A chain name from ps_machine_joints.")],
    target: Annotated[dict, Field(description="{xyz: [x, y, z]} in metres.")],
    seed: Annotated[dict[str, float] | None, Field(description="Joint angles to start from, by joint name (radians; metres for a prismatic joint).")] = None,
    placement: Annotated[dict | None, Field(description="Give it to put the target in the site frame: {xyz: [x, y, z] where the robot stands in the site [m], "
                                                        "yaw: its turn about z [rad] (0 when left out)}.")] = None,
) -> CallToolResult:
    body = {"ref": ref, "chain": chain, "target": target}
    if seed is not None:
        body["seed"] = seed
    if placement is not None:
        body["placement"] = placement
    return _text(call("POST", "agent/ik", body, timeout=60))


# ---- the stream and records ----

@_tool
def ps_stream_play(
    messages: Annotated[list, Field(description=MESSAGES)],
    loop: Annotated[bool | None, Field(description="Go round again at the end (default false).")] = None,
    speed: Annotated[float | None, Field(description="Playing speed, 0.1 to 10 (default 1); the times kept are the ones written.")] = None,
    append: Annotated[bool | None, Field(description="Keep the states of the last ps_stream_play too, instead of replacing them (default false).")] = None,
) -> CallToolResult:
    body = {"messages": messages}
    for key, value in (("loop", loop), ("speed", speed), ("append", append)):
        if value is not None:
            body[key] = value
    played = call("POST", "agent/play", body)
    if played["count"] == 0:
        why = [f"messages[{p['index']}]: {p['reason']}" for p in played["invalid"][:5]]
        why += [f"messages[{p['index']}]: another site ({p['site']}; the scene's is {played['site']})" for p in played["otherSite"][:5]]
        raise Told(WORDS["nothingToPlay"] + (f" ({'; '.join(why)})" if why else ""))
    out = {k: played[k] for k in ("count", "duration", "invalid", "otherSite", "unknownNames")}
    if played["invalid"] or played["otherSite"] or played["unknownNames"]:
        out["next"] = WORDS["leftOut"]
    return _text({**out, "status": played["status"]})


@_tool
def ps_stream_stop() -> CallToolResult:
    return _text(call("POST", "stream/stop", {}))


@_tool
def ps_stream_clear() -> CallToolResult:
    return _text(call("POST", "stream/clear", {}))


@_tool
def ps_record_inline(messages: Annotated[list, Field(description=MESSAGES)]) -> CallToolResult:
    return _text(call("POST", "agent/inline", {"messages": messages}))


@_tool
def ps_record_open(ref: Annotated[str, Field(min_length=1, description="handle/name, or handle/name:version.")]) -> CallToolResult:
    return _text(call("POST", "stream/play", {"ref": ref}, timeout=120))


@_tool
def ps_record_save(
    mode: Literal["new", "over"],
    name: Annotated[str | None, Field(description="For new, optional: the catalog name in the address, 2 to 39 lowercase letters, digits or hyphens (-). Left out, one is made.")] = None,
    title: Annotated[str | None, Field(description="The name people read. Free text.")] = None,
) -> CallToolResult:
    body = {"mode": mode}
    if name is not None:
        body["name"] = name
    if title is not None:
        body["title"] = title
    saved = call("POST", "record/save", body, timeout=300)
    saved.pop("reasonWords", None)  # the agent is told the Japanese reason, as on Node-RED
    return _text({**saved, **({} if saved.get("saved") else {"next": WORDS["unsent"]})})


# ---- looking at the page ----

@_tool
def ps_pane_frames(times: Annotated[list[float] | None, Field(description=TIMES)] = None) -> CallToolResult:
    got = call("POST", "agent/frames", {} if times is None else {"times": times}, timeout=60)
    info = {"frames": got["frames"], **({"duration": got["duration"]} if "duration" in got else {})}
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(info, ensure_ascii=False)),
                                   *(ImageContent(type="image", data=i["data"], mime_type=i["mimeType"]) for i in got["images"])])

"""The stage's hub: the scene (the site, what is placed, the floor, the background, the camera), the states that
flow in, and what the page is told of them.

It follows the Node-RED pane's hub (its ``plugin/hub.ts`` and ``plugin/actions.ts``) rule for rule, since the page
is the same one: the scene is normalised the same way, a state is taken by the same rules (PS.com's ``state.js``:
an older ``at`` never wins, what a message leaves out stays), and the page is told on the same topics
(``ps-pane/scene``, ``snapshot``, ``drive`` and ``status`` kept for whoever comes later; ``state`` as it comes).
The scene is kept in the work folder, under ``stage/``.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
import time

from .. import catalog
from .._atomic import write_text_atomic
from ..errors import InputError
from . import drive, hits, site_checks
from .player import Player
from .server import Answer

SCENE_TOPIC, STATE_TOPIC, SNAPSHOT_TOPIC, STATUS_TOPIC, DRIVE_TOPIC = (f"ps-pane/{t}" for t in ("scene", "state", "snapshot", "status", "drive"))
SNAPSHOT_MS = 100
OTHER_SITE_MS = 30_000  # another site's motion not shown is told at most this often per site
# What the hub does on a hit (the Node-RED hub's collisionMode): check nothing, only tell, stop the robot that
# would go into another, or stop it and pause the play too
COLLISION_MODES = ("off", "notify", "stopRobot", "stopAll")
RANK = {mode: i for i, mode in enumerate(COLLISION_MODES)}
DEFAULT_COLLISION_MODE = "notify"
STREAM_MAX = 200_000  # states kept; then the record is full
MAX_CHECKS = 20_000  # collisions_now checks at most this many times, however long the record

# What the person is told, in both languages (the Node-RED pane's words, so the same page says the same)
WORDS = {
    "bad-place": {"ja": "ロボットと置く位置（x, y）を指定してください", "en": "Give a robot and where to place it (x, y)"},
    "id-taken": {"ja": "その名前はもう使われています。別の名前を指定してください", "en": "That name is already in use. Give another name"},
    "no-device": {"ja": "その名前のロボットはありません", "en": "There is no robot of that name"},
    "bad-render": {"ja": "色は #rrggbb の形（例: #ff8a3d）か、色なし（null）で指定してください",
                   "en": "Give the colour as #rrggbb (for example #ff8a3d), or null for no colour"},
    "bad-render-kind": {"ja": "見た目は kind に \"plain\"（色なし）か \"product\"（色あり）、または colorHex に色を指定してください",
                        "en": 'Give kind as "plain" (no colour) or "product" (product colours), or a colour in colorHex'},
    "no-product": {"ja": "そのロボットは見つかりませんでした", "en": "That robot was not found"},
    "bad-goto": {"ja": "ロボットと行き先（x, y）を指定してください", "en": "Give a robot and where it goes (x, y)"},
    "playing": {"ja": "再生中は、床をクリックしてロボットを動かせません。再生を停止してから操作してください",
                "en": "A robot cannot be sent while a record plays. Stop the playback first"},
    "item": {"ja": "物は床をクリックしても動きません。「置き直す」で置き場所を変えてください", "en": "An object does not move to a floor click. Use Re-place to move it"},
    "bad-site": {"ja": "現地の名前が正しくありません（英数字など 1〜80 文字で、/ + # は使えません）",
                 "en": "The site name is not valid (1–80 characters such as letters and digits; / + # are not allowed)"},
}


def refuse(status: int, reason: str, extra: dict | None = None, words: dict | None = None) -> Answer:
    return Answer(status, reason, words or WORDS[reason], extra)


# ---- names, topics, states (PS.com's devices/state.js) ----

_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")
_NOT_IN_A_NAME = re.compile(r"[/+#\x00-\x1f\x7f]")
_KINDS = ("state", "command", "event")


def is_topic_name(value) -> bool:
    """A name a device can answer to: one topic segment (no ``/ + #``, no control character, not ``$`` first),
    1 to 80 characters."""
    return (isinstance(value, str) and 1 <= len(value) <= 80 and not _NOT_IN_A_NAME.search(value) and not value.startswith("$")
            and value not in ("__proto__", "constructor", "prototype"))


def parse_topic(topic) -> dict | None:
    parts = str(topic).split("/")
    if len(parts) != 4 or parts[0] != "ps" or not parts[1] or not parts[2] or parts[3] not in _KINDS:
        return None
    return {"site": parts[1], "id": parts[2], "kind": parts[3]}


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_object(v) -> bool:
    return isinstance(v, dict)


def _three(p) -> bool:
    return isinstance(p, list) and len(p) == 3 and all(finite(v) for v in p)


def apply_state(store: dict, key: str, kind: str, msg: dict) -> bool:
    """Take a state into ``store[key]``; False when it is not one, or older than the one held."""
    held = store.get(key)
    if held and msg["at"] < held["at"]:
        return False
    if kind == "item":
        if not isinstance(msg.get("parent"), str) or not msg["parent"] or not _three(msg.get("xyz")):
            return False
        store[key] = {"at": msg["at"], "parent": msg["parent"], "xyz": list(msg["xyz"])}
        return True
    has_position, has_yaw = "position" in msg, "yaw" in msg
    if (has_position and not _three(msg["position"])) or (has_yaw and not finite(msg["yaw"])):
        return False
    given = msg.get("joints")
    joints = {n: v for n, v in given.items() if is_topic_name(n) and finite(v)} if _is_object(given) else {}
    if not has_position and not joints:
        return False
    new = {"at": msg["at"]}
    if has_position:
        new["position"] = list(msg["position"])
    elif held and "position" in held:
        new["position"] = held["position"]
    if has_yaw:
        new["yaw"] = msg["yaw"]
    elif held and "yaw" in held:
        new["yaw"] = held["yaw"]
    new["joints"] = {**(held.get("joints", {}) if held else {}), **joints}
    store[key] = new
    return True


def check_message(raw) -> tuple:
    """``(message, None)`` for one message as the hub takes it (``ps/<site>/<id>/<kind>`` with a payload that has a
    finite ``at``), else ``(None, why)``: the Node-RED hub's reasons (its ``checkMessage``), which the agent is told."""
    if not _is_object(raw) or not isinstance(raw.get("topic"), str):
        return None, "not an object with a topic (a string)"
    topic = parse_topic(raw["topic"])
    if not topic or not is_topic_name(topic["site"]) or not is_topic_name(topic["id"]):
        return None, "the topic is not ps/<site>/<id>/<kind> (kind state, command or event; site and id without / + #)"
    payload = raw.get("payload")
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except ValueError:
            payload = None
    if not _is_object(payload):
        return None, "the payload is not an object (or the JSON text of one)"
    if not finite(payload.get("at")):
        return None, "payload.at is not a finite number (milliseconds)"
    return {"topic": raw["topic"], "payload": copy.deepcopy(payload), "at": payload["at"]}, None


def valid_message(raw) -> dict | None:
    """One message as the hub takes it (see ``check_message``), or None."""
    return check_message(raw)[0]


# ---- the scene ----

def _is_file_name(v) -> bool:
    return isinstance(v, str) and v != "" and not re.search(r"[\\/\x00]", v) and ".." not in v


def _is_point(c) -> bool:
    return _is_object(c) and all(finite(c.get(k)) for k in "xyz")


def _name_table(v) -> dict:
    return {k: i for k, i in v.items() if is_topic_name(k) and isinstance(i, str)} if _is_object(v) else {}


def parse_anchor(raw) -> dict | None:
    """``{lat, lon, bearingDeg}`` read strictly, the bearing in 0..360."""
    if not _is_object(raw):
        return None
    lat, lon, bearing = raw.get("lat"), raw.get("lon"), raw.get("bearingDeg", 0)
    if not finite(lat) or not finite(lon) or not finite(bearing) or abs(lat) > 90 or abs(lon) > 180:
        return None
    return {"lat": lat, "lon": lon, "bearingDeg": math.fmod(math.fmod(bearing, 360) + 360, 360)}  # as JavaScript's %


def is_file_background(bg) -> bool:
    return _is_object(bg) and bg.get("kind") in ("still", "video", "splat", "usd")


def _background(bg):
    if not _is_object(bg):
        return None
    kind = bg.get("kind")
    if kind in ("still", "video", "splat", "usd") and _is_file_name(bg.get("name")):
        out = {"kind": kind, "name": bg["name"]}
        # A 3D background's fingerprint (its .frame.json is matched to it)
        if kind in ("splat", "usd") and isinstance(bg.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", bg["sha256"]) \
                and finite(bg.get("bytes")) and bg["bytes"] >= 0:
            out.update(sha256=bg["sha256"], bytes=bg["bytes"])
        return out
    if kind == "geo":
        anchor = parse_anchor(bg)
        return {"kind": "geo", **anchor} if anchor else None
    return {"kind": "camera"} if kind == "camera" else None


def normalize_scene(raw, site: str, check_fixed_site=None) -> dict:
    """A scene from anything (scene.json, a patch): what is not right is left out or set to its empty value."""
    s = raw if _is_object(raw) else {}
    cam, floor = s.get("camera"), s.get("floor")
    camera = {"intr": cam["intr"], "extr": cam["extr"]} if _is_object(cam) and _is_object(cam.get("intr")) and _is_object(cam.get("extr")) else None
    floor_ok = (_is_object(floor) and isinstance(floor.get("corners"), list) and len(floor["corners"]) == 4 and all(_is_point(c) for c in floor["corners"])
                and isinstance(floor.get("edgesM"), list) and len(floor["edgesM"]) == 2 and all(finite(e) and e > 0 for e in floor["edgesM"]))
    out = {
        "site": s["site"] if is_topic_name(s.get("site")) else site,
        "siteFrameId": s["siteFrameId"] if isinstance(s.get("siteFrameId"), str) and s["siteFrameId"] else None,
        "background": _background(s.get("background")),
        "camera": camera,
        "floor": {"corners": [{k: c[k] for k in "xyz"} for c in floor["corners"]], "edgesM": list(floor["edgesM"])} if floor_ok else None,
        "devices": [d for d in s["devices"] if _is_object(d) and is_topic_name(d.get("id"))] if isinstance(s.get("devices"), list) else [],
        "names": _name_table(s.get("names")),
    }
    stream_names = _name_table(s.get("streamNames"))
    if stream_names:
        out["streamNames"] = stream_names
    from_record = [k for k in ("background", "floor") if k in s["fromRecord"]] if isinstance(s.get("fromRecord"), list) else []
    if from_record:
        out["fromRecord"] = from_record
    # The fixed points' site, only with the camera it was decided on
    fixed = (check_fixed_site or site_checks.check_fixed_site)(s.get("fixedSite")) if camera else None
    if fixed:
        out["fixedSite"] = fixed
    return copy.deepcopy(out)


def dimensions_of(bundle) -> list | None:
    """[length, width, height] from a bundle's ``dimensions``: {lengthM,widthM,heightM} (what psbx and PS.com's
    page write), an array, or {length,width,height} / {x,y,z}."""
    own = bundle.get("dimensions") if _is_object(bundle) else None
    if _is_object(own):
        own = [next((own[k] for k in keys if k in own), None) for keys in (("lengthM", "length", "x"), ("widthM", "width", "y"), ("heightM", "height", "z"))]
    return list(own) if isinstance(own, list) and len(own) == 3 and all(finite(n) and n > 0 for n in own) else None


def draws(bundle) -> bool:
    """Whether a bundle draws anything: a link with a visual. The page draws such a thing by its bundle, as a robot."""
    links = bundle.get("links") if _is_object(bundle) else None
    return _is_object(links) and any(_is_object(link) and isinstance(link.get("visuals"), list) and link["visuals"] for link in links.values())


def _wrap(angle: float) -> float:
    a = angle % (2 * math.pi)
    return a - 2 * math.pi if a > math.pi else a


def _r6(v: float) -> float:
    return math.floor(v * 1e6 + 0.5) / 1e6 + 0.0  # as JavaScript's Math.round: a half goes up


class RealClock:
    """The hub's clock: now in milliseconds, and something done later."""

    def now(self) -> int:
        return int(time.time() * 1000)

    def set_timeout(self, fn, ms):
        timer = threading.Timer(max(0.0, ms / 1000), fn)
        timer.daemon = True
        timer.start()
        return timer

    def clear_timeout(self, timer) -> None:
        timer.cancel()


class Hub:
    """``publish(topic, data, retain)`` is what tells the page (a ``Comms.publish``). ``bundle_of(product)`` gives a
    product's bundle.json (None when it is not to be had). ``login_status()`` gives ``{signedIn, handle}``."""

    def __init__(self, work: str, publish, clock=None, bundle_of=None, default_site: str = "local", login_status=None,
                 stream_max: int = STREAM_MAX, threaded: bool = False):
        self.work = os.path.abspath(work)
        self.root = os.path.join(self.work, "stage")
        self.dirs = {"backgrounds": os.path.join(self.root, "backgrounds"), "exports": os.path.join(self.root, "exports"),
                     "unsent": os.path.join(self.work, "unsent")}
        self.default_site = default_site
        self.clock = clock or RealClock()
        self.lock = threading.RLock()
        self._publish_out = publish
        self._bundle_of = bundle_of or (lambda product: None)
        self._login_status = login_status or (lambda: {"signedIn": False, "handle": None})
        self._stream_max = stream_max
        self._listed_kinds: dict = {}
        self._store: dict = {}      # topic -> the latest state held
        self._live: list = []       # the states kept, as they came
        self._loaded: list = []     # the opened record's states, on the record's time
        self._loaded_keys: set = set()  # the devices the opened record's states are of
        self._loaded_all: list = []  # every state of the opened record (an agent's attempt let go gives some back)
        self._agent_kept: set = set()  # the ids of the states in ``_live`` the agent's last play kept
        self._dropped_by_agent: set = set()  # the devices whose opened states an agent's state dropped
        self._agent_frames_file = os.path.join(self.root, "agent-frames.json")
        self._agent_frames = self._read_agent_frames()
        self._base = None           # the record a save goes over: the opened one, with no traces after a clear
        self._opened = None         # where it came from: {file, record} or {ref, version, latest, own, record}
        self._opened_floor = None
        self._run = None            # the play under way: {player, source}
        self._threaded = threaded   # bundles are read for their sizes off the caller's thread (the catalog may be slow)
        self._sizes: dict = {}      # product -> its size, or None when its bundle has none
        self._pairs: list = []      # the pairs of robots hitting now, by outside names
        self._solid: dict = {}      # name -> the shape of the background the page says it is in
        self._collision_file = os.path.join(self.root, "collision.json")
        self._mode = self._read_collision_mode()
        self._stopped: dict = {}    # name -> {with, kind}: the robots a hit stopped, in the order they stopped
        self._paused = False        # a stopAll hit paused the play (until resume, or the stops are freed)
        self.unsent_shown = None    # the kept copies as the page lists them (set by what saves)
        self.on_out = None          # given each message the stage gives out (the hand's, a played record's): {topic, payload}
        self.on_site = None         # told the site when it changes
        self.mqtt = False           # connected to a broker (psbx stage --broker)
        self._other_site = None     # the latest live message not shown for its other site: {site, at}
        self._other_told: dict = {}  # site -> when the status last told of it (at most once per site per 30 s)
        self._runs: dict = {}       # name -> a robot on its way by hand: {startedAt, plan | face}
        self._marks: dict = {}      # name -> what the page draws of its way
        self._hand_timer = None
        self._tick_timer = None
        self._last_tick = -math.inf
        self._recorded_shown = 0
        self._scene_file = os.path.join(self.root, "scene.json")
        self._scene = self._restore_scene()
        self._publish(SCENE_TOPIC, self._scene, True)
        self._publish(SNAPSHOT_TOPIC, [], True)
        self._publish(DRIVE_TOPIC, {}, True)
        self.publish_status()
        self._sync_hits()

    # ---- telling the page ----

    def _publish(self, topic: str, data, retain: bool) -> None:
        self._publish_out(topic, copy.deepcopy(data), retain)

    def status(self) -> dict:
        with self.lock:
            return {
                "login": self._login_status(), "unsent": self._unsent(),
                "playing": {"source": self._run["source"], "t": self._run["player"].t(), "duration": self._run["player"].duration} if self._run else None,
                "agentFrames": self._agent_frames, "recorded": len(self._loaded) + len(self._live),
                "opened": {k: v for k, v in self._opened.items() if k in ("file", "ref", "version", "own", "laid")} if self._opened else None,
                "defaultSite": self.default_site, "site": self._scene["site"],
                "otherSite": copy.deepcopy(self._other_site),
                # Hits are told (the robots red on the stage); under stopRobot and stopAll a played robot stops
                "collision": {"mode": self._mode, "pairs": copy.deepcopy(self._pairs),
                              "stopped": [{"name": n, **s} for n, s in self._stopped.items()], "paused": self._paused,
                              "solid": [{"name": n, "kind": k} for n, k in self._solid.items()], "stops": self._stops()},
                "full": len(self._live) >= self._stream_max,
                # What this stage is and can do: the page shows nothing of what it cannot
                "host": "psbx", "can": {"open": True, "trials": True, "pscom": True, "compare": True, "flows": False, "frames": True, "agent": True, "mqtt": self.mqtt},
            }

    def publish_status(self) -> None:
        with self.lock:
            status = self.status()
            self._recorded_shown = status["recorded"]
            self._publish(STATUS_TOPIC, status, True)

    def _snapshot(self) -> list:
        return _snapshot_of(self._store)

    # ---- 「エージェントに映像を渡す」: whether the agent may have the page's picture ----

    def _read_agent_frames(self) -> bool:
        """The switch as ``agent-frames.json`` keeps it (``{"on": true}``); none, or one that cannot be read, is off."""
        try:
            with open(self._agent_frames_file, encoding="utf-8") as f:
                kept = json.load(f)
        except (OSError, ValueError):
            return False
        return isinstance(kept, dict) and kept.get("on") is True

    def agent_frames(self) -> bool:
        with self.lock:
            return self._agent_frames

    def set_agent_frames(self, on: bool) -> None:
        """Turn the switch (the page's button posts it), keep it in ``agent-frames.json`` and tell the page."""
        with self.lock:
            self._agent_frames = on is True
            os.makedirs(self.root, exist_ok=True)
            write_text_atomic(self._agent_frames_file, json.dumps({"on": self._agent_frames}) + "\n")
            self.publish_status()

    def _tick(self) -> None:
        with self.lock:
            self._tick_timer = None
            self._last_tick = self.clock.now()
            self._publish(SNAPSHOT_TOPIC, self._snapshot(), True)
            if self._recorded_shown != len(self._loaded) + len(self._live):
                self.publish_status()

    def _schedule_tick(self) -> None:
        """The snapshot at once when the last one is 100 ms old, else once when it is."""
        if self._tick_timer is not None:
            return
        wait = self._last_tick + SNAPSHOT_MS - self.clock.now()
        if wait <= 0:
            self._tick()
        else:
            self._tick_timer = self.clock.set_timeout(self._tick, wait)

    # ---- the scene ----

    def _restore_scene(self) -> dict:
        try:
            with open(self._scene_file, encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, ValueError):
            raw = None
        restored = normalize_scene(raw, self.default_site)
        # The picture is the person's file: when it is gone, so is the background
        bg = restored["background"]
        if is_file_background(bg) and not os.path.isfile(os.path.join(self.dirs["backgrounds"], bg["name"])):
            restored["background"] = None
        return restored

    def scene(self) -> dict:
        with self.lock:
            return copy.deepcopy(self._scene)

    def replace_scene(self, new) -> dict:
        with self.lock:
            before = self._scene["site"] if getattr(self, "_scene", None) else None
            self._scene = normalize_scene(new, self.default_site)
            if before is not None and self._scene["site"] != before:
                # What came from the new site was another site's a moment ago: it is no longer told
                self._other_site, self._other_told = None, {}
                # Another site (set on the page, or a record's own): a broker's listening follows it
                if getattr(self, "on_site", None) is not None:
                    self.on_site(self._scene["site"])
            os.makedirs(self.root, exist_ok=True)
            try:
                write_text_atomic(self._scene_file, json.dumps(self._scene, ensure_ascii=False, indent=1) + "\n")
            except OSError:
                pass  # the stage goes on with what it holds
            # A robot on its way by hand that is gone (removed, renamed) stops
            for name in [n for n in self._runs if self.device_id_of(n) is None]:
                self.hand_stop(name)
            self._publish(SCENE_TOPIC, self._scene, True)
            self._sync_hits()  # other robots, or robots elsewhere: the sizes are read and the pairs counted again
            return copy.deepcopy(self._scene)

    def set_scene(self, patch: dict) -> dict:
        """The scene with ``patch`` over it (a key given as None where the scene has no empty value for it, as
        ``streamNames`` and ``fixedSite``, is taken out)."""
        with self.lock:
            new = {**self._scene, **patch}
            # A background or a floor set here is the person's, no longer the record's
            if "fromRecord" not in patch and self._scene.get("fromRecord"):
                new["fromRecord"] = [k for k in self._scene["fromRecord"] if k not in patch]
            return self.replace_scene(new)

    def floor_is_known(self) -> bool:
        """Whether the floor is an opened record's (its corners are then kept, in their order)."""
        with self.lock:
            return self._opened_floor is not None and self._opened_floor == _corners_key(self._scene["floor"])

    def _unsent(self) -> list:
        return self.unsent_shown() if self.unsent_shown else []

    def set_site(self, site) -> dict:
        if site is not None and not is_topic_name(site):
            raise refuse(400, "bad-site")
        with self.lock:
            new = site or self.default_site
            if new == self._scene["site"]:
                return self.scene()
            self._stop_run()
            self._empty_stream()
            shown = self.replace_scene({**self._scene, "site": new})
            self._publish(SNAPSHOT_TOPIC, [], True)
            self._last_tick = self.clock.now()
            self.publish_status()
            return shown

    # ---- the states ----

    def _empty_stream(self) -> None:
        """An empty buffer and no latest states; the opened record's traces go too."""
        if self._base is not None:
            self._base = {**stream.as_version3(self._base), "traces": []}
        self._store, self._live, self._loaded, self._loaded_keys = {}, [], [], set()
        self._loaded_all, self._agent_kept, self._dropped_by_agent = [], set(), set()
        if self._tick_timer is not None:
            self.clock.clear_timeout(self._tick_timer)
            self._tick_timer = None

    def device_id_of(self, name: str):
        return self._scene["names"].get(name) or self._scene.get("streamNames", {}).get(name)

    def name_of_device(self, device_id: str):
        for table in (self._scene["names"], self._scene.get("streamNames", {})):
            for name, to in table.items():
                if to == device_id:
                    return name
        return None

    def _is_item_topic(self, name: str, payload: dict) -> bool:
        device_id = self.device_id_of(name)
        device = next((d for d in self._scene["devices"] if d["id"] == device_id), None) if device_id is not None else None
        return device.get("type") == "item" if device else payload.get("type") == "item"

    def _told_other_site(self, site: str) -> None:
        """A message of another site was not shown: the status says so, for each site at most once per 30 s."""
        now = self.clock.now()
        self._other_site = {"site": site, "at": now}
        if now - self._other_told.get(site, -math.inf) >= OTHER_SITE_MS:
            self._other_told[site] = now
            self.publish_status()

    def push(self, raw, source: str, keep: bool = True, keep_at=None) -> bool:
        """One message into the stream, from ``source`` (``record``: a play; ``hand``: moved on the stage;
        ``mqtt``; ``agent``). A state is kept, told to the page at once, and in the next snapshot; an event is
        told only. The agent's play keeps a state only on its first round (``keep``), at the time the agent wrote
        (``keep_at``) whatever the speed."""
        with self.lock:
            message = valid_message(raw)
            if not message:
                return False
            topic = parse_topic(message["topic"])
            if topic["site"] != self._scene["site"]:
                self._told_other_site(topic["site"])
                return False
            if topic["kind"] == "state":
                kind = "item" if self._is_item_topic(topic["id"], message["payload"]) else "mover"
                # Under stopRobot and stopAll a played state of a stopped robot, or one that would take it into
                # another, is held: it goes nowhere (taken, so the play goes on)
                if source in ("record", "agent") and kind != "item" and self._held(topic["id"], message):
                    # The motion is the agent's whole motion: a held state is kept as a free one is, only the page misses it
                    if source == "agent" and keep and apply_state({}, message["topic"], kind, message["payload"]):
                        self._keep(self._at(message, keep_at), agent=True)
                    return True
                # A place from outside takes a robot on its way by hand over: the hand lets go
                if source != "hand" and (isinstance(message["payload"].get("position"), list) or finite(message["payload"].get("yaw"))):
                    self.hand_stop(topic["id"])
                if not apply_state(self._store, message["topic"], kind, message["payload"]):
                    return False
                if source != "record" and keep:  # a record's own states are not recorded again
                    self._keep(self._at(message, keep_at), agent=source == "agent")
                if kind != "item" and ("position" in message["payload"] or "yaw" in message["payload"]):
                    self._check_hits(message["at"])
            self._publish(STATE_TOPIC, {**message, "from": source}, False)
            if topic["kind"] == "state":
                self._schedule_tick()
            if source in ("hand", "record") and self.on_out is not None:
                self.on_out({"topic": message["topic"], "payload": copy.deepcopy(message["payload"])})
            return True

    def _device_key(self, topic: str) -> str:
        """Which device a state message is of: the device its outside name stands for, else the topic itself."""
        parsed = parse_topic(topic)
        device_id = self.device_id_of(parsed["id"]) if parsed else None
        return f"device:{device_id}" if device_id is not None else f"topic:{topic}"

    @staticmethod
    def _at(message: dict, at) -> dict:
        return message if at is None else {**message, "payload": {**message["payload"], "at": at}, "at": at}

    def _keep(self, message: dict, agent: bool = False) -> None:
        """A live or agent state into the buffer: the first one of a device drops that device's states of the opened
        record."""
        if self._loaded_keys:
            key = self._device_key(message["topic"])
            if key in self._loaded_keys:
                self._loaded_keys.discard(key)
                self._loaded = [m for m in self._loaded if self._device_key(m["topic"]) != key]
                if agent:
                    self._dropped_by_agent.add(key)
        if len(self._live) < self._stream_max:
            self._live.append(message)
            if agent:
                self._agent_kept.add(id(message))

    def _drop_agent_states(self) -> None:
        """The agent's kept states out of the buffer (before its next attempt): a device whose opened states an agent
        state dropped, and that nothing live moves now, gets them back."""
        self._live = [m for m in self._live if id(m) not in self._agent_kept]
        self._agent_kept = set()
        if not self._dropped_by_agent:
            return
        moved = {self._device_key(m["topic"]) for m in self._live}
        for key in list(self._dropped_by_agent):
            if key not in moved:
                self._loaded_keys.add(key)
                self._dropped_by_agent.discard(key)
        self._loaded = [m for m in self._loaded_all if self._device_key(m["topic"]) in self._loaded_keys]

    # ---- records: opened, played, and what flowed written as one ----

    def opened_record(self):
        with self.lock:
            return self._opened

    def rebase(self, source: dict, record: dict) -> None:
        """The record just saved is the opened one from now on: the next save over goes on from it."""
        with self.lock:
            self._opened = {**source, "record": record}
            self._base = record
            self.publish_status()

    def note_sent(self, sent: list) -> None:
        """Kept copies that reached PS.com: one saved over the opened record makes its version the opened one."""
        with self.lock:
            for s in sent or []:
                if self._opened and s.get("mode") == "over" and s.get("ref") == self._opened.get("ref"):
                    self._opened = {**self._opened, "version": s["version"], "latest": s["version"]}

    def open(self, record: dict, source: dict) -> dict:
        """Stand the stage as ``record`` has it (its site, its robots and things, its floor, the place it says it
        is at); its states, on its own time, are the stream now. ``source``: ``{file}`` or ``{ref, version,
        latest, own}``."""
        with self.lock:
            self._stop_run()
            scene = self._scene
            new = stream.record_to_messages(record)["scene"]
            same_floor = new["floor"] is not None and _corners_key(new["floor"]) == _corners_key(scene["floor"])
            # What the last record brought is not the person's: a record without its own leaves it
            brought = set(scene.get("fromRecord", []))
            kept_background = None if "background" in brought else scene["background"]
            kept_floor = None if "floor" in brought else scene["floor"]
            # A camera (and the fixed points decided on it) fitted to another floor or background no longer fits
            moved = bool(new["background"] or (new["floor"] and not same_floor) or kept_background != scene["background"] or kept_floor != scene["floor"])
            from_record = (["background"] if new["background"] else []) + (["floor"] if new["floor"] else [])
            # The camera the record's floor was decided with (none over a public background) is the one now; the
            # fixed points decided on the camera of before do not go with it
            camera = new["camera"] if not new["background"] else None
            kept_camera = not camera and not moved
            shown = {
                "site": new["site"],
                "siteFrameId": new["siteFrameId"] or (None if new["floor"] or kept_floor != scene["floor"] else scene["siteFrameId"]),
                "background": new["background"] or kept_background,
                "camera": camera or (scene["camera"] if kept_camera else None),
                "floor": new["floor"] or kept_floor,
                **({"fixedSite": scene["fixedSite"]} if scene.get("fixedSite") and kept_camera else {}),
                "devices": new["devices"], "names": new["names"],
                **({"streamNames": new["streamNames"]} if new.get("streamNames") else {}),
                **({"fromRecord": from_record} if from_record else {}),
            }
            self._opened = {**source, "record": record}
            self._opened_floor = _corners_key(new["floor"])
            self._empty_stream()
            self._base = record
            out = self.replace_scene(shown)
            # The record's states, on its own time, are the stream now: a save over it changes nothing until
            # something live comes in
            self._loaded = stream.record_to_messages(record, {"site": self._scene["site"]})["messages"]
            self._loaded_keys = {self._device_key(m["topic"]) for m in self._loaded}
            self._loaded_all = list(self._loaded)
            self._publish(SNAPSHOT_TOPIC, self._snapshot(), True)
            self._last_tick = self.clock.now()
            self.publish_status()
            return out

    def lay(self, record: dict, source: dict, motion: dict | None = None) -> None:
        """Open a record laid on what stands (its motion alone, 「位置」 off; 2026-12-16, the owner): ``record`` is what
        stands with that motion on it. It is the opened record and its states are the stream, as ``open``'s, but
        **the stage is not touched**: what stands, the background, the floor and the camera stay. ``motion``: the
        record its states are read from (what is played), when ``record`` carries the stage's own floor — a floor
        decided on the stage may be smaller than one a record may bring (a strip of tape, 0.061 m), and is not read back."""
        with self.lock:
            self._stop_run()
            self._opened = {**source, "record": record, "laid": True}
            self._opened_floor = _corners_key(self._scene["floor"])
            self._empty_stream()
            self._base = record
            self._loaded = stream.record_to_messages(motion if motion is not None else record, {"site": self._scene["site"]})["messages"]
            self._loaded_keys = {self._device_key(m["topic"]) for m in self._loaded}
            self._loaded_all = list(self._loaded)
            self._publish(SNAPSHOT_TOPIC, self._snapshot(), True)
            self._last_tick = self.clock.now()
            self.publish_status()

    def play(self, record, loop: bool = False, speed=None, source: str = "record") -> dict:
        """Play a record's states on what stands, on the hub's clock: ``{count, duration}``."""
        with self.lock:
            self._stop_run()
            messages = stream.record_to_messages(record if _is_object(record) else {}, {"site": self._scene["site"]})["messages"]
            box = {}

            def ended() -> None:
                if self._run and self._run["player"] is box["player"]:
                    self._run = None
                    self._release_stops()
                    self.publish_status()

            def round_again() -> None:  # a loop goes round again: the robots it stopped are free
                self._release_stops()
                self.publish_status()

            player = box["player"] = Player(messages, _Locked(self.clock, self.lock), on_message=lambda m, n: self.push(m, "record"),
                                            speed=speed, loop=loop, on_round=round_again, on_end=ended)
            if messages:
                self._run = {"player": player, "source": source}
            self.publish_status()
            player.start()
            return {"count": player.count, "duration": player.duration}

    def _stop_run(self) -> bool:
        # A play, another record or another site: the robots on their way by hand stop where they are
        # and the robots a play stopped are free again (a pause ends)
        self.hand_stop_all()
        had = self._run is not None
        if had:
            self._run["player"].stop()
            self._run = None
        return self._release_stops() or had

    def stop(self) -> None:
        with self.lock:
            if self._stop_run():
                self.publish_status()

    def clear_stream(self) -> None:
        """「記録を空にする」: an empty buffer (an empty snapshot goes to the page); what stands stays."""
        with self.lock:
            if self._run and self._run["source"] == "agent":  # the agent's play stops with what it kept
                self._stop_run()
            self._empty_stream()
            self._publish(SNAPSHOT_TOPIC, [], True)
            self._last_tick = self.clock.now()
            self.publish_status()

    # ---- the agent's messages (the MCP's ps_stream_play, ps_record_inline) ----

    def _state_problem(self, message: dict) -> str | None:
        """Why a state moves nothing (a mover with neither joints nor a position, an item with no parent or xyz)."""
        topic = parse_topic(message["topic"])
        if topic["kind"] != "state":
            return None
        kind = "item" if self._is_item_topic(topic["id"], message["payload"]) else "mover"
        if apply_state({}, message["topic"], kind, message["payload"]):
            return None
        return ("an item's state needs parent (a string) and xyz ([x, y, z])" if kind == "item"
                else "a state needs joints ({name: number}) or position ([x, y, z]), with yaw a number if given")

    def sort_messages(self, raw) -> dict:
        """The agent's messages sorted out as the Node-RED hub sorts them: ``{messages, invalid: [{index, reason}],
        otherSite: [{index, site}], unknownNames}`` (``unknownNames``: outside names of states that no device of the
        scene answers to; taken, but they move nothing a record keeps)."""
        out = {"messages": [], "invalid": [], "otherSite": [], "unknownNames": []}
        with self.lock:
            for index, one in enumerate(raw if isinstance(raw, list) else []):
                message, problem = check_message(one)
                if message is None:
                    out["invalid"].append({"index": index, "reason": problem})
                    continue
                topic = parse_topic(message["topic"])
                if topic["site"] != self._scene["site"]:
                    out["otherSite"].append({"index": index, "site": topic["site"]})
                    continue
                problem = self._state_problem(message)
                if problem:
                    out["invalid"].append({"index": index, "reason": problem})
                    continue
                device_id = self.device_id_of(topic["id"])
                known = device_id is not None and any(d["id"] == device_id for d in self._scene["devices"])
                if topic["kind"] == "state" and not known and topic["id"] not in out["unknownNames"]:
                    out["unknownNames"].append(topic["id"])
                out["messages"].append(message)
        return out

    def play_messages(self, raw, loop: bool = False, speed=None, append: bool = False) -> dict:
        """Play the agent's messages from now, on the hub's clock (``from: agent``), each when its ``at`` (counted
        from the smallest) falls due. They are kept once (a loop does not keep them again), at the times written
        whatever the speed, in place of what its last play kept unless ``append``. ``{count, duration, invalid,
        otherSite, unknownNames}``."""
        sorted_ = self.sort_messages(raw)
        told = {k: sorted_[k] for k in ("invalid", "otherSite", "unknownNames")}
        taken = sorted(sorted_["messages"], key=lambda m: m["at"])  # stable: the agent's order at the same time
        if not taken:
            return {"count": 0, "duration": 0, **told}
        first = taken[0]["at"]
        messages = [{"topic": m["topic"], "payload": {**m["payload"], "at": m["at"] - first}, "at": m["at"] - first} for m in taken]
        with self.lock:
            self._stop_run()
            if append is not True:
                self._drop_agent_states()
            # Kept at the times the agent wrote from the start of the play; an appended attempt after the last kept
            # one (one 30/s gap on), so the two never overlap
            start = self.clock.now()
            if append is True:
                kept = [m["at"] for m in self._live if id(m) in self._agent_kept]
                if kept:
                    start = max(start, max(kept) + math.ceil(stream.DEVICE_TRACE_MIN_GAP_MS))
            box = {"round": 0}

            def ended() -> None:
                if self._run and self._run["player"] is box["player"]:
                    self._run = None
                    self._release_stops()
                    self.publish_status()

            def round_again() -> None:
                box["round"] += 1
                self._release_stops()
                self.publish_status()

            def one(m, sent) -> None:
                self.push(m, "agent", keep=box["round"] == 0, keep_at=start + messages[sent - 1]["at"])

            player = box["player"] = Player(messages, _Locked(self.clock, self.lock), on_message=one, speed=speed,
                                            loop=loop is True, on_round=round_again, on_end=ended)
            self._run = {"player": player, "source": "agent"}
            self.publish_status()
            player.start()
            return {"count": player.count, "duration": player.duration, **told}

    def states_at(self, times: list) -> dict | None:
        """What the record a save would write replays at each of ``times`` (seconds; each device counts from its own
        first state): ``{states: [[{topic, payload, at}]], duration}``, or None when it holds no state."""
        with self.lock:
            every = stream.record_to_messages(self.record_now()["record"], {"site": self._scene["site"]})["messages"]
            if not every:
                return None
            states: list = [None] * len(times)
            at: dict = {}
            nxt = 0
            for i, t in sorted(enumerate(times), key=lambda p: p[1]):
                until = _js_round(t * 1000)
                while nxt < len(every) and every[nxt]["at"] <= until:
                    m = every[nxt]
                    nxt += 1
                    name = parse_topic(m["topic"])["id"]
                    apply_state(at, m["topic"], "item" if self._is_item_topic(name, m["payload"]) else "mover", m["payload"])
                states[i] = _snapshot_of(at)
            return {"states": states, "duration": every[-1]["at"] / 1000}

    def collisions_now(self, step_s: float = 0.1) -> dict | None:
        """When robots of the record a save would write overlap, whatever the setting on a hit is: checked every
        ``step_s`` (wider for a long record, at most MAX_CHECKS checks). ``{collisions: [{a, b, from, to}],
        duration, stepS}``, or None when it holds no state. Robots only, of a size that can be read."""
        with self.lock:
            unread = sorted({d["product"] for d in self._hitters().values()} - set(self._sizes))
        for product in unread:  # read here, not on another thread: the answer needs them
            try:
                size = hits.size_of(self._bundle_of(product))
            except LookupError:
                continue
            except Exception:  # noqa: BLE001 - a bundle that cannot be read has no size
                size = None
            with self.lock:
                self._sizes[product] = size
        with self.lock:
            first = self.states_at([0])
            if not first:
                return None
            duration = first["duration"]
            step = max(step_s if finite(step_s) and step_s > 0 else 0.1, duration / (MAX_CHECKS - 1))
            times, k = [], 0
            while k * step <= duration + 1e-9:
                times.append(_js_round(k * step * 1e6) / 1e6)
                k += 1
            found = self.states_at(times)
            hitters = self._hitters()
            sized = {name: self._sizes[d["product"]] for name, d in hitters.items() if self._sizes.get(d["product"])}
            site = self._scene["site"]
            open_: dict = {}
            collisions: list = []
            for t, states in zip(times, found["states"]):
                held = {}
                for m in states:
                    parsed = parse_topic(m["topic"])
                    if parsed and parsed["id"] in sized and m["topic"] == f"ps/{site}/{parsed['id']}/state":
                        held[parsed["id"]] = m["payload"]
                boxes = {}
                for name, size in sized.items():
                    place = _place_from(hitters[name], held.get(name))
                    if place:
                        boxes[name] = hits.box_of(size, place)
                now = set()
                for a, b in hits.overlapping_pairs(boxes, lambda x, y: self._related(hitters[x], hitters[y])):
                    key = (a, b)
                    now.add(key)
                    if key in open_:
                        open_[key]["to"] = t
                    else:
                        open_[key] = {"a": a, "b": b, "from": t, "to": t}
                        collisions.append(open_[key])
                for key in [k for k in open_ if k not in now]:
                    del open_[key]
            collisions.sort(key=lambda c: (c["from"], c["a"], c["b"]))
            return {"collisions": collisions, "duration": duration, "stepS": step}

    def record_now(self, title=None, based_on: bool = False) -> dict:
        """What the stage holds as a record (schema version 3): ``{record, skipped}`` (``skipped``: the names no
        robot answers to, left out). With a record opened, that record with what came since over it."""
        with self.lock:
            if not self._opened or self._base is None:
                return stream.messages_to_record(self._scene, self._loaded + self._live, {"title": title} if title else None)
            record = stream.merge_stream_into(self._base, self._scene, self._live)
            if title:
                record["name"] = title
            if based_on and "ref" in self._opened:
                record["basedOn"] = f"{self._opened['ref']}:{self._opened['version']}"
            return {"record": record, "skipped": stream.messages_to_record(self._scene, self._live)["skipped"]}

    def export(self, body: dict) -> dict:
        """「エクスポート」: the record a save would write, as a file in the work folder (``stage/exports/``), never
        over another: ``{file, name, skipped}``."""
        with self.lock:
            made = self.record_now(title=body.get("title") if isinstance(body.get("title"), str) and body["title"].strip() else None)
            name = body.get("name")
            stem = name if isinstance(name, str) and re.fullmatch(catalog._NAME, name) else "record"
            folder = self.dirs["exports"]
            os.makedirs(folder, exist_ok=True)
            file, k = f"{stem}.record.json", 1
            while os.path.exists(os.path.join(folder, file)):
                k += 1
                file = f"{stem}-{k}.record.json"
            write_text_atomic(os.path.join(folder, file), json.dumps(made["record"], ensure_ascii=False, indent=1) + "\n")
            return {"file": os.path.join(folder, file), "name": file, "skipped": made["skipped"]}

    # ---- hits: robots in each other, and the hits the page finds in a background's shapes ----

    def _hitters(self) -> dict:
        """The robots that are checked, by outside name: those with a product (a thing is not one)."""
        out = {}
        for device in self._scene["devices"]:
            if device.get("type") != "item" and isinstance(device.get("product"), str):
                name = self.name_of_device(device["id"])
                if name is not None:
                    out[name] = device
        return out

    def _sync_hits(self) -> None:
        """Read the size of each product not read yet (from its bundle.json), then count the pairs again."""
        with self.lock:
            unread = sorted({d["product"] for d in self._hitters().values()} - set(self._sizes))
        if not unread:
            self._check_hits(self.clock.now())
            return

        def read() -> None:
            found = {}
            for product in unread:
                try:
                    found[product] = hits.size_of(self._bundle_of(product))
                except LookupError:
                    continue  # not to be had now: asked for again at the next change
                except Exception:  # noqa: BLE001 - a bundle that cannot be read has no size
                    found[product] = None
            with self.lock:
                self._sizes.update(found)
                self._check_hits(self.clock.now())

        if self._threaded:
            threading.Thread(target=read, daemon=True).start()
        else:
            read()

    def _related(self, a: dict, b: dict) -> bool:
        """A pair that never hits: one device, or one riding the other."""
        return a["id"] == b["id"] or a.get("parent") == b["id"] or b.get("parent") == a["id"]

    def _check_hits(self, at) -> None:
        with self.lock:
            hitters = self._hitters()
            boxes = {}
            for name, device in hitters.items():
                size, place = self._sizes.get(device["product"]), self._place_of(name, device)
                if size and place and _three(place["position"]):
                    boxes[name] = hits.box_of(size, place)
            off = self._mode == "off"
            pairs = [] if off else hits.overlapping_pairs(boxes, lambda a, b: self._related(hitters[a], hitters[b]))
            # A stopped robot that is no longer checked (gone, no size) is free: told as a release is
            unchecked = [name for name in self._stopped if name not in hitters or not self._sizes.get(hitters[name]["product"])]
            freed = bool(unchecked) and self._free(unchecked, at)
            was, self._pairs = self._pairs, pairs
            site, events = self._scene["site"], []
            for event, changed in (("clear", [p for p in was if p not in pairs]), ("hit", [p for p in pairs if p not in was])):
                for a, b in changed:
                    events += [(a, event, b, "robot"), (b, event, a, "robot")]
            gone = [name for name in self._solid if name not in boxes or off]
            for name in gone:
                if off and name in boxes:  # nothing is checked: the shapes it was in are cleared
                    events.append((name, "clear", self._solid[name], self._solid[name]))
                del self._solid[name]
            for name, event, other, kind in events:
                if name in hitters:  # a robot that is gone is told nothing
                    self.push({"topic": f"ps/{site}/{name}/event", "payload": {"at": at, "event": event, "with": other, "kind": kind}}, "hub")
            if pairs != was or gone or freed:
                self.publish_status()

    def solid_hit(self, body: dict) -> dict:
        """The page found a robot in a shape of the background (a building, street furniture, a thing of a USD), or
        out of it again: ``{name, kind | None, at}``. ``{accepted, held}`` (nothing is held on a hit here)."""
        name, kind, at = body.get("name"), body.get("kind"), body.get("at")
        with self.lock:
            hitters = self._hitters()
            sized = isinstance(name, str) and name in hitters and self._sizes.get(hitters[name]["product"])
            if not sized or self._mode == "off" or (kind is not None and kind not in hits.SOLID_KINDS):
                return {"accepted": False, "held": False}
            was = self._solid.get(name)
            if was != kind:
                when = at if finite(at) else self.clock.now()
                topic = f"ps/{self._scene['site']}/{name}/event"
                # A robot a shape stopped is cleared when it is freed, not when the page says it left
                if was and self._stopped.get(name, {}).get("with") != was:
                    self.push({"topic": topic, "payload": {"at": when, "event": "clear", "with": was, "kind": was}}, "hub")
                if kind:
                    self._solid[name] = kind
                    stops = RANK[self._mode] >= RANK["stopRobot"] and name not in self._stopped
                    if stops:
                        self._stopped[name] = {"with": kind, "kind": kind}
                    self.push({"topic": topic, "payload": {"at": when, "event": "hit", "with": kind, "kind": kind, **({"stopped": True} if stops else {})}}, "hub")
                    if stops and self._mode == "stopAll":
                        self._pause()
                else:
                    self._solid.pop(name, None)
                self.publish_status()
            return {"accepted": True, "held": name in self._stopped}

    # ---- what is done on a hit: off, notify, stopRobot, stopAll (the Node-RED hub's collisionMode) ----

    def _read_collision_mode(self) -> str:
        """The mode kept in ``collision.json``; none, or one that cannot be read, is notify."""
        try:
            with open(self._collision_file, encoding="utf-8") as f:
                kept = json.load(f)
        except (OSError, ValueError):
            return DEFAULT_COLLISION_MODE
        mode = kept.get("mode") if isinstance(kept, dict) else None
        return mode if isinstance(mode, str) and mode in COLLISION_MODES else DEFAULT_COLLISION_MODE

    def collision_mode(self) -> str:
        return self._mode

    def set_collision_mode(self, mode) -> str:
        """Set what is done on a hit, and keep it in ``collision.json``. Below stopRobot the stopped robots are free;
        off clears the pairs there were; on again counts them from where the robots are. A ValueError for what is no
        mode."""
        if not isinstance(mode, str) or mode not in COLLISION_MODES:
            raise ValueError(f"not a collision mode: {mode!r} (off, notify, stopRobot or stopAll)")
        with self.lock:
            was, self._mode = self._mode, mode
            os.makedirs(self.root, exist_ok=True)
            write_text_atomic(self._collision_file, json.dumps({"mode": mode}) + "\n")
            now = self.clock.now()
            if RANK[mode] < RANK["stopRobot"]:
                self._free(list(self._stopped), now)
            if was != mode:
                self._end_pause()
            self._check_hits(now)
            self.publish_status()
            return mode

    def _stops(self) -> list:
        """The robots whose setting stops on a hit (the page holds such a robot's drawing where it hits a shape)."""
        if RANK[self._mode] < RANK["stopRobot"]:
            return []
        return sorted(name for name, device in self._hitters().items() if self._sizes.get(device["product"]))

    def _held(self, name: str, message: dict) -> bool:
        """Whether a played state of robot ``name`` is held: its robot is stopped, or the state would take it into
        another robot it is not in already (PS.com's stop gate). The first hold stops it and tells the hit (to the
        robot with ``stopped: true``, and to the other); under stopAll the play pauses too."""
        if RANK[self._mode] < RANK["stopRobot"]:
            return False
        if name in self._stopped:
            return True
        hitters = self._hitters()
        device = hitters.get(name)
        size = self._sizes.get(device["product"]) if device else None
        if not size:
            return False
        current = self._place_of(name, device)
        current = current if current and _three(current["position"]) else None
        payload = message["payload"]
        position = payload["position"] if _three(payload.get("position")) else current["position"] if current else None
        if position is None:
            return False
        yaw = payload["yaw"] if finite(payload.get("yaw")) else current["yaw"] if current else 0
        going = hits.box_of(size, {"position": position, "yaw": yaw})
        now_box = hits.box_of(size, current) if current else None
        for other in sorted(hitters):
            if other == name or self._related(device, hitters[other]):
                continue
            other_size, other_place = self._sizes.get(hitters[other]["product"]), self._place_of(other, hitters[other])
            if not other_size or not other_place or not _three(other_place["position"]):
                continue
            box = hits.box_of(other_size, other_place)
            if not hits.boxes_overlap(going, box) or (now_box and hits.boxes_overlap(now_box, box)):
                continue
            self._stopped[name] = {"with": other, "kind": "robot"}
            site, at = self._scene["site"], message["at"]
            self.push({"topic": f"ps/{site}/{name}/event", "payload": {"at": at, "event": "hit", "with": other, "kind": "robot", "stopped": True}}, "hub")
            self.push({"topic": f"ps/{site}/{other}/event", "payload": {"at": at, "event": "hit", "with": name, "kind": "robot"}}, "hub")
            if self._mode == "stopAll":
                self._pause()
            self.publish_status()
            return True
        return False

    def _free(self, names: list, at) -> bool:
        """Free the stopped ``names``: a clear for both robots of a robot's stop (unless the two still overlap: that
        clear comes when they part), and one for the robot of a shape's stop (what the page said is forgotten)."""
        site, hitters = self._scene["site"], self._hitters()
        freed = [n for n in self._stopped if n in names]
        for name in freed:
            stop = self._stopped.pop(name)
            if stop["kind"] == "robot":
                told = [] if sorted([name, stop["with"]]) in self._pairs else [(name, stop["with"]), (stop["with"], name)]
            else:
                if self._solid.get(name) == stop["with"]:
                    del self._solid[name]
                told = [(name, stop["with"])]
            for who, other in told:
                if who in hitters:  # a robot that is gone is told nothing
                    self.push({"topic": f"ps/{site}/{who}/event", "payload": {"at": at, "event": "clear", "with": other, "kind": stop["kind"]}}, "hub")
        return bool(freed)

    def _release_stops(self) -> bool:
        """The robots a play stopped are free again and a pause ends: whether there were any, or a pause."""
        had = bool(self._stopped)
        if had:
            self._free(list(self._stopped), self.clock.now())
        return self._end_pause() or had

    def _pause(self) -> None:
        if self._paused:
            return
        self._paused = True
        if self._run:
            self._run["player"].pause()

    def _end_pause(self) -> bool:
        """Go on from a pause (the play too); whether it was paused."""
        if not self._paused:
            return False
        self._paused = False
        if self._run:
            self._run["player"].resume()  # going on may stop another robot at once and pause again
        return True

    def resume(self) -> None:
        """Go on after a stopAll pause (the stopped robots stay stopped); nothing when not paused."""
        with self.lock:
            if self._end_pause():
                self.publish_status()

    # ---- placing ----

    def note_listed(self, rows: list) -> None:
        """The kind of each robot of the last listing (a robot or a thing), for placing it."""
        with self.lock:
            self._listed_kinds = {row["ref"]: row.get("kind") for row in rows if isinstance(row.get("ref"), str)}

    def place(self, body: dict) -> dict:
        """``{id?, product, xyz: [x, y] or [x, y, height], yaw?}``: a new robot or thing on the stage, or one that
        stands (``id``) moved and turned."""
        device_id, product, xyz, yaw = body.get("id"), body.get("product"), body.get("xyz"), body.get("yaw")
        product_ok = isinstance(product, str) and (_is_ref(product) or (is_topic_name(product) and ":" not in product))
        if not product_ok or not (isinstance(xyz, list) and len(xyz) >= 2 and finite(xyz[0]) and finite(xyz[1])) or (yaw is not None and not finite(yaw)):
            raise refuse(400, "bad-place")
        if device_id is not None and not is_topic_name(device_id):
            raise refuse(400, "bad-place")
        # A third value is the height its feet stand at (a table top)
        given = len(xyz) >= 3 and xyz[2] is not None
        if given and not finite(xyz[2]):
            raise refuse(400, "bad-place")
        height = xyz[2] if given else None
        turn = yaw if yaw is not None else 0

        with self.lock:
            moving = device_id is not None and any(d["id"] == device_id for d in self._scene["devices"])
            kind = self._listed_kinds.get(product)
        bundle = None
        if not moving and kind != "machine":  # asked before the scene is read again: nothing may wait in between
            try:
                bundle = self._bundle_of(product)
            except LookupError:
                bundle = None
            if not bundle and kind is None:
                raise refuse(404, "no-product")  # found nowhere: it could never be drawn
            kind = kind or ("object" if bundle.get("kind") == "object" else "machine")

        with self.lock:
            devices = copy.deepcopy(self._scene["devices"])
            names = dict(self._scene["names"])
            at = next((i for i, d in enumerate(devices) if d["id"] == device_id), -1) if device_id is not None else -1
            if at >= 0:
                # Placed again: moved and turned, keeping its height (unless one is given), roll and pitch
                held = devices[at]
                pose = held.get("pose") if _is_object(held.get("pose")) else {}
                size = (held.get("shape") or {}).get("sizeM") if _is_object(held.get("shape")) else None
                box = size[2] / 2 if held.get("type") == "item" and isinstance(size, list) and len(size) == 3 and finite(size[2]) else 0
                kept = pose.get("xyz")[2] if isinstance(pose.get("xyz"), list) and len(pose["xyz"]) > 2 and finite(pose["xyz"][2]) else 0
                rpy = pose.get("rpy") if isinstance(pose.get("rpy"), list) and len(pose["rpy"]) == 3 else [0, 0, 0]
                devices[at] = {**held, "pose": {"xyz": [xyz[0], xyz[1], height + box if height is not None else kept], "rpy": [rpy[0], rpy[1], turn]}}
                self.set_scene({"devices": devices})
                self.hand_moved(device_id)  # moved by hand: it says where it now stands
                return {"device": copy.deepcopy(devices[at])}

            def taken(name: str) -> bool:
                return any(d["id"] == name for d in devices) or name in names

            if device_id is not None:
                if taken(device_id):
                    raise refuse(409, "id-taken")
                new_id = device_id
            else:
                stem = catalog.parse_ref(product)[1] if _is_ref(product) else product
                n = 1
                while taken(f"{stem}-{n}"):
                    n += 1
                new_id = f"{stem}-{n}"
            # A thing whose bundle draws something stands as its own shape, as PS.com places one (a device with
            # no type: the page draws its bundle). One that draws nothing, or whose bundle is not to be had, is
            # a box, drawn centred on its pose: half its height up, it stands on the floor
            size = (dimensions_of(bundle) or [0.2, 0.2, 0.2]) if kind == "object" and not draws(bundle) else None
            device = {"id": new_id, "product": product, "owner": "viewer", "parent": "site",
                      "pose": {"xyz": [xyz[0], xyz[1], (height or 0) + (size[2] / 2 if size else 0)], "rpy": [0, 0, turn]}}
            if size:
                device.update(type="item", shape={"sizeM": size})
            devices.append(device)
            names[new_id] = new_id
            self.set_scene({"devices": devices, "names": names})
            return {"device": copy.deepcopy(device)}

    def hand_moved(self, device_id: str) -> None:
        """A robot moved by hand says where it now stands: into the stream and to the page."""
        with self.lock:
            device = next((d for d in self._scene["devices"] if d["id"] == device_id), None)
            name = self.name_of_device(device_id)
            if not device or name is None or device.get("type") == "item":
                return
            pose = device.get("pose") if _is_object(device.get("pose")) else {}
            self.hand_stop(name)
            if not _three(pose.get("xyz")):
                return
            self.say_pose(name, self.clock.now(), pose["xyz"], _placed_yaw(device))

    def say_pose(self, name: str, at, position, yaw) -> None:
        self.push({"topic": f"ps/{self._scene['site']}/{name}/state",
                   "payload": {"at": at, "type": "mover", "position": [_r6(v) for v in position], "yaw": _r6(_wrap(yaw))}}, "hand")

    # ---- sent by hand: a click on the floor drives the robot there ----

    def playing(self) -> bool:
        return self._run is not None

    def _place_of(self, name: str, device: dict) -> dict | None:
        """Where a robot is: its latest state's position (a state with no yaw keeps the yaw it was placed with),
        else where it was placed."""
        held = self._store.get(f"ps/{self._scene['site']}/{name}/state")
        if held and isinstance(held.get("position"), list):
            return {"position": held["position"], "yaw": held["yaw"] if finite(held.get("yaw")) else _placed_yaw(device)}
        pose = device.get("pose") if _is_object(device.get("pose")) else {}
        return {"position": pose["xyz"], "yaw": _placed_yaw(device)} if _three(pose.get("xyz")) else None

    def goto(self, body: dict) -> dict:
        """``{id, to: [x, y]}``: the robot drives there as its bundle says it moves (or turns to face the point,
        when it does not drive), saying where it is ten times a second. ``{kind, defaults, durationS, cannot}``."""
        device_id, to = body.get("id"), body.get("to")
        if not isinstance(device_id, str) or not (isinstance(to, list) and len(to) >= 2 and finite(to[0]) and finite(to[1])):
            raise refuse(400, "bad-goto")

        def checked():
            device = next((d for d in self._scene["devices"] if d["id"] == device_id), None)
            name = self.name_of_device(device_id)
            if not device or name is None:
                raise refuse(404, "no-device")
            if device.get("type") == "item":
                raise refuse(409, "item")
            if self.playing():
                raise refuse(409, "playing")
            return device, name

        with self.lock:
            device, name = checked()
        bundle = None
        if isinstance(device.get("product"), str):
            try:
                bundle = self._bundle_of(device["product"])
            except LookupError:
                bundle = None
        with self.lock:
            device, again = checked()  # the scene may have moved on while the bundle was read
            if again != name:
                raise refuse(404, "no-device")
            start = self._place_of(name, device)
            if not start:
                raise refuse(404, "no-device")
            run = drive.hand_go(start, [to[0], to[1]], drive.hand_spec_of(bundle))
            self._runs[name] = {"startedAt": self.clock.now(), "plan": run["plan"], "face": run["face"]}
            self._marks[name] = run["mark"]
            self._publish(DRIVE_TOPIC, self._marks, True)
            # Where it starts from, at once; then ten a second
            if self._hand_timer is not None:
                self.clock.clear_timeout(self._hand_timer)
                self._hand_timer = None
            self._hand_step()
            return run["answer"]

    def _hand_step(self) -> None:
        with self.lock:
            self._hand_timer = None
            now = self.clock.now()
            for name, run in list(self._runs.items()):
                pose = drive.hand_pose(run, (now - run["startedAt"]) / 1000)
                self.say_pose(name, now, pose["position"], pose["yaw"])
                if pose["done"] and self._runs.get(name) is run:
                    del self._runs[name]
                    self._marks.pop(name, None)
                    self.push({"topic": f"ps/{self._scene['site']}/{name}/event", "payload": {"at": now, "event": "arrived"}}, "hand")
                    self._publish(DRIVE_TOPIC, self._marks, True)
            if self._runs:
                self._hand_timer = self.clock.set_timeout(self._hand_step, drive.HAND_STEP_MS)

    def hand_stop(self, name: str) -> bool:
        """Stop a robot on its way, where it is (no ``arrived``): something else moved it."""
        with self.lock:
            if self._runs.pop(name, None) is None:
                return False
            self._marks.pop(name, None)
            self._publish(DRIVE_TOPIC, self._marks, True)
            if not self._runs and self._hand_timer is not None:
                self.clock.clear_timeout(self._hand_timer)
                self._hand_timer = None
            return True

    def hand_stop_all(self) -> None:
        for name in list(self._runs):
            self.hand_stop(name)

    def render(self, body: dict) -> dict:
        """「色…」: how a placed device is drawn, kept in its ``render``. ``{id, colorHex: "#rrggbb"}``: in that one colour
        (``render.colorHex``; a ``kind`` of plain or product goes); ``colorHex: null`` takes the colour only away (and
        ``render`` with it when nothing else is left in it). ``{id, kind: "plain"}``: 色なし, ``render`` is ``{kind: "plain"}``;
        ``{id, kind: "product"}``: 色あり, ``render`` is taken away (no render is drawn in the product's colours). ``{device}``."""
        device_id, colour = body.get("id"), body.get("colorHex", False)
        kind = body.get("kind")
        if "kind" in body:
            if kind not in ("plain", "product") or "colorHex" in body:
                raise refuse(400, "bad-render-kind")
        elif not (colour is None or (isinstance(colour, str) and _COLOUR.fullmatch(colour))):
            raise refuse(400, "bad-render")
        with self.lock:
            devices = copy.deepcopy(self._scene["devices"])
            at = next((i for i, d in enumerate(devices) if d["id"] == device_id), -1) if isinstance(device_id, str) else -1
            if at < 0:
                raise refuse(404, "no-device")
            device = devices[at]
            if kind == "plain":
                kept = {"kind": "plain"}
            elif kind == "product":
                kept = {}
            else:
                was = device["render"] if _is_object(device.get("render")) else {}
                # A colour takes the place of a kind of look; null takes the colour only
                kept = {k: v for k, v in was.items() if k != "colorHex" and not (colour is not None and k == "kind" and v in ("plain", "product"))}
                if colour is not None:
                    kept["colorHex"] = colour.lower()
            device.pop("render", None)
            if kept:
                device["render"] = kept
            self.set_scene({"devices": devices})
            return {"device": copy.deepcopy(device)}

    def remove(self, body: dict) -> dict:
        device_id = body.get("id")
        with self.lock:
            if not isinstance(device_id, str) or not any(d["id"] == device_id for d in self._scene["devices"]):
                raise refuse(404, "no-device")
            stream_names = {k: v for k, v in self._scene.get("streamNames", {}).items() if v != device_id}
            self.set_scene({"devices": [d for d in self._scene["devices"] if d["id"] != device_id],
                            "names": {k: v for k, v in self._scene["names"].items() if v != device_id},
                            "streamNames": stream_names or None})
            return {"removed": device_id}


def _place_from(device: dict, held) -> dict | None:
    """Where a robot is with ``held`` its state then: the state's position (and yaw), else where it was placed."""
    pose = device.get("pose") if _is_object(device.get("pose")) else {}
    position = held.get("position") if _is_object(held) and _three(held.get("position")) else pose.get("xyz") if _three(pose.get("xyz")) else None
    if position is None:
        return None
    return {"position": position, "yaw": held["yaw"] if _is_object(held) and finite(held.get("yaw")) else _placed_yaw(device)}


def _snapshot_of(store: dict) -> list:
    """The latest states of ``store`` as the page takes them: ``[{topic, payload, at}]``."""
    return [{"topic": topic, "payload": {**held, "type": "item"} if "xyz" in held else copy.deepcopy(held), "at": held["at"]}
            for topic, held in store.items()]


def _js_round(v: float) -> int:
    return math.floor(v + 0.5)


def _corners_key(floor) -> str | None:
    """A floor's corners to the millimetre: a record keeps them so, the floor decided on the stage has them as
    solved, and both are the same floor."""
    if not floor:
        return None
    return json.dumps([[math.floor(c[k] * 1000 + 0.5) / 1000 + 0 for k in "xyz"] for c in floor["corners"]])


class _Locked:
    """A clock whose later calls run holding a lock: what a timer does never crosses what a call does."""

    def __init__(self, clock, lock):
        self._clock, self._lock = clock, lock

    def now(self):
        return self._clock.now()

    def set_timeout(self, fn, ms):
        def held():
            with self._lock:
                fn()
        return self._clock.set_timeout(held, ms)

    def clear_timeout(self, timer) -> None:
        self._clock.clear_timeout(timer)


def _placed_yaw(device: dict) -> float:
    """The yaw a robot was placed with (0 when it has none)."""
    pose = device.get("pose") if _is_object(device.get("pose")) else {}
    rpy = pose.get("rpy")
    return rpy[2] if isinstance(rpy, list) and len(rpy) == 3 and finite(rpy[2]) else 0


def _is_ref(product: str) -> bool:
    try:
        catalog.parse_ref(product)
        return True
    except InputError:
        return False


from . import stream  # noqa: E402 - it takes the names, topics and states above

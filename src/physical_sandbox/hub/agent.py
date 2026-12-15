"""The stage's calls for an agent: what psbx's MCP server (``mcp/stage_tools.py``, another process) asks the running
stage for, beside the calls the page makes. They are the Node-RED plugin's MCP tools' own work (its
``plugin/tools/*.ts``), done here because only the stage has the scene, the stream and the open page:

- ``POST agent-frames {on}``: the page's button 「エージェントに映像を渡す」 (also the page's call).
- ``POST editor/answer``: an open page's answer to a request on the link (``link.py``; also the page's call).
- ``GET agent/presence``: how many pages are open.
- ``POST agent/frames {times?}``: the page's picture, only while the switch is on (``ps_pane_frames``).
- ``POST agent/play``, ``POST agent/inline``: the agent's messages played, or written as a record.
- ``GET agent/collisions``: when the record's robots overlap.
- ``POST agent/joints``, ``POST agent/ik``: a robot's joints and chains, and joint angles that put a tip at a point.

Every refusal carries a reason and the words in both languages, as the page's calls do.
"""
from __future__ import annotations

import base64
import json
import math

from .. import kinematics
from .link import NoPane, PaneRefused
from .server import Answer

FRAMES_MAX = 6
FRAME_MAX_SIDE = 1280
FRAME_MAX_BYTES = int(3.75 * 1024 * 1024)
FRAMES_TOTAL_BYTES = 13 * 1024 * 1024
LIMIT_M = 1000  # the largest coordinate (and yaw) ps_ik takes: far beyond any site, and far from an overflow
NOT_MOVABLE = ("fixed", "floating", "planar")  # not listed as movable: no single value moves them

# What the agent is told, to pass on to the person, who may read either language (the Node-RED tools' words, with
# the stage's page in place of the Node-RED editor)
WORDS = {
    "bad-agent-frames": {"ja": "「エージェントに映像を渡す」は {\"on\": true} か {\"on\": false} で指定してください",
                         "en": "Give \"Give the agent the picture\" as {\"on\": true} or {\"on\": false}"},
    "bad-answer": {"ja": "ページからの答えの形が正しくありません", "en": "The page's answer is not in the expected form"},
    "switch-off": {"ja": "ステージの画面（psbx stage）のバーにある「エージェントに映像を渡す」を押して、オンにしてください",
                   "en": "Ask the person to press 「エージェントに映像を渡す」 (Give the agent the picture) on the bar of the stage's page "
                         "(psbx stage) to turn it on: the picture is given only while it is on"},
    "no-pane": {"ja": "ステージの画面をブラウザで開いてください",
                "en": "Open the stage's page (the address psbx stage printed) in a browser: the picture comes from an open page"},
    "too-many": {"ja": f"一度に取得できる映像は {FRAMES_MAX} 枚までです", "en": f"At most {FRAMES_MAX} frames can be had at once"},
    "bad-times": {"ja": "times には、保存した記録として再生したときの秒数（0 以上の数）を指定してください",
                  "en": "times are seconds into the stream as a saved record replays it (numbers, 0 or more)"},
    "empty-stream": {"ja": "流れている動きには、現地のロボットの状態がまだありません。times を指定せずに、今のペインの映像を取得してください",
                     "en": "The stream holds no states of the devices on the scene yet: leave out times to get what the pane shows now"},
    "bad-frames": {"ja": "ペインから受け取った映像の形が正しくありません",
                   "en": f"The pane's answer was not PNG or JPEG pictures of at most {FRAME_MAX_SIDE} px"},
    "no-states": {"ja": "チェックできる状態がありません", "en": "There are no states to check: play or open a record first"},
    "bad-messages": {"ja": "messages にはメッセージの配列を指定してください", "en": "Give messages as an array of messages"},
    "no-machine": {"ja": "このロボットは見つかりません。ps_machines_list で一覧を確認してください",
                   "en": "No such robot: see ps_machines_list for the robots there are"},
    "not-machine": {"ja": "この機器はロボットではありません（製品が指定されていません）", "en": "This device is not a robot (it has no product)"},
    "out-of-range": {"ja": f"目標と placement の値は、それぞれ {LIMIT_M} 以内の数で指定してください（m、yaw は rad）",
                     "en": f"The target and placement values must each be numbers within {LIMIT_M} (metres; radians for yaw)"},
    "bad-ik": {"ja": "ref・chain・target.xyz（3 つの数）を指定してください", "en": "Give ref, chain and target.xyz (three numbers)"},
}


def frame_budget(count: int) -> int:
    """How many bytes each of ``count`` frames may take."""
    return min(FRAME_MAX_BYTES, FRAMES_TOTAL_BYTES // max(1, count))


def png_size(data: bytes):
    """A PNG's size from its IHDR, or None when it is not a PNG."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    return {"width": int.from_bytes(data[16:20], "big"), "height": int.from_bytes(data[20:24], "big")}


def jpeg_size(data: bytes):
    """A JPEG's size from its first SOF segment; ``...`` (Ellipsis) when no SOF comes before the image data, None
    when it is not a JPEG."""
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xFF:  # a fill byte
            i += 1
            continue
        if marker in (0xD9, 0xDA):
            return ...
        length = (data[i + 2] << 8) | data[i + 3]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if i + 9 > len(data):
                return ...
            return {"height": (data[i + 5] << 8) | data[i + 6], "width": (data[i + 7] << 8) | data[i + 8]}
        i += 2 + length
    return ...


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def pictures_of(result, count: int) -> list | None:
    """The page's pictures, checked: PNG (its size from IHDR) or JPEG (from SOF, else the size the page gave), each
    within FRAME_MAX_SIDE and its share of the bytes, base64 again from their bytes; or None."""
    frames = result.get("frames") if isinstance(result, dict) else None
    if not isinstance(frames, list) or len(frames) != count:
        return None
    budget, out = frame_budget(count), []
    for frame in frames:
        if not isinstance(frame, dict) or not isinstance(frame.get("data"), str):
            return None
        try:
            data = base64.b64decode(frame["data"], validate=False)
        except ValueError:
            return None
        if len(data) > budget:
            return None
        if frame.get("type") == "image/png":
            mime, size = "image/png", png_size(data)
        elif frame.get("type") == "image/jpeg":
            mime, read = "image/jpeg", jpeg_size(data)
            size = {"width": frame.get("width"), "height": frame.get("height")} if read is ... else read
        else:
            return None
        if not size or not all(isinstance(size[k], int) and not isinstance(size[k], bool) for k in ("width", "height")):
            return None
        if size["width"] < 1 or size["height"] < 1 or max(size["width"], size["height"]) > FRAME_MAX_SIDE:
            return None
        out.append({"data": base64.b64encode(data).decode(), "mimeType": mime, "width": size["width"], "height": size["height"]})
    return out


def _refuse(status: int, reason: str, words: dict | None = None, extra: dict | None = None) -> Answer:
    return Answer(status, reason, words or WORDS[reason], extra)


def _on_site(parent) -> bool:
    return parent is None or parent == "" or parent == "site"


class AgentCalls:
    """The calls above, on a ``StageApp`` (its hub, its link to the page, its robots)."""

    def __init__(self, app):
        self.app, self.hub, self.link = app, app.hub, app.link

    def register(self, s) -> None:
        s.post("agent-frames", self.agent_frames)
        s.post("editor/answer", self.editor_answer)
        s.get("agent/presence", lambda req: self.link.presence())
        s.post("agent/frames", self.frames)
        s.post("agent/play", self.play)
        s.post("agent/inline", self.inline)
        s.get("agent/collisions", self.collisions)
        s.post("agent/joints", self.joints)
        s.post("agent/ik", self.ik)
        # The person's switch: from the page only, never with the agent key
        s.page_only("agent-frames")
        # What psbx's MCP may reach with its agent key: the calls its tools make, and reads
        s.allow_agent("GET", "pane/status", "scene", "machines", "records/mine", "records/search", "records/get", "record/opened",
                      "agent/presence", "agent/collisions")
        s.allow_agent("POST", "scene/place", "scene/remove", "scene/background-geo", "collision/mode",
                      "stream/play", "stream/stop", "stream/resume", "stream/clear", "record/save",
                      "agent/frames", "agent/play", "agent/inline", "agent/joints", "agent/ik")

    # ---- the switch, and the page's answers ----

    def agent_frames(self, req) -> dict:
        on = (req.json or {}).get("on")
        if not isinstance(on, bool):
            raise _refuse(400, "bad-agent-frames")
        self.hub.set_agent_frames(on)
        return {"status": self.hub.status()}

    def editor_answer(self, req) -> dict:
        """A page's answer: JSON, or text with the page's header (pictures are large)."""
        body = req.json
        if body is None:
            try:
                body = json.loads(req.body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                body = None
        shaped = isinstance(body, dict) and isinstance(body.get("id"), str) and 0 < len(body["id"]) <= 100 and isinstance(body.get("ok"), bool)
        if not shaped:
            raise _refuse(400, "bad-answer")
        return self.link.answer(body)

    # ---- the page's picture ----

    def frames(self, req) -> dict:
        """``{times?}`` → ``{frames: [{t, width, height}], duration?, images: [{data, mimeType}]}``."""
        if not self.hub.agent_frames():
            raise _refuse(403, "switch-off")
        times = (req.json or {}).get("times")
        if times is not None:
            if not isinstance(times, list) or not all(_number(t) and t >= 0 for t in times):
                raise _refuse(400, "bad-times")
            if len(times) > FRAMES_MAX:
                raise _refuse(400, "too-many")
        at = times if times else None
        asked, duration = [{}], None
        if at:
            found = self.hub.states_at(at)
            if not found:
                raise _refuse(409, "empty-stream")
            asked = [{"t": t, "states": [{"topic": m["topic"], "payload": m["payload"]} for m in found["states"][i]]} for i, t in enumerate(at)]
            duration = found["duration"]
        try:
            result = self.link.ask("frames", {"frames": asked})
        except NoPane as e:
            raise _refuse(503, "no-pane") from e
        except PaneRefused as e:
            raise _refuse(409, "pane-refused", {"ja": str(e), "en": str(e)}) from e
        if not self.hub.agent_frames():  # turned off while the page drew: what came back is not given
            raise _refuse(403, "switch-off")
        pictures = pictures_of(result, len(asked))
        if pictures is None:
            raise _refuse(502, "bad-frames")
        out = {"frames": [{"t": at[i] if at else None, "width": p["width"], "height": p["height"]} for i, p in enumerate(pictures)]}
        if duration is not None:
            out["duration"] = duration
        out["images"] = [{"data": p["data"], "mimeType": p["mimeType"]} for p in pictures]
        return out

    # ---- the agent's messages ----

    def play(self, req) -> dict:
        body = req.json or {}
        if not isinstance(body.get("messages"), list):
            raise _refuse(400, "bad-messages")
        played = self.hub.play_messages(body["messages"], loop=body.get("loop") is True, speed=body.get("speed"), append=body.get("append") is True)
        return {**played, "site": self.hub.scene()["site"], "status": self.hub.status()}

    def inline(self, req) -> dict:
        from .stream import messages_to_record
        body = req.json or {}
        if not isinstance(body.get("messages"), list):
            raise _refuse(400, "bad-messages")
        sorted_ = self.hub.sort_messages(body["messages"])
        made = messages_to_record(self.hub.scene(), sorted_["messages"])
        out = {"record": made["record"], "unknownNames": made["skipped"], "invalid": sorted_["invalid"]}
        if sorted_["otherSite"]:
            sites = []
            for m in sorted_["otherSite"]:
                if m["site"] not in sites:
                    sites.append(m["site"])
            out["otherSite"] = {"sites": sites, "count": len(sorted_["otherSite"])}
        return out

    def collisions(self, req) -> dict:
        found = self.hub.collisions_now()
        if found is None:
            raise _refuse(409, "no-states")
        return found

    # ---- robots: joints, chains, and joint angles for a point ----

    def _robot_of(self, ref: str) -> tuple:
        """The robot ``ref`` names: a device of the scene (by id), else a product. ``(device, product, bundle)``."""
        device = next((d for d in self.hub.scene()["devices"] if d["id"] == ref), None)
        if device is not None and not (isinstance(device.get("product"), str) and device["product"]):
            w = WORDS["not-machine"]
            raise _refuse(404, "not-machine", {"ja": f"{ref}: {w['ja']}", "en": w["en"]})
        product = device["product"] if device is not None else ref
        try:
            bundle = self.app.kinematic_bundle(product)
        except Exception as e:  # noqa: BLE001 - whatever stops it is told as no such robot, with what it was
            w = WORDS["no-machine"]
            raise _refuse(404, "no-machine", {"ja": f"{ref}: {w['ja']}", "en": f"{w['en']} ({e})"}) from e
        return device, product, bundle

    def joints(self, req) -> dict:
        ref = (req.json or {}).get("ref")
        if not isinstance(ref, str) or not ref:
            raise _refuse(404, "no-machine")
        device, product, bundle = self._robot_of(ref)
        joints = []
        for j in bundle["joints"]:
            if j.get("type") in NOT_MOVABLE:
                continue
            free = j.get("type") not in ("revolute", "prismatic")
            row = {"name": j.get("name"), "type": j.get("type"),
                   "lower": None if free else j.get("lower"), "upper": None if free else j.get("upper")}
            if isinstance(j.get("mimic"), dict):
                m = j["mimic"]
                row["mimic"] = {"joint": m.get("joint"), "multiplier": m.get("multiplier") if m.get("multiplier") is not None else 1,
                                "offset": m.get("offset") if m.get("offset") is not None else 0}
            joints.append(row)
        chains = [{"name": c["name"], "baseLink": c.get("baseLink"), "tipLink": c.get("tipLink"),
                   "joints": c.get("joints") if c.get("joints") is not None else c.get("jointNames") or []}
                  for c in kinematics.chain_specs_of(bundle)]
        answer = {"product": product}
        if device is not None:
            answer["device"] = device["id"]
            if not _on_site(device.get("parent")):
                answer["parent"] = device["parent"]
            pose = device.get("pose")
            if isinstance(pose, dict):
                answer["pose"] = pose
                roll, pitch, yaw = pose.get("rpy") if isinstance(pose.get("rpy"), list) and len(pose["rpy"]) == 3 else (0, 0, 0)
                if not _on_site(device.get("parent")):
                    parent = str(device["parent"])
                    answer["note"] = (f"この機器は {parent} に取り付けられています。pose は {parent} から見た位置と向きのため、場の座標の目標には使えません"
                                      f" / This device hangs on {parent}: its pose is relative to {parent}, so site-frame targets are not available for it")
                elif roll != 0 or pitch != 0:
                    answer["note"] = ("この機器は傾けて置かれています（roll または pitch が 0 ではありません）。ps_ik の placement は向き（yaw）しか扱わないため、場の座標の目標には使えません"
                                      " / This device is placed tilted (its roll or pitch is not 0): ps_ik's placement takes the yaw only, so site-frame targets are not available for it")
                else:
                    answer["placement"] = {"xyz": pose.get("xyz"), "yaw": yaw or 0}
        return {**answer, "joints": joints, "chains": chains}

    def ik(self, req) -> dict:
        body = req.json or {}
        ref, chain_name, target = body.get("ref"), body.get("chain"), body.get("target")
        xyz = target.get("xyz") if isinstance(target, dict) else None
        placement, seed = body.get("placement"), body.get("seed")
        if not (isinstance(ref, str) and ref and isinstance(chain_name, str) and chain_name and isinstance(xyz, list) and len(xyz) == 3):
            raise _refuse(400, "bad-ik")
        if placement is not None and not (isinstance(placement, dict) and isinstance(placement.get("xyz"), list) and len(placement["xyz"]) == 3):
            raise _refuse(400, "bad-ik")
        values = list(xyz) + ([*placement["xyz"], placement.get("yaw") or 0] if placement is not None else [])
        if not all(_number(v) and abs(v) <= LIMIT_M for v in values):
            raise _refuse(400, "out-of-range")
        _, _, bundle = self._robot_of(ref)
        try:
            chain = kinematics.chain_of(bundle, chain_name)
        except ValueError as e:
            names = [c["name"] for c in kinematics.chain_specs_of(bundle)]
            if chain_name in names:
                words = {"ja": f"このチェーンでは関節角を求められません: {e}", "en": f"The joint angles cannot be worked out for this chain: {e}"}
            else:
                listed = ", ".join(names)
                words = {"ja": f"このロボットに {chain_name} というチェーンはありません。指定できるチェーン: {listed or 'なし'}",
                         "en": f"This robot has no chain {chain_name}; its chains: {listed or 'none'}"}
            raise _refuse(404, "no-chain", words) from e
        goal = kinematics.to_base_frame(xyz, {"xyz": placement["xyz"], "yaw": placement.get("yaw") or 0}) if placement is not None else xyz
        seed = {k: v for k, v in seed.items() if isinstance(k, str) and _number(v)} if isinstance(seed, dict) else None
        solved = kinematics.solve_position(bundle, chain, goal, seed=seed)
        if not solved["reached"]:
            e = solved["errorM"]
            solved["next"] = (f"目標の位置に届きません。最も近づく関節角を返しました（目標まで {e:.3f} m）"
                              f" / The target is out of reach: these are the joint angles that come closest ({e:.3f} m from the target)")
        return solved

"""What is sent to the stage when a record is chosen: its position (where its robots and things stand: the stage
is stood again as the record), its motion, or both. The two boxes of 「ステージに送信」, the same on PS.com's stage
and the Node-RED pane. This follows PS.com's ``app/src/record-send.js`` rule for rule and is checked with the same
numbers.

With the motion alone, what stands stays where it stands. Each robot of the record that moves is given a partner
among the ones standing: one of the same product (a version apart is the same), the one of the same name first,
else the first put that has no partner yet. Its joints go over as they are. A motion that says where the robot is
(a trace's ``position`` and ``yaw``, a route's waypoints) is turned and moved so that it sets out from where the
partner was put, facing as it was put; its height is the partner's, plus what the record rose or fell by.
"""
from __future__ import annotations

import copy
import math
import re


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _round(v: float) -> float:
    return math.floor(v * 1e6 + 0.5) / 1e6 + 0.0  # as JavaScript's Math.round: a half goes up


def _bare(product) -> str:
    """A product without its version: ``physical-sandbox/so101:1`` and ``physical-sandbox/so101`` are one."""
    return re.sub(r":[^/:]*$", "", str(product or ""))


def _wrap(angle: float) -> float:
    """An angle in (-π, π]."""
    turn = 2 * math.pi
    a = angle % turn
    return a - turn if a > math.pi else a


def _place_of(device) -> dict:
    pose = (device or {}).get("pose") or {}
    xyz = pose.get("xyz") if isinstance(pose.get("xyz"), list) else []
    rpy = pose.get("rpy") if isinstance(pose.get("rpy"), list) else []
    at = [xyz[i] if i < len(xyz) and _num(xyz[i]) else 0 for i in range(3)]
    return {"x": at[0], "y": at[1], "z": at[2], "yaw": rpy[2] if len(rpy) > 2 and _num(rpy[2]) else 0}


class _Mover:
    """The move that lays ``origin`` (a place) on ``to``: for a point of the record, and for a yaw."""

    def __init__(self, origin: dict, to: dict):
        self.origin, self.to = origin, to
        self.turn = to["yaw"] - origin["yaw"]
        self.c, self.s = math.cos(self.turn), math.sin(self.turn)

    def point(self, position) -> list:
        x, y = position[0], position[1]
        z = position[2] if len(position) > 2 and _num(position[2]) else self.origin["z"]
        dx, dy = x - self.origin["x"], y - self.origin["y"]
        return [_round(self.to["x"] + self.c * dx - self.s * dy), _round(self.to["y"] + self.s * dx + self.c * dy),
                _round(self.to["z"] + (z - self.origin["z"]))]

    def yaw(self, yaw: float) -> float:
        return _round(_wrap(yaw + self.turn))


def _trace_from(trace: dict, recorded: dict, to: dict) -> list:
    """A trace moved to set out from ``to``. Where it sets out from in the record is what its first sample says;
    what that sample does not say (joints first, a place later) is where the record put the robot."""
    samples = trace.get("samples") or []
    if not any(isinstance(s.get("position"), list) or _num(s.get("yaw")) for s in samples):
        return copy.deepcopy(samples)  # joints alone, as they are
    first = samples[0]
    at = first["position"] if isinstance(first.get("position"), list) else []
    origin = {"x": at[0] if len(at) > 0 and _num(at[0]) else recorded["x"], "y": at[1] if len(at) > 1 and _num(at[1]) else recorded["y"],
              "z": at[2] if len(at) > 2 and _num(at[2]) else recorded["z"], "yaw": first["yaw"] if _num(first.get("yaw")) else recorded["yaw"]}
    move = _Mover(origin, to)
    out = []
    for sample in samples:
        moved = copy.deepcopy(sample)
        if isinstance(sample.get("position"), list):
            moved["position"] = move.point(sample["position"])
        if _num(sample.get("yaw")):
            moved["yaw"] = move.yaw(sample["yaw"])
        out.append(moved)
    return out


def send_plan(record: dict, placed: list, *, position: bool = True, motion: bool = True, keep_unmatched: bool = False) -> dict:
    """``{stand, record, matched, unmatched}``. ``stand``: whether the stage is stood again as the record.
    ``record``: what is played (None when nothing is sent). ``matched`` and ``unmatched`` (the motion alone): which
    robot of the record moves which one standing, and which have none to move, by the names they answer to.

    ``placed``: what stands now, ``[{id, name?, product, pose?}]`` in the order it was put (``name``: what it
    answers to outside, its id when it has none). ``keep_unmatched``: the robots of the record with no partner stay
    in what is played, their motion as recorded (for a player whose messages go on to something else)."""
    if position:
        played = copy.deepcopy(record)
        if not motion:
            played["routes"], played["traces"] = [], []
        return {"stand": True, "record": played, "matched": [], "unmatched": []}
    if not motion:
        return {"stand": False, "record": None, "matched": [], "unmatched": []}

    equipment = record.get("equipment") or {}
    devices = equipment.get("devices") if isinstance(equipment.get("devices"), list) else []
    routes = record.get("routes") if isinstance(record.get("routes"), list) else []
    traces = record.get("traces") if isinstance(record.get("traces"), list) else []
    name_of = {d["id"]: d["id"] for d in devices}
    for name, did in (record.get("names") or {}).items():
        if did in name_of:
            name_of[did] = name
    moves = {r.get("deviceId") for r in routes} | {t.get("deviceId") for t in traces}

    standing = [{**d, "name": d.get("name") or d["id"]} for d in placed]
    taken: set = set()
    partner_of: dict = {}
    movers = [d for d in devices if d["id"] in moves]

    def same_product(a, b) -> bool:
        return _bare(a.get("product")) == _bare(b.get("product"))

    for device in movers:  # the same name first
        named = next((s for s in standing if s["id"] not in taken and same_product(s, device)
                      and (s["name"] == name_of[device["id"]] or s["id"] == device["id"])), None)
        if named is not None:
            partner_of[device["id"]] = named
            taken.add(named["id"])
    for device in movers:  # then the first put
        if device["id"] in partner_of:
            continue
        nxt = next((s for s in standing if s["id"] not in taken and same_product(s, device)), None)
        if nxt is not None:
            partner_of[device["id"]] = nxt
            taken.add(nxt["id"])

    recorded_of = {d["id"]: _place_of(d) for d in devices}
    kept = [d for d in movers if d["id"] not in partner_of] if keep_unmatched else []
    kept_ids = {d["id"] for d in kept}

    def without_name(device: dict) -> dict:
        return {k: copy.deepcopy(v) for k, v in device.items() if k != "name"}

    sent_routes = []
    for route in routes:
        did = route.get("deviceId")
        if did in kept_ids:
            sent_routes.append(copy.deepcopy(route))
        elif did in partner_of:
            partner = partner_of[did]
            move = _Mover(recorded_of[did], _place_of(partner))  # a route sets out from where its robot stood in the record
            sent_routes.append({**copy.deepcopy(route), "routeId": f"r-{partner['id']}", "deviceId": partner["id"],
                                "waypoints": [{**copy.deepcopy(p), "position": move.point(p["position"])} for p in route.get("waypoints") or []]})
    sent_traces = []
    for trace in traces:
        did = trace.get("deviceId")
        if did in kept_ids:
            sent_traces.append(copy.deepcopy(trace))
        elif did in partner_of:
            partner = partner_of[did]
            sent_traces.append({**copy.deepcopy(trace), "deviceId": partner["id"],
                                "samples": _trace_from(trace, recorded_of[did], _place_of(partner))})
    sent = {**copy.deepcopy(record),
            "equipment": {**copy.deepcopy(equipment), "devices": [without_name(d) for d in standing] + [copy.deepcopy(d) for d in kept]},
            "names": {**{d["name"]: d["id"] for d in standing}, **{name_of[d["id"]]: d["id"] for d in kept}},
            "routes": sent_routes, "traces": sent_traces}
    return {"stand": False, "record": sent,
            "matched": [{"from": name_of[d["id"]], "to": partner_of[d["id"]]["name"]} for d in movers if d["id"] in partner_of],
            "unmatched": [name_of[d["id"]] for d in movers if d["id"] not in partner_of]}


def says_no_place(record) -> bool:
    """A record read from a dataset (Hugging Face, a LeRobot folder, an Isaac Lab file: PS.com's lerobot-read.js
    ``recordOf``, ``device: "lerobot"``) says no place: its robot stands at the middle of the floor only because it
    has to stand somewhere."""
    return isinstance(record, dict) and record.get("device") == "lerobot"


def boxes_for(record: dict, placed: list, *, position: bool = True, motion: bool = True) -> dict:
    """The two boxes as they apply to ``record`` on what stands (2026-12-15, the owner, case A; PS.com's
    ``boxesFor``): a record that says no place, chosen with both boxes while a robot of its product stands, goes with
    its motion alone, so the robot put by hand moves where it stands; else the boxes are as they were asked."""
    if not position or not motion or not says_no_place(record):
        return {"position": position, "motion": motion}
    devices = (record.get("equipment") or {}).get("devices") or []
    standing = {_bare(d.get("product")) for d in placed if isinstance(d, dict)}
    if any(isinstance(d, dict) and _bare(d.get("product")) in standing for d in devices):
        return {"position": False, "motion": True}
    return {"position": position, "motion": motion}


def send_steps(*, position: bool, motion: bool, same: bool) -> dict:
    """What a list of records does when one is chosen: whether it stands the record in place of what stands, and
    what it then replays — the record (``"record"``), its motion on what stands (``"standing"``) or nothing.
    ``same``: the record chosen is the one standing; sent with its motion it is not stood again, its position
    alone puts it back as the record has it."""
    if position:
        return {"stand": not same or not motion, "replay": "record" if motion else None}
    return {"stand": False, "replay": "standing" if motion else None}

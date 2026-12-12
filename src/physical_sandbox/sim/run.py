"""The loop that runs a field live: commands in, the physics and a head, states and events out.

Whoever sends the commands decides what happens (a flow, an agent): it puts or slides an item, asks the arm to pick
or place, or sends it back to its rest pose. The loop steps the physics by the wall clock, gives the arm the head's
joint targets frame by frame, tells the arm's joints at STATE_HZ and an item's place when it moves, and says what
the judge saw (picked, placed, dropped, failed) and ``unreachable`` when the head cannot plan an order. A screen
only draws what is told.

The physics follows the clock and never skips; the clock stops while the head plans or thinks, so the arm pauses
rather than jumps. Topics: ``ps/<site>/<name>/command | state | event`` (``link.Link``). No MQTT client is imported
here except inside ``run_over_mqtt``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import events as rules
from .constants import AT_REST_RAD, BEHIND_WARN_S, CHUNK_STEPS, FPS, MOVED_M, PICK_MAX_STEPS, RESET_S, SLIDE_MPS, STATE_HZ
from .events import JudgeView
from .heads.base import Unreachable

MAX_QUEUE = 1  # arm orders that may wait while one runs
QUIET_S = 3.0  # a motion that has run out and brought nothing for this long is given up
ARM_COMMANDS = ("pick", "place", "reset")
ITEM_COMMANDS = ("put", "slide")
MOTIONS = ("pick", "place")


def _time(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _site_xyz(msg: dict, key: str):
    """The xyz of ``{key: {parent: "site", xyz}}``, or None when it is not that."""
    target = msg.get(key)
    if not isinstance(target, dict) or target.get("parent", "site") != "site":
        return None
    xyz = target.get("xyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) != 3 or not all(_time(v) for v in xyz):
        return None
    return [float(v) for v in xyz]


class Loop:
    def __init__(self, field, head, judge, link, now_ms, log=print, writer=None):
        self.field, self.head, self.judge, self.link, self.now_ms, self.log = field, head, judge, link, now_ms, log
        self.writer = writer  # a record.RecordWriter that is told what the link is told
        spec = field.spec
        self.arm = spec.machine["deviceId"]
        self.rest = None if spec.rest is None else np.asarray(spec.rest, dtype=np.float64)
        self.free = [i for i in field.item_ids if not spec.items[i].get("fixed")]
        self.fixed = [i for i in field.item_ids if spec.items[i].get("fixed")]
        self.cube, self.tray, self.table = (self._with_role(r) for r in ("cube", "tray", "table"))
        self.started_ms = now_ms()
        self.sim_s = 0.0
        self.last_state_s = -1.0
        self.last_at: dict = {}  # name -> the newest command time taken
        self.order = None  # the arm's order under way: a pick, a place, or the way back to rest
        self.queue: list = []
        self.slide = None  # {"item", "target", "at", "pos"}; "pos" is None until it starts moving
        self.pick_waits = None  # a pick that came during a slide starts when the slide ends
        self.holding = None
        self.linked = True
        self.warned_behind = False
        self.unknown: set = set()  # commands this field does not take, said once each
        self._hold_still()
        self.told = {i: field.item_xyz(i) for i in self.free}  # the items' places last told

    def _with_role(self, role: str):
        return next((i for i in self.field.item_ids if self.field.spec.items[i].get("role") == role), None)

    # ---- in

    def on_message(self, device_id: str, kind: str, msg) -> None:
        if kind != "command" or not isinstance(msg, dict):
            return
        at = msg.get("at")
        if not _time(at) or at < self.last_at.get(device_id, -math.inf):
            return
        if device_id == self.arm:
            self._on_arm(msg, at)
        elif device_id in self.free:
            self._on_item(device_id, msg, at)

    def _takes(self, what: str) -> bool:
        if what in self.field.spec.commands:
            return True
        if what not in self.unknown:
            self.unknown.add(what)
            self.log(f"{what}: not a command of field '{self.field.spec.id}', dropped")
        return False

    def _on_item(self, item: str, msg: dict, at) -> None:
        what = next((k for k in ITEM_COMMANDS if k in msg), None)
        if what is None or not self._takes(what):
            return
        xyz = _site_xyz(msg, what)
        if xyz is None or (what == "slide" and not self.field.spec.items[item].get("slide")):
            return
        refused = None
        if self.holding == item:
            refused = "in the hand"
        elif self._picking():
            refused = "a pick is under way"
        elif self.table is not None and not rules.on_table(xyz, *self.field.item_box(self.table)):
            refused = f"{xyz} is not on the table"
        elif self.tray is not None and rules.over_tray_footprint(xyz, self.field.item_xyz(self.tray)):
            refused = f"{xyz} is inside the tray"  # it gets its contacts back where it ends: in the wall they would throw it
        elif what == "slide" and self.slide is not None and self.slide["item"] != item:
            refused = f"{self.slide['item']} is sliding"
        if refused is not None:
            self.log(f"{item}: {refused}, {what} refused")
            return
        self.last_at[item] = at
        if what == "put":
            self.field.move_item(item, xyz)
            if self.slide is not None and self.slide["item"] == item:
                self._stop_slide()
            self._tell_item(item, force=True)
        elif self.slide is not None:
            self.slide = {**self.slide, "target": xyz, "at": at}  # a new target goes on from where the item is
        else:
            self.slide = {"item": item, "target": xyz, "at": at, "pos": None}

    def _on_arm(self, msg: dict, at) -> None:
        what = next((k for k in ARM_COMMANDS if k in msg), None)
        if what is None or (what == "reset" and msg["reset"] is not True) or not self._takes(what):
            return
        if what == "reset":
            if self.rest is None:
                self.log(f"{self.arm}: field '{self.field.spec.id}' has no rest pose, reset dropped")
                return
            self.last_at[self.arm] = at  # a reset does not wait: it replaces what runs and what waits
            self.queue.clear()
            self.pick_waits = None
            self.head.reset()
            self._start_reset(then_pick=None)
            return
        if what == "pick":
            item = msg["pick"]
            if not isinstance(item, str) or item not in self.free:
                return
            if self.holding is not None:
                self.log(f"{self.arm}: already holding {self.holding}, pick refused")
                return
            order = {"kind": "pick", "item": item}
        else:
            xyz = _site_xyz(msg, "place")
            if xyz is None:
                return
            order = {"kind": "place", "xyz": xyz}
        self.last_at[self.arm] = at
        if self.order is None and self.pick_waits is None:
            self._start(order)
        elif len(self.queue) < MAX_QUEUE:
            self.queue.append(order)
        else:
            self.log(f"{self.arm}: busy, {order['kind']} dropped")

    def _start(self, order: dict) -> None:
        if order["kind"] == "place":
            if self.holding is None:
                self.log("place: nothing in the hand")
                return self._next()
            order = {**order, "item": self.holding}
        else:
            item = order["item"]
            if self.holding is not None:
                self.log(f"{self.arm}: already holding {self.holding}, pick refused")
                return self._next()
            if self.slide is not None:
                self.pick_waits = order  # stopping the slide would give the item its contacts back wherever it is
                self.log(f"{self.arm}: the pick waits for {self.slide['item']}'s slide to end")
                return None
            if self.tray is not None and self._in_tray(item):
                self.log(f"{self.arm}: {item} is already in the tray, pick failed")
                self._event("failed", item)
                return self._next()
        self.head.reset()
        if order["kind"] == "pick" and self.rest is not None and not self._at_rest():
            self._start_reset(then_pick=order)
        else:
            self._begin(order)
        return None

    def _begin(self, order: dict) -> None:
        """Let the head plan the order, then start the motion."""
        try:
            self._paused(lambda: self.head.begin(order))
        except Unreachable as why:
            self.log(f"unreachable: {why}")
            self._event("unreachable", order["item"])
            return self._next()
        z0 = float(self.field.item_xyz(order["item"])[2])
        self.order = {**order, "t0": self.sim_s, "z0": z0, "steps": 0, "chunk": None, "tick0": 0, "first_rows": None,
                      "done": False, "done_s": None}
        self.judge.clear()
        return None

    def _start_reset(self, then_pick) -> None:
        self.order = {"kind": "reset", "t0": self.sim_s, "from": self.field.joints(), "then_pick": then_pick}
        self.judge.clear()

    def _next(self) -> None:
        """End the order; one that waits starts now."""
        self.order = None
        self.judge.clear()
        if self.queue:
            self._start(self.queue.pop(0))

    def _finish(self) -> None:
        self.head.reset()
        self._next()

    def _picking(self) -> bool:
        if self.pick_waits is not None:
            return True
        return self.order is not None and (self.order["kind"] == "pick" or bool(self.order.get("then_pick")))

    def _at_rest(self) -> bool:
        return float(np.abs(self.field.joints() - self.rest).max()) <= AT_REST_RAD

    def _in_tray(self, item: str) -> bool:
        grasped = rules.grasped(self.field.touching(item))
        return rules.in_tray(self.field.item_xyz(item), self.field.item_xyz(self.tray), self.field.item_speed(item), grasped)

    def _over_tray(self, xyz) -> bool:
        tray = self.field.item_xyz(self.tray)
        return abs(xyz[0] - tray[0]) <= rules.BOX_INNER_HALF and abs(xyz[1] - tray[1]) <= rules.BOX_INNER_HALF

    def _stop_slide(self) -> None:
        """End a slide where the item is, and give it its contacts back."""
        if self.slide is not None and self.slide["pos"] is not None:
            self.field.set_item_collides(self.slide["item"], True)
        self.slide = None

    def _hold_still(self) -> None:
        self.field.set_targets(self.field.joints())

    def _paused(self, work):
        """Run ``work`` with the clock stopped: the arm pauses and goes on from where it was, instead of catching
        up in a burst a screen draws as a jump."""
        asked_ms = self.now_ms()
        try:
            return work()
        finally:
            self.started_ms += self.now_ms() - asked_ms

    # ---- the clock

    def advance(self, now_ms) -> None:
        wall_s = (now_ms - self.started_ms) / 1000.0
        behind = wall_s - self.sim_s
        if behind > BEHIND_WARN_S and not self.warned_behind:
            self.log(f"warning: the physics is {behind:.1f} s behind the clock")
            self.warned_behind = True
        dt = self.field.dt
        while self.sim_s < wall_s:
            self._drive()
            self.field.step()
            self.sim_s += dt
            self._judge()
            if self.sim_s - self.last_state_s >= 1.0 / STATE_HZ - dt / 2:  # within half a step: rounding skips no state
                self.last_state_s = self.sim_s
                self._tell_arm()
                for item_id in self.free:
                    self._tell_item(item_id)

    def _drive(self) -> None:
        if not self.linked:
            return
        if self.slide is not None and (self.order is None or self.order["kind"] != "reset"):
            self._slide_step()  # a slide that came during a reset waits for the arm to be back
        if self.order is None:
            return
        if self.order["kind"] == "reset":
            self._reset_step()
        else:
            self._motion_step()

    def _slide_step(self) -> None:
        """Move the item by hand from where the slide last put it, with its contacts off."""
        slide = self.slide
        item = slide["item"]
        if slide["pos"] is None:
            slide["pos"] = self.field.item_xyz(item)
            self.field.set_item_collides(item, False)
        target = np.asarray(slide["target"], dtype=np.float64)
        gap = target - slide["pos"]
        distance = float(np.linalg.norm(gap))
        reach = SLIDE_MPS * self.field.dt
        if distance <= reach:
            self.field.move_item(item, target)
            self._stop_slide()
            if self.pick_waits is not None:
                order, self.pick_waits = self.pick_waits, None
                self._start(order)
            return
        slide["pos"] = slide["pos"] + gap * (reach / distance)
        self.field.move_item(item, slide["pos"])

    def _reset_step(self) -> None:
        o = self.order
        t = self.sim_s - o["t0"]
        if t < RESET_S:
            self.field.set_targets(o["from"] + (self.rest - o["from"]) * (t / RESET_S))
            return
        self.field.set_targets(self.rest)
        if o["then_pick"] is not None:
            self._begin(o["then_pick"])
            if self.order is not None and self.order["kind"] in MOTIONS:
                self._motion_step()
            return
        self.order = None
        self.judge.clear()
        held = self.holding
        if self.tray is not None and held is not None and not rules.grasped(self.field.touching(held)):
            if not self._over_tray(self.field.item_xyz(held)):  # the hand came back empty; over the tray is left to placed
                self.holding = None
                self._event("dropped", held)
        self._next()

    def _motion_step(self) -> None:
        """This frame's targets from the head's chunk. The head is asked again when the chunk is used up; once its
        whole plan has run, only every CHUNK_STEPS. A head whose first chunk of the order is one row (a policy that
        answers one step at a time) has no plan to run out of: its order ends only by an event."""
        o = self.order
        ticks = (self.sim_s - o["t0"]) * FPS
        tick = int(math.floor(ticks + 1e-9))
        chunk = o["chunk"]
        row = tick - o["tick0"]
        if chunk is None or (row >= len(chunk) and (not o["done"] or row >= CHUNK_STEPS)):
            first = chunk is None
            chunk = o["chunk"] = self._ask_head()
            o["tick0"], row = tick, 0
            if first:
                o["first_rows"] = len(chunk)
            elif len(chunk) == 1 and o["first_rows"] > 1 and not o["done"]:
                o["done"], o["done_s"] = True, self.sim_s  # the head's whole plan has run
        last = len(chunk) - 1  # between two rows when the physics steps faster than the frames: no jump every frame
        a, b = chunk[min(row, last)], chunk[min(row + 1, last)]
        self.field.set_targets(a + (b - a) * min(1.0, max(0.0, ticks - tick)))
        o["steps"] = tick + 1

    def _ask_head(self) -> np.ndarray:
        """The next chunk, with the clock stopped while the head looks and thinks."""
        def ask():
            images = {cam: self.field.render(cam, hw) for cam, hw in self.head.cameras.items()}
            started = time.perf_counter()
            chunk = self.head.chunk(self.field.joints(), images)
            if self.head.cameras:
                self.log(f"chunk took {time.perf_counter() - started:.2f} s")
            return chunk
        return np.asarray(self._paused(ask), dtype=np.float64)

    # ---- judging

    def _judge(self) -> None:
        o = self.order
        item = (o or {}).get("item") or self.holding or self.cube
        if item is None:
            return
        f = self.field
        view = JudgeView(sim_s=self.sim_s, order=o, holding=self.holding, item_xyz=f.item_xyz(item),
                         item_speed=f.item_speed(item), touching=f.touching(item),
                         tray_xyz=None if self.tray is None else f.item_xyz(self.tray))
        for name in self.judge.tick(view):
            self._apply(name, item)
        o = self.order
        if o is not None and o["kind"] in MOTIONS and o["done"] and self.sim_s - o["done_s"] >= QUIET_S:
            self.log(f"{o['kind']} ended without {'picked' if o['kind'] == 'pick' else 'placed'}")
            if o["kind"] == "place":
                self.holding = None
            self._finish()

    def _apply(self, name: str, item: str) -> None:
        kind = self.order["kind"] if self.order is not None else None
        self._event(name, item)
        if name == "picked":
            self.holding = item
            # a head that plans order by order has done its pick; a policy carries the item on to the tray
            if kind == "pick" and (self.judge.ends_pick_on_picked or getattr(self.head, "plans_each_order", False)):
                self._finish()
        elif name in ("placed", "dropped"):
            self.holding = None
            if kind in MOTIONS:
                self._finish()
        elif name == "failed":
            self.log(f"pick ended after {PICK_MAX_STEPS} steps without placed")
            self._finish()

    # ---- out

    def _at(self) -> int:
        return int(self.now_ms())

    def _event(self, name: str, item: str) -> None:
        self.link.publish(self.arm, "event", {"at": self._at(), "event": name, "id": item})

    def _tell_arm(self) -> None:
        f = self.field
        q = f.joints()
        joints = {name: round(float(v), 5) for name, v in zip(f.joint_names, q)}
        touching = [i for i in self.free if f.touching(i) > 0]
        self.link.publish(self.arm, "state", {"at": self._at(), "joints": joints, "touching": touching})
        if self.writer is not None:
            self.writer.machine_state(self.sim_s, f.joint_names, q)

    def _publish_item(self, item_id: str, xyz, speed: float) -> None:
        payload = {"at": self._at(), "type": "item", "parent": "site", "xyz": [round(float(v), 4) for v in xyz],
                   "speed": round(float(speed), 3)}
        self.link.publish(item_id, "state", payload)
        if self.writer is not None:
            self.writer.item_state(self.sim_s, item_id, xyz, force=True)

    def _tell_item(self, item_id: str, force: bool = False) -> None:
        xyz = self.field.item_xyz(item_id)
        if not force and float(np.linalg.norm(xyz - self.told[item_id])) < MOVED_M:
            return
        self.told[item_id] = xyz
        self._publish_item(item_id, xyz, self.field.item_speed(item_id))

    def link_lost(self) -> None:
        """Nothing resumes when the link is back: the order and what waits end, the head forgets its plan, what is
        in the hand stays. A slide under way is finished at its target before the item gets its contacts back."""
        self.linked = False
        if self.order is not None:
            self.log(f"link lost: {self.order['kind']} abandoned")
        if self.slide is not None and self.slide["pos"] is not None:
            self.field.move_item(self.slide["item"], self.slide["target"])
        self._stop_slide()
        self.pick_waits = None
        self.queue.clear()
        self.head.reset()
        self.order = None
        self.judge.clear()
        self._hold_still()

    def link_back(self) -> None:
        self.linked = True
        self._tell_arm()
        for item_id in self.free:
            self._tell_item(item_id, force=True)
        for item_id in self.fixed:  # a screen draws an item at its centre; a body item's origin may be lower
            dz = float(self.field.spec.items[item_id].get("centerDz", 0.0))
            self._publish_item(item_id, self.field.item_xyz(item_id) + [0.0, 0.0, dz], 0.0)


def run_over_mqtt(loop: Loop, broker: str, site: str, *, seconds: float | None = None, say=print) -> None:
    """Connect ``loop`` to the broker and run until interrupted (or for ``seconds``). The loop's link must publish
    through the client this makes: ``loop.link.client`` is set here."""
    import queue

    import paho.mqtt.client as mqtt

    from .link import parse_broker, parse_topic

    host, port = parse_broker(broker)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    loop.link.client = client
    inbox: queue.Queue = queue.Queue()

    def on_connect(c, userdata, flags, reason, properties=None):
        if reason.is_failure:
            say(f"the broker refused the connection: {reason}")
            return
        c.subscribe(f"ps/{site}/+/command")
        inbox.put(("back",))
        say(f"connected to {broker}; site '{site}'")

    def on_disconnect(c, userdata, flags, reason, properties=None):
        inbox.put(("lost",))
        say("broker lost; the arm holds still until it is back")

    def on_message(c, userdata, message):
        import json

        parsed = parse_topic(site, message.topic)
        if parsed is None:
            return
        try:
            inbox.put(("message", parsed[0], parsed[1], json.loads(message.payload.decode("utf-8"))))
        except (UnicodeDecodeError, ValueError):
            pass

    client.on_connect, client.on_disconnect, client.on_message = on_connect, on_disconnect, on_message
    client.reconnect_delay_set(min_delay=1, max_delay=30)
    client.connect_async(host, port)
    client.loop_start()
    started = time.time()
    try:
        while seconds is None or time.time() - started < seconds:
            while True:
                try:
                    what = inbox.get_nowait()
                except queue.Empty:
                    break
                if what[0] == "back":
                    loop.link_back()
                elif what[0] == "lost":
                    loop.link_lost()
                else:
                    loop.on_message(*what[1:])
            loop.advance(loop.now_ms())
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()

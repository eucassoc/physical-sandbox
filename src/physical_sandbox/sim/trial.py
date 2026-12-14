"""A trial: one field and one head, run episode after episode from starts that differ; every episode is judged and
written as a recording.

An episode starts from the field's settled start with the items put where ``placement`` says, gives the head a pick
(and, for a head that plans order by order, a place into the tray), steps the physics frame by frame without
waiting for a clock, and ends when the judge says placed (success), dropped or failed, when the head cannot reach,
or when the time is up. With task rules the recording of the episode is checked against them instead, and their
verdict is the result.

The folder of a trial: ``trial.json`` (what was run), ``episodes.jsonl`` (one line per episode, written as each
ends) and ``episodes/NNNN.record.json``. Nothing of this computer's paths and no picture is written.
"""
from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import constants, events
from .events import JudgeView

FORMAT = "physical-sandbox.trial/1"
AXES = ("dx", "dy", "yaw_deg")
DEFAULT_SECONDS = 30.0
QUIET_S = 3.0  # a plan that has run out and brought nothing for this long is given up


def placement(vary: dict, n: int, rng) -> dict:
    """Where each item of ``vary`` starts in episode ``n``: ``{item: {dx, dy, yaw_deg}}`` from its home. Per axis a
    number is fixed, a list is a grid (several lists make their product, the last fastest; episode n takes point
    n modulo its size) and ``{"uniform": [lo, hi]}`` is drawn for every episode."""
    grid = []
    for item, axes in vary.items():
        for axis, value in axes.items():
            if axis not in AXES:
                raise ValueError(f"'{item}' varies '{axis}': the axes are {', '.join(AXES)}")
            if isinstance(value, dict) and list(value) != ["uniform"]:
                raise ValueError(f"'{item}.{axis}' is {value!r}: a number, a list or {{\"uniform\": [lo, hi]}}")
            if isinstance(value, list):
                grid.append((item, axis, value))
    points = list(itertools.product(*(values for _, _, values in grid)))
    point = points[n % len(points)]
    out = {item: dict.fromkeys(AXES, 0.0) for item in vary}
    for (item, axis, _), value in zip(grid, point):
        out[item][axis] = float(value)
    for item, axes in vary.items():
        for axis, value in axes.items():
            if isinstance(value, dict):
                lo, hi = value["uniform"]
                out[item][axis] = float(rng.uniform(lo, hi))
            elif not isinstance(value, list):
                out[item][axis] = float(value)
    return out


def _role(spec, role: str):
    return next((i for i, d in spec.items.items() if d.get("role") == role), None)


def run_episode(field, head, where: dict, *, seconds: float, writer=None, on_frame=None) -> dict:
    """One episode on ``field`` (brought back to its settled start first). Returns ``{start, result, reason, atS,
    durationS, events, rows}``; ``rows`` are the joint targets of every frame (to play the episode again).
    ``on_frame(joints, targets)`` sees every frame before it is stepped."""
    from .heads.base import Unreachable

    spec = field.spec
    cube, tray = _role(spec, "cube"), _role(spec, "tray")
    if cube is None or tray is None:
        raise ValueError(f"the field '{spec.id}' has no item with the role 'cube' and one with 'tray': a trial needs both")
    field.restore()
    for item, axes in where.items():
        if item not in spec.items:
            raise ValueError(f"the field '{spec.id}' has no item '{item}'")
        field.place_item(item, axes["dx"], axes["dy"], axes["yaw_deg"])
    field.settle()
    head.reset()
    free = [i for i in field.item_ids if not spec.items[i].get("fixed")]
    fixed = [i for i in field.item_ids if spec.items[i].get("fixed")]
    start = {i: [round(float(v), 4) for v in field.item_xyz(i)] for i in free}
    judge = events.make_judge(spec.judge or "tray")
    happened: list = []
    rows: list = []
    t, dt = 0.0, field.dt

    def tell(force: bool = False) -> None:
        if writer is None:
            return
        writer.machine_state(t, field.joint_values())
        for item in free:
            writer.item_state(t, item, field.item_xyz(item), force)

    if writer is not None:
        for item in fixed:  # said once; a body item's origin may be lower than its centre (a tray's floor)
            dz = float(spec.items[item].get("centerDz", 0.0))
            writer.item_state(0.0, item, field.item_xyz(item) + [0.0, 0.0, dz], True)
    tell(True)

    def ended(result: str, reason: str | None) -> dict:
        return {"start": start, "result": result, "reason": reason,
                "atS": happened[-1]["t"] if happened else None, "durationS": round(t, 3),
                "events": happened, "rows": np.array(rows) if rows else np.empty((0, len(field.joint_names)))}

    def images() -> dict:
        return {cam: field.render(cam, hw) for cam, hw in head.cameras.items()}

    tray_xyz = field.item_xyz(tray)
    orders = [{"kind": "pick", "item": cube}, {"kind": "place", "item": cube, "xyz": tray_xyz.tolist()}]
    order = holding = chunk = None
    row = first_rows = 0
    done_s = None  # when the head's plan for the last order ran out
    while t < seconds:
        if order is None or (chunk is not None and row >= len(chunk)):
            asked_again = order is not None
            if asked_again:
                chunk = np.asarray(head.chunk(field.joints(), images()), dtype=np.float64)
                row = 0
                plan_ran_out = first_rows > 1 and len(chunk) == 1  # a head that plans: its plan was one long chunk
            if not asked_again or plan_ran_out:
                # the next order, for a head that plans order by order; a policy carries a pick on to the tray itself
                if not asked_again or (orders and getattr(head, "plans_each_order", False)):
                    order = {**orders.pop(0), "z0": float(field.item_xyz(cube)[2]), "steps": 0}
                    try:
                        head.begin(order)
                    except Unreachable:
                        happened.append({"t": round(t, 3), "event": "unreachable", "item": cube})
                        return ended("fail", "unreachable")
                    judge.clear()
                    chunk = np.asarray(head.chunk(field.joints(), images()), dtype=np.float64)
                    row, first_rows = 0, len(chunk)
                elif done_s is None:
                    done_s = t
        targets = chunk[min(row, len(chunk) - 1)]
        if on_frame is not None:
            on_frame(field.joints(), targets)
        field.set_targets(targets)
        field.step()
        rows.append(targets)
        row += 1
        t += dt
        order["steps"] += 1
        tell()
        view = JudgeView(sim_s=t, order=order, holding=holding, item_xyz=field.item_xyz(cube),
                         item_speed=field.item_speed(cube), touching=field.touching(cube), tray_xyz=field.item_xyz(tray))
        for name in judge.tick(view):
            happened.append({"t": round(t, 3), "event": name, "item": cube})
            if name == "picked":
                holding = cube
            elif name == "placed":
                return ended("success", None)
            elif name in ("dropped", "failed"):
                return ended("fail", name)
        if done_s is not None and t - done_s >= QUIET_S:
            return ended("fail", "notPlaced")
    return ended("fail", "timeout")


def _json_line(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, separators=(", ", ": "))


def run_trial(field_id: str, policy: str, *, episodes: int, out, seed: int = 0, vary: dict | None = None,
              seconds: float | None = None, task=None, fields_dir=None, device: str = "auto", say=None,
              on_episode=None, dataset=None) -> dict:
    """Run ``episodes`` episodes and write the trial's folder ``out`` (new or empty). ``task``: task rules (a dict
    or a path) that decide each episode's result. ``on_episode(line)`` is told every line as it is written.
    ``dataset``: a ``demos.DatasetWriter`` that is handed every successful episode to write with its pictures.
    Returns ``{episodes, success, fail, unknown, out}``."""
    from .. import __version__
    from ..task import check, load_task
    from .engines import make_field
    from .field import field_named
    from .heads import make_head
    from .record import RecordWriter, item_sizes

    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} is not empty: a trial is written to a new folder")
    if episodes < 1:
        raise ValueError("episodes must be 1 or more")
    vary = vary or {}
    placement(vary, 0, np.random.default_rng(0))  # a bad vary is refused before anything is built
    rules = None if task is None else load_task(task)
    spec = field_named(field_id, fields_dir)
    field = make_field(spec, say)
    head = make_head(policy, field, device)
    seconds = float(seconds if seconds is not None else spec.seconds or DEFAULT_SECONDS)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    import mujoco
    header = {
        "format": FORMAT, "field": spec.id, "policy": policy if policy == "pose" or "/" in policy and not Path(policy).exists() else Path(policy).name,
        "episodes": episodes, "seed": seed, "vary": vary, "seconds": seconds, "fps": constants.FPS,
        "task": None if rules is None else (rules.title or True),
        "versions": {"physical-sandbox": __version__, "mujoco": mujoco.__version__},
        "startedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "trial.json").write_text(json.dumps(header, indent=2, ensure_ascii=False) + "\n")
    counts = {"success": 0, "fail": 0, "unknown": 0}
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as lines:
        for n in range(episodes):
            rng = np.random.default_rng(seed + n)  # episode n is its own seed: the same seed is the same start
            where = placement(vary, n, rng)
            writer = RecordWriter(spec, sizes=item_sizes(field))
            got = run_episode(field, head, where, seconds=seconds, writer=writer)
            record = writer.record(f"{out.name} #{n}")
            rel = f"episodes/{n:04d}.record.json"
            line = {"episode": n, "seed": seed + n, "where": where, "start": got["start"], "result": got["result"],
                    "reason": got["reason"], "atS": got["atS"], "durationS": got["durationS"], "events": got["events"], "record": rel}
            if rules is not None:  # the rules decide: what the recording says, not what the field's own judge saw
                verdict = check(rules, record)
                broken = next((r for r in verdict["rules"] if r["verdict"] == "fail"), None)
                unknown = next((r for r in verdict["rules"] if r["verdict"] == "unknown"), None)
                line["task"] = verdict
                line["result"] = {"pass": "success", "fail": "fail", "unknown": "unknown"}[verdict["verdict"]]
                why = broken or unknown
                line["reason"] = None if why is None else f"{why['id']}: {why['reason']}"
                line["atS"] = why.get("t", line["atS"]) if why is not None else line["atS"]
            record["source"] = {"trial": out.name, "episode": n, "seed": seed + n, "result": line["result"]}
            (out / rel).write_text(json.dumps(record, ensure_ascii=False) + "\n")
            lines.write(_json_line(line) + "\n")
            lines.flush()  # a trial stopped half way is readable up to there
            counts[line["result"]] += 1
            if dataset is not None and line["result"] == "success":
                dataset.episode(field, head, where, got["rows"])
            if on_episode is not None:
                on_episode(line)
    return {"episodes": episodes, **counts, "out": str(out)}


def trial_episodes(folder) -> list:
    """The lines of a trial's ``episodes.jsonl``."""
    path = Path(folder) / "episodes.jsonl"
    if not path.is_file():
        raise ValueError(f"{folder} is not a trial's folder (no episodes.jsonl)")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def episode_record(folder, episode: int, dest) -> Path:
    """Copy one episode's recording to ``dest``, as a record of its own. The trial's own file is not changed."""
    folder = Path(folder)
    line = next((e for e in trial_episodes(folder) if e["episode"] == episode), None)
    if line is None:
        raise ValueError(f"{folder.name} has no episode {episode}")
    record = json.loads((folder / line["record"]).read_text(encoding="utf-8"))
    record["name"] = f"{folder.name} #{episode}"
    record["source"] = {"trial": folder.name, "episode": episode, "seed": line["seed"], "result": line["result"]}
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest

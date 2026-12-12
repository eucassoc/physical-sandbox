# Task rules

A task file says what a recorded motion has to do and what it must not do: goals, things that hold all the
time, things that never happen, and an order. `psbx task check` replays a recording by its own clock and
answers, rule by rule, **pass**, **fail** (the first frame, why, and the numbers then) or **unknown** (why it
cannot be told).

It checks what the recording says. It plans nothing and simulates nothing: whether a cup stays upright is
only in a recording that came from a physics engine.

This document is the format. `tests/conformance/task-rules.json` holds the cases (a task, a recording, the
exact result) that any implementation has to answer the same.

## The file (`physical-sandbox.task/1`)

```json
{
  "format": "physical-sandbox.task/1",
  "title": "Two robots drive in line to the dock",
  "places": {
    "lane":   {"polygon": [[0, -2], [60, -2], [60, 2], [0, 2]]},
    "gate":   {"circle": {"x": 30, "y": 0, "r": 2}},
    "dock":   {"circle": {"x": 58, "y": 0, "r": 1.5}},
    "tray":   {"box": {"min": [0.5, 0, 0], "max": [0.7, 0.2, 0.1]}},
    "school": {"geoCircle": {"lat": 35.0, "lon": 139.0, "r": 30}}
  },
  "goal":   [{"id": "arrive", "reach": {"robot": "lead", "place": "dock", "byS": 120}}],
  "always": [
    {"id": "stay-in-lane", "inside": {"robot": "*", "place": "lane"}},
    {"id": "spacing", "distance": {"a": "lead", "b": "follow", "minM": 3, "maxM": 8}},
    {"id": "slow", "speed": {"robot": "*", "maxMps": 2.0}},
    {"id": "no-hit", "noHit": {"robot": "*", "with": ["robot"]}},
    {"id": "arm-safe", "joint": {"robot": "arm-1", "joint": "shoulder_lift", "min": -1.2, "max": 0.4}}
  ],
  "never":  [{"id": "not-school", "inside": {"robot": "*", "place": "school"}}],
  "order":  [
    {"id": "via-gate", "reach": {"robot": "lead", "place": "gate"}},
    {"id": "to-dock",  "reach": {"robot": "lead", "place": "dock"}}
  ]
}
```

- `format` is required. `title`, `places` and the four sections are optional.
- **A key or a condition that is not written here is refused**, not skipped: a mistyped rule must not pass
  by being ignored.
- Every rule has an `id`, unique in the file, and exactly one condition. Results are given by `id`.

### Names

`robot`, `a` and `b` are the names a recording's devices answer to outside (its `names`, else the device
ids). An item (a device of `type: "item"`) can be named the same way; it has a place only.
`"robot": "*"` is every robot of the recording (no item), each with a verdict of its own. `*` is not
allowed for `a` and `b`, nor in `order`.

### Places

Coordinates are the recording's: x forward, y left, z up, in metres.

| Place | Shape |
|---|---|
| `circle` | `{x, y, r}` on the floor (z is not looked at) |
| `polygon` | `[[x, y], …]`, three points or more, not crossing itself, on the floor |
| `box` | `{min: [x, y, z], max: [x, y, z]}`, with the height |
| `geoCircle` | `{lat, lon, r}` |
| `geoPolygon` | `[[lat, lon], …]` |

A geo place needs the recording's `anchor` (`{lat, lon, bearingDeg}`: where its origin is and the bearing of
its +x, clockwise from north). It is laid on the ground by the same earth-centred frame the screens use.
The edge of a place is inside.

### Conditions

| Condition | True when |
|---|---|
| `inside {robot, place}` | the robot's place is in the place (its size is not looked at) |
| `reach {robot, place, byS?}` | the same; with `byS`, only up to that second |
| `distance {a, b, minM?, maxM?}` | the level distance between the two is within the limits (one at least) |
| `speed {robot, maxMps}` | the level speed between its last two places is at most the limit |
| `joint {robot, joint, min?, max?}` | the joint (radians) is within the limits (one at least) |
| `yaw {robot, minDeg, maxDeg}` | the heading, in (-180, 180], is in the range (a range with `minDeg > maxDeg` goes through 180) |
| `noHit {robot, with: […]}` | the robot overlaps nothing of the kinds listed: `robot`, `building`, `furniture`, `real` |
| `all [conditions]`, `any [conditions]`, `not condition` | as they read |

Limits are closed (the limit itself is allowed), with a slack of `1e-9`.

### Sections

- `goal`: each rule becomes true at some frame.
- `always`: true at every frame.
- `never`: true at no frame.
- `order`: each rule becomes true at a frame after the one the rule before it became true at.

## How it is checked

### Frames

A recording's traces all start at the same instant when it is replayed, and a sample is sent at
`round(t × 1000)` milliseconds. **A frame is every instant at which some sample is sent**; samples of the
same millisecond are one frame. There is no fixed step.

At a frame a device is what was last sent of it: its place, its heading and each joint stay until sent
again. A device with nothing sent yet is not there yet: a condition about it is not counted at that frame
(it breaks no `always`, it meets no `goal`).

A motion a recording drives by `routes` is not in its traces and is not checked; the result then carries
the note `routesNotChecked`.

### When the recording ends

A recording is finite, and nothing is assumed about what would have come after its last frame.

- `always` and `never` are judged at every frame up to and including the last one.
- A `goal` that has not become true by the last frame has **failed** (`notReached`, at the last frame), not
  become unknown: the recording is all there is. That holds even when its `byS` is later than the end.
  One that becomes true at the very last frame passes.
- In an `order`, a rule that never becomes true after the one before it has failed the same way. A rule that
  comes after one that never became true is `outOfOrder` when it is true at any frame, `notReached` when not.
- A recording of one frame is checked at that frame. A speed needs two places, so with one there is nothing
  to judge and the rule passes.
- A recording with no sample at all has no frame. Nothing was ever sent of any device, so every rule about
  one is unknown (`neverSeen`), and so is the whole.
- A device with nothing sent yet at a frame is not counted there; once something is sent it stays as last
  sent until the end.

### Hits

- `with: ["robot"]`: every robot is a box of its size (`lengthM` along +x at yaw 0, `widthM`, `heightM` up
  from its place's z). Two boxes hit when they overlap by more than `1e-9` m on the floor and in height;
  touching is not a hit. Sizes are handed in by the caller (`psbx task check` reads them from a pulled
  machine's `bundle.json`, or `--size`).
- `with: ["building", "furniture"]`: only a screen that has the shapes can tell. The checker uses the
  `hit` / `clear` events such a screen saw, when they are handed in; else the rule is unknown.
- `with: ["real"]` (the real room, in AR) is unknown here.

### The result (`physical-sandbox.task-result/1`)

```json
{
  "format": "physical-sandbox.task-result/1",
  "verdict": "fail",
  "frames": 3612, "durationS": 120.4,
  "rules": [
    {"id": "arrive", "verdict": "pass", "frame": 3401, "t": 113.4},
    {"id": "spacing", "verdict": "fail", "frame": 512, "t": 17.07,
     "reason": "distanceBelow", "values": {"a": "lead", "b": "follow", "m": 2.413, "minM": 3}},
    {"id": "no-hit", "robot": "lead", "verdict": "unknown",
     "reason": "sizeNotGiven", "values": {"robot": "lead"}}
  ]
}
```

- The whole is `fail` when any rule fails (a goal met does not make up for a rule broken), else `unknown`
  when any is unknown, else `pass`.
- Every rule is checked to the end of the recording. A failure names the **first** frame (`frame` counts
  from 0, `t` in seconds), a reason and the numbers at that frame. A `goal` or `order` rule that passes
  names the frame it became true at.
- Numbers are rounded to three decimals (millimetres, milliseconds).
- Reasons are keys, not sentences; a screen words them in its own language.

| Verdict | Reason | Meaning |
|---|---|---|
| fail | `outsidePlace` | not in the place (`always inside`) |
| fail | `insidePlace` | in the place (`never inside`, `not inside`) |
| fail | `notReached` | never became true |
| fail | `reachedLate` | in the place only after `byS` |
| fail | `distanceBelow`, `distanceAbove` | closer than `minM`, farther than `maxM` |
| fail | `tooFast` | faster than `maxMps` |
| fail | `jointBelow`, `jointAbove` | under `min`, over `max` |
| fail | `yawOutside` | heading out of the range |
| fail | `hitRobot`, `hitSolid` | overlaps another robot; hit what stands there |
| fail | `outOfOrder` | true only before the rule before it |
| fail | `conditionMet`, `conditionNotMet` | a `never` / `not` of another condition was true; no part of an `any` was |
| unknown | `noSuchName` | the recording has no device of that name |
| unknown | `neverSeen` | nothing was ever sent of it |
| unknown | `noPosition`, `noYaw` | it never says where it is; which way it faces (an arm with joints only) |
| unknown | `noSuchJoint` | the recording never names that joint |
| unknown | `sizeNotGiven` | the size of that robot was not handed in |
| unknown | `solidsNotGiven` | no screen's hits were handed in |
| unknown | `realNotChecked` | the real room is not checked here |

### A task file that is refused

A file that cannot be used is refused before anything is checked, with a JSON pointer to the place and a
reason key: `/always/1/distance/minM: badNumber`.

`wrongFormat`, `notJson`, `cannotRead`, `unknownKey`, `unknownCondition`, `missingId`, `duplicateId`,
`missingKey`, `badName`, `badNumber`, `emptyCondition`, `noSuchPlace`, `polygonTooFew`, `polygonCrossing`,
`starNotAllowed`, `geoNeedsAnchor` (a geo place against a recording without an anchor).

## Using it

```sh
psbx task check rules.task.json run.record.json            # one line per rule
psbx task check rules.task.json run.record.json --json     # the result JSON only
psbx task check rules.task.json run.record.json --size lead=0.93,0.70,0.35
psbx task check rules.task.json                            # the file's shape only
```

Exit code: 0 when nothing failed (pass or unknown), 1 when a rule failed, 2 when the task file or the
recording cannot be used.

From Python:

```python
from physical_sandbox.task import check, load_task
result = check(load_task("rules.task.json"), "run.record.json", sizes={"lead": {"lengthM": 0.93, "widthM": 0.7, "heightM": 0.35}})
```

Over MCP: the tool `ps_task_check`.

## What it does not do

- It does not find the real place of things from a camera, and it has no physics.
- The place of an arm's tool is not a condition yet.
- A recording's traces each start at 0: a robot that set out late in reality sets out with the others in
  the replay, and the replay is what is checked.

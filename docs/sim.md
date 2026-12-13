# A simulated field

`psbx sim` runs a MuJoCo scene with a machine in it: the OpenArm cell (two arms, a cube, a tray, a table). It
answers commands with the machine's joints and the items' places, so the screens that replay a recording can
show it live, and it can be run episode after episode as a trial.

```sh
pip install 'physical-sandbox[sim]'      # adds an MQTT client; a trial does not need it
psbx sim doctor                          # what this computer has
psbx sim check                           # what the cell needs; downloads its scene the first time
```

The cell's scene and meshes (about 21 MB) are not shipped. The first use downloads them from a fixed commit
of an upstream repository, checks every file by size and sha256, and keeps them under
`~/.cache/physical-sandbox/sim/` (`PS_CACHE_DIR`). After that the network is not used. `NOTICE` says where
they come from. To work offline, run `psbx sim check` once while online.

## What moves the machine

`--policy pose` is the fixed-pose head: it plans a pick or a place by inverse kinematics, with no policy and
no camera. Anything else is a LeRobot policy, by its Hub id or its folder, and needs
`pip install 'physical-sandbox[lerobot]'` (Python 3.12 or newer). `psbx sim check --policy <id>` says whether
the policy's cameras and joint count fit the field, from its `config.json` alone.

## Live, over MQTT

```sh
psbx sim run --broker mqtt://localhost:1883 --site local [--record run.record.json] [--seconds 60]
```

Topics are `ps/<site>/<name>/command | state | event`.

| To | Command (`at` is a time in ms; an older one than the last taken is dropped) |
|---|---|
| the arm (`openarm`) | `{"at", "pick": "box-1"}`, `{"at", "place": {"parent": "site", "xyz": [x, y, z]}}`, `{"at", "reset": true}` |
| an item (`box-1`) | `{"at", "put": {"parent": "site", "xyz": […]}}` (at once), `{"at", "slide": {…}}` (over the table, 5 cm/s) |

It answers on `state` (retained): the arm's `{at, joints, touching}` thirty times a second, an item's
`{at, type: "item", parent: "site", xyz, speed}` when it has moved a millimetre; and on the arm's `event`:
`picked`, `placed`, `dropped`, `failed`, `unreachable`, each `{at, event, id}`. An order that comes while
another runs waits (one at most); a `reset` replaces what runs.

`--record` writes what was told as a recording (version 3) when the run ends: the arm's joints, and the
items as devices of `type: "item"`. `psbx task check` reads it (see [task-rules.md](task-rules.md)).

## Trials

A trial runs the same field and head episode after episode, from starts that differ, without a broker and
without waiting for a clock. Every episode is judged and written as a recording.

```sh
psbx sim trial run --episodes 20 --seed 0 --out trials/pick-1 \
  --vary '{"box-1": {"dx": {"uniform": [-0.03, 0.03]}, "dy": [0, 0.02]}}'
psbx sim trial list trials/pick-1                    # number, result, reason, seconds, recording
psbx sim trial record trials/pick-1 --episode 7 -o fail-7.record.json
```

- `--vary`: where an item starts, from its home: per axis (`dx`, `dy` in metres, `yaw_deg`) a number, a list
  (a grid: episode n takes point n modulo its size; several lists make their product) or
  `{"uniform": [lo, hi]}` (drawn for every episode). Episode n uses `seed + n`: the same seed is the same start.
- An episode is `success` when the cube ends in the tray, `fail` (`dropped`, `failed`, `unreachable`,
  `notPlaced`, `timeout`) otherwise. With `--task rules.task.json` the episode's recording is checked against
  those task rules instead, and their verdict (`pass`, `fail`, `unknown`) is the result.
- An episode the head could not even begin (`unreachable`) has no motion: its recording is one still frame, and
  `psbx sim trial record` says so.
- The folder: `trial.json` (what was run), `episodes.jsonl` (one line per episode, written as each ends) and
  `episodes/NNNN.record.json`. No picture and no path of this computer is written.
- Exit code 0 when the trial ran; with `--fail-under 0.8`, 1 when fewer than that share succeeded.
- A chosen episode is a record like any other: on the stage (`psbx stage`) open its file with 記録を開く… (Open a
  record…), `psbx stage --classic` lists the episodes of the trials under the work folder's `trials/`,
  `psbx push` uploads one, and the other screens open it.

What a trial counts is what happened on this scene from these starts. It says nothing about a real machine.

### The successful episodes as a dataset

```sh
psbx sim trial run --episodes 50 --out trials/pick-2 --dataset data/pick-2 [--backdrop backdrop.json]
```

With `--dataset` (the `[lerobot]` extra) every successful episode is played again from the same start with the
field's cameras on, and written as a LeRobotDataset in that folder: `observation.state`, `action` and one
video per camera, thirty frames a second. `--backdrop` adds a camera `site`: the machine and the items drawn
on a picture of a real place (see the README's backdrop section). Nothing is trained and nothing is uploaded.

## A field of your own

`--fields DIR` adds the field files of a folder (`physical-sandbox.field/1`; the bundled
`src/physical_sandbox/sim/fields/cell.json` is the example). A field names its scene (an MJCF beside the field
file), the machine's joints and actuators, its tool point, the items by their bodies and roles, and the cameras.
`psbx sim fields` lists what there is.

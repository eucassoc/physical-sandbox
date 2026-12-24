# physical-sandbox

Overlay robots on photos and videos of a real site, at real scale. Fix a site from a single picture (the
floor's four corners), put a machine on it, play a robot motion over the picture, and compare two motions with
numbers and a replay video. The command is `psbx`.

`psbx stage` opens the stage: the same screen as PS.com's and the Node-RED pane's, with a background (a picture,
a video, a 3DGS, a USD, a place on the map), a floor, several robots and things, and records opened and played
(see [Stage](#stage)). Comparing two motions and writing the replay video are on the earlier stage,
`psbx stage --classic` (see [The earlier stage](#the-earlier-stage)), until they move over.

Everything runs on your machine: photos, videos and cut-outs never leave it.

## Try it

Five minutes, one photo of your own desk:

1. Download a motion to play: `hf download lerobot/svla_so101_pickplace --repo-type dataset` (`hf` comes with
   psbx).
2. Put an A4 sheet on a desk and take a photo of it, `desk.jpg`.
3. `psbx stage --classic desk.jpg`. Drag the four corners onto the sheet's corners, pick A4, press 決定 (Decide). The work
   folder is `desk/`, next to the photo.
4. In the robot step pick `physical-sandbox/so101` (it is pulled from the public catalog; the page offers it as
   that one line only while no machine is cached, otherwise type `so101` in the catalog search box and take it
   from the hits), drag it beside the sheet, press 決定 (Decide).
   Without the catalog (offline, or a model of your own): `psbx stage --classic desk.jpg --machine DIR`, where `DIR` holds
   the robot's URDF folder, and the robot step lists it.
5. In the motion step pick `svla_so101_pickplace` from the list, episode 0: choosing from the list loads the
   motion (読み込む (Load) is for a path you typed). Press 再生 (Play): the arm moves on your desk. 動画に書き出す (Export video) writes the replay.
6. In the compare step pick the same dataset, episode 1, as the second motion and press 比べる (Compare): the
   table of gaps and two shells. 書き出す (Export) writes the report.

The steps are described under [The earlier stage](#the-earlier-stage).

## Install

```sh
uv tool install physical-sandbox            # the psbx command, in its own environment
pip install physical-sandbox                # or into a virtualenv of yours (python3 -m venv .venv first)
pip install 'physical-sandbox[sam,mcp]'     # plus SAM 2.1 (cut out objects) and the MCP server (screens in the chat)
psbx --version                              # the version installed
```

From a checkout of this repository:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e .                  # the core: psbx stage, psbx site fit, psbx compare
.venv/bin/pip install -e '.[sam,mcp,dev]'   # plus the extras and what the tests need
```

Python 3.10 or newer, macOS or Linux. The core includes everything the stage needs, mesh thinning
(`fast-simplification`) and the reading of GLB (`trimesh`) among it. The extras: `[sam]` cuts out fixed objects with SAM 2.1 (ultralytics), `[mcp]`
is the MCP SDK that serves the in-chat screens (`psbx mcp`), `[usd]` reads SimReady assets (`psbx simready`),
`[dev]` runs the tests. The replay video is drawn
with MuJoCo offscreen: on macOS that works as it is; on a Linux machine without a display set `MUJOCO_GL=egl`
(or `osmesa`).

## Stage

```sh
psbx stage                 # over the folder you are in
psbx stage desk.jpg        # with a file as the background; the work folder is desk/, next to it
psbx stage desk/           # a work folder again
```

opens the stage in your browser. It is the page of the Node-RED pane
([node-red-contrib-physical-sandbox](https://github.com/eucassoc/node-red-contrib-physical-sandbox)), served by
psbx itself, so the three screens (PS.com, the pane, psbx) are operated the same way, in Japanese or English by
the browser's language.

- **背景 (Background)**: a picture or a video, this computer's camera, a 3DGS (`.ply`, `.spz`), a USD (`.usd`,
  `.usda`, `.usdc`, `.usdz`; one file, a USD that names other files is refused), or a place on the map by
  address or latitude and longitude. The file given on the command line is the background to begin with.
- **床を決定 (Decide the floor)**: click the floor's four corners and give two lengths. On a picture that also
  gives the camera; on a 3DGS or a USD it says where the file stands.
- **配置… (Place…)**: robots and things of the public catalog, of psbx's cache, and of `--machine DIR` (a folder
  with a `bundle.json`, or a URDF folder: its drawing is made in the work folder). Place several, move and turn
  them, put them on a table top, remove them. Click a robot to pick it (置き直す Re-place, 移動 Move, 色… Colour, 削除 Delete
  come up beside it; ← → turn it). 移動, for a robot that drives, starts a move mode: each click on the floor
  sends it there the way its kind moves, until Esc, a right-click or a click on it again. A click away from
  the robots lets go. 色… gives 色なし (plain), 色あり (the product's colours, from its URDF; a robot is placed
  so) or any colour (eight swatches or a colour of your own), kept in the record.
- **記録 (Record)**: 記録を開く… (Open a record…) takes a record file, with 位置 (Position) and 動き (Motion): with
  its position the stage is stood as the record has it; with its motion alone what you placed stays where it is
  and moves as the record's robots did. 試験の回を開く… (Open an episode of a trial…) lists the episodes of the
  trials run into the work folder (`trials/`, see [docs/sim.md](docs/sim.md)) with how each ended, and opens the
  one you choose the same way. PS.com の記録を開く (Open a PS.com record) takes a record of PS.com by its name
  (`handle/name`, or `handle/name:version`): a public one as it is, a private one of yours after `psbx login`,
  which also lists your own records to choose from. What you place and move is recorded; 記録を空にする (Clear),
  エクスポート (Export: a record file under the work folder's `stage/exports/`), 新しい記録として保存 and 上書き保存
  (save to PS.com, after `psbx login`). A save that cannot reach PS.com is kept on this computer
  (`unsent/` in the work folder) and sent again with 再送信する (Send again).
- **比べる (Compare)**, under 記録: the record that is open is A, and a record file you choose is B. The same
  robot is drawn twice, see-through, in two colours you can change (a palette), a slider moves both, and a
  table gives the figures of [`psbx compare`](#compare-two-motions) that need no camera: the tool-tip gap (the
  largest and when, the mean), the gap of the path's shape, the lengths, the smoothness, the grasps, each
  joint. A click on the largest gap jumps there. 書き出す (Export) saves `compare.json` and `compare.csv`.
  With no record open, choose two. The other record can also be an episode of a trial (試験の回) or a record
  of PS.com by its name (PS.com の記録); neither is opened by being compared.
- **Hugging Face のデータセット**, in 記録を開く and in 比べる: paste a public LeRobot dataset (`org/name`,
  `org/name#3`, or its address) and press once. The browser reads that one episode straight from
  huggingface.co (nothing is downloaded by hand, nothing goes to PS.com) and opens it as a record or compares
  it. LeRobot v2 and v3; the SO-100/SO-101 arm, the OpenArm (three makers' layouts), the Unitree G1's two arms as Unitree's
  recorder names them, and a Panda, a UR5, a G1 or an OpenArm whose joints the dataset names as the catalog's robot does. A dataset of
  a robot whose joints have no table, or whose values are in other units, is refused, not guessed; a gripper
  whose values are not known to be the finger's angle is left still and named.
- **LeRobot のフォルダ** and **Isaac Lab の HDF5**, in 記録を開く and in 比べる (フォルダ, HDF5): a dataset already on
  this computer (a LeRobot folder, v2 or v3) or an Isaac Lab recording (`.hdf5`, up to 512 MB) is read in the
  page, the same robots as above for a folder and the Panda (a Franka environment) for HDF5; the files never
  leave the page but as the one record opened. Isaac Lab files are read as we understand their layout (the
  absolute joint positions under `states/articulation/robot/joint_position`, one step taken as 0.05 s): this
  is not yet checked against a real Isaac Lab recording, and the page says so.

A picture whose work folder already has a site fitted on it (`psbx site fit photo.jpg --out photo/site.json`, or
the earlier stage's) opens with that floor and that camera, as they are, the first time: a robot placed at the
site's x and y stands where `psbx compare` draws it.

What the stage keeps is in the work folder: `stage/scene.json` (what stands where), `stage/backgrounds/` (the
background's file and where a 3D one stands), `stage/exports/`, `unsent/`. The page is served on 127.0.0.1
only, at an address with a random token. Pictures, videos, 3DGS and USD files never leave your machine; the
network is used for the catalog (the list of robots and their drawings), for the map when you ask for a place,
for Hugging Face when you paste a dataset, and for PS.com when you save.

Not on this stage yet: the replay video, the figures that need the camera's picture,
and stopping a robot on a hit (a hit is shown: the robots turn red, and the page names the pair). A work
folder of the earlier stage opens with its picture and its floor (decided again from the corners in its
`site.json`); the machine placed there is not carried over.

### Signing in from the stage

The stage can sign in to PS.com itself, the way the Node-RED pane does (its PS.com ログイン button, once the page
has it): it asks PS.com for a code, the page shows it with the address to enter it at (`https://physicalsandbox.com/app/?new`:
sign in, choose "Connect a VR headset" from the icon at the top right, enter the code, press "Allow"), and the page
asks again until it is allowed. The token is kept where `psbx login` keeps it
(`~/.config/physical-sandbox/ps-com-token.json`), so the terminal and the stage share one sign-in; PS.com
ログアウト forgets it. The calls are `POST login/start`, `GET login/poll` and `POST login/logout`, as the pane's.

### On an MQTT broker

```sh
psbx stage --broker mqtt://localhost:1883
psbx stage --broker mqtts://broker.example:8883 --site yard --username ada   # TLS, and a user
```

With `--broker` the stage takes the site's states and events (`ps/<site>/+/state`, `ps/<site>/+/event`) from
the broker as live messages; another site's live motion is not shown, but the stage's status says it is coming
(at most once per site every 30 s). It sends out its own: what you move or turn by hand, and the states of a record
it plays (a state is retained). It does not take back what it sent (MQTT 5's "no local"; on a broker that speaks
only 3.1.1, a message it sent is dropped when it comes back within a few seconds). The site is the stage's own
unless `--site` says; the terminal says when the broker is connected and when it is lost, and paho connects
again by itself. With `--username`, the password is read from `PSBX_MQTT_PASSWORD`, else asked in the terminal
(nothing shown); it is not written anywhere. The MQTT client (`paho-mqtt`) comes with the core.

### The agent and the stage

`psbx mcp` (the `[mcp]` extra) gives an agent the same stage tools as the Node-RED plugin's MCP, with the same
names, arguments and answers: `ps_status`, `ps_scene_get`, `ps_scene_place`, `ps_scene_remove`,
`ps_scene_background`, `ps_scene_collision`, `ps_collisions`, `ps_machines_list`, `ps_machine_joints`, `ps_ik`,
`ps_stream_play`, `ps_stream_stop`, `ps_stream_resume`, `ps_stream_clear`, `ps_record_open`, `ps_record_save`,
`ps_record_inline` and `ps_pane_frames` (Node-RED's flow tools are its own). They work on the running stage:
`psbx stage` writes where it is (its address without the page's token, an agent key of its own made at each start,
and its process) to `stage.json` in the cache folder (`PS_CACHE_DIR`, default `~/.cache/physical-sandbox`),
readable by you only, and takes it away when it ends; the MCP server reads it and makes the stage's calls with that
key. The agent key opens only what the tools need: it cannot turn the switch below, sign in or out, or reach the
page's comms; the page's own address opens everything, as before. With no stage running, each tool says to start
`psbx stage`.

The agent sees the stage's picture (`ps_pane_frames`: the background with the robots drawn over it, now or at
times of the stream) only while you turn on 「エージェントに映像を渡す」 (Give the agent the picture) on the bar of
the stage's page. It is off at first, kept in the work folder (`stage/agent-frames.json`), and the picture comes
from the page open in your browser, to the agent's host only, never to PS.com. A page in a background tab
refuses. (The page copied into this version has no such button yet; it comes with the next copy of the
Node-RED pane. Until then the switch is the stage's call `POST agent-frames {"on": true}`, made with the page's
address and its marks: `X-PS-Pane: 1`, or JSON from the page's own origin.)

The tool of the earlier releases that wrote a site folder's scene file is now `ps_site_place`.

## The earlier stage

```sh
psbx stage --classic desk.jpg
```

opens one page in your browser with four steps, in this order. A step opens when the one before it is done:
the robot step after the floor is decided, the motion and compare steps after a machine is placed.

1. **床 (Floor).** Drag the four corners onto a rectangle on the ground, going round, 1 to 4. Pick the object's
   size from the menu, or type the lengths of edge 1→2 and edge 2→3 in centimetres. Tick 長さは実測した値
   when you measured them. 決定 writes `site.json`.
2. **ロボット (Robot).** Pick a machine: the ones in `~/.cache/physical-sandbox/machines`, the ones already
   pulled from the catalog, and the folders you gave with `--machine`. The public catalog can be searched and
   pulled from the page, no account needed; you can also type the path of a URDF. Drag the machine's shell on the
   floor and set its yaw. 決定 writes `scene.json`.
3. **動き (Motion).** Pick a motion: a record file (`*.record.json`) in the work folder, or a LeRobot dataset
   found under `$HF_HOME/hub` and `$HF_HOME/lerobot/hub` (`~/.cache/huggingface` unless `HF_HOME` is set) or
   given with `--lerobot`, with its episode number; or type a record's path or `lerobot:<folder>#<episode>`.
   Choosing from the list loads it (読み込む (Load) reads a typed path); 再生 (Play) draws it over the photo.
   ステージに送信 (Send to the stage) has two boxes for what of a record is sent: 位置 (Position) puts the robot
   where the record has it (x, y and yaw on the floor), 動き (Motion) reads its motion. With 位置 off the robot
   stays where you put it and takes the record's motion. A LeRobot dataset, and a record that says no place,
   leave the robot where it is. To move
   the robot while the motion plays, use the robot step: the shell there follows the motion, and the motion view
   follows the robot. 動画に書き出す (Export video) writes `replay-<label>.mp4` in the work folder, where the
   label is the record file's name without `.record.json` (`<file>-<motion>` when the file holds several motions;
   `<dataset> ep<N>` for a LeRobot episode). A record with one device
   drives the placed machine, and the page says so.
4. **比べる (Compare).** The motion of the step before is A. Pick a second motion B the same way (and, if you
   like, the しきい値 (threshold) of the grasp, in radians). 比べる (Compare) shows both shells, the tool-tip trails, the line between the two tips and the
   table of figures; 書き出す (Export) writes `compare/<A>-vs-<B>/gaps.json`, `gaps.csv`, `gaps.png` and
   `replay.mp4`, the same files as [`psbx compare`](#compare-two-motions).

The options: `--dir DIR` is the work folder (default: next to the picture, named after it), `--camera side`
names the camera in the site (default: the one the folder's floor was decided with, else `camera`), `--machine DIR` and `--lerobot DIR` offer a machine folder or a
dataset folder (both repeatable), `--port` fixes the port, `--no-browser` only prints the address, for a machine
you reach over SSH (forward the port).

Slot A can open a record from PS.com: your own records are listed under 「PS.com の記録」, and anyone's public
one is opened by typing `handle/name[:version]`. Three buttons save what the page has:

- **上書き保存 (Save over)**, for your own record when signed in: the next version under the same name. The
  parts of the record that psbx does not edit (other devices, markers, and so on) are kept as they were.
- **新しい記録として保存 (Save as new)**: a name and a title, and a new record on PS.com.
- **エクスポート (Export)**: writes `<work>/<name>.record.json` in the work folder.

When you are offline or signed out, the save waits in `<work>/unsent/` and the page shows it in red as
「PS.com 未保存」. It is sent on the next start, after the next save, or with 再送信する (Send again). If the
record was saved over elsewhere after you opened it, the save becomes a new record and the page says so. Signing
in stays in the terminal (`psbx login`). A machine you place is written into the record as `device.pose`
(`xyz: [x, y, 0]`, `rpy: [0, 0, yaw]`) in the site's own frame, which is the ROS frame PS.com reads.

One folder is one site: a folder fixed on another picture is refused. `stage.json` in the folder keeps what the
page had (the picture, the machine, motions A and B, the grasp threshold), so `psbx stage --classic desk/` reopens where
you left off.

The page is served on 127.0.0.1 only, at an address with a random token. The photo and the videos never leave
your machine; the only network use is the catalog search and pull you ask for. The line at the bottom of the page
shows whether `psbx login` has been run (it only looks at the token file). Searching and pulling the public
catalog needs no account, and a kept token also lets you pull your own private items; pushing is
[`psbx push`](#push-to-the-catalog) in a terminal. Ctrl-C in the terminal when done.

## Fix a site

A site is a JSON file with the camera that took the picture (its lens and where it stands) and the floor, in
metres: x forward, y left, z up, the floor at z = 0. The first site comes from four corners of a rectangle on
the ground in one picture and the lengths of two of its edges. Further cameras can then be tied to that site
through fixed objects both pictures show (`physical_sandbox.site.add_camera` in Python). The stage's first step
writes it; the rest of this section is for when you want only the floor, or no browser.

The rectangle needs real lengths, and a picture cannot give them. The easy way is to put something of a known
size on the floor before taking the picture: a sheet of A4 paper on a table (21 × 29.7 cm), a pallet on a
factory floor (110 × 110 cm). Tape on the table and a ruler work too. A lane width or a desk width guessed by eye
works as well, but then every report says the dimensions are estimated.

`psbx site fit photo.jpg --out site.json` is the floor step alone: a page with only the floor, and
`site.json` written where you say (press 決定 again after a change to overwrite it; Ctrl-C when done). `--camera`, `--edges 0.6 0.4` (the lengths to start from, in metres),
`--no-browser` and `--port 8797` work as on the stage.

### From a script

```sh
psbx site fit photo.jpg --corners 42,330 120,360 290,272 219.6,257.3 --edges 0.061 0.129 --out site.json
```

fits the site without the screen, from corners already known in pixels `u,v` (going round; a corner outside
the picture, with a negative `u`, is fine) and `--edges`, the lengths of edge 1-2 and edge 2-3 in metres. Add
`--measured` when you measured them. Nobody has confirmed a site made this way, and the file says so. This is
what [`examples/so101-pickplace`](examples/so101-pickplace) uses, with corners read off a frame of the dataset.

### From Claude Desktop

An AI agent looks at a photo, proposes the floor's four corners and the fixed objects, and a screen inside the
chat shows them over the photo. Drag a corner if it is off, press 決定 (Decide), and the site file is written as
`site.json` in the folder the agent was given.

Add this to `claude_desktop_config.json` (Settings > Developer > Edit Config), with your own paths, and quit
and reopen Claude Desktop with Cmd+Q:

```json
{
  "mcpServers": {
    "physical-sandbox": {
      "command": "/path/to/physical-sandbox/.venv/bin/psbx",
      "args": ["mcp"]
    }
  }
}
```

Needs the `[mcp]` extra, and `[sam]` to cut out objects. A site fixed in the chat calls its camera `camera`
unless the agent names another. The display copy of a photo is kept in `~/.cache/physical-sandbox/` (set
`PS_CACHE_DIR` to move it).

SAM's weights (about 80 MB) are downloaded the first time an object is cut out; that is the only time the
network is used. To work offline, fetch them ahead of time with `psbx fetch-sam` (into
`~/.cache/physical-sandbox/`, or `$PS_CACHE_DIR`; `--dest` puts the file elsewhere, for
`physical_sandbox.objects.sam_segmenter(weights=...)`).

## A real place as a backdrop

`physical_sandbox.backdrop` draws a machine and loose items over one picture of a real place, one frame at a
time, through the camera that took the picture. A simulator can store that as one more camera of a dataset, and
a trial can show it to a policy, so both look at the real place and no 3D model of the room is made.

A backdrop file (JSON) sits beside the picture and says where everything is (the numbers here are shortened):

```json
{"format": "physical-sandbox-backdrop/1",
 "picture": "desk.png",
 "camera": {"width": 800, "height": 800, "K": [[1600, 0, 420], [0, 1600, 360], [0, 0, 1]],
            "dist": [0, 0, 0, 0, 0], "R": [[1, 0, 0], [0, -0.37, -0.93], [0, 0.93, -0.37]], "t": [-0.14, 0.31, 1.21]},
 "machine": {"ref": "physical-sandbox/openarm:1", "x": 0.15, "y": 0.61, "z": -0.36, "yaw_deg": -90},
 "items": {"x": 0.15, "y": 0.79, "z": -1.0, "yaw_deg": -90},
 "surface": {"z": 0, "outline_px": [[1169, 485], [1169, 1095], [30, 1095], [30, 485]]}}
```

- `camera` is the site camera as `Camera.to_dict()` writes it (from [a fixed site](#fix-a-site)), sized as the
  picture. Coordinates are the site's: metres, z up, the plane the camera was solved on at z = 0.
- `machine` is a catalog reference (pulled on first use) or `"urdf"`, a file beside this one, and where its base
  stands. It may stand below z = 0 (a robot on the floor behind a desk whose top is z = 0).
- `items` is the frame the item poses are given in, usually the simulator's world.
- `surface` is optional: the outline, in the picture, of the top the machine stands behind. Inside it nothing
  below `z` is drawn, because the picture already shows the desk there.

```python
from physical_sandbox.backdrop import Overlay, load_backdrop

with Overlay(load_backdrop("backdrop.json"), items=model, item_bodies=["orange_cube", "tray"]) as view:
    rgb = view.frame(joints={"joint1": 0.3}, items={"orange_cube": (0.5, 0.0, 1.02, 1, 0, 0, 0)})
```

`items` is a MuJoCo model (`MjModel`) holding the named bodies; `frame` takes joint values by name and item
poses as x, y, z and a quaternion w, x, y, z, and returns the picture as an RGB array. A name the machine or
the items do not have is an error that lists the names they do have.

Not drawn: anything of the simulator but the named bodies (its table, stand, walls), shadows and textures (an
item takes its geoms' colours, the machine its URDF's). There is no command that writes a backdrop file yet; it
is written by hand from a site file. Needs MuJoCo 3.2 or newer. Tried with one desk and one OpenArm; one frame
of 800 × 800 took about 0.15 s on Linux without a GPU.

## Take a machine from the catalog

```sh
psbx catalog search arm          # name  version  category  display
psbx pull physical-sandbox/so101 # prints the cache folder
```

```python
from physical_sandbox import catalog
from physical_sandbox.machine import load_machine

machine = load_machine(catalog.urdf_path(catalog.pull("physical-sandbox/so101")))
```

Files are checked against the manifest's sha256 and cached under `~/.cache/physical-sandbox/catalog/`
(`$PS_CACHE_DIR`); a second `pull` of the same version does not touch the network. `$PS_CATALOG_URL` points
at another catalog server.

## Your lists

PS.com keeps lists of catalog items for your account; the stage's Place opens your default list first.
The same lists from here (signed in as `psbx push` is):

```sh
psbx lists                                      # * marks the default; records is automatic
psbx list show default                          # reference, name, size in mm
psbx list add default physical-sandbox/so101    # held at the latest version now (:latest follows the newest)
psbx list remove default physical-sandbox/so101
psbx list pull default                          # every item into the cache, at the versions the list holds
```

A list is named by its id, its name, `default` or `records` (what your records name); the last is worked out
by PS.com. A push also writes the item's outside size at its starting pose
(`sizeMm`) and a 256 x 256 `thumbnail.png` into the manifest, which the lists show; when one cannot be worked
out, the push goes on without it and says so.

## Get your own machine ready for the catalog

```sh
psbx machine init my-arm/     # product.json and profile.json templates beside the URDF
psbx machine check my-arm/    # one line per check: the URDF reads, the meshes are there, its size in
                              # metres, the names and licence are filled in, wheels are continuous joints
psbx machine bundle my-arm/   # the display bundle (bundle.json, assets/) written to ./my-arm-bundle
psbx machine init statue.glb  # a mesh-only object: object.json (with its unit, m or mm)
                              # add "heightM": 0.19 (or lengthM, widthM) to give its real size
```

The browser draws a display bundle made from the URDF (`physical_sandbox.bundle.make_bundle`): `bundle.json`
and binary meshes, large meshes thinned to 20,000 triangles, a GLB stood up (glTF is Y up) with its colours
and pictures kept. The fields of `product.json`, `profile.json` and
`object.json`, and how the SO-101's grasp was measured, are in [docs/machines.md](docs/machines.md). In Claude
Desktop the same check is the `ps_machine_check` tool.

## Objects from NVIDIA's SimReady assets

```sh
pip install 'physical-sandbox[usd]'
psbx simready get vehicle_forklift_blue_a01 --out simready/    # download, convert: a GLB and its object.json
psbx simready get --list examples/simready/first-set.csv --out simready/ --jobs 4
```

makes objects of the things in `nvidia/simready-assets` (OpenUSD, CC BY 4.0), with their mass, friction, a collision
shape of convex pieces, and whose work they are. A long list goes on where it stopped. What comes over and what does
not is in [docs/simready.md](docs/simready.md).

## Push to the catalog

```sh
psbx push <handle>/my-arm:1 my-arm/              # a machine folder: checked, bundled, uploaded
psbx push <handle>/statue statue.stl             # an object (beside its object.json); version 1, then 2, ...
psbx push <handle>/run-1:1 record.json --public  # a record (schemaVersion 3), published
```

The first push signs in: it prints a 6-digit code to enter in the PS.com app (sign in at
`<PS.com>/app/?new`, choose "Connect a VR headset" from the icon at the top right, enter the code and press
"Allow"), and keeps the token in
`~/.config/physical-sandbox/ps-com-token.json` (mode 0600) until it expires (`psbx login` does only this
step). You push under your own handle, decided once on PS.com at `/catalog/me`. Everything is private (only
you see it) unless you add `--public`. A version that is already there is refused (`taken`); without a
version, push takes 1, or one more than the highest number there.

A record is saved in two ways, here as on the stage and in the PS.com app:

```sh
psbx push <handle>/run-1 record.json              # a new name creates it; a name that exists is refused
psbx push <handle>/run-1 record.json --over       # save over: the next version under the same name
psbx push <handle>/run-1 record.json --over 3     # the same, only if the latest version is still 3
```

Saving over never changes a version that is written: it makes the next one, the list still shows one row, and
the earlier versions stay (the record page on PS.com has a version picker once there are two). With
`--over BASE`, a record that was saved over elsewhere in the meantime is refused as `moved`, not overwritten.
A ref that names a version (`run-1:2`) that already exists is refused. `ps_catalog_push` in Claude Desktop takes
`over` and `base` for the same two things.

A record whose devices name a local machine (`"product": "so101"`) takes that machine along: when
`<handle>/so101` is not in the catalog, it goes up **privately** as `<handle>/so101:1` from
`~/.cache/physical-sandbox/machines/so101/` or `--machine-dir DIR` (`DIR/so101/`). When it is there and the
files are the same it is used as it is; when they differ, it goes up as the next version. The uploaded record
names `<handle>/so101:<version>`; your file is left as it was. In Claude Desktop, `ps_catalog_push` does the
same (private by default) once `psbx login` has been run in a terminal.

## Compare two motions

```sh
psbx compare --site site.json --scene scene.json --camera camera \
  --a demo.record.json --b policy.record.json --video site.mp4 --out out/
```

writes, into `out/`:

- `gaps.json` and `gaps.csv`: the site's quality first (its residual in pixels, whether its dimensions are
  measured or estimated, whether a person confirmed it), then the gaps: the tool tips' distance at the same
  time (maximum, when, mean), the difference in path shape (time ignored), each joint's gap, the durations, the
  smoothness (jerk) and the grasps (where the gripper closes through the middle of the range it went through;
  the threshold used is in the files, and `--grip-threshold` sets another; a gripper that hardly moved, under
  5 % of its joint's range, gets no grasps and a note instead, so its wobble is never counted). What the numbers
  cannot tell yet is listed with the reason. A machine with two or more arms also gets the tool-tip gap of
  each arm (`chains.<name>.…`, after the other rows), measured at the tip link of each chain that the
  `profile.json` or `bundle.json` beside its URDF names; a URDF alone names none, and none is guessed.
- `gaps.png`: the tool gap over time.
- `replay.mp4`: both machines over the picture as see-through shells, A blue and B orange, with the tool tips'
  paths. (One machine alone, in the stage's robot and motion steps and in its exported video, is drawn solid and
  white instead: the see-through colours are only there to tell two apart.) A picture wider or taller than 1920 pixels (a phone photo) is shrunk to 1920 for the video; the numbers
  are not affected.

A motion (`--a`, `--b`) is either a recording file, `file.record.json` or `file.record.json#label` to pick one
motion in it, or one episode of a LeRobot v3 dataset, `lerobot:<dataset folder>#<episode>`. With a LeRobot A
and no `--video`, the replay is drawn on A's own recording, cut to A's episode; `--lerobot-camera side` names
the dataset's camera when it is not called like the site camera (a site fixed in the chat calls its camera
`camera`). An SO-100/SO-101 episode is read as LeRobot's -100..100 for the arm and 0..100 for the gripper. A
dataset whose values go more than a tenth of that range past either end (an arm recorded in degrees, LeRobot's
`use_degrees`) is refused with the joint and the value, not compared: the dataset's `meta/stats.json` is
checked as well as the episode, so an episode that happens to stay inside the range is refused too. Values
inside the range are not proof of the units (a small motion in degrees stays inside), so look at the arm on
the stage over its own video once.

The scene says where each machine stands on the site. It is a small JSON file next to the site:

```json
{
  "format": "physical-sandbox.scene/1",
  "site": "site",
  "machines": {
    "so101": {"urdf": "robots/so101.urdf", "x": -0.025, "y": 0.251, "yaw": -0.242, "confirmedByPerson": false}
  },
  "records": []
}
```

`site` is the site's `id`, `x` and `y` are metres on the site and `yaw` radians counter-clockwise; the urdf path
is relative to the scene's folder. The machine's id (`so101`) is what a motion drives; a LeRobot motion drives
the scene's only machine. To write one from Python:

```python
from physical_sandbox.machine import load_machine
from physical_sandbox.scene import PlacedMachine, Scene, save_scene
from physical_sandbox.site import load_site

urdf = "robots/so101.urdf"
arm = PlacedMachine(load_machine(urdf), urdf, x=-0.025, y=0.251, yaw=-0.242)
save_scene(Scene(load_site("site.json"), {"so101": arm}), "scene.json")
```

Recordings come from numpy (`physical_sandbox.motion.motion_from_numpy`, then `save_record`) or from LeRobot
directly. [`examples/so101-pickplace`](examples/so101-pickplace) runs all of this on a real LeRobot dataset:
the site from one frame, the arm placed on it, two episodes compared.

### In a notebook

The same comparison, on the work folder the stage left (or a folder with a `site.json` and a `scene.json` alone,
as `psbx site fit` and `save_scene` write them), as a Python call: `physical_sandbox.compare(folder, a, b)`
(the motions are written as on the stage, `file.record.json`, `file.record.json#label` or `lerobot:<dataset>#<n>`,
and `grip_threshold=` is the stage's threshold). Its result shows the stage's table when it is the last thing in a
cell, and gives the numbers in the forms a notebook wants:

```python
import physical_sandbox as ps

D = "~/.cache/huggingface/lerobot/hub/datasets--lerobot--svla_so101_pickplace/snapshots/<hash>"
gaps = ps.compare("~/Desktop/desk", f"lerobot:{D}#0", f"lerobot:{D}#1")
gaps                  # the stage's table (mm, degrees, seconds), the site line above it
gaps.figure()         # the tool gap over time (what gaps.png draws), a matplotlib Figure
gaps.to_dataframe()   # the rows of gaps.csv as pandas: item, value, unit, at_s, note
gaps.to_dict()        # what gaps.json holds

# One line per comparison makes a table over many episodes:
import pandas as pd
table = pd.DataFrame(ps.compare("~/Desktop/desk", f"lerobot:{D}#0", f"lerobot:{D}#{i}").row() for i in range(1, 50))
table[["b", "tool_deviation.max", "shape_deviation", "duration.b"]]
```

`row()` is flat (`a`, `b`, then `item -> value` in metres, radians and seconds). A LeRobot episode is named
`<dataset> ep<N>` (a dataset `hf download` fetched is named by its name, not its snapshot folder), and printing a
comparison gives one line of its main gaps. A comparison takes about a
second; the stage's video is not made here (export it on the stage, or run `psbx compare`).

### In Claude Desktop

The `ps_compare` tool opens the same comparison as a screen in the chat: the site's picture with both machines
as see-through shells, the tool-tip paths, a slider and a play button, and the table of numbers (click a time to
jump there). Its arguments are those of `psbx compare` (`videoCamera` for `--lerobot-camera`, `gripThreshold` for
`--grip-threshold`); from the chat it opens only local files, `rtsp://` cameras and camera numbers. Leave `b`
out to look at one motion alone: the same screen without the gaps between two (it shows the duration and the
grasps).

`ps_site_place(siteDir, machine, x, y, yaw, scenePath=None, urdf=None)` writes the scene file the screen
needs: it puts `machine` (a catalog ref such as `physical-sandbox/so101`, pulled if it is not cached, or, with
`urdf`, the id to give that URDF file) at `x`, `y` metres and `yaw` radians on the site in `siteDir`, into
`siteDir/scene.json` unless `scenePath` says another file.

## Task rules

A task file says what a recorded motion has to do and must not do; `psbx task check` replays the recording and
answers rule by rule.

```json
{
  "format": "physical-sandbox.task/1",
  "places": {"dock": {"circle": {"x": 58, "y": 0, "r": 1.5}}},
  "goal":   [{"id": "arrive", "reach": {"robot": "lead", "place": "dock", "byS": 120}}],
  "always": [{"id": "spacing", "distance": {"a": "lead", "b": "follow", "minM": 3}},
             {"id": "slow", "speed": {"robot": "*", "maxMps": 2.0}}]
}
```

```sh
psbx task check rules.task.json run.record.json
# FAIL  3612 frames, 120.4 s
# pass  arrive  t=113.4
# FAIL  spacing  t=17.07  distanceBelow  {"a": "lead", "b": "follow", "m": 2.413, "minM": 3}
```

Each rule is **pass**, **fail** (the first frame, a reason and the numbers then) or **unknown** (why it cannot
be told: a size that was not given, a robot that never says where it is). The exit code is 1 when a rule
failed, 0 otherwise, 2 when the task file or the recording cannot be used; `--json` prints the result as
JSON. Over MCP the tool is `ps_task_check`.

It checks what the recording says, with no physics. The format, every condition and every reason are in
[docs/task-rules.md](docs/task-rules.md); `tests/conformance/task-rules.json` holds the cases another
implementation has to answer the same.

## A simulated field

`psbx sim` runs a MuJoCo scene with a machine in it (the OpenArm cell: two arms, a cube, a tray) and answers
commands with the machine's joints and the items' places, in the same messages the screens replay.

```sh
pip install physical-sandbox                        # [sim] is still accepted; its MQTT client is in the core now
psbx sim check                                      # downloads the cell's scene the first time (about 21 MB)
psbx sim run --broker mqtt://localhost:1883         # live: pick, place, reset, put, slide over MQTT
psbx sim trial run --episodes 20 --out trials/pick-1   # episode after episode, each judged and recorded
psbx sim trial record trials/pick-1 --episode 7 -o fail-7.record.json
```

A trial writes one line and one recording per episode, so an episode you choose is a record you can open on
a stage, check with task rules, or push. `--policy pose` moves the arm by fixed poses with no policy; a
LeRobot policy runs with `pip install 'physical-sandbox[lerobot]'`. The successful episodes can also be
written as a LeRobotDataset (`--dataset`). The scene's files are not shipped: they are downloaded once from a
fixed commit and checked by sha256 (`NOTICE`). Everything is in [docs/sim.md](docs/sim.md).

## A remote MCP server

`psbx mcp --remote` serves, over HTTP, only the MCP tools that take numbers and JSON: the floor solved from four
corner pixels and two lengths (`ps_floor_solve`), pixels on that floor in metres (`ps_floor_points`), task rules
checked against a recording given as JSON (`ps_task_check`) and the public catalog (`ps_catalog_search`). No photo
and no file path reaches it, and it keeps nothing. What it serves and what it leaves out is in
[docs/remote-mcp.md](docs/remote-mcp.md).

## License

Apache-2.0. Copyright Atsushi Kojo. The in-chat screens bundle three.js and the MCP Apps SDK; see `NOTICE`.

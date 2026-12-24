# Machines and objects for the catalog

A machine you register in the PS.com catalog is a folder: its URDF, the meshes the URDF points at,
`product.json` and, optionally, `profile.json`. A mesh-only thing (a statue, a shelf, a fixture) is an
**object**: one mesh file and `object.json`.

```sh
psbx machine init my-arm/      # writes product.json and profile.json templates (never overwrites)
psbx machine check my-arm/     # one line per check; exit 1 while any line says NG
psbx machine init statue.stl   # writes object.json beside the mesh
psbx machine check statue.stl
```

`init` sets every field a person has to decide to `"<fill>"`, and `check` stays NG until none is left. A
field you do not need (say `maker` on a generic product) can be deleted instead.

`check` also says how large the thing is at its starting pose, for a machine and for an object:

```
ok  size: 4.36 m long, 1.87 m wide, 1.35 m high
```

Length is along X (the front), width along Y, height up Z. Read the line: a model lying on its side, or one
in the wrong unit, shows here before it is pushed. A size under a millimetre or over 100 m is a `warn` line
(`warn size: ... (check the unit and the scale)`); it does not stop a push.

The browser does not read URDF. When a machine is pushed, psbx turns it into a **display bundle**:
`bundle.json` (links and their visual meshes, joints, chains, the profile's figures) and one binary mesh per
visual under `assets/`. In Python:

```python
from pathlib import Path
from physical_sandbox.bundle import make_bundle

result = make_bundle(Path("my-arm/my-arm.urdf"), product=product, profile=profile, name="my-arm",
                     out_dir=Path("bundle"))
print(result.links, result.joints, result.warnings)
```

What the bundle does with the meshes:

- STL (binary or ASCII), OBJ (with its UVs, normals and `map_Kd` texture) and Collada DAE (with the scene's
  node transforms) are read with numpy alone. GLB, glTF and 3MF are read with `trimesh`, which is installed
  with psbx.
- A GLB or glTF is stood up as it is read: glTF is Y up with +Z to the front and +X to the left, a URDF is
  Z up with +X to the front and +Y to the left, so (x, y, z) becomes (z, x, y). It becomes one visual a
  look: every part of one colour together (`colorHex`, and `opacity` when see-through), every part with one
  picture together (`texture`, written as a PNG, its longer side at most 1024 px). A `<material>` colour on
  the URDF's `<visual>` wins over the file's own colours. Bones, animations, lights and cameras are not
  read. `tests/conformance/glb-read.json` says what a GLB reads as; PS.com reads the same.
- A `<mesh scale="...">` is baked into the vertices (a mirror reverses the winding). One mesh used at two
  scales becomes two files.
- A mesh at or under 20,000 triangles is left untouched. One with more is thinned to 20,000 with its
  surface kept whole (quadric decimation, after corners that share a place are made one), so thin shapes
  such as a skeleton's ribs stay in one piece. A warning says how far it was thinned. A GLB's parts are
  thinned each on its own. Keep display meshes under 20,000 triangles if the detail matters to you.
- Only visual meshes are carried; `<box>`, `<cylinder>` and `<sphere>` visuals are not drawn (a warning
  names them).
- `dimensions` is measured from the meshes with every joint at 0 (not in a home pose, so an arm is measured
  as it stands stretched out at its zeros). A footprint in `profile.json`'s
  `motion.footprint` wins for length and width.

Mesh references are found as written relative to the URDF, then with `.obj` for `.stl`, then under
`meshes/`. `package://<pkg>/` is dropped, since the package folder is not known.

## product.json

What the catalog shows. The fields are those of the old open build's `schema/product.schema.json`
(vocabulary 0.4).

| field | required | what |
|---|---|---|
| `id` | yes | `a-z 0-9 _ -`, starting with a letter or digit |
| `displayName` | yes | `{"ja": "...", "en": "..."}`, both |
| `licenseId` | yes | an SPDX identifier or expression (`Apache-2.0`, `MIT OR Apache-2.0`, `LicenseRef-<name>` for your own terms). It is the licence of the URDF and meshes you push, so it must be one you may grant |
| `maker` | no | who makes it. Left out for a generic product |
| `generic` | yes | `true` when it is not a particular maker's model |
| `class` | yes | `equipment`, `sensor`, `mover`, `substance` or `item` |
| `category` | for push | the catalog category (`arm`, `amr`, `figure`, ...) when not given with `--category` |
| `<class>` | per class | the class's own block, under its name (`"mover": {"robotId": "...", "speedMps": 0.5}`) |
| `arm` | no | `null` for a robot without an arm; otherwise `{"mount": ..., "hand": ...}` (below) |

`arm.mount` is what a hand bolts onto, `{"link": "tool0", "standard": "ISO 9409-1-50-4-M6"}`, or `null`
when the hand is part of the robot. `arm.hand` is the hand it comes with: `name`, `grasp` (or `null` with
`graspMissing` saying why) and `actuation` (`{"kind": "gripper", "joints": {"<chain>": ["<joint>"]},
"open": .., "closed": ..}`).

## profile.json

How it moves. Every field is optional; keys starting with `_` are notes for the person editing the file
(where a figure came from) and are not carried into the bundle.

| field | what |
|---|---|
| `vendor` | shown with the machine (falls back to `product.json`'s `maker`) |
| `urdfSourceUrl` | where the URDF came from |
| `totalMassKg` | `init` sums the URDF's link masses |
| `locomotion` | `Static` (default), or how it moves over the ground |
| `hoverHeightM` | how high above the surface it rests (0 for anything standing on the ground) |
| `chains` | `[{"name", "baseLink", "tipLink", "jointNames"}]`: the joints that get handles, and the root and tip the IK works between. `init` guesses one from the root to the deepest link |
| `motion` | `maxJointVel`, `maxJointAcc` (one per chain joint), `maxLinearVel`, `maxLinearAcc`, `maxYawRate`, `maxYawAcc`, `footprint` `{lengthM, widthM}` |
| `environment` | `fordingDepthM` with `fordingRated` (whether the maker publishes that depth); both or neither |
| `wheels` | below |

`check` makes sure every chain's links and joints are in the URDF.

### wheels

For a machine that drives, which joints turn as it goes:

```json
"wheels": {
  "radius": 0.30,
  "halfTrack": 0.45,
  "joints": [
    {"name": "front_left_wheel", "spin": 1, "turn": -1, "radius": 0.25},
    {"name": "rear_left_wheel", "spin": 1}
  ]
}
```

`radius` is the drive wheels' radius and `halfTrack` half the distance between the left and right wheels, in
metres. Each joint names a URDF joint, which `check` requires to be `continuous`; `spin` is +1 or -1 (which
way the joint turns when the machine goes forward), `turn` the same for a steered wheel, and a joint's own
`radius` overrides the common one (a smaller front wheel).

## Measuring grasp

`arm.hand.grasp` tells a simulation how the hand holds something. The SO-101's values come from a trial on
2026-10-14 (S0, in MuJoCo 3.10, the cube lifted and held), and they are measured, not guessed:

1. Put the arm in the pose it grasps from, with the jaws closed on the object (for the SO-101, a 2.5 cm cube
   at gripper value 0.10).
2. From each jaw's mesh vertices at that pose, find the face that touches the object. Put a thin box there,
   1.5 mm thick, as a **pad**: `{"link", "pos", "quatWxyz", "half"}` in that jaw link's own frame, its z axis
   the face normal pointing at the object. A jaw's convex-hull collision shape is fat and tilted, and a
   clamped object squirts out; a flat pad holds it.
3. `tcp` `{"link", "pos"}` is the point between the pads; `approachLocal` the direction the hand comes in
   along, in that link's frame; `aimShiftM` the small offset from the object's centre to where the tool point
   should aim.
4. `gripperJoint`, `open`, `closed`: the joint and its values; `padFriction`; and `gains` `{kp, kd,
   effortNm}` per joint, tuned until the object lifts and stays.

Write where each figure came from in `grasp._source`. When you have not measured it, set `grasp` to `null`
and say why in `graspMissing`.

## object.json

```json
{"name": "statue", "display": {"ja": "像", "en": "Statue"}, "license": "CC-BY-4.0",
 "category": "figure", "unit": "mm"}
```

| field | what |
|---|---|
| `name` | the catalog name: `a-z 0-9 _ -`, two characters or more |
| `display` | `{ja, en}` |
| `license` | SPDX, as for machines |
| `category` | `figure` by default |
| `unit` | the mesh file's unit, `m` or `mm`. A mesh carries no unit, and a model exported from CAD or a 3D scan in millimetres is drawn 1000 times too big if this is wrong. Required; there is no default |
| `lengthM`, `widthM` or `heightM` | optional, one of the three: a real length of the thing in metres (front to back, side to side, floor to top, once it stands). The whole mesh is scaled so that length is the given one and the other two follow; `unit` then no longer sets the scale. For a model whose numbers are in no real unit (a download, a phone scan). Two of them is an error |
| `massKg` | optional: its mass. Without it the URDF says 1 kg, a placeholder, and the bundle no mass |
| `centerOfMassM` | optional: three numbers, in the mesh file's own frame (as it is read: a GLB stood up) and unit; else the middle of its outside box |
| `friction` | optional: `{"static": .., "dynamic": ..}`. A URDF has no field for it: it is kept here for a simulation to read |
| `restitution` | optional: 0 to 1, kept as `friction` is |
| `collision` | optional: a list of STL files in a folder beside the mesh (`["collision/00.stl", ...]`), each a convex piece, in the mesh's frame and unit. They become the URDF's `<collision>` shapes and are uploaded with it |
| `attribution` | optional: whose work it is, for the item's page. See below |
| `description`, `sourceUrl`, `maker` | optional: carried into the catalog's manifest |

The mesh can be GLB, STL, OBJ or 3MF. A GLB keeps its colours and pictures and is stood up (see the bundle's
meshes above); an STL, an OBJ and a 3MF are taken as Z up. When it is pushed, psbx wraps it in a one-link URDF
(`physical_sandbox.machine_tools.wrap_object(mesh, unit="mm", out_dir=...)`, `scale="0.001 0.001 0.001"`
for millimetres) and makes the same display bundle a machine gets.

An object is always set on the floor with its middle at the origin, wherever it sits in its file: the URDF's
`<origin>` moves it, and the mesh file is not changed. `psbx machine check` says the size it comes to
(`ok  size: 0.07 m long, 0.12 m wide, 0.19 m high`); when that is under a millimetre or over 100 m it is a
`warn` line that names these fields.

The stage and PS.com find hits by the outside box, not by `collision`, and draw no sliding: the physics fields are
for what reads the URDF and `object.json` (MuJoCo, a simulator of yours).

## Attribution

Every object and machine can carry whose work it is made from, so that its own page can say it. `attribution` is a
list (a thing made from two works has two), in `object.json` or `product.json`; a push puts it into the manifest as
`product.attribution`, for both.

```json
"attribution": [{
  "title": "vehicle_forklift_blue_a01",
  "author": "NVIDIA",
  "collection": "SimReady Assets",
  "sourceUrl": "https://huggingface.co/datasets/nvidia/simready-assets/tree/<commit>/vehicle_forklift_blue_a01",
  "revision": "<commit>",
  "licenseId": "CC-BY-4.0",
  "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
  "changes": {"ja": "...", "en": "..."}
}]
```

| field | required | what |
|---|---|---|
| `title` | yes | the work's name, as its author gives it |
| `author` | yes | who to credit |
| `authorUrl` | no | the author's page |
| `collection` | no | the set it comes from |
| `sourceUrl` | yes | where the work is |
| `revision` | no | the version of the source it was made from |
| `licenseId` | yes | SPDX |
| `licenseUrl` | yes | the licence's text |
| `changes` | no | `{ja, en}`: what was changed. CC BY asks for this when anything was |

A push also uploads the licence and source notes at the top of the folder (`LICENSE`, `NOTICE`, `SOURCE.md` and the
like, as `.txt` or `.md` too), which the item's page on PS.com opens under 「ライセンスと出典」.

`check` refuses one that is not complete, and warns when a CC BY item has none. Items without it stay as they are.

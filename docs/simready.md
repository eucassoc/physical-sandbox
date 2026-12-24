# NVIDIA SimReady assets as objects

[nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets) is a set of over 3,000 things
(forklifts, racks, pallets, cones, tools, kitchenware) as OpenUSD, with their mass and friction, under CC BY 4.0.
`psbx simready` makes each one an object folder that `psbx machine check` and `psbx push` take.

```sh
pip install 'physical-sandbox[usd]'                                    # OpenUSD (usd-core)
psbx simready get vehicle_forklift_blue_a01 --out simready/            # download one, convert it
psbx simready get --list examples/simready/first-set.csv --out simready/ --jobs 4
psbx simready convert ~/Downloads/simready-assets --out simready/      # what is already on this computer
psbx push <handle>/vehicle-forklift-blue-a01 simready/vehicle_forklift_blue_a01/
```

The list is a CSV with the columns `item`, `ja`, `en` and `category` (or one name a line). An item with no Japanese
name gets `"<fill>"`, and `machine check` is NG until there is one: give it in the list and run again, which changes
only `object.json`. `convert --revision <commit>` records which version of the dataset the downloads are; without it
the source is given as the dataset's latest.

`get` downloads the USD layers and the colour pictures they name, and nothing else: about a seventh of an item's
bytes. The download is thrown away once converted (`--keep DIR` keeps it). Hugging Face slows down downloads by those
who are not signed in; `hf auth login` helps with a long list.

## Many of them

Run the same command again to go on where it stopped: an item converted from the same source with the same settings is
skipped. One that fails is written down and the next is taken; the exit code is then 1. `report.csv` in the output
folder has a line for each item: its size, mass, friction, triangles, pieces, joints, why it failed, and notes.
`report.jsonl` is the same as it happened. `--again` converts all of them anew.

## What comes over

| in the USD | in the object |
|---|---|
| the drawn meshes, at their authored pose | one GLB, metres, a part for each colour or picture |
| up to millions of triangles | 60,000 (`--faces`), at most 20,000 a colour or picture; one full of small holes keeps more, and a note says so |
| colour pictures, UDIM sets among them | PNG, the longer side 1024 px (`--pixels`) |
| colours | the MDL material's, where it and the UsdPreviewSurface differ |
| mass, centre of mass | `massKg`, `centerOfMassM`: the parts' summed |
| friction, restitution | those of the heaviest part, for the whole |
| colliding meshes | up to 64 convex pieces, one for each loose bit (a board of a pallet, a leg of a table) |
| the licence and the maker | `license`, `attribution`, `LICENSE.txt`, `SOURCE.md`, and the GLB's own copyright line |

## What does not

- **Joints.** Wheels, forks and doors are in one piece with the rest. To move they need a URDF: a link for each body
  and a joint for each axis, which is a machine, not an object.
- **Hollows inside one convex piece.** A bin moulded as one mesh is filled for a simulation; it is drawn hollow.
- **Roughness, metal and normal pictures**, and glass: a clear part is a see-through colour.
- **Front.** SimReady does not say which side is the front; what is along X in the USD is along X here.

The figures are the dataset's, not corrected. Some are plainly off (a 6 m gate of 9 kg), and a note says so when a
thing would be heavier than water over its whole box: look at `massKg` before a simulation rests on it.

An item is converted only when its package file says CC-BY-4.0 and its `LICENSE.txt` is that licence's text. CC BY
does not cover trademarks: look at an item for a maker's name or logo before you publish it.

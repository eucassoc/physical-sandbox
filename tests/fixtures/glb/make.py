"""Write the small GLB files the reading of glTF is checked with (tests/conformance/glb-read.json).

    python tests/fixtures/glb/make.py

glTF is Y up, +Z to the front, +X to the left; every file here says so by being longer one way than the others.
Run again only to change a file: the tests read the files, not this script.
"""
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).parent


def box(size, at=(0, 0, 0), colour=(255, 255, 255, 255), name="m"):
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(at)
    mesh.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(name=name, baseColorFactor=list(colour)))
    return mesh


def save(name, parts):
    scene = trimesh.Scene()
    for i, part in enumerate(parts):
        scene.add_geometry(part, node_name=f"n{i}", geom_name=f"g{i}")
    (HERE / name).write_bytes(scene.export(file_type="glb"))


def main():
    # (a) one red box: 0.2 across (X), 0.6 high (Y), 0.4 front to back (Z), its foot at Y = 0.1
    save("box.glb", [box((0.2, 0.6, 0.4), at=(0, 0.4, 0), colour=(204, 34, 0, 255), name="red")])

    # (b) a blue body and a half see-through grey lid on top
    save("two.glb", [box((0.2, 0.2, 0.4), at=(0, 0.1, 0), colour=(0, 51, 204, 255), name="blue"),
                     box((0.2, 0.1, 0.4), at=(0, 0.25, 0), colour=(64, 64, 64, 128), name="lid")])

    # (c) a box with a 4 x 4 picture
    pixels = np.zeros((4, 4, 3), np.uint8)
    pixels[::2, ::2] = (255, 200, 0)
    pixels[1::2, 1::2] = (0, 120, 255)
    mesh = trimesh.creation.box(extents=(0.3, 0.3, 0.3))
    uv = (mesh.vertices[:, :2] / 0.3) + 0.5
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(name="pic", baseColorTexture=Image.fromarray(pixels)))
    save("picture.glb", [mesh])

    # (d) a chain of thin rings, 31,104 triangles in one part: thinning must not tear it
    rings = []
    for i in range(12):
        ring = trimesh.creation.torus(major_radius=0.1, minor_radius=0.008, major_sections=72, minor_sections=18)
        if i % 2:
            ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        ring.apply_translation([0, 0.11, i * 0.15])
        rings.append(ring)
    chain = trimesh.util.concatenate(rings)
    chain.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(name="bone", baseColorFactor=[150, 120, 90, 255]))
    save("rings.glb", [chain])


if __name__ == "__main__":
    main()

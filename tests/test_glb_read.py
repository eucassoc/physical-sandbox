"""A GLB read into parts: stood up (glTF is Y up), one part a material, colours and pictures kept
(tests/conformance/glb-read.json, shared with PS.com's register page)."""

import json
from pathlib import Path

import numpy as np
import pytest

from physical_sandbox.bundle import MAX_FACES, decimate, make_bundle, read_meshes

HERE = Path(__file__).parent
CONFORMANCE = json.loads((HERE / "conformance" / "glb-read.json").read_text())
GLB = HERE / "fixtures" / "glb"
CASES = CONFORMANCE["cases"]


def _thinned(part):
    return decimate(part.positions, part.faces, uvs=part.uvs, normals=part.normals)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_a_glb_reads_as_the_conformance_file_says(case):
    parts = read_meshes(GLB / case["file"])
    assert len(parts) == len(case["parts"])
    for part, want in zip(parts, case["parts"]):
        colour = part.colour or {}
        assert colour.get("colorHex") == want.get("colorHex")
        assert colour.get("opacity") == want.get("opacity")
        assert (part.image is not None) == want["texture"]
        assert (part.uvs is not None) == want["texture"]
    points = np.concatenate([_thinned(p)[0] for p in parts])
    assert np.allclose(points.min(0), case["min"], atol=case["toleranceM"])
    assert np.allclose(points.max(0), case["max"], atol=case["toleranceM"])
    for part in parts:
        assert len(_thinned(part)[1]) <= CONFORMANCE["maxFaces"] == MAX_FACES


def _pieces(faces: np.ndarray) -> int:
    """How many separate pieces the triangles make (corners joined by a triangle are one piece)."""
    parent = np.arange(int(faces.max()) + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    return len({find(i) for i in np.unique(faces)})


def _open_edges(faces: np.ndarray) -> int:
    """Edges that belong to one triangle only: none on a closed surface."""
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum())


def test_thinning_the_rings_leaves_twelve_whole_rings():
    case = next(c for c in CASES if "piecesAfterThinning" in c)
    (part,) = read_meshes(GLB / case["file"])
    positions, faces, _ = _thinned(part)
    assert len(part.faces) > MAX_FACES >= len(faces)
    assert _pieces(faces) == case["piecesAfterThinning"]
    assert _open_edges(faces) == 0


def test_thinning_is_the_same_each_time():
    (part,) = read_meshes(GLB / "rings.glb")
    first, second = _thinned(part), _thinned(part)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])


def _urdf(folder: Path, mesh: str, material: str = "") -> Path:
    path = folder / "one.urdf"
    path.write_text(f'<?xml version="1.0"?>\n<robot name="one"><link name="base_link">'
                    f'<visual><geometry><mesh filename="{mesh}"/></geometry>{material}</visual></link></robot>\n')
    return path


def _copy(folder: Path, name: str) -> None:
    (folder / name).write_bytes((GLB / name).read_bytes())


def test_a_glb_visual_becomes_one_bundle_visual_a_material(tmp_path):
    _copy(tmp_path, "two.glb")
    result = make_bundle(_urdf(tmp_path, "two.glb"), product={}, profile=None, name="one", out_dir=tmp_path / "out")
    bundle = json.loads(result.bundle_path.read_text())
    visuals = bundle["links"]["base_link"]["visuals"]
    assert [v.get("colorHex") for v in visuals] == ["#0033cc", "#404040"]
    assert [v.get("opacity") for v in visuals] == [None, 0.5]
    assert len({v["mesh"] for v in visuals}) == 2
    assert all((tmp_path / "out" / v["mesh"]).is_file() for v in visuals)
    assert bundle["dimensions"] == pytest.approx({"lengthM": 0.4, "widthM": 0.2, "heightM": 0.3}, abs=0.0011)


def test_a_glb_picture_is_written_beside_the_mesh(tmp_path):
    _copy(tmp_path, "picture.glb")
    result = make_bundle(_urdf(tmp_path, "picture.glb"), product={}, profile=None, name="one", out_dir=tmp_path / "out")
    (visual,) = json.loads(result.bundle_path.read_text())["links"]["base_link"]["visuals"]
    image = tmp_path / "out" / visual["texture"]
    assert image.suffix == ".png" and image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "colorHex" not in visual


def test_the_urdf_colour_wins_over_the_glb_colours(tmp_path):
    _copy(tmp_path, "two.glb")
    material = '<material name="paint"><color rgba="0 1 0 1"/></material>'
    result = make_bundle(_urdf(tmp_path, "two.glb", material), product={}, profile=None, name="one",
                         out_dir=tmp_path / "out")
    visuals = json.loads(result.bundle_path.read_text())["links"]["base_link"]["visuals"]
    assert [v.get("colorHex") for v in visuals] == ["#00ff00", "#00ff00"]
    assert all("opacity" not in v for v in visuals)

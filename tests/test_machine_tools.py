"""psbx machine check / init, and a mesh-only object wrapped as a one-link URDF."""
import json
import shutil
from pathlib import Path

import pytest

from physical_sandbox.bundle import make_bundle
from physical_sandbox.cli import main
from physical_sandbox.errors import InputError
from physical_sandbox.machine_tools import check, init, wrap_object

MINI = Path(__file__).parent / "fixtures" / "mini-robot"


@pytest.fixture
def mini(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    shutil.copytree(MINI, tmp_path / "mini")
    return tmp_path / "mini"


def red(result):
    return [text for ok, text in result.items if not ok]


def test_a_complete_machine_folder_is_green(mini):
    result = check(mini)
    assert result.ok, red(result)
    assert all(ok for ok, _ in result.items) and len(result.items) >= 5


def test_a_missing_mesh_is_red_and_named(mini):
    (mini / "meshes" / "box.stl").unlink()
    result = check(mini)
    assert not result.ok
    assert any("box.stl" in t for t in red(result))


def test_no_product_json_is_red(mini):
    (mini / "product.json").unlink()
    result = check(mini)
    assert not result.ok
    assert any("product.json" in t for t in red(result))


def test_product_fields_left_to_fill_are_red(mini):
    product = json.loads((mini / "product.json").read_text())
    product["displayName"]["ja"] = "<fill>"
    del product["class"]
    (mini / "product.json").write_text(json.dumps(product))
    reds = " ".join(red(check(mini)))
    assert "displayName.ja" in reds and "class" in reds


def test_a_license_that_is_not_spdx_is_red(mini):
    product = json.loads((mini / "product.json").read_text())
    product["licenseId"] = "free for research"
    (mini / "product.json").write_text(json.dumps(product))
    assert any("SPDX" in t for t in red(check(mini)))
    product["licenseId"] = "MIT OR Apache-2.0"
    (mini / "product.json").write_text(json.dumps(product))
    assert check(mini).ok


def test_wheels_must_be_continuous_joints_of_the_urdf(mini):
    profile = json.loads((mini / "profile.json").read_text())
    profile["wheels"] = {"radius": 0.05, "halfTrack": 0.1, "joints": [{"name": "pan", "spin": 1},
                                                                        {"name": "nowhere", "spin": 1}]}
    (mini / "profile.json").write_text(json.dumps(profile))
    reds = " ".join(red(check(mini)))
    assert "pan" in reds and "continuous" in reds and "nowhere" in reds
    urdf = (mini / "mini.urdf").read_text().replace('type="revolute"', 'type="continuous"')
    (mini / "mini.urdf").write_text(urdf)
    profile["wheels"]["joints"].pop()
    (mini / "profile.json").write_text(json.dumps(profile))
    assert check(mini).ok, red(check(mini))


def test_a_folder_without_a_urdf_is_red(tmp_path):
    result = check(tmp_path)
    assert not result.ok and any("URDF" in t for t in red(result))


def test_init_writes_templates_for_a_urdf_folder(mini):
    (mini / "product.json").unlink()
    (mini / "profile.json").unlink()
    written = init(mini)
    assert sorted(p.name for p in written) == ["product.json", "profile.json"]
    product = json.loads((mini / "product.json").read_text())
    assert product["displayName"] == {"ja": "<fill>", "en": "<fill>"}
    assert product["licenseId"] == "<fill>" and product["class"] == "<fill>"
    profile = json.loads((mini / "profile.json").read_text())
    assert profile["totalMassKg"] == pytest.approx(0.6)  # the URDF's masses summed
    assert profile["chains"][0]["jointNames"] == ["pan"]
    assert not check(mini).ok  # the template still has to be filled in
    assert init(mini) == []  # never overwrites


def test_init_on_an_stl_writes_object_json(tmp_path):
    stl = tmp_path / "statue.stl"
    shutil.copy(MINI / "meshes" / "box.stl", stl)
    written = init(stl)
    assert written == [tmp_path / "object.json"]
    obj = json.loads(written[0].read_text())
    assert obj == {"name": "statue", "display": {"ja": "<fill>", "en": "<fill>"}, "license": "<fill>",
                   "category": "figure", "unit": "<m|mm>"}


def test_wrap_object_in_mm_scales_by_a_thousandth(tmp_path):
    stl = tmp_path / "src" / "statue.stl"
    stl.parent.mkdir()
    shutil.copy(MINI / "meshes" / "box.stl", stl)
    urdf = wrap_object(stl, unit="mm", out_dir=tmp_path / "wrapped")
    text = urdf.read_text()
    assert 'scale="0.001 0.001 0.001"' in text
    result = make_bundle(urdf, product={}, profile=None, name="statue", out_dir=tmp_path / "bundle")
    assert result.links == 1 and result.joints == [] and len(result.mesh_paths) == 1
    assert "scale" not in wrap_object(stl, unit="m", out_dir=tmp_path / "wrapped-m").read_text()
    with pytest.raises(InputError, match="unit"):
        wrap_object(stl, unit="cm", out_dir=tmp_path / "x")


def test_cli_machine_check_and_init(mini, tmp_path, capsys):
    assert main(["machine", "check", str(mini)]) == 0
    assert "product.json" in capsys.readouterr().out
    (mini / "meshes" / "box.stl").unlink()
    assert main(["machine", "check", str(mini)]) == 1
    assert "box.stl" in capsys.readouterr().out
    stl = tmp_path / "thing.stl"
    shutil.copy(MINI / "meshes" / "box.stl", stl)
    assert main(["machine", "init", str(stl)]) == 0
    assert "object.json" in capsys.readouterr().out


GLB = Path(__file__).parent / "fixtures" / "glb"


def _object(tmp_path: Path, mesh: Path, unit: str = "m", **more) -> Path:
    folder = tmp_path / "thing"
    folder.mkdir()
    shutil.copy(mesh, folder / mesh.name)
    (folder / "object.json").write_text(json.dumps({
        "name": "thing", "display": {"ja": "物", "en": "Thing"}, "license": "CC0-1.0", "category": "figure",
        "unit": unit, **more}))
    return folder


def test_check_says_the_size_of_an_object(tmp_path):
    result = check(_object(tmp_path, GLB / "box.glb"))
    assert result.ok and result.warnings == []
    assert (True, "size: 0.40 m long, 0.20 m wide, 0.60 m high") in result.items


def test_check_says_the_size_of_a_machine(mini):
    result = check(mini)
    assert any(ok and text.startswith("size: ") and text.endswith(" m high") for ok, text in result.items)


def test_a_size_that_is_not_believable_is_a_warning_and_not_a_failure(tmp_path):
    # a 0.2 x 0.6 x 0.4 box read as if its numbers were millimetres is under a millimetre across
    result = check(_object(tmp_path, GLB / "box.glb", unit="mm"))
    assert result.ok
    assert result.warnings == ["size: 0.0004 m long, 0.0002 m wide, 0.0006 m high (check unit, or give lengthM, widthM or heightM in object.json)"]
    assert not any(text.startswith("size:") for _, text in result.items)


def test_cli_machine_check_prints_a_warning_line(tmp_path, capsys):
    from physical_sandbox.cli import main

    assert main(["machine", "check", str(_object(tmp_path, GLB / "box.glb", unit="mm"))]) == 0
    out = capsys.readouterr().out
    assert "warn size: 0.0004 m long" in out and "ready to push" in out


def _box_of(urdf: Path):
    import numpy as np

    from physical_sandbox.bundle import shapes_at_rest

    points = np.concatenate([v for v, _ in shapes_at_rest(urdf)])
    return points.min(axis=0), points.max(axis=0)


def test_an_object_is_set_on_the_floor_with_its_middle_at_the_origin(tmp_path):
    # box.glb stands 0.1 m above the floor in its file
    lo, hi = _box_of(wrap_object(GLB / "box.glb", unit="m", out_dir=tmp_path / "w"))
    assert lo == pytest.approx([-0.2, -0.1, 0.0], abs=1e-6) and hi == pytest.approx([0.2, 0.1, 0.6], abs=1e-6)


def test_one_given_length_sets_the_whole_size(tmp_path):
    lo, hi = _box_of(wrap_object(GLB / "box.glb", unit="m", size=("heightM", 1.2), out_dir=tmp_path / "h"))
    assert lo == pytest.approx([-0.4, -0.2, 0.0], abs=1e-6) and hi == pytest.approx([0.4, 0.2, 1.2], abs=1e-6)
    # the given length wins over the unit
    lo, hi = _box_of(wrap_object(GLB / "box.glb", unit="mm", size=("lengthM", 2.0), out_dir=tmp_path / "l"))
    assert hi - lo == pytest.approx([2.0, 1.0, 3.0], abs=1e-6) and lo[2] == pytest.approx(0.0, abs=1e-6)
    lo, hi = _box_of(wrap_object(GLB / "box.glb", unit="m", size=("widthM", 0.1), out_dir=tmp_path / "w"))
    assert hi - lo == pytest.approx([0.2, 0.1, 0.3], abs=1e-6)


def test_check_reads_the_length_in_object_json(tmp_path):
    result = check(_object(tmp_path, GLB / "box.glb", heightM=1.2))
    assert result.ok and result.warnings == []
    assert (True, "size: 0.80 m long, 0.40 m wide, 1.20 m high") in result.items


def test_two_lengths_in_object_json_are_red(tmp_path):
    result = check(_object(tmp_path, GLB / "box.glb", heightM=1.2, lengthM=1.0))
    assert not result.ok
    assert (False, "object.json: give one of lengthM, widthM, heightM, not 2 (the others follow)") in result.items


@pytest.mark.parametrize("value", [0, -1, "1.2", True, float("inf")])
def test_a_length_that_is_not_a_positive_number_is_red(tmp_path, value):
    result = check(_object(tmp_path, GLB / "box.glb", widthM=value))
    assert not result.ok
    assert any(not ok and text.startswith("object.json: widthM must be a number above 0") for ok, text in result.items)


WORK = {"title": "thing_a01", "author": "Someone", "sourceUrl": "https://example.com/thing", "licenseId": "CC-BY-4.0",
        "licenseUrl": "https://creativecommons.org/licenses/by/4.0/", "changes": {"ja": "縮小", "en": "Made smaller"}}


def test_an_object_with_mass_friction_and_a_collision_shape(tmp_path):
    folder = _object(tmp_path, GLB / "box.glb", massKg=8, friction={"static": 0.6, "dynamic": 0.5}, restitution=0.1,
                     collision=["collision/00.stl"])
    (folder / "collision").mkdir()
    shutil.copy(MINI / "meshes" / "box.stl", folder / "collision" / "00.stl")
    result = check(folder)
    assert result.ok, red(result)
    assert (True, "physics: 8 kg, friction 0.6/0.5, 1 collision pieces") in result.items
    urdf = wrap_object(folder / "box.glb", unit="m", size=("heightM", 1.2), out_dir=tmp_path / "w",
                       physics=json.loads((folder / "object.json").read_text())).read_text()
    # scaled and moved with the mesh; with no centre of mass given it is the middle of the box
    assert '<origin xyz="0 0 0.6" rpy="0 0 0" />' in urdf and '<mass value="8" />' in urdf
    assert urdf.count('scale="2.0') == 2 and "box-collision-00.stl" in urdf


def test_an_object_without_physics_is_wrapped_as_before(tmp_path):
    urdf = wrap_object(GLB / "box.glb", unit="m", out_dir=tmp_path / "w").read_text()
    assert '<mass value="1" />' in urdf and 'ixx="0.01"' in urdf and "<collision>" not in urdf


@pytest.mark.parametrize("field, value", [
    ("massKg", 0), ("massKg", "8"), ("centerOfMassM", [1, 2]), ("friction", 0.5), ("friction", {"rolling": 1}),
    ("friction", {"static": -1}), ("restitution", 2), ("collision", []), ("collision", ["../x.stl"]),
    ("collision", ["none.stl"]), ("collision", ["x.glb"])])
def test_physics_that_cannot_be_used_is_red(tmp_path, field, value):
    result = check(_object(tmp_path, GLB / "box.glb", **{field: value}))
    assert not result.ok and any(field in t for t in red(result))


def test_attribution_is_checked_and_a_cc_by_without_one_is_a_warning(tmp_path, mini):
    folder = _object(tmp_path, GLB / "box.glb", attribution=[WORK])
    assert (True, "attribution: thing_a01 by Someone (CC-BY-4.0)") in check(folder).items
    obj = json.loads((folder / "object.json").read_text())
    for broken, word in (({"author": ""}, "author"), ({"sourceUrl": "javascript:x"}, "sourceUrl"),
                         ({"licenseId": "free"}, "SPDX"), ({"changes": "smaller"}, "changes")):
        (folder / "object.json").write_text(json.dumps({**obj, "attribution": [{**WORK, **broken}]}))
        assert any(word in t for t in red(check(folder)))
    del obj["attribution"]
    (folder / "object.json").write_text(json.dumps({**obj, "license": "CC-BY-4.0"}))
    result = check(folder)
    assert result.ok and any("asks for the maker to be named" in w for w in result.warnings)
    product = json.loads((mini / "product.json").read_text())
    (mini / "product.json").write_text(json.dumps({**product, "attribution": [WORK]}))
    assert check(mini).ok and any("Someone" in t for _, t in check(mini).items)

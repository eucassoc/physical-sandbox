"""A machine's or object's outside size at its starting pose, and a small picture of it, for the
catalog's lists (PS.com 2026-12-14)."""

from pathlib import Path

import pytest

from physical_sandbox.look import look_of, size_mm, thumbnail_png

URDF = """<?xml version="1.0"?>
<robot name="block">
  <link name="base">
    <visual><geometry><box size="0.2 0.4 0.6"/></geometry></visual>
    <collision><geometry><box size="0.2 0.4 0.6"/></geometry></collision>
    <inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
</robot>
"""

TWO = """<?xml version="1.0"?>
<robot name="two">
  <link name="base">
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
    <inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <link name="top">
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
    <inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="j" type="revolute"><parent link="base"/><child link="top"/><origin xyz="0 0 0.5"/>
    <axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
</robot>
"""


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "m.urdf"
    p.write_text(text)
    return p


def test_the_size_of_one_box_is_its_length_width_and_height_in_mm(tmp_path):
    assert size_mm(_write(tmp_path, URDF)) == {"length": 200, "width": 400, "height": 600}


def test_the_size_covers_every_link_at_the_starting_pose(tmp_path):
    # Two 0.2 m cubes, the second 0.5 m above the first: 0.2 x 0.2 x 0.7
    assert size_mm(_write(tmp_path, TWO)) == {"length": 200, "width": 200, "height": 700}


def test_the_thumbnail_is_a_256_square_png(tmp_path):
    from PIL import Image
    import io

    data = thumbnail_png(_write(tmp_path, URDF))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert Image.open(io.BytesIO(data)).size == (256, 256)


def test_the_thumbnail_is_the_same_bytes_each_time(tmp_path):
    p = _write(tmp_path, URDF)
    assert thumbnail_png(p) == thumbnail_png(p)


def test_look_of_gives_both_and_a_reason_when_a_part_fails(tmp_path, monkeypatch):
    p = _write(tmp_path, URDF)
    look = look_of(p)
    assert look.size_mm == {"length": 200, "width": 400, "height": 600}
    assert look.thumbnail and look.problems == []
    import physical_sandbox.look as look_module

    def broken(*_a, **_k):
        raise RuntimeError("no picture here")

    monkeypatch.setattr(look_module, "thumbnail_png", broken)
    look = look_of(p)
    assert look.size_mm is not None
    assert look.thumbnail is None
    assert any("no picture here" in s for s in look.problems)


GLB = Path(__file__).parent / "fixtures" / "glb"


def _wrapped(tmp_path: Path, name: str) -> Path:
    from physical_sandbox.machine_tools import wrap_object

    return wrap_object(GLB / name, unit="m", out_dir=tmp_path / "wrapped")


def test_a_glb_object_has_a_size_though_mujoco_cannot_read_a_glb(tmp_path):
    # box.glb is 0.2 across, 0.6 high and 0.4 front to back in glTF's axes: 0.4 long, 0.2 wide, 0.6 high here
    assert size_mm(_wrapped(tmp_path, "box.glb")) == {"length": 400, "width": 200, "height": 600}


def test_a_glb_object_has_a_thumbnail(tmp_path):
    look = look_of(_wrapped(tmp_path, "two.glb"))
    assert look.problems == [] and look.thumbnail[:8] == b"\x89PNG\r\n\x1a\n"
    assert look.size_mm == {"length": 400, "width": 200, "height": 300}

"""A machine with two or more arms: the tool-tip gap of each (its chain's tip link), beside the single tool's."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from physical_sandbox.comparison import compare
from physical_sandbox.machine import load_machine
from physical_sandbox.motion import motion_from_numpy
from physical_sandbox.report import _rows, write_report
from physical_sandbox.scene import PlacedMachine, Scene
from physical_sandbox.site import Site

FIXTURE = Path(__file__).parent / "fixtures" / "arm2x"
NAMES = ["left_shoulder", "left_elbow", "right_shoulder", "right_elbow"]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    shutil.copytree(FIXTURE, tmp_path / "arm2x")
    return tmp_path / "arm2x"


def _scene(folder, **placed):
    urdf = folder / "arm2x.urdf"
    machine = load_machine(urdf)
    return Scene(site=Site(id="s-1", cameras={}), machines={"arm2x": PlacedMachine(machine, str(urdf), placed.get("x", 0.0), placed.get("y", 0.0), placed.get("yaw", 0.0))})


def _motion(scene, left=0.0, right=0.0, *, seconds=2.0, label=""):
    names = list(scene.machines["arm2x"].machine.joint_names)
    t = np.arange(int(seconds * 30) + 1) / 30
    swing = np.sin(np.pi * t / seconds)
    q = np.zeros((len(t), len(names)))
    q[:, names.index("left_shoulder")] = 0.6 * swing + left * swing
    q[:, names.index("right_shoulder")] = 0.6 * swing + right * swing
    q[:, names.index("left_elbow")] = 0.3 * swing
    q[:, names.index("right_elbow")] = -0.3 * swing
    return motion_from_numpy(q, t=t, joint_names=names, machine="arm2x", label=label)


def test_a_machine_knows_its_chains_from_the_profile_beside_its_urdf(folder):
    machine = load_machine(folder / "arm2x.urdf")
    assert machine.chains == [{"name": "left_arm", "tip_link": "left_tip_link"}, {"name": "right_arm", "tip_link": "right_tip_link"}]
    assert sorted(machine.joint_names) == sorted(NAMES)
    # where a chain's tip is: its own link, not the machine's one tool
    q = np.zeros(len(machine.joint_names))
    left, right = machine.tip(q, "left_tip_link"), machine.tip(q, "right_tip_link")
    assert left[1] > 0 > right[1]
    np.testing.assert_allclose(machine.tip(q, machine.tool_link), machine.fk(q))
    with pytest.raises(ValueError, match="nobody_link"):
        machine.tip(q, "nobody_link")


def test_a_pulled_catalog_machine_knows_them_from_its_bundle_and_a_bare_urdf_has_none(folder):
    profile = json.loads((folder / "profile.json").read_text())
    (folder / "profile.json").unlink()
    assert load_machine(folder / "arm2x.urdf").chains == []
    # bundle.json names a chain's joints "joints"; only the name and the tip link are read
    (folder / "bundle.json").write_text(json.dumps({"chains": [{"name": c["name"], "baseLink": c["baseLink"], "tipLink": c["tipLink"], "joints": c["jointNames"]} for c in profile["chains"]]}))
    assert [c["name"] for c in load_machine(folder / "arm2x.urdf").chains] == ["left_arm", "right_arm"]
    # the profile, a person's own file, comes first
    (folder / "profile.json").write_text(json.dumps({"chains": [profile["chains"][1], profile["chains"][0]]}))
    assert [c["name"] for c in load_machine(folder / "arm2x.urdf").chains] == ["right_arm", "left_arm"]


def test_a_chain_that_names_no_link_of_the_machine_or_a_file_that_is_not_json_gives_no_chain(folder):
    profile = json.loads((folder / "profile.json").read_text())
    profile["chains"][0]["tipLink"] = "nobody_link"
    profile["chains"].append({"name": "right_arm", "tipLink": "left_tip_link"})  # a name twice: the first is kept
    profile["chains"].append({"tipLink": "left_tip_link"})
    profile["chains"].append("left")
    (folder / "profile.json").write_text(json.dumps(profile))
    assert load_machine(folder / "arm2x.urdf").chains == [{"name": "right_arm", "tip_link": "right_tip_link"}]
    (folder / "profile.json").write_text("{not json")
    assert load_machine(folder / "arm2x.urdf").chains == []


def test_each_arm_has_its_own_gap_and_the_single_tool_figures_stay_as_they_were(folder):
    scene = _scene(folder, x=0.3, y=-0.2, yaw=0.5)
    a, b = _motion(scene, label="a"), _motion(scene, left=0.5, label="b")
    result = compare(scene, a, b)
    d = result.to_dict()
    assert list(d)[-1] == "chains" and list(d["chains"]) == ["left_arm", "right_arm"]
    left, right = d["chains"]["left_arm"], d["chains"]["right_arm"]
    assert list(left) == ["tip_link", "max", "mean", "at_s", "tool_gap_m"]
    assert left["tip_link"] == "left_tip_link" and right["tip_link"] == "right_tip_link"
    # only the left arm differs: its tip is apart most where the swing is widest, the right arm's never
    assert left["max"] > 0.05 and left["at_s"] == pytest.approx(1.0) and 0 < left["mean"] < left["max"]
    assert right["max"] == pytest.approx(0, abs=1e-12) and right["mean"] == pytest.approx(0, abs=1e-12)
    assert len(left["tool_gap_m"]) == len(d["series"]["t"]) == len(right["tool_gap_m"])
    assert max(left["tool_gap_m"]) == left["max"] and np.mean(left["tool_gap_m"]) == pytest.approx(left["mean"])
    # the gap is that of the chain's tip link, placed on the site as the tool is
    machine = scene.machines["arm2x"].machine
    apart = np.linalg.norm(machine.tip(a.at(1.0), "left_tip_link") - machine.tip(b.at(1.0), "left_tip_link"))
    assert left["max"] == pytest.approx(apart)

    # the same comparison of the same machine without its chains: every other figure is the same
    (folder / "profile.json").unlink()
    bare = _scene(folder, x=0.3, y=-0.2, yaw=0.5)
    plain = compare(bare, _motion(bare, label="a"), _motion(bare, left=0.5, label="b")).to_dict()
    assert "chains" not in plain
    assert plain == {k: v for k, v in d.items() if k != "chains"}


def test_one_chain_alone_gives_no_per_arm_figures(folder):
    profile = json.loads((folder / "profile.json").read_text())
    profile["chains"] = profile["chains"][:1]
    (folder / "profile.json").write_text(json.dumps(profile))
    scene = _scene(folder)
    result = compare(scene, _motion(scene), _motion(scene, left=0.5))
    assert result.chains == {} and "chains" not in result.to_dict()


def test_the_report_adds_each_arms_rows_after_every_row_it_wrote_before(folder, tmp_path):
    scene = _scene(folder)
    result = compare(scene, _motion(scene, label="a"), _motion(scene, right=-0.4, label="b"))
    d = result.to_dict()
    header = {"site": "s-1", "residualPx": {}, "dimensions": "measured", "dimensionsNote": None, "confirmedByPerson": False}
    rows = _rows(d, header)
    before = _rows({k: v for k, v in d.items() if k != "chains"}, header)
    assert rows[:len(before)] == before
    right = d["chains"]["right_arm"]
    assert rows[len(before):] == [
        ("chains.left_arm.tool_deviation.max", d["chains"]["left_arm"]["max"], "m", d["chains"]["left_arm"]["at_s"], "left_tip_link"),
        ("chains.left_arm.tool_deviation.mean", d["chains"]["left_arm"]["mean"], "m", None, ""),
        ("chains.right_arm.tool_deviation.max", right["max"], "m", right["at_s"], "right_tip_link"),
        ("chains.right_arm.tool_deviation.mean", right["mean"], "m", None, ""),
    ]
    # and so do the files
    paths = write_report(result, tmp_path / "out", site=scene.site)
    kept = json.loads(paths["gaps.json"].read_text(encoding="utf-8"))
    assert kept["chains"]["right_arm"]["max"] == right["max"] and len(kept["chains"]["right_arm"]["tool_gap_m"]) == len(kept["series"]["t"])
    with paths["gaps.csv"].open(newline="", encoding="utf-8") as f:
        lines = list(csv.reader(f))
    assert [line[0] for line in lines[-4:]] == [r[0] for r in rows[-4:]]
    assert float(lines[-2][1]) == right["max"] and float(lines[-2][3]) == right["at_s"]

"""A trial: the same field and head run episode after episode from starts that differ, each judged and recorded."""
import json

import numpy as np
import pytest

from physical_sandbox.motion import load_record
from physical_sandbox.sim.trial import placement, run_trial, trial_episodes, episode_record
from physical_sandbox.tracks import load_tracks
from sim_helpers import cell_assets


# ---- where the items start (no mujoco)

def test_a_number_is_fixed_a_list_is_a_grid_and_uniform_is_drawn_for_every_episode():
    vary = {"box-1": {"dx": [-0.02, 0.02], "dy": 0.01, "yaw_deg": {"uniform": [-10, 10]}}}
    rng = np.random.default_rng(0)
    got = [placement(vary, n, rng) for n in range(3)]
    assert [g["box-1"]["dx"] for g in got] == [-0.02, 0.02, -0.02] and all(g["box-1"]["dy"] == 0.01 for g in got)
    yaws = [g["box-1"]["yaw_deg"] for g in got]
    assert len(set(yaws)) == 3 and all(-10 <= y <= 10 for y in yaws)


def test_several_lists_make_their_product_with_the_last_axis_fastest():
    vary = {"box-1": {"dx": [0.0, 0.1], "dy": [0.0, 0.2, 0.4]}}
    rng = np.random.default_rng(0)
    got = [(p["box-1"]["dx"], p["box-1"]["dy"]) for p in (placement(vary, n, rng) for n in range(6))]
    assert got == [(0.0, 0.0), (0.0, 0.2), (0.0, 0.4), (0.1, 0.0), (0.1, 0.2), (0.1, 0.4)]


def test_nothing_varied_is_every_item_at_home_and_an_axis_it_does_not_know_is_refused():
    assert placement({}, 3, np.random.default_rng(0)) == {}
    with pytest.raises(ValueError, match="dz"):
        placement({"box-1": {"dz": 0.1}}, 0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="uniform"):
        placement({"box-1": {"dx": {"normal": [0, 1]}}}, 0, np.random.default_rng(0))


# ---- the trial itself (the cell)

@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    cell_assets()
    out = tmp_path_factory.mktemp("trials") / "pick-1"
    # the cube at home, 3 cm off, and far out of reach
    vary = {"box-1": {"dy": [0.0, 0.03, -1.5]}}
    summary = run_trial("cell", "pose", episodes=3, seed=7, vary=vary, out=out)
    return out, summary


@pytest.mark.sim_assets
def test_a_trial_writes_its_header_one_line_per_episode_and_one_record_per_episode(trial):
    out, summary = trial
    head = json.loads((out / "trial.json").read_text())
    assert head["format"] == "physical-sandbox.trial/1" and head["field"] == "cell" and head["policy"] == "pose"
    assert head["episodes"] == 3 and head["seed"] == 7 and head["vary"] == {"box-1": {"dy": [0.0, 0.03, -1.5]}}
    lines = trial_episodes(out)
    assert [e["episode"] for e in lines] == [0, 1, 2] and [e["seed"] for e in lines] == [7, 8, 9]
    assert sorted(p.name for p in (out / "episodes").iterdir()) == ["0000.record.json", "0001.record.json", "0002.record.json"]
    assert summary == {"episodes": 3, "success": 2, "fail": 1, "unknown": 0, "out": str(out)}


@pytest.mark.sim_assets
def test_the_pose_head_places_the_cube_and_a_cube_out_of_reach_fails_as_unreachable(trial):
    out, _ = trial
    home, moved, far = trial_episodes(out)
    assert home["result"] == "success" and [e["event"] for e in home["events"]] == ["picked", "placed"]
    assert moved["result"] == "success" and abs(moved["start"]["box-1"][1] - home["start"]["box-1"][1] - 0.03) < 2e-3
    assert far["result"] == "fail" and far["reason"] == "unreachable" and far["events"] == [{"t": 0.0, "event": "unreachable", "item": "box-1"}]
    assert home["durationS"] > 5 and home["atS"] == home["events"][-1]["t"]


@pytest.mark.sim_assets
def test_an_episodes_record_is_read_by_the_stage_and_holds_the_cube_as_an_item(trial):
    out, _ = trial
    line = trial_episodes(out)[0]
    path = out / line["record"]
    (motion,) = load_record(path)   # what psbx stage plays: the arm's joints
    # the machine is the catalog's OpenArm, standing where the scene has it: a screen can draw it
    record = json.loads(path.read_text())
    arm = record["equipment"]["devices"][0]
    assert arm["product"] == "physical-sandbox/openarm:1" and arm["pose"] == {"xyz": [0.185, 0.0, 0.6416], "rpy": [0.0, 0.0, 0.0]}
    # every joint of it, the fingers that follow too
    assert motion.machine == "physical-sandbox/openarm:1" and len(motion.joint_names) == 18 and motion.t[-1] == pytest.approx(line["durationS"], abs=0.05)
    tracks = load_tracks(path)
    cube, tray = tracks.names["box-1"], tracks.names["tray-1"]
    assert cube.kind == "item" and cube.position[-1][2] > 0 and len(cube.t_ms) > 10
    assert tray.kind == "item" and len(tray.t_ms) == 1    # a fixed item is said once
    # the cube ends in the tray, by the record alone
    assert np.allclose(cube.position[-1][:2], tray.position[0][:2], atol=0.04)


@pytest.mark.sim_assets
def test_every_item_of_every_written_record_has_its_size_three_numbers_more_than_zero(trial):
    out, _ = trial
    for line in trial_episodes(out):
        record = json.loads((out / line["record"]).read_text())
        items = [d for d in record["equipment"]["devices"] if d.get("type") == "item"]
        assert sorted(d["id"] for d in items) == ["box-1", "table-1", "tray-1"]
        for item in items:
            size = item["shape"]["sizeM"]
            assert isinstance(size, list) and len(size) == 3 and all(isinstance(v, float) and v > 0 for v in size), item
        sizes = {d["id"]: d["shape"]["sizeM"] for d in items}
        assert sizes["box-1"] == pytest.approx([0.04, 0.04, 0.04]) and sizes["tray-1"] == pytest.approx([0.14, 0.14, 0.04])


@pytest.mark.sim_assets
def test_the_same_seed_gives_the_same_starts_and_results(trial, tmp_path):
    out, _ = trial
    again = tmp_path / "again"
    run_trial("cell", "pose", episodes=2, seed=7, vary={"box-1": {"dy": [0.0, 0.03, -1.5]}}, out=again)
    first, second = trial_episodes(out)[:2], trial_episodes(again)
    assert [(e["start"], e["result"], e["events"]) for e in first] == [(e["start"], e["result"], e["events"]) for e in second]


@pytest.mark.sim_assets
def test_nothing_of_this_computer_and_no_picture_is_written(trial):
    out, _ = trial
    for path in out.rglob("*"):
        if path.is_file():
            assert path.suffix in (".json", ".jsonl")
            text = path.read_text()
            assert "/home/" not in text and "/Users/" not in text and str(out.parent) not in text


@pytest.mark.sim_assets
def test_a_chosen_episode_is_copied_as_a_record_with_its_name_and_where_it_came_from(trial, tmp_path):
    out, _ = trial
    before = (out / "episodes" / "0001.record.json").read_text()
    path = episode_record(out, 1, tmp_path / "moved.record.json")
    record = json.loads(path.read_text())
    assert record["name"] == "pick-1 #1" and record["source"] == {"trial": "pick-1", "episode": 1, "seed": 8, "result": "success"}
    assert (out / "episodes" / "0001.record.json").read_text() == before
    with pytest.raises(ValueError, match="episode 9"):
        episode_record(out, 9, tmp_path / "none.record.json")


@pytest.mark.sim_assets
def test_task_rules_decide_the_result_when_they_are_given(tmp_path):
    cell_assets()
    rules = {"format": "physical-sandbox.task/1",
             "places": {"tray": {"box": {"min": [-10, -10, 0], "max": [10, 10, 10]}}, "nowhere": {"circle": {"x": 50, "y": 50, "r": 0.1}}},
             "goal": [{"id": "in-tray", "reach": {"robot": "box-1", "place": "tray"}}]}
    summary = run_trial("cell", "pose", episodes=1, seed=0, vary={}, out=tmp_path / "a", task=rules)
    assert summary["success"] == 1 and trial_episodes(tmp_path / "a")[0]["task"]["verdict"] == "pass"
    rules["goal"] = [{"id": "far", "reach": {"robot": "box-1", "place": "nowhere"}}]
    summary = run_trial("cell", "pose", episodes=1, seed=0, vary={}, out=tmp_path / "b", task=rules)
    line = trial_episodes(tmp_path / "b")[0]
    assert summary["fail"] == 1 and line["result"] == "fail" and line["reason"] == "far: notReached"


def test_a_folder_that_holds_something_is_not_written_over(tmp_path):
    (tmp_path / "x.txt").write_text("mine")
    with pytest.raises(ValueError, match="not empty"):
        run_trial("cell", "pose", episodes=1, seed=0, vary={}, out=tmp_path)

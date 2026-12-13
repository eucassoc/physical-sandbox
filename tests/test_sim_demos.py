"""Demonstrations: the successful episodes of a trial written, with the field's cameras, as a LeRobotDataset."""
import numpy as np
import pytest

from physical_sandbox.errors import InputError
from physical_sandbox.sim import demos
from physical_sandbox.sim.trial import run_trial, trial_episodes
from sim_helpers import cell_assets


class FakeDataset:
    """Stands in for LeRobotDataset: keeps what it was given."""

    made = []

    def __init__(self, **kw):
        self.kw, self.frames, self.episodes, self.cleared, self.finalized = kw, [], [], 0, False
        FakeDataset.made.append(self)

    def add_frame(self, frame):
        self.frames.append(frame)

    def save_episode(self):
        self.episodes.append(self.frames)
        self.frames = []

    def clear_episode_buffer(self):
        self.cleared += 1
        self.frames = []

    def finalize(self):
        self.finalized = True


@pytest.fixture
def fake(monkeypatch):
    FakeDataset.made = []
    monkeypatch.setattr(demos, "_create_dataset", lambda **kw: FakeDataset(**kw))
    monkeypatch.setattr(demos, "_require_lerobot", lambda: None)
    # no way to draw here: a camera gives a grey picture of the asked size
    from physical_sandbox.sim.engines.mujoco import MujocoField
    monkeypatch.setattr(MujocoField, "render", lambda self, camera, hw: np.full((hw[0], hw[1], 3), 128, np.uint8))
    return FakeDataset


@pytest.mark.sim_assets
def test_only_the_successful_episodes_are_written_one_frame_per_step_with_every_camera(fake, tmp_path):
    cell_assets()
    writer = demos.DatasetWriter(tmp_path / "data", "cell", cameras={"ceiling": (48, 64), "wrist_right": (24, 32)})
    summary = run_trial("cell", "pose", episodes=2, seed=0, vary={"box-1": {"dy": [0.0, -1.5]}}, out=tmp_path / "t", dataset=writer)
    writer.close()
    assert summary["success"] == 1 and writer.kept == 1
    (data,) = fake.made
    assert data.finalized and len(data.episodes) == 1 and data.cleared == 0
    frames = data.episodes[0]
    line = trial_episodes(tmp_path / "t")[0]
    assert len(frames) == round(line["durationS"] * 30)
    first = frames[0]
    assert first["observation.state"].shape == (16,) and first["action"].dtype == np.float32 and first["task"] == "Pick up the cube."
    assert first["observation.images.ceiling"].shape == (48, 64, 3) and first["observation.images.wrist_right"].shape == (24, 32, 3)
    # the dataset is named and shaped by the field: the policy-side joint keys, 30 frames a second
    kw = data.kw
    assert kw["fps"] == 30 and kw["root"] == tmp_path / "data" and kw["robot_type"] == "openarm_bimanual"
    assert kw["features"]["action"]["names"][0] == "right_joint1.pos" and kw["features"]["action"]["shape"] == (16,)
    assert kw["features"]["observation.images.ceiling"] == {"dtype": "video", "shape": (48, 64, 3), "names": ["height", "width", "channels"]}
    assert "/" not in kw["repo_id"].split("/", 1)[1] and str(tmp_path) not in kw["repo_id"]


@pytest.mark.sim_assets
def test_every_camera_of_the_field_at_the_scenes_own_size_when_none_is_named(fake, tmp_path):
    cell_assets()
    writer = demos.DatasetWriter(tmp_path / "data", "cell")
    run_trial("cell", "pose", episodes=1, seed=0, vary={}, out=tmp_path / "t", dataset=writer)
    writer.close()
    features = fake.made[0].kw["features"]
    assert sorted(k.rsplit(".", 1)[1] for k in features if k.startswith("observation.images.")) == [
        "ceiling", "head_left", "head_right", "wrist_left", "wrist_right"]


def test_nothing_is_made_when_no_episode_succeeded_and_closing_twice_is_fine(fake, tmp_path):
    writer = demos.DatasetWriter(tmp_path / "data", "cell")
    writer.close()
    writer.close()
    assert fake.made == [] and writer.kept == 0


def test_a_folder_that_is_there_is_not_written_over(tmp_path):
    (tmp_path / "data").mkdir()
    with pytest.raises(InputError, match="already there"):
        demos.DatasetWriter(tmp_path / "data", "cell")


def test_lerobot_is_asked_for_before_any_episode_runs_and_the_reason_it_does_not_load_is_said(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def broken(name, *args, **kw):
        if name.startswith("lerobot"):
            raise ImportError("No module named 'torchcodec'")   # LeRobot is there, something it needs is not
        return real(name, *args, **kw)
    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(InputError) as e:
        demos.DatasetWriter(tmp_path / "data", "cell")   # at once: not after the first episode
    assert "physical-sandbox[lerobot]" in str(e.value) and "No module named 'torchcodec'" in str(e.value)
    assert "Python " in str(e.value)   # which Python this is: LeRobot needs 3.12 or newer


def test_without_lerobot_it_says_which_extra_to_install(tmp_path, monkeypatch):
    import builtins
    real = builtins.__import__

    def no_lerobot(name, *args, **kw):
        if name.startswith("lerobot"):
            raise ImportError(name)
        return real(name, *args, **kw)
    monkeypatch.setattr(builtins, "__import__", no_lerobot)
    with pytest.raises(InputError, match=r"physical-sandbox\[lerobot\]"):
        demos._create_dataset(repo_id="local/x", fps=30, features={}, root=tmp_path / "d", robot_type=None)

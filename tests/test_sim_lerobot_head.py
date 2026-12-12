"""The LeRobot head: a pretrained policy asked for joint targets. No policy is loaded here."""
import json

import numpy as np
import pytest

from physical_sandbox.sim.field import JointRow
from physical_sandbox.sim.heads.lerobot import LeRobotHead, policy_requirements


def test_the_policy_requirements_are_read_from_config_json_alone_without_the_weights(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"type": "act", "input_features": {
        "observation.state": {"type": "STATE", "shape": [16]},
        "observation.images.ceiling": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.wrist_right": {"type": "VISUAL", "shape": [3, 240, 320]}}}))
    need = policy_requirements(str(tmp_path))
    assert need.policy_type == "act" and need.state_dim == 16 and not need.needs_gpu
    assert need.cameras == {"ceiling": (480, 640), "wrist_right": (240, 320)} and need.joint_keys is None
    with pytest.raises(FileNotFoundError):
        policy_requirements(str(tmp_path / "none"))


def test_a_chunk_goes_to_the_policy_in_its_own_units_and_comes_back_in_the_scenes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    rows = [JointRow("a.pos", "ja", deg=True), JointRow("b.pos", "jb")]
    seen = {}

    class Policy:
        config = None

        def predict_action_chunk(self, obs):
            seen["state"] = obs["observation.state"]
            return torch.tensor([[[90.0, 0.5], [180.0, 1.0]]])
    head = LeRobotHead.__new__(LeRobotHead)
    head._install(Policy(), lambda obs: obs, lambda actions: actions, rows)
    out = head.chunk(np.array([np.pi, 0.25]), {})
    assert out.shape == (2, 2) and out[0] == pytest.approx([np.pi / 2, 0.5]) and out[1] == pytest.approx([np.pi, 1.0])
    assert seen["state"].flatten().tolist() == pytest.approx([180.0, 0.25])

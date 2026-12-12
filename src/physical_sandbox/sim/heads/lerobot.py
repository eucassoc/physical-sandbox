"""The LeRobot head: a pretrained LeRobot policy, loaded through LeRobot's own factory and asked for joint targets.

LeRobot, torch and huggingface_hub are imported only inside the functions that need them (the ``[lerobot]``
extra). ``policy_requirements`` reads ``config.json`` alone, never the weights.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..field import rows_to_policy, rows_to_scene

IMAGE_KEY = "observation.images."
STATE_KEY = "observation.state"
GPU_POLICIES = ("pi0", "pi05", "groot")
NEED = "a LeRobot policy needs LeRobot: pip install 'physical-sandbox[lerobot]' (Python 3.12 or newer)"


@dataclass
class Requirements:
    """What a policy needs of a field, from its config.json (and its dataset's info, when that can be found)."""

    cameras: dict  # camera name -> (height, width)
    state_dim: int
    joint_keys: list | None
    robot_type: str | None
    policy_type: str
    needs_gpu: bool


def pick_device(asked: str) -> str:
    """``auto`` is mps on Apple silicon, else cuda when there is a GPU, else cpu."""
    if asked != "auto":
        return asked
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_observation(state, images: dict) -> dict:
    """The batch LeRobot's processors expect: float32 state, CHW images in [0, 1], an empty task."""
    from lerobot.envs.utils import preprocess_observation

    obs = preprocess_observation({"pixels": images, "agent_pos": np.asarray(state, dtype=np.float32)})
    obs["task"] = [""]
    return obs


def _cameras(input_features: dict) -> dict:
    out = {}
    for key, feature in input_features.items():
        if key.startswith(IMAGE_KEY):
            shape = feature["shape"] if isinstance(feature, dict) else feature.shape
            out[key[len(IMAGE_KEY):]] = (int(shape[1]), int(shape[2]))
    return out


class LeRobotHead:
    """A pretrained LeRobot policy. Asked for a whole chunk when it can give one, else one step at a time."""

    plans_each_order = False  # a policy carries a pick on by itself; it is asked again as its chunks run out

    def __init__(self, path: str, field, device: str = "auto"):
        try:
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        except ImportError:
            raise ImportError(NEED) from None

        device = pick_device(device)
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = device
        policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).eval()
        pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=path,
                                             preprocessor_overrides={"device_processor": {"device": device}})
        self.device = device
        self._install(policy, pre, post, field.spec.joints)

    def _install(self, policy, pre, post, rows) -> None:
        """Take a loaded policy and its processors (where a test puts a stand-in)."""
        self.policy, self.preprocessor, self.postprocessor = policy, pre, post
        self.rows = list(rows)
        config = getattr(policy, "config", None)
        features = getattr(config, "input_features", None)
        self.cameras = _cameras(features) if features else {}
        self.state_names = None
        self.chunk_size = getattr(config, "n_action_steps", None)  # how many steps of a predicted chunk to use

    def begin(self, order: dict) -> None:
        pass

    def chunk(self, state, images: dict) -> np.ndarray:
        import torch

        state_policy = rows_to_policy(self.rows, state) if self.rows else np.asarray(state, dtype=np.float64)
        obs = self.preprocessor(make_observation(state_policy, images))
        with torch.inference_mode():
            actions = self.postprocessor(self._predict(obs))
        out = actions[0].detach().float().cpu().numpy().astype(np.float64)
        return np.vstack([rows_to_scene(self.rows, a) for a in out]) if self.rows else out

    def _predict(self, obs):
        """A chunk (1, n, joints) when the policy gives one, else one step as a chunk of one."""
        predict = getattr(self.policy, "predict_action_chunk", None)
        if predict is not None:
            try:
                return predict(obs)[:, :self.chunk_size]
            except NotImplementedError:
                pass
        actions = self.policy.select_action(obs)
        if actions.dim() == 1:
            return actions.reshape(1, 1, -1)
        return actions.unsqueeze(1) if actions.dim() == 2 else actions

    def reset(self) -> None:
        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset()


def _read_json(path: str, filename: str, repo_type: str | None = None) -> dict:
    """``filename`` from a folder, or from the Hub (cached after the first time)."""
    folder = Path(path).expanduser()
    if folder.is_dir():
        return json.loads((folder / filename).read_text(encoding="utf-8"))
    if folder.is_absolute() or path.startswith((".", "~")) or path.count("/") != 1:
        raise FileNotFoundError(f"no policy folder {path}")
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(path, filename, repo_type=repo_type)).read_text(encoding="utf-8"))


def _dataset_names(path: str) -> tuple:
    """The training dataset's state names and robot type; (None, None) when they cannot be found."""
    try:
        repo_id = _read_json(path, "train_config.json")["dataset"]["repo_id"]
        info = _read_json(repo_id, "meta/info.json", repo_type="dataset")
        names = info["features"][STATE_KEY].get("names")
        return (list(names) if names is not None else None), info.get("robot_type")
    except Exception:  # noqa: BLE001 - a missing file, no network, another layout: not known, not an error
        return None, None


def policy_requirements(path: str) -> Requirements:
    """What the policy at ``path`` (a folder or a Hub id) needs, from config.json alone."""
    cfg = _read_json(path, "config.json")
    features = cfg.get("input_features", {})
    joint_keys, robot_type = _dataset_names(path)
    return Requirements(cameras=_cameras(features), state_dim=int(features[STATE_KEY]["shape"][0]), joint_keys=joint_keys,
                        robot_type=robot_type, policy_type=cfg["type"], needs_gpu=cfg["type"] in GPU_POLICIES)

"""Heads: what looks at a field and answers with joint targets."""
from __future__ import annotations


def make_head(name: str, field, device: str = "auto", pace: float = 1.0):
    """``pose`` is the fixed-pose head. Anything else is a LeRobot policy (a Hub id or a folder), with the
    ``[lerobot]`` extra."""
    if name == "pose":
        from .pose import PoseHead
        return PoseHead(field, pace)
    if name.split(":", 1)[0] in ("onnx", "remote", "robomimic"):
        raise ValueError(f"the head {name!r} is not included in this build (pose, or a LeRobot policy)")
    from .lerobot import LeRobotHead
    return LeRobotHead(name, field, device)

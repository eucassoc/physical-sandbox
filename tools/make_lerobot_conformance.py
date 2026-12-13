"""Write tests/conformance/lerobot-map.json: LeRobot dataset values turned into joint angles by
``physical_sandbox.lerobot.map_joints``, for the stage's page (JavaScript) to be checked against.

    python tools/make_lerobot_conformance.py            # write
    python tools/make_lerobot_conformance.py --check    # exit 1 when the file is not what this writes

The limits are the SO-101's as the public catalog's bundle.json gives them (2026-12-13).
"""
import json
import sys
from pathlib import Path

import numpy as np

from physical_sandbox.lerobot import JOINT_MAP, map_joints

OUT = Path(__file__).parent.parent / "tests" / "conformance" / "lerobot-map.json"
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LIMITS = {"shoulder_pan": [-1.91986, 1.91986], "shoulder_lift": [-1.74533, 1.74533], "elbow_flex": [-1.69, 1.69],
          "wrist_flex": [-1.65806, 1.65806], "wrist_roll": [-2.74385, 2.84121], "gripper": [-0.174533, 1.74533]}
# Rows as a dataset has them: the first is a real first row of a public SO-101 dataset, then the ends and beyond
VALUES = [
    [-2.5948104858398438, -98.49246215820312, 99.0138931274414, 73.37854766845703, -61.56288146972656, 1.4093959331512451],
    [-100, -100, -100, -100, -100, 0], [100, 100, 100, 100, 100, 100], [0, 0, 0, 0, 0, 50],
    [12.5, -37.25, 64.125, -80.5, 99.999, 0.001], [-120, 130, 0.5, -0.5, 250, -10],
]


def text() -> str:
    out = map_joints(np.array(VALUES, float), NAMES, [LIMITS[n] for n in NAMES])
    return json.dumps({
        "format": "physical-sandbox.lerobot-map-conformance/1", "names": NAMES, "limits": LIMITS,
        "map": {n: list(JOINT_MAP[n]) for n in NAMES}, "values": VALUES, "expect": [[float(v) for v in row] for row in out],
    }, indent=1) + "\n"


def main(argv) -> int:
    new = text()
    if "--check" in argv:
        same = OUT.is_file() and OUT.read_text(encoding="utf-8") == new
        print("same" if same else f"{OUT} is not what this writes")
        return 0 if same else 1
    OUT.write_text(new, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

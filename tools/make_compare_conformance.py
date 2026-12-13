"""Write tests/conformance/compare.json: two motions of one robot, its drawing (bundle.json), and the numbers
``physical_sandbox.comparison.compare`` gives for them.

    python tools/make_compare_conformance.py            # write
    python tools/make_compare_conformance.py --check    # exit 1 when the file is not what this writes

The file is what the JavaScript compare of the stage's page is checked against, so that the page and the
``psbx compare`` command give the same numbers. The robot is the small test arm (tests/fixtures/arm4); its
bundle.json is made by ``make_bundle``, as for any machine folder. ``two_arm`` holds the same for the small
two-arm robot (tests/fixtures/arm2x, whose profile names its two chains): there the numbers have each arm's
own tool-tip gap (``expect.chains``) too.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from physical_sandbox.bundle import make_bundle
from physical_sandbox.comparison import compare
from physical_sandbox.machine import load_machine
from physical_sandbox.motion import motion_from_numpy
from physical_sandbox.scene import PlacedMachine, Scene
from physical_sandbox.site import Site

ROOT = Path(__file__).parent.parent
URDF = ROOT / "tests" / "fixtures" / "arm4" / "arm4.urdf"
OUT = ROOT / "tests" / "conformance" / "compare.json"
FORMAT = "physical-sandbox.compare-conformance/1"


def _wave(t, *, amp, period, phase=0.0, mid=0.0):
    return mid + amp * np.sin(2 * math.pi * t / period + phase)


def _motion(seconds: float, fps: float, *, shift=0.0, scale=1.0, grip=(0.2, 1.2), closes=(0.35, 0.75)):
    """A reach and two grasps: the arm swings out and back while the gripper closes at ``closes`` (shares of the
    motion) from ``grip[1]`` to ``grip[0]``."""
    n = int(round(seconds * fps)) + 1
    t = np.arange(n) / fps
    u = t / seconds
    pan = _wave(t, amp=0.8 * scale, period=seconds, phase=shift)
    lift = _wave(t, amp=0.5, period=seconds / 2, phase=0.4 + shift, mid=0.3)
    roll = _wave(t, amp=1.1 * scale, period=seconds * 1.5, phase=-0.2)
    gripper = np.full(n, grip[1])
    for at in closes:  # closed for a tenth of the motion after each
        gripper[(u >= at) & (u < at + 0.1)] = grip[0]
    return t, np.stack([pan, lift, roll, gripper], axis=1)


def cases() -> list:
    machine = load_machine(URDF)
    names = list(machine.joint_names)
    with tempfile.TemporaryDirectory() as tmp:
        made = make_bundle(URDF, product={"displayName": {"en": "Test arm"}}, profile=None, name="arm4", out_dir=Path(tmp))
        bundle = json.loads(made.bundle_path.read_text(encoding="utf-8"))
        bundle["version"] = "conformance"  # make_bundle stamps the time it ran: not something to compare
    out = []
    specs = [
        ("the same reach, the second a little later and wider", dict(seconds=4.0, fps=30), dict(seconds=4.0, fps=30, shift=0.15, scale=1.1), {}, (0.0, 0.0, 0.0)),
        ("the second is longer and sampled slower", dict(seconds=3.0, fps=30), dict(seconds=4.2, fps=10, shift=-0.1), {}, (0.4, -0.2, 0.7)),
        ("the same motion twice", dict(seconds=2.0, fps=30), dict(seconds=2.0, fps=30), {}, (0.0, 0.0, 0.0)),
        ("a gripper that hardly moves", dict(seconds=2.0, fps=30, grip=(0.50, 0.52)), dict(seconds=2.0, fps=30, grip=(0.50, 0.52), shift=0.2), {}, (0.0, 0.0, 0.0)),
        ("a grasp threshold given, a coarse step", dict(seconds=3.0, fps=30), dict(seconds=3.0, fps=30, closes=(0.4, 0.8), shift=0.05), dict(step_s=0.1, grip_threshold=0.6), (1.0, 2.0, -1.2)),
        ("one grasp against two", dict(seconds=3.0, fps=30, closes=(0.5,)), dict(seconds=3.0, fps=30, scale=0.9), {}, (0.0, 0.0, 0.0)),
        ("a very short motion", dict(seconds=0.05, fps=30), dict(seconds=0.1, fps=30), {}, (0.0, 0.0, 0.0)),
    ]
    for name, a_spec, b_spec, options, (x, y, yaw) in specs:
        scene = Scene(Site(id="conformance", cameras={}), {"arm4": PlacedMachine(machine, str(URDF), x, y, yaw)})
        ta, qa = _motion(**a_spec)
        tb, qb = _motion(**b_spec)
        a = motion_from_numpy(qa, t=ta, joint_names=names, machine="arm4", label="a")
        b = motion_from_numpy(qb, t=tb, joint_names=names, machine="arm4", label="b")
        result = compare(scene, a, b, **options).to_dict()
        # Where the tool is at a few times of A, in the site frame: the forward kinematics on its own
        probe = [float(v) for v in np.linspace(0, ta[-1], 5)]
        tips = [[float(c) for c in (scene.machines["arm4"].base_transform() @ np.append(machine.fk(a.at(s)), 1.0))[:3]] for s in probe]
        out.append({
            "name": name, "placed": {"x": x, "y": y, "yaw": yaw}, "options": options,
            "a": {"t": [float(v) for v in ta], "joints": {n: [float(v) for v in qa[:, j]] for j, n in enumerate(names)}},
            "b": {"t": [float(v) for v in tb], "joints": {n: [float(v) for v in qb[:, j]] for j, n in enumerate(names)}},
            "tool": {"link": machine.tool_link, "at_s": probe, "position": tips},
            "expect": result,
        })
    return [{"bundle": bundle, "limits": {n: [float(lo), float(hi)] for n, (lo, hi) in zip(names, machine.limits)}, "cases": out}]


TWO_ARM = ROOT / "tests" / "fixtures" / "arm2x" / "arm2x.urdf"


def _two_arm_motion(names, seconds: float, fps: float, *, left=1.0, right=1.0, shift=0.0):
    """Both arms reach out and back; ``left`` and ``right`` scale how far each one's shoulder swings."""
    n = int(round(seconds * fps)) + 1
    t = np.arange(n) / fps
    columns = {
        "left_shoulder": _wave(t, amp=0.7 * left, period=seconds, phase=shift),
        "left_elbow": _wave(t, amp=0.5, period=seconds / 2, phase=0.3 + shift, mid=0.2),
        "right_shoulder": _wave(t, amp=0.6 * right, period=seconds, phase=-0.2),
        "right_elbow": _wave(t, amp=0.4, period=seconds / 1.5, phase=0.1, mid=-0.3),
    }
    return t, np.stack([columns[name] for name in names], axis=1)


def two_arm_cases() -> dict:
    machine = load_machine(TWO_ARM)
    names = list(machine.joint_names)
    profile = json.loads((TWO_ARM.parent / "profile.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        made = make_bundle(TWO_ARM, product={"displayName": {"en": "Test two-arm robot"}}, profile=profile, name="arm2x", out_dir=Path(tmp))
        bundle = json.loads(made.bundle_path.read_text(encoding="utf-8"))
        bundle["version"] = "conformance"
    specs = [
        ("only the left arm differs", dict(seconds=3.0, fps=30), dict(seconds=3.0, fps=30, left=1.4, shift=0.15), {}, (0.0, 0.0, 0.0)),
        ("both arms differ, the second motion longer and sampled slower", dict(seconds=2.0, fps=30), dict(seconds=2.8, fps=10, left=0.8, right=1.3, shift=0.2), {}, (0.4, -0.2, 0.7)),
        ("the same motion twice, a coarse step", dict(seconds=2.0, fps=30), dict(seconds=2.0, fps=30), dict(step_s=0.1), (1.0, 2.0, -1.2)),
    ]
    out = []
    for name, a_spec, b_spec, options, (x, y, yaw) in specs:
        placed = PlacedMachine(machine, str(TWO_ARM), x, y, yaw)
        scene = Scene(Site(id="conformance", cameras={}), {"arm2x": placed})
        ta, qa = _two_arm_motion(names, **a_spec)
        tb, qb = _two_arm_motion(names, **b_spec)
        a = motion_from_numpy(qa, t=ta, joint_names=names, machine="arm2x", label="a")
        b = motion_from_numpy(qb, t=tb, joint_names=names, machine="arm2x", label="b")
        probe = [float(v) for v in np.linspace(0, ta[-1], 5)]
        at = lambda link: [[float(c) for c in (placed.base_transform() @ np.append(machine.tip(a.at(s), link), 1.0))[:3]] for s in probe]  # noqa: E731
        out.append({
            "name": name, "placed": {"x": x, "y": y, "yaw": yaw}, "options": options,
            "a": {"t": [float(v) for v in ta], "joints": {n: [float(v) for v in qa[:, j]] for j, n in enumerate(names)}},
            "b": {"t": [float(v) for v in tb], "joints": {n: [float(v) for v in qb[:, j]] for j, n in enumerate(names)}},
            "tool": {"link": machine.tool_link, "at_s": probe, "position": at(machine.tool_link)},
            "tips": {c["name"]: {"link": c["tip_link"], "at_s": probe, "position": at(c["tip_link"])} for c in machine.chains},
            "expect": compare(scene, a, b, **options).to_dict(),
        })
    return {"robot": "tests/fixtures/arm2x", "bundle": bundle,
            "limits": {n: [float(lo), float(hi)] for n, (lo, hi) in zip(names, machine.limits)}, "cases": out}


def text() -> str:
    (robot,) = cases()
    return json.dumps({"format": FORMAT, "robot": "tests/fixtures/arm4", **robot, "two_arm": two_arm_cases()},
                      ensure_ascii=False, separators=(",", ":")) + "\n"


def main(argv) -> int:
    new = text()
    if "--check" in argv:
        same = OUT.is_file() and OUT.read_text(encoding="utf-8") == new
        print("same" if same else f"{OUT} is not what this writes")
        return 0 if same else 1
    OUT.write_text(new, encoding="utf-8")
    print(f"wrote {OUT} ({len(new)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

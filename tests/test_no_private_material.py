"""A guard: nothing private, nothing of the author's computer and no mesh ships in the package."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src" / "physical_sandbox"
TEXT = {".py", ".json", ".html", ".js", ".md", ".txt", ".toml", ".cfg", ""}
# joined so that this file does not name them either
PRIVATE = ["/Us" + "ers/", "~/wo" + "rk", "desk" + "-site", "PS_" + "ROOT", "physical-sandbox" + "-proto", "eucassoc/ps" + "-sim",
           "lerobot-env-physical" + "-sandbox", "lerobot-robot" + "-mqtt", "claude.ai/" + "code", "Claude-" + "Session",
           "@gm" + "ail", "joearts" + "ea/"]


def _texts():
    for path in sorted(SRC.rglob("*")):
        if path.is_file() and "vendor" not in path.parts and "__pycache__" not in path.parts and path.suffix in TEXT:
            yield path, path.read_text(encoding="utf-8", errors="replace")


def test_nothing_under_src_names_a_home_folder_a_private_repository_a_session_url_or_a_personal_address():
    found = [(str(path.relative_to(ROOT)), word) for path, text in _texts() for word in PRIVATE if word in text]
    assert found == []


def test_no_private_field_ships():
    names = [p.name for p in (SRC / "sim").rglob("*")]
    assert not [n for n in names if n in ("desk.json", "real.example.json") or "newton" in n]


def test_no_mesh_or_scene_file_ships():
    assert [str(p.relative_to(ROOT)) for p in SRC.rglob("*") if p.suffix.lower() in (".stl", ".obj", ".mtl", ".xml")] == []


def test_importing_the_sim_package_loads_neither_mujoco_paho_lerobot_nor_torch():
    code = ("import physical_sandbox.sim, physical_sandbox.sim.field, sys, json; "
            "print(json.dumps([m for m in ('mujoco', 'paho', 'lerobot', 'torch') if m in sys.modules]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == []


def test_the_notice_names_every_upstream_the_asset_list_names():
    notice = (ROOT / "NOTICE").read_text()
    for path in (SRC / "sim" / "fields").glob("*-assets.json"):
        listed = json.loads(path.read_text())
        owner_repo = "/".join(listed["source"].split("/")[3:5])
        assert owner_repo in notice and listed["commit"] in notice, path.name

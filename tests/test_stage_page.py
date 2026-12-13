"""The stage's page: the Node-RED pane's built page, copied here with where it came from."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
PAGE = ROOT / "src" / "physical_sandbox" / "stage_page"


def test_the_page_is_here_whole_as_its_source_file_says():
    source = json.loads((PAGE / "SOURCE.json").read_text())
    assert source["repository"] == "https://github.com/eucassoc/node-red-contrib-physical-sandbox" and len(source["commit"]) == 40
    assert sorted(source["files"]) == ["draco/draco_decoder.js", "draco/draco_decoder.wasm", "draco/draco_wasm_wrapper.js", "index.html", "main.js"]
    for name, sha in source["files"].items():
        assert hashlib.sha256((PAGE / name).read_bytes()).hexdigest() == sha, name


def test_the_licences_of_what_the_page_bundles_come_with_it_and_the_notice_says_so():
    text = (PAGE / "THIRD_PARTY_LICENSES").read_text()
    assert "three.js" in text and "MIT License" in text
    notice = (ROOT / "NOTICE").read_text()
    assert "stage_page" in notice and "node-red-contrib-physical-sandbox" in notice


def test_the_page_ships_in_the_package():
    import tomllib
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    assert set(data["physical_sandbox.stage_page"]) >= {"index.html", "main.js", "draco/*", "SOURCE.json", "THIRD_PARTY_LICENSES"}

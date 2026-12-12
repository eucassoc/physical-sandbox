"""The cell's scene and meshes: downloaded on first use from a fixed commit, checked by sha256, kept in the cache."""
import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from physical_sandbox.sim import assets
from physical_sandbox.sim.assets import AssetError, asset_list, ensure_assets


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    """A small stand-in for the upstream repository, and an asset list that names it."""
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    files = {"cell/demo.xml": b"<mujoco/>", "assets/visual/a.stl": b"solid a" * 100, "LICENSE": b"Apache"}
    served, state = dict(files), {"cut": None, "hits": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["hits"] += 1
            name = self.path.split("/files/", 1)[-1]
            body = served.get(name)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: len(body) // 2] if state["cut"] == name else body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/files/"
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    listed = {"format": "physical-sandbox.sim-assets/1", "name": "tiny", "source": base, "commit": "abc123",
              "origin": "a test", "license": "Apache-2.0",
              "license_file": {"url": base + "LICENSE", "bytes": 6, "sha256": sha(files["LICENSE"])},
              "files": [{"path": p, "bytes": len(b), "sha256": sha(b)} for p, b in files.items() if p != "LICENSE"]}
    monkeypatch.setattr(assets, "asset_list", lambda name: listed)
    yield {"served": served, "state": state, "cache": tmp_path / "cache", "listed": listed}
    server.shutdown()


def test_assets_are_downloaded_once_checked_by_sha256_and_kept_under_the_cache_folder(upstream):
    folder = ensure_assets("tiny")
    assert folder == upstream["cache"] / "sim" / "tiny" / "abc123"
    assert (folder / "cell" / "demo.xml").read_bytes() == b"<mujoco/>" and (folder / "assets" / "visual" / "a.stl").is_file()
    hits = upstream["state"]["hits"]
    assert ensure_assets("tiny") == folder and upstream["state"]["hits"] == hits   # the network is not used again


def test_the_kept_folder_has_the_mesh_licence_and_a_source_file_naming_the_commit(upstream):
    folder = ensure_assets("tiny")
    assert (folder / "MESH_LICENSE").read_bytes() == b"Apache"
    source = json.loads((folder / "SOURCE.json").read_text())
    assert source["commit"] == "abc123" and source["license"] == "Apache-2.0" and source["origin"] == "a test" and "fetched" in source


def test_a_file_whose_sha256_does_not_match_is_refused_named_and_nothing_is_kept(upstream):
    upstream["served"]["assets/visual/a.stl"] = b"solid b" * 100
    with pytest.raises(AssetError, match="assets/visual/a.stl"):
        ensure_assets("tiny")
    assert not (upstream["cache"] / "sim" / "tiny" / "abc123").exists()


def test_a_cut_off_download_leaves_no_folder_that_looks_complete(upstream):
    upstream["state"]["cut"] = "cell/demo.xml"
    with pytest.raises(AssetError, match="cell/demo.xml"):
        ensure_assets("tiny")
    assert not (upstream["cache"] / "sim" / "tiny" / "abc123").exists()
    upstream["state"]["cut"] = None
    assert (ensure_assets("tiny") / "cell" / "demo.xml").is_file()   # the next try is whole


def test_a_file_that_is_not_there_says_which_and_that_the_network_is_needed_once(upstream):
    del upstream["served"]["cell/demo.xml"]
    with pytest.raises(AssetError, match="cell/demo.xml"):
        ensure_assets("tiny")


def test_the_list_of_the_cell_has_85_files_of_about_21_megabytes_and_safe_paths():
    listed = asset_list("openarm")
    assert listed["format"] == "physical-sandbox.sim-assets/1" and len(listed["files"]) == 85
    assert sum(f["bytes"] for f in listed["files"]) == 21682468
    assert all(len(f["sha256"]) == 64 and not f["path"].startswith("/") and ".." not in f["path"] for f in listed["files"])
    assert "cell/demo.xml" in [f["path"] for f in listed["files"]] and len(listed["commit"]) == 40
    with pytest.raises(AssetError, match="nothing"):
        asset_list("nothing")


@pytest.mark.sim_assets
def test_the_real_upstream_files_match_the_list():
    if os.environ.get("PSBX_SIM_FETCH") != "1":
        pytest.skip("set PSBX_SIM_FETCH=1 to download the cell's assets (about 21 MB)")
    folder = ensure_assets("openarm")
    assert (folder / "cell" / "demo.xml").is_file() and len([p for p in Path(folder).rglob("*") if p.is_file()]) == 87

"""Where the running stage is, for psbx's MCP server (another process): ``psbx stage`` writes its address (with its
token) and its pid to ``stage.json`` in the cache folder, readable by this user only, and takes it away when it ends."""
import json
import os
import stat
import sys

import pytest

from physical_sandbox.hub import whereabouts

JPEG = bytes.fromhex("ffd8ffe000104a46494600010100000100010000ffd9")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_the_file_is_written_for_this_user_only_read_back_and_taken_away(cache):
    assert whereabouts.read() is None
    whereabouts.write("http://127.0.0.1:5000/", "/w", "agent-key")
    file = cache / "stage.json"
    if sys.platform != "win32":
        assert stat.S_IMODE(file.stat().st_mode) == 0o600
    kept = json.loads(file.read_text())
    assert kept == {**kept, "url": "http://127.0.0.1:5000/", "pid": os.getpid(), "work": "/w", "agentKey": "agent-key"}
    assert whereabouts.read()["agentKey"] == "agent-key"
    whereabouts.remove()
    assert not file.exists() and whereabouts.read() is None


def test_another_stage_s_file_is_left_alone_and_one_of_a_stage_that_is_gone_is_not_read(cache):
    cache.mkdir(parents=True)
    other = {"url": "http://127.0.0.1:1/", "pid": os.getpid() + 100000, "work": "/w", "agentKey": "k"}
    (cache / "stage.json").write_text(json.dumps(other))
    whereabouts.remove()                       # not this process's: it stays
    assert (cache / "stage.json").is_file()
    assert whereabouts.read() is None          # its process is gone
    for bad in ("", "[]", '{"url": 5, "pid": 1, "agentKey": "k"}', '{"url": "ftp://x/", "pid": 1, "agentKey": "k"}',
                '{"url": "http://127.0.0.1:1/", "pid": 1}'):
        (cache / "stage.json").write_text(bad)
        assert whereabouts.read() is None, bad


def test_the_stage_command_writes_where_it_is_while_it_serves_and_takes_it_away_after(tmp_path, cache, monkeypatch):
    import webbrowser

    from physical_sandbox.cli import main
    from physical_sandbox.hub.app import StageApp
    seen = []

    def serve(self):
        seen.append((json.loads((cache / "stage.json").read_text()), self.server, self.hub.work))
        raise KeyboardInterrupt

    monkeypatch.setattr(webbrowser, "open", lambda url: None)
    monkeypatch.setattr(StageApp, "serve_forever", serve)
    assert main(["stage", "--dir", str(tmp_path / "w"), "--no-browser"]) == 0
    (kept, server, work), = seen
    # the address without the page's token, and the agent's own key: never the page's token
    assert kept["url"] == f"{server.origin}/" and kept["agentKey"] == server.agent_key and kept["pid"] == os.getpid() and kept["work"] == work
    assert server.token not in json.dumps(kept)
    assert not (cache / "stage.json").exists()

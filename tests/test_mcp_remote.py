"""The remote MCP (``psbx mcp --remote``): numbers and JSON in, numbers out; no photo, no path, nothing kept."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from physical_sandbox.fit_screen import floor_grid  # noqa: E402
from physical_sandbox.mcp import remote  # noqa: E402

W, H = 2020, 1108
EDGES = [3.5, 6.8]
F, RVEC, TVEC = 900, (1.9, 0.15, -0.1), (-1.5, 0.8, 9.0)
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], float)


def project(points):
    px, _ = cv2.projectPoints(np.array(points, float), np.array(RVEC, float), np.array(TVEC, float), K, None)
    return px.reshape(-1, 2)


CORNERS = [{"u": float(u), "v": float(v)} for u, v in project([[0, 0, 0], [3.5, 0, 0], [3.5, 6.8, 0], [0, 6.8, 0]])]

TASK = "physical-sandbox.task/1"
RECORD = {"schemaVersion": 3, "equipment": {"devices": [{"id": "ra", "product": "p"}, {"id": "rb", "product": "p"}]},
          "names": {"a": "ra", "b": "rb"},
          "traces": [{"deviceId": "ra", "samples": [{"t": 0, "position": [0, 0, 0]}]},
                     {"deviceId": "rb", "samples": [{"t": 0, "position": [3, 0, 0]}, {"t": 1, "position": [0.9, 0, 0]}]}]}
RULES = {"format": TASK, "always": [{"id": "gap", "distance": {"a": "a", "b": "b", "minM": 2}}]}
ONE = {"lengthM": 1, "widthM": 1, "heightM": 1}


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, 90))


def call(name, args):
    async def go():
        async with Client(remote.build()) as client:
            return await client.call_tool(name, args)
    return run(go())


def answer(name, args):
    result = call(name, args)
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


# ---- what is served ----

def test_only_the_numeric_tools_are_served_with_no_screen_and_no_resource():
    async def go():
        async with Client(remote.build()) as client:
            tools = [t.model_dump(by_alias=True) for t in (await client.list_tools()).tools]
            resources = (await client.list_resources()).resources
            return tools, resources
    tools, resources = run(go())
    assert {t["name"] for t in tools} == {"ps_floor_solve", "ps_floor_points", "ps_task_check", "ps_catalog_search"}
    assert resources == []
    for t in tools:
        assert "ui" not in (t.get("_meta") or {}), t["name"]


def test_no_tool_takes_a_path_or_a_picture():
    async def go():
        async with Client(remote.build()) as client:
            return [t.model_dump(by_alias=True) for t in (await client.list_tools()).tools]
    for t in run(go()):
        for prop in t["inputSchema"].get("properties", {}):
            assert not any(word in prop.lower() for word in remote.PATHLIKE), (t["name"], prop)


def test_the_remote_server_loads_neither_the_local_server_nor_the_cut_out_nor_the_stage():
    code = ("import sys, physical_sandbox.mcp.remote as r; r.build();"
            "bad = [m for m in ('physical_sandbox.mcp.server', 'physical_sandbox.mcp.stage_tools', 'physical_sandbox.objects',"
            " 'physical_sandbox.hub', 'physical_sandbox.push', 'ultralytics') if m in sys.modules]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# ---- the floor ----

def test_floor_solve_answers_what_the_local_screen_draws():
    assert answer("ps_floor_solve", {"width": W, "height": H, "corners": CORNERS, "edgesM": EDGES}) == \
        json.loads(json.dumps(floor_grid(W, H, CORNERS, EDGES)))


def test_floor_solve_refuses_a_size_that_is_no_picture_size():
    out = answer("ps_floor_solve", {"width": 0, "height": H, "corners": CORNERS, "edgesM": EDGES})
    assert out["ok"] is False and out["reason"].startswith("bad-input")


def test_floor_points_put_pixels_on_the_floor_in_metres():
    want = {"corner-3": (3.5, 6.8), "box-foot": (1.2, 2.5), "door": (3.0, 0.4)}
    px = project([[x, y, 0] for x, y in want.values()])
    points = [{"name": n, "u": float(u), "v": float(v)} for n, (u, v) in zip(want, px)]
    out = answer("ps_floor_points", {"width": W, "height": H, "corners": CORNERS, "edgesM": EDGES, "points": points})
    assert out["ok"] and not out["mirrored"] and out["residualPx"] < 0.5
    got = {p["name"]: p["xyM"] for p in out["points"]}
    for name, (x, y) in want.items():
        assert got[name] == pytest.approx([x, y], abs=0.01), name
    assert out["cornersM"] == [[0, 0], [3.5, 0], [3.5, 6.8], [0, 6.8]]


def test_floor_points_says_null_above_the_horizon_and_refuses_bad_points():
    sky = {"name": "sky", "u": W / 2, "v": -5000}
    out = answer("ps_floor_points", {"width": W, "height": H, "corners": CORNERS, "edgesM": EDGES, "points": [sky]})
    assert out["ok"] and out["points"][0]["xyM"] is None
    bad = answer("ps_floor_points", {"width": W, "height": H, "corners": CORNERS, "edgesM": EDGES,
                                     "points": [{"name": "x", "u": "1"}]})
    assert bad["ok"] is False and bad["reason"].startswith("bad-input")
    many = [{"u": 1, "v": 1}] * (remote.MAX_POINTS + 1)
    assert answer("ps_floor_points", {"width": W, "height": H, "corners": CORNERS, "edgesM": EDGES,
                                      "points": many})["ok"] is False


# ---- the task rules ----

def test_task_check_takes_the_rules_and_the_record_as_json():
    out = answer("ps_task_check", {"rules": RULES, "record": RECORD})
    assert out["verdict"] == "fail" and out["rules"] == [
        {"id": "gap", "verdict": "fail", "frame": 1, "t": 1.0, "reason": "distanceBelow",
         "values": {"a": "a", "b": "b", "m": 0.9, "minM": 2}}]
    hit = {"format": TASK, "always": [{"id": "clear", "noHit": {"robot": "b", "with": ["robot"]}}]}
    assert answer("ps_task_check", {"rules": hit, "record": RECORD, "sizes": {"a": ONE, "b": ONE}})["rules"][0][
        "reason"] == "hitRobot"
    assert answer("ps_task_check", {"rules": RULES}) == {"format": "physical-sandbox.task-result/1", "verdict": "valid",
                                                         "rules": ["gap"]}


def test_task_check_uses_only_the_sizes_given_never_a_pulled_machines():
    hit = {"format": TASK, "always": [{"id": "clear", "noHit": {"robot": "b", "with": ["robot"]}}]}
    out = answer("ps_task_check", {"rules": hit, "record": RECORD})
    assert out["verdict"] == "unknown" and out["rules"][0]["reason"] == "sizeNotGiven"


def test_task_check_never_reads_a_path_given_in_place_of_the_json(tmp_path):
    rules_file = tmp_path / "gap.task.json"
    rules_file.write_text(json.dumps(RULES))
    record_file = tmp_path / "run.record.json"
    record_file.write_text(json.dumps(RECORD))
    # over MCP the schema takes objects only
    assert call("ps_task_check", {"rules": str(rules_file)}).is_error
    assert call("ps_task_check", {"rules": RULES, "record": str(record_file)}).is_error
    # and the function itself refuses a string rather than reading it
    assert json.loads(remote.ps_task_check(str(rules_file))) == {"error": {"pointer": "/", "reason": "noRules"}}
    assert json.loads(remote.ps_task_check(RULES, str(record_file)))["error"]["pointer"] == "/record"


def test_a_broken_rule_comes_back_with_its_pointer():
    bad = {"format": TASK, "always": [{"id": "gap", "distance": {"a": "a", "b": "b", "minM": "2"}}]}
    assert answer("ps_task_check", {"rules": bad, "record": RECORD}) == {
        "error": {"pointer": "/always/0/distance/minM", "reason": "badNumber"}}


# ---- the catalog ----

def test_catalog_search_never_sends_a_token_kept_on_the_server(catalog_server, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PS_CATALOG_URL", catalog_server.url)
    kept = tmp_path / ".config" / "physical-sandbox" / "ps-com-token.json"
    kept.parent.mkdir(parents=True)
    expires = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    kept.write_text(json.dumps({"base": catalog_server.url, "token": "tok-1", "expiresAt": expires}))
    from physical_sandbox.push import kept_token
    assert kept_token(catalog_server.url) == "tok-1"  # the local tools would send it

    out = answer("ps_catalog_search", {"q": "mini"})
    assert [i["name"] for i in out["items"]] == ["mini"]
    assert "Authorization" not in catalog_server.headers[-1]


def test_catalog_search_offline_is_said_without_the_address(monkeypatch):
    monkeypatch.setenv("PS_CATALOG_URL", "http://127.0.0.1:9")
    assert answer("ps_catalog_search", {"q": "x"}) == {"ok": False, "reason": "catalog-unreachable"}


# ---- nothing reaches a log ----

def test_a_failure_is_answered_by_its_kind_and_logs_nothing_of_the_input(monkeypatch, caplog):
    def broken(*a, **k):
        raise ValueError("SECRET-ROOM-4471 at 1.2, 3.4")
    monkeypatch.setattr("physical_sandbox.task.check", broken)
    with caplog.at_level("DEBUG"):
        out = answer("ps_task_check", {"rules": RULES, "record": RECORD})
    assert out == {"error": {"pointer": "/record", "reason": "unreadable", "kind": "ValueError"}}
    assert "SECRET" not in caplog.text


# ---- over HTTP, as it is served ----

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_served_over_http_stateless_and_keeps_nothing(tmp_path):
    port = _free_port()
    cache = tmp_path / "cache"
    env = {**os.environ, "PS_CACHE_DIR": str(cache), "HOME": str(tmp_path)}
    proc = subprocess.Popen([sys.executable, "-m", "physical_sandbox.cli", "mcp", "--remote", "--port", str(port)],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.2)
        else:
            pytest.fail("the remote server did not start")

        secret = {**RECORD, "names": {"SECRET-ROOM-4471": "ra", "b": "rb"}}

        async def go():
            async with Client(f"http://127.0.0.1:{port}/mcp") as client:
                names = {t.name for t in (await client.list_tools()).tools}
                checked = await client.call_tool("ps_task_check", {"rules": RULES, "record": RECORD})
                await client.call_tool("ps_task_check", {"rules": {"format": "nope"}, "record": secret})
                await client.call_tool("ps_floor_points", {"width": W, "height": H, "corners": CORNERS,
                                                           "edgesM": EDGES, "points": [{"name": "SECRET-ROOM-4471"}]})
                return names, json.loads(checked.content[0].text)
        names, checked = run(go())
        assert "ps_fit_floor" not in names and "ps_task_check" in names
        assert checked["verdict"] == "fail"
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=10)
    assert "SECRET" not in err
    assert not cache.exists() or not any(cache.rglob("*"))
    assert not (tmp_path / ".config").exists()


def test_psbx_mcp_remote_passes_its_options_on(monkeypatch):
    from physical_sandbox import cli

    got = []
    monkeypatch.setattr(remote, "main", lambda argv: got.append(argv))
    assert cli.main(["mcp", "--remote", "--host", "0.0.0.0", "--port", "9100",
                     "--allowed-host", "mcp.example.com"]) == 0
    assert got == [["--host", "0.0.0.0", "--port", "9100", "--path", "/mcp", "--allowed-host", "mcp.example.com"]]

"""The MCP tool ``ps_task_check``: a recording checked against task rules, for an agent that writes both."""
import json

import pytest

pytest.importorskip("mcp")

from test_mcp_site import run, started, text  # noqa: E402

F = "physical-sandbox.task/1"
RECORD = {"schemaVersion": 3, "equipment": {"devices": [{"id": "ra", "product": "p"}, {"id": "rb", "product": "p"}]},
          "names": {"a": "ra", "b": "rb"},
          "traces": [{"deviceId": "ra", "samples": [{"t": 0, "position": [0, 0, 0]}]},
                     {"deviceId": "rb", "samples": [{"t": 0, "position": [3, 0, 0]}, {"t": 1, "position": [0.9, 0, 0]}]}]}
RULES = {"format": F, "always": [{"id": "gap", "distance": {"a": "a", "b": "b", "minM": 2}}]}
ONE = {"lengthM": 1, "widthM": 1, "heightM": 1}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "run.record.json").write_text(json.dumps(RECORD))
    (tmp_path / "gap.task.json").write_text(json.dumps(RULES))
    return {"cache": tmp_path / "cache", "record": str(tmp_path / "run.record.json"), "rules": str(tmp_path / "gap.task.json")}


def ask(env, args):
    async def go():
        async with started(env) as client:
            return json.loads(text(await client.call_tool("ps_task_check", args)))
    return run(go())


def test_ps_task_check_over_stdio_answers_the_result_for_a_record(env):
    out = ask(env, {"rulesPath": env["rules"], "recordPath": env["record"]})
    assert out["verdict"] == "fail" and out["rules"] == [
        {"id": "gap", "verdict": "fail", "frame": 1, "t": 1.0, "reason": "distanceBelow", "values": {"a": "a", "b": "b", "m": 0.9, "minM": 2}}]
    # the rules given as they are, and sizes for a hit between robots
    hit = {"format": F, "always": [{"id": "clear", "noHit": {"robot": "b", "with": ["robot"]}}]}
    out = ask(env, {"rules": hit, "recordPath": env["record"], "sizes": {"a": ONE, "b": ONE}})
    assert out["rules"][0]["reason"] == "hitRobot"


def test_without_a_record_it_only_checks_the_task_file(env):
    assert ask(env, {"rulesPath": env["rules"]}) == {"format": "physical-sandbox.task-result/1", "verdict": "valid", "rules": ["gap"]}


def test_a_broken_task_comes_back_with_its_pointer_and_reason(env):
    bad = {"format": F, "always": [{"id": "gap", "distance": {"a": "a", "b": "b", "minM": "2"}}]}
    assert ask(env, {"rules": bad, "recordPath": env["record"]}) == {"error": {"pointer": "/always/0/distance/minM", "reason": "badNumber"}}
    assert ask(env, {"recordPath": env["record"]})["error"]["reason"] == "noRules"
    assert ask(env, {"rules": RULES, "rulesPath": env["rules"]})["error"]["reason"] == "noRules"


def test_a_building_in_no_hit_is_unknown_with_solids_not_given(env):
    rules = {"format": F, "always": [{"id": "clear", "noHit": {"robot": "b", "with": ["building"]}}]}
    out = ask(env, {"rules": rules, "recordPath": env["record"]})
    assert out["verdict"] == "unknown" and out["rules"][0]["reason"] == "solidsNotGiven"

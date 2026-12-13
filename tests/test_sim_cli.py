"""``psbx sim``: the fields there are, a trial, its episodes, one episode as a record."""
import json

import pytest

from physical_sandbox.cli import main
from sim_helpers import cell_assets


def test_sim_fields_lists_the_fields_there_are(capsys):
    assert main(["sim", "fields"]) == 0
    assert capsys.readouterr().out.splitlines() == ["cell  OpenArm cell (Enactic)  mujoco  commands: pick, place, reset, put, slide"]


def test_an_unknown_field_is_exit_2_and_lists_the_fields_there_are(tmp_path, capsys):
    assert main(["sim", "trial", "run", "--field", "desk", "--out", str(tmp_path / "t")]) == 2
    assert "there is cell" in capsys.readouterr().err


def test_a_vary_that_is_no_json_and_an_out_that_is_not_empty_are_bad_inputs(tmp_path, capsys):
    assert main(["sim", "trial", "run", "--vary", "{box", "--out", str(tmp_path / "t")]) == 2
    assert "--vary" in capsys.readouterr().err
    (tmp_path / "x.txt").write_text("mine")
    assert main(["sim", "trial", "run", "--out", str(tmp_path)]) == 2
    assert main(["sim", "trial", "list", str(tmp_path)]) == 2 and "no episodes.jsonl" in capsys.readouterr().err


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    cell_assets()
    out = tmp_path_factory.mktemp("cli") / "pick-2"
    code = main(["sim", "trial", "run", "--field", "cell", "--policy", "pose", "--episodes", "2", "--seed", "3",
                 "--vary", '{"box-1": {"dy": [0.0, -1.5]}}', "--out", str(out)])
    return out, code


@pytest.mark.sim_assets
def test_a_trial_says_each_episode_as_it_ends_and_the_count_at_the_end(ran, capsys, tmp_path):
    out, code = ran
    assert code == 0   # a trial that ran is 0, whatever the episodes did
    code = main(["sim", "trial", "run", "--episodes", "1", "--out", str(tmp_path / "t")])
    lines = capsys.readouterr().out.splitlines()
    assert code == 0 and lines[0].startswith("episode 0  success") and lines[-1] == f"1 episode: 1 success, 0 fail, 0 unknown  ({tmp_path / 't'})"


@pytest.mark.sim_assets
def test_fail_under_turns_the_share_of_successes_into_the_exit_code(ran, tmp_path):
    vary = '{"box-1": {"dy": [0.0, -1.5]}}'
    assert main(["sim", "trial", "run", "--episodes", "2", "--vary", vary, "--fail-under", "0.5", "--out", str(tmp_path / "a")]) == 0
    assert main(["sim", "trial", "run", "--episodes", "2", "--vary", vary, "--fail-under", "0.6", "--out", str(tmp_path / "b")]) == 1


@pytest.mark.sim_assets
def test_trial_list_prints_one_line_per_episode_and_json_prints_the_lines(ran, capsys):
    out, _ = ran
    assert main(["sim", "trial", "list", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:3] == ["0", "success", "-"] and lines[1].split()[:3] == ["1", "fail", "unreachable"]
    assert main(["sim", "trial", "list", str(out), "--json"]) == 0
    assert [json.loads(line)["episode"] for line in capsys.readouterr().out.splitlines()] == [0, 1]


@pytest.mark.sim_assets
def test_trial_record_writes_the_chosen_episode_as_a_record(ran, capsys, tmp_path):
    out, _ = ran
    dest = tmp_path / "fail-1.record.json"
    assert main(["sim", "trial", "record", str(out), "--episode", "1", "-o", str(dest)]) == 0
    assert json.loads(dest.read_text())["source"] == {"trial": "pick-2", "episode": 1, "seed": 4, "result": "fail"}
    assert str(dest) in capsys.readouterr().out
    assert main(["sim", "trial", "record", str(out), "--episode", "7", "-o", str(dest)]) == 2


@pytest.mark.sim_assets
def test_trial_record_says_so_when_the_chosen_episode_has_no_motion(ran, capsys, tmp_path):
    out, _ = ran
    # episode 1 was out of reach: the arm never moved, so its record is one still frame
    assert main(["sim", "trial", "record", str(out), "--episode", "1", "-o", str(tmp_path / "a.record.json")]) == 0
    said = capsys.readouterr()
    assert "no motion" in said.err and "unreachable" in said.err and (tmp_path / "a.record.json").is_file()
    # one that moved says nothing more
    assert main(["sim", "trial", "record", str(out), "--episode", "0", "-o", str(tmp_path / "b.record.json")]) == 0
    assert capsys.readouterr().err == ""


# ---- check, doctor, run

def test_sim_doctor_lists_what_this_computer_has_and_is_always_0(capsys):
    assert main(["sim", "doctor"]) == 0
    rows = dict(line.split(None, 1) for line in capsys.readouterr().out.splitlines())
    assert rows["Python"].count(".") == 2 and rows["mujoco"][0].isdigit() and set(rows) >= {"paho-mqtt", "lerobot", "torch", "assets"}


@pytest.mark.sim_assets
def test_sim_check_says_ok_line_by_line_and_names_what_is_missing_with_how_to_get_it(capsys, monkeypatch):
    cell_assets()
    from physical_sandbox.sim import check
    monkeypatch.setattr(check, "_has", lambda module: True)
    assert main(["sim", "check", "--field", "cell", "--policy", "pose"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert all(line.startswith("ok ") for line in lines) and any("field cell" in line for line in lines)
    assert any("16 joints" in line for line in lines) and any("pose" in line for line in lines)
    monkeypatch.setattr(check, "_has", lambda module: module != "paho")
    assert main(["sim", "check"]) == 1
    out = capsys.readouterr().out
    assert "NG  paho-mqtt" in out and "physical-sandbox[sim]" in out


@pytest.mark.sim_assets
def test_sim_check_json_prints_one_object_per_line_and_a_broker_that_is_not_there_is_ng(capsys, monkeypatch):
    cell_assets()
    from physical_sandbox.sim import check
    monkeypatch.setattr(check, "_has", lambda module: True)
    assert main(["sim", "check", "--broker", "mqtt://127.0.0.1:9", "--json"]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all(set(r) == {"ok", "what", "text"} for r in rows) and [r for r in rows if not r["ok"]][0]["what"] == "broker"


def test_a_lerobot_policy_without_lerobot_says_which_extra_to_install(capsys, monkeypatch):
    from physical_sandbox.sim import check
    monkeypatch.setattr(check, "_has", lambda module: module not in ("lerobot", "torch"))
    monkeypatch.setattr(check, "_scene", lambda spec, say: None)   # no need of the assets for this
    assert main(["sim", "check", "--policy", "someone/some-policy"]) == 1
    assert "physical-sandbox[lerobot]" in capsys.readouterr().out


def test_sim_run_without_the_sim_extra_says_which_extra_to_install(capsys, monkeypatch):
    from physical_sandbox.sim import check
    monkeypatch.setattr(check, "_has", lambda module: module != "paho")
    assert main(["sim", "run", "--broker", "mqtt://localhost"]) == 1
    assert "physical-sandbox[sim]" in capsys.readouterr().err
    assert main(["sim", "run", "--broker", "localhost"]) == 2   # not an mqtt:// address


@pytest.mark.sim_assets
def test_trial_run_json_prints_each_episodes_line_then_the_summary(capsys, tmp_path):
    cell_assets()
    assert main(["sim", "trial", "run", "--episodes", "1", "--out", str(tmp_path / "t"), "--json"]) == 0
    first, last = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert first["episode"] == 0 and first["result"] == "success" and first["record"] == "episodes/0000.record.json"
    assert last == {"summary": {"episodes": 1, "success": 1, "fail": 0, "unknown": 0, "out": str(tmp_path / "t")}}

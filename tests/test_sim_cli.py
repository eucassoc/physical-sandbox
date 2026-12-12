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

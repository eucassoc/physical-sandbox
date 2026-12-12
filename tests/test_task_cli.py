"""``psbx task check``: one line per rule, the result JSON, the exit codes, sizes from a pulled machine."""
import json

import pytest

from physical_sandbox.cli import main

F = "physical-sandbox.task/1"


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", "http://127.0.0.1:9")  # nothing listens: the network is never used
    record = {"schemaVersion": 3, "equipment": {"devices": [
        {"id": "ra", "product": "ada/cart:1"}, {"id": "rb", "product": "ada/cart"}, {"id": "arm", "product": "so101"}]},
        "names": {"a": "ra", "b": "rb"},
        "traces": [{"deviceId": "ra", "samples": [{"t": 0, "position": [0, 0, 0]}]},
                   {"deviceId": "rb", "samples": [{"t": 0, "position": [3, 0, 0]}, {"t": 1, "position": [0.9, 0, 0]}]},
                   {"deviceId": "arm", "samples": [{"t": 0, "joints": {"lift": 0.2}}]}]}
    (tmp_path / "run.record.json").write_text(json.dumps(record))

    def write(name, **sections):
        path = tmp_path / name
        path.write_text(json.dumps({"format": F, "places": {"home": {"circle": {"x": 0, "y": 0, "r": 1}}}, **sections}))
        return str(path)
    return tmp_path, write, str(tmp_path / "run.record.json")


def _pull(tmp_path, version="1", dims=(1.0, 1.0, 1.0)):
    folder = tmp_path / "cache" / "catalog" / "ada" / "cart" / version
    folder.mkdir(parents=True)
    (folder / "bundle.json").write_text(json.dumps({"dimensions": dict(zip(("lengthM", "widthM", "heightM"), dims))}))
    (folder / "manifest.json").write_text(json.dumps({"files": [{"path": "bundle.json"}]}))
    (folder.parent / "latest").write_text(version)


def test_task_check_passes_with_exit_0_and_one_line_per_rule(files, capsys):
    _, write, record = files
    rules = write("ok.task.json", always=[{"id": "home", "inside": {"robot": "a", "place": "home"}}],
                  goal=[{"id": "meet", "reach": {"robot": "b", "place": "home"}}])
    assert main(["task", "check", rules, record]) == 0
    assert capsys.readouterr().out.splitlines() == ["pass  2 frames, 1.0 s", "pass  meet  t=1.0", "pass  home"]


def test_task_check_fails_with_exit_1_and_names_the_first_frame_and_the_reason(files, capsys):
    _, write, record = files
    rules = write("far.task.json", always=[{"id": "gap", "distance": {"a": "a", "b": "b", "minM": 2}}])
    assert main(["task", "check", rules, record]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "FAIL  2 frames, 1.0 s", 'FAIL  gap  t=1.0  distanceBelow  {"a": "a", "b": "b", "m": 0.9, "minM": 2}']


def test_task_check_json_prints_the_result_json_only(files, capsys):
    _, write, record = files
    rules = write("far.task.json", always=[{"id": "gap", "distance": {"a": "a", "b": "b", "minM": 2}}])
    assert main(["task", "check", rules, record, "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["format"] == "physical-sandbox.task-result/1" and result["rules"][0]["reason"] == "distanceBelow"


def test_a_broken_task_file_is_exit_2_with_its_json_pointer_and_reason(files, capsys):
    _, write, record = files
    rules = write("bad.task.json", always=[{"id": "x", "inside": {"robot": "a", "place": "nowhere"}}])
    assert main(["task", "check", rules, record]) == 2
    assert "/always/0/inside/place: noSuchPlace" in capsys.readouterr().err
    assert main(["task", "check", rules, str(files[0] / "none.record.json")]) == 2


def test_without_a_record_only_the_shape_of_the_task_file_is_checked(files, capsys):
    _, write, _ = files
    rules = write("ok.task.json", always=[{"id": "home", "inside": {"robot": "a", "place": "home"}}])
    assert main(["task", "check", rules]) == 0
    assert capsys.readouterr().out.splitlines() == ["valid  1 rule: home"]


def test_sizes_come_from_a_pulled_machines_bundle_without_the_network_and_size_overrides_them(files, capsys):
    tmp_path, write, record = files
    rules = write("hit.task.json", always=[{"id": "clear", "noHit": {"robot": "b", "with": ["robot"]}}])
    # nothing pulled: the size is not known, and that is exit 0 with the reason
    assert main(["task", "check", rules, record]) == 0
    assert capsys.readouterr().out.splitlines()[1] == 'unknown  clear  sizeNotGiven  {"robot": "b"}'
    _pull(tmp_path)   # ada/cart:1, and ada/cart by its latest
    assert main(["task", "check", rules, record]) == 1
    assert 'FAIL  clear  t=1.0  hitRobot  {"robot": "b", "with": "a"}' in capsys.readouterr().out
    # a smaller b clears a
    assert main(["task", "check", rules, record, "--size", "b=0.5,0.5,1"]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith("pass")
    assert main(["task", "check", rules, record, "--size", "b=wide"]) == 2


def test_a_rule_for_every_robot_names_each_and_a_local_machine_has_no_size(files, capsys):
    _, write, record = files
    rules = write("all.task.json", always=[{"id": "clear", "noHit": {"robot": "*", "with": ["robot"]}}])
    assert main(["task", "check", rules, record]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("unknown") and [line.split()[:3] for line in lines[1:]] == [
        ["unknown", "clear", "[a]"], ["unknown", "clear", "[arm]"], ["unknown", "clear", "[b]"]]

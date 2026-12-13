"""The episodes of the trials run into the work folder, offered on the stage and opened as records."""
import json

import pytest

from physical_sandbox.hub import trials
from test_record_send import RECORD


def make_trial(work, name="pick", lines=None):
    folder = work / "trials" / name
    (folder / "episodes").mkdir(parents=True)
    lines = lines if lines is not None else [
        {"episode": 0, "seed": 7, "result": "success", "reason": None, "record": "episodes/0000.record.json"},
        {"episode": 1, "seed": 8, "result": "fail", "reason": "dropped", "record": "episodes/0001.record.json"},
        {"episode": 2, "seed": 9, "result": "unknown", "reason": None, "record": "episodes/0002.record.json"}]
    (folder / "episodes.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    for line in lines:
        if line.get("write", True) and isinstance(line.get("record"), str) and line["record"].startswith("episodes/"):
            (folder / line["record"]).write_text(json.dumps(RECORD))
    return folder


def test_the_episodes_are_listed_by_trial_number_and_how_each_ended(tmp_path):
    make_trial(tmp_path, "pick")
    make_trial(tmp_path, "again", [{"episode": 0, "seed": 1, "result": "success", "reason": None, "record": "episodes/0000.record.json"}])
    assert trials.list_episodes(tmp_path) == [
        {"trial": "again", "episode": 0, "result": "success"}, {"trial": "pick", "episode": 0, "result": "success"},
        {"trial": "pick", "episode": 1, "result": "fail", "reason": "dropped"}, {"trial": "pick", "episode": 2, "result": "unknown"}]
    assert trials.list_episodes(tmp_path / "nothing") == []


def test_an_episode_whose_recording_is_gone_or_outside_its_trial_is_left_out(tmp_path):
    (tmp_path / "secret.record.json").write_text(json.dumps(RECORD))
    make_trial(tmp_path, "odd", [
        {"episode": 0, "seed": 1, "result": "success", "record": "episodes/0000.record.json", "write": False},
        {"episode": 1, "seed": 1, "result": "success", "record": "../../../secret.record.json"},
        {"episode": 2, "seed": 1, "result": "other", "record": "episodes/0002.record.json"},
        {"episode": "x", "seed": 1, "result": "success", "record": "episodes/0003.record.json"},
        {"episode": 4, "seed": 1, "result": "success", "record": "episodes/0004.record.json"}])
    (tmp_path / "trials" / "odd" / "episodes.jsonl").open("a").write("not json\n")
    assert trials.list_episodes(tmp_path) == [{"trial": "odd", "episode": 4, "result": "success"}]
    with pytest.raises(LookupError):
        trials.episode_record(tmp_path, "odd", 1)


def test_an_episode_opens_as_a_record_of_its_own_named_after_its_trial(tmp_path):
    make_trial(tmp_path)
    record = trials.episode_record(tmp_path, "pick", 1)
    assert record["name"] == "pick #1" and record["source"] == {"trial": "pick", "episode": 1, "seed": 8, "result": "fail"}
    assert record["traces"] == RECORD["traces"]
    for trial, episode in (("pick", 9), ("nothing", 0), ("../pick", 0), ("pick", "0"), (3, 0)):
        with pytest.raises(LookupError):
            trials.episode_record(tmp_path, trial, episode)

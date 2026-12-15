"""What the stage's hub does on a hit, as the Node-RED hub does (its ``collisionMode``): off, notify, stopRobot or
stopAll, kept in ``collision.json`` beside the scene and set over ``POST collision/mode``."""
import json

import pytest
from hub_helpers import FakeClock, make_hub
from test_hub_hits import SIZED, events

from physical_sandbox.hub.stream import messages_to_record

START = 1000


def stage(tmp_path, mode=None):
    """r0 (a box) at the origin, r1 (a tall one) 3 m along x, r2 (a box) 5 m along y; ``mode`` kept beforehand."""
    if mode is not None:
        (tmp_path / "stage").mkdir(parents=True, exist_ok=True)
        (tmp_path / "stage" / "collision.json").write_text(json.dumps({"mode": mode}))
    clock = FakeClock(START)
    hub, said = make_hub(tmp_path, clock, bundles=SIZED)
    for name, product, xy in (("r0", "t/box:1", (0, 0)), ("r1", "t/tall:1", (3, 0)), ("r2", "t/box:1", (0, 5))):
        hub.place({"id": name, "product": product, "xyz": list(xy)})
    said.clear()
    return hub, said, clock


def drive_record(hub):
    """r1 drives into r0 (at 1 s it would be in it) while r2 drives along its own line, one step each 500 ms."""
    messages = []
    for i, x in enumerate((2.0, 1.4, 0.6, 0.0)):
        at = START + 10 + i * 500
        messages.append({"topic": "ps/local/r1/state", "payload": {"at": at, "position": [x, 0, 0], "yaw": 0}, "at": at})
        messages.append({"topic": "ps/local/r2/state", "payload": {"at": at, "position": [1.0 + i, 5, 0], "yaw": 0}, "at": at})
    return messages_to_record(hub.scene(), messages)["record"]


def x_of(hub, name):
    return hub._store[f"ps/local/{name}/state"]["position"][0]


def test_the_mode_is_notify_unless_collision_json_says_another_and_a_bad_file_is_notify(tmp_path):
    hub, _, _ = stage(tmp_path / "a")
    assert hub.collision_mode() == "notify" and hub.status()["collision"]["mode"] == "notify"
    hub, _, _ = stage(tmp_path / "b", "stopAll")
    assert hub.status()["collision"]["mode"] == "stopAll"
    for i, bad in enumerate(("{not json", json.dumps({"mode": "explode"}), json.dumps(["stopAll"]))):
        folder = tmp_path / f"bad{i}" / "stage"
        folder.mkdir(parents=True)
        (folder / "collision.json").write_text(bad)
        assert make_hub(tmp_path / f"bad{i}", FakeClock(), bundles=SIZED)[0].collision_mode() == "notify", bad


def test_a_mode_set_is_kept_in_collision_json_and_told_and_a_bad_one_is_refused(tmp_path):
    hub, said, _ = stage(tmp_path)
    assert hub.set_collision_mode("stopRobot") == "stopRobot"
    assert json.loads((tmp_path / "stage" / "collision.json").read_text()) == {"mode": "stopRobot"}
    assert said.of("status")[-1]["collision"]["mode"] == "stopRobot"
    assert said.of("status")[-1]["collision"]["stops"] == ["r0", "r1", "r2"]   # the robots whose setting stops on a hit
    for bad in ("explode", None, 3, "STOPALL"):
        with pytest.raises(ValueError):
            hub.set_collision_mode(bad)
    assert hub.collision_mode() == "stopRobot"
    assert make_hub(tmp_path, FakeClock(), bundles=SIZED)[0].collision_mode() == "stopRobot"   # read again at start


def test_off_checks_nothing_and_the_pairs_there_were_are_cleared(tmp_path):
    hub, said, _ = stage(tmp_path)
    hub.place({"id": "r1", "product": "t/tall:1", "xyz": [0.5, 0]})
    assert hub.status()["collision"]["pairs"] == [["r0", "r1"]]
    said.clear()
    hub.set_collision_mode("off")
    assert hub.status()["collision"]["pairs"] == [] and events(said) == [("r0", "clear", "r1", "robot"), ("r1", "clear", "r0", "robot")]
    said.clear()
    hub.place({"id": "r2", "product": "t/box:1", "xyz": [0.2, 0]})
    assert hub.status()["collision"]["pairs"] == [] and events(said) == []
    assert hub.solid_hit({"name": "r0", "kind": "building"}) == {"accepted": False, "held": False}
    hub.set_collision_mode("notify")                                         # on again: counted from where they are
    assert hub.status()["collision"]["pairs"] == [["r0", "r1"], ["r0", "r2"], ["r1", "r2"]]


def test_notify_lets_a_played_robot_go_into_another_and_tells_it(tmp_path):
    hub, said, clock = stage(tmp_path)
    hub.play(drive_record(hub))
    clock.go(1600)
    assert x_of(hub, "r1") == 0.0 and x_of(hub, "r2") == 4.0
    assert ("r1", "hit", "r0", "robot") in events(said) and hub.status()["collision"]["stopped"] == []


def test_stop_robot_holds_the_played_robot_that_would_go_into_another_and_the_others_go_on(tmp_path):
    hub, said, clock = stage(tmp_path, "stopRobot")
    hub.play(drive_record(hub))
    clock.go(1100)
    assert x_of(hub, "r1") == 1.4 and x_of(hub, "r2") == 3.0                   # r1 stopped before r0; r2 goes on
    status = hub.status()["collision"]
    assert status["stopped"] == [{"name": "r1", "with": "r0", "kind": "robot"}] and status["paused"] is False and status["pairs"] == []
    clock.go(400)
    assert x_of(hub, "r1") == 1.4 and x_of(hub, "r2") == 4.0                   # r2 played to its end; r1's last state was held too
    hit = [m["payload"] for m in said.of("state") if m["topic"] == "ps/local/r1/event"]
    assert hit == [{"at": START + 1000, "event": "hit", "with": "r0", "kind": "robot", "stopped": True},   # at the held state's time
                   {"at": START + 1500, "event": "clear", "with": "r0", "kind": "robot"}]                    # freed at the play's end
    assert ("r0", "hit", "r1", "robot") in events(said)
    assert [m["payload"]["position"][0] for m in said.of("state") if m["topic"] == "ps/local/r1/state"] == [2.0, 1.4]   # the held ones go nowhere


def test_a_stopped_robot_is_freed_when_the_play_ends_stops_or_starts_again(tmp_path):
    hub, said, clock = stage(tmp_path, "stopRobot")
    record = drive_record(hub)
    hub.play(record)
    clock.go(1600)                                                           # the play is through: the stop is freed
    assert hub.status()["playing"] is None and hub.status()["collision"]["stopped"] == []
    assert events(said)[-2:] == [("r1", "clear", "r0", "robot"), ("r0", "clear", "r1", "robot")]
    hub.place({"id": "r1", "product": "t/tall:1", "xyz": [3, 0]})
    hub.play(record, loop=True)
    clock.go(1100)
    assert hub.status()["collision"]["stopped"] != []
    hub.stop()
    assert hub.status()["collision"]["stopped"] == []
    hub.place({"id": "r1", "product": "t/tall:1", "xyz": [3, 0]})
    hub.play(record)
    clock.go(1100)
    assert hub.status()["collision"]["stopped"] != []
    hub.play(record)                                                         # played again from the start
    assert hub.status()["collision"]["stopped"] == []


def test_stop_all_pauses_the_play_and_resume_goes_on_with_the_stopped_robot_still_stopped(tmp_path):
    hub, said, clock = stage(tmp_path, "stopAll")
    hub.play(drive_record(hub))
    clock.go(1100)
    status = hub.status()
    assert status["collision"]["paused"] is True and status["collision"]["stopped"] == [{"name": "r1", "with": "r0", "kind": "robot"}]
    assert said.of("status")[-1]["collision"]["paused"] is True
    r2_at = x_of(hub, "r2")
    assert r2_at == 2.0                                                       # its state at 1 s came after r1's held one: it waits
    clock.go(5000)
    assert x_of(hub, "r2") == r2_at and status["playing"] is not None         # everything waits
    t = hub.status()["playing"]["t"]
    clock.go(1000)
    assert hub.status()["playing"]["t"] == t                                  # the play's time stands still too
    hub.resume()
    assert hub.status()["collision"]["paused"] is False and said.of("status")[-1]["collision"]["paused"] is False
    assert x_of(hub, "r2") == 3.0                                             # what was due when it paused comes at once
    clock.go(100)
    assert hub.status()["collision"]["stopped"] == [{"name": "r1", "with": "r0", "kind": "robot"}]   # r1 stays stopped
    clock.go(400)
    assert x_of(hub, "r2") == 4.0 and x_of(hub, "r1") == 1.4                   # r2 went on to the end; r1 did not
    assert hub.status()["playing"] is None and hub.status()["collision"]["stopped"] == []           # the play is through: freed


def test_a_player_paused_sends_nothing_and_resumed_goes_on_as_late_as_the_pause_was_long():
    from test_hub_records import MESSAGES

    from physical_sandbox.hub.player import Player
    clock, sent = FakeClock(0), []
    player = Player(MESSAGES, clock, on_message=lambda m, n: sent.append(m["payload"]["at"]))
    player.resume()                                                          # not paused: nothing
    player.start()
    clock.go(100)
    player.pause()
    assert player.paused() and player.t() == 0.1
    clock.go(3000)
    assert sent == [0] and player.t() == 0.1
    player.resume()
    clock.go(400)
    assert sent == [0, 3500] and not player.paused()
    player.pause()
    player.stop()
    assert not player.paused()


def test_resume_when_not_paused_changes_nothing(tmp_path):
    hub, said, _ = stage(tmp_path, "stopAll")
    hub.resume()
    assert said.of("status") == []


def test_a_mode_below_stop_robot_frees_the_stopped_robots_and_ends_a_pause(tmp_path):
    hub, said, clock = stage(tmp_path, "stopAll")
    hub.play(drive_record(hub))
    clock.go(1100)
    assert hub.status()["collision"]["paused"] is True
    hub.set_collision_mode("stopRobot")                                     # still stops: the robot stays stopped, the pause ends
    status = hub.status()["collision"]
    assert status["paused"] is False and status["stopped"] == [{"name": "r1", "with": "r0", "kind": "robot"}]
    hub.set_collision_mode("notify")
    assert hub.status()["collision"]["stopped"] == []
    assert events(said)[-2:] == [("r1", "clear", "r0", "robot"), ("r0", "clear", "r1", "robot")]
    clock.go(600)
    assert x_of(hub, "r1") == 0.0                                            # free again: it plays on into r0


def test_only_played_states_are_held_a_robot_moved_by_hand_or_live_is_not(tmp_path):
    hub, _, _ = stage(tmp_path, "stopRobot")
    hub.push({"topic": "ps/local/r1/state", "payload": {"at": 2000, "position": [0.6, 0, 0]}}, "mqtt")
    assert x_of(hub, "r1") == 0.6 and hub.status()["collision"]["stopped"] == [] and hub.status()["collision"]["pairs"] == [["r0", "r1"]]


def test_a_robot_the_page_finds_in_a_building_is_stopped_under_stop_robot(tmp_path):
    hub, said, _ = stage(tmp_path, "stopRobot")
    assert hub.solid_hit({"name": "r2", "kind": "building", "at": 5}) == {"accepted": True, "held": True}
    assert hub.status()["collision"]["stopped"] == [{"name": "r2", "with": "building", "kind": "building"}]
    assert [m["payload"] for m in said.of("state") if m["topic"] == "ps/local/r2/event"] == [{"at": 5, "event": "hit", "with": "building", "kind": "building", "stopped": True}]
    hub.play(drive_record(hub))                                              # a play starting frees it
    assert hub.status()["collision"]["stopped"] == []


# ---- over HTTP ----

from test_hub_app import app, ask, page_post  # noqa: F401


def test_the_mode_is_set_over_http_and_a_bad_one_is_refused_in_both_languages(app):  # noqa: F811
    status, body = ask(app, "collision/mode", {"mode": "stopAll"})
    assert status == 200 and body["status"]["collision"]["mode"] == "stopAll"
    with open(app.hub._collision_file) as f:
        assert json.load(f) == {"mode": "stopAll"}
    for bad in ({"mode": "explode"}, {}, {"mode": None}):
        status, body = ask(app, "collision/mode", bad)
        assert (status, body["reason"]) == (400, "bad-mode") and body["message"]["ja"] and body["message"]["en"], bad
    assert ask(app, "pane/status")[1]["status"]["collision"]["mode"] == "stopAll"
    status, body = page_post(app, "stream/resume")
    assert status == 200 and body["status"]["collision"]["paused"] is False

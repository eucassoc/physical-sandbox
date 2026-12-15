"""The stage's calls for an agent over HTTP (``hub/agent.py``): the page's button 「エージェントに映像を渡す」, the
page's answers on the link, the page's picture, the agent's messages and robots."""
import base64
import json
import threading

import pytest

from fake_page import FakePage, png
from physical_sandbox.hub.app import StageApp
from test_hub_app import ask, call
from test_hub_machines import BUNDLE, put_bundle

SO101 = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "so101-bundle.json").read_text())


@pytest.fixture
def app(tmp_path, monkeypatch, catalog_server):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", f"http://127.0.0.1:{catalog_server.port}")
    so101 = {k: v for k, v in SO101.items() if not k.startswith("_") and k != "forwardReference"}
    put_bundle(tmp_path / "robots" / "so101", {**so101, "kind": "machine"})
    put_bundle(tmp_path / "robots" / "cart", {**BUNDLE, "displayName": "Cart"})
    # A cached catalog robot whose bundle names no chains: its manifest's profile does
    no_chains = {k: v for k, v in so101.items() if k != "chains"}
    put_bundle(tmp_path / "cache" / "catalog" / "t" / "arm" / "1", {**no_chains, "kind": "machine"},
               manifest={"kind": "machine", "profile": {"chains": [{"name": "hand", "baseLink": "base_link", "tipLink": "gripper_frame_link",
                                                                    "jointNames": SO101["chains"][0]["joints"]}]}})
    a = StageApp(str(tmp_path / "work"), machine_dirs=[str(tmp_path / "robots")])
    a.link.ping_s, a.link.frames_timeout_s = 0.3, 1
    threading.Thread(target=a.serve_forever, daemon=True).start()
    yield a
    a.shutdown()


def page_ask(app, path, body):
    """A POST as the page makes it: JSON from its own origin."""
    status, _, raw = call(app, path, body, {"Origin": app.server.origin})
    return status, json.loads(raw)


def agent_call(app, method, path, body=None, key="agent", headers=None):
    """A call as psbx's MCP makes it: under no page token, with the agent key (``key``: agent, page, a wrong one or
    None for no key)."""
    import urllib.error
    import urllib.request
    token = {"agent": app.server.agent_key, "page": app.server.token, None: None}.get(key, key)
    head = {**({"Content-Type": "application/json"} if body is not None else {}), **({"Authorization": f"Bearer {token}"} if token else {}), **(headers or {})}
    request = urllib.request.Request(f"{app.server.origin}/physical-sandbox/{path}", data=None if body is None else json.dumps(body).encode(),
                                     method=method, headers=head)
    try:
        with urllib.request.urlopen(request, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        return e.code, json.loads(raw) if raw else None


def state(name, at, x=0.0, site="local"):
    return {"topic": f"ps/{site}/{name}/state", "payload": {"at": at, "position": [x, 0, 0]}}


# ---- 「エージェントに映像を渡す」 ----

def test_the_page_s_button_turns_the_switch_and_it_is_kept_in_the_work_folder(app, tmp_path):
    status, answer = ask(app, "pane/status")
    assert answer["status"]["agentFrames"] is False and answer["status"]["can"]["agent"] is True
    status, answer = page_ask(app, "agent-frames", {"on": True})
    assert status == 200 and answer["status"]["agentFrames"] is True
    assert json.loads((tmp_path / "work" / "stage" / "agent-frames.json").read_text()) == {"on": True}
    for bad in ({}, {"on": "yes"}, {"on": 1}):
        status, answer = page_ask(app, "agent-frames", bad)
        assert status == 400 and answer["reason"] == "bad-agent-frames" and answer["message"]["en"].startswith("Give")
    assert page_ask(app, "agent-frames", {"on": False})[1]["status"]["agentFrames"] is False


def test_an_answer_of_no_shape_is_refused_and_one_nobody_waits_for_is_not_taken(app):
    status, answer = ask(app, "editor/answer", {"id": "x"})
    assert status == 400 and answer["reason"] == "bad-answer"
    assert ask(app, "editor/answer", {"id": "nobody", "ok": True, "result": {}}) == (200, {"taken": False})
    status, _, raw = call(app, "editor/answer", json.dumps({"id": "nobody", "ok": False}).encode(), {"X-PS-Pane": "1", "Content-Type": "text/plain"})
    assert status == 200 and json.loads(raw) == {"taken": False}


def test_presence_counts_the_pages_that_answer_a_ping(app):
    assert ask(app, "agent/presence") == (200, {"editors": 0, "panes": 0})
    page = FakePage(app.server)
    try:
        app.link.presence_s = 0
        assert ask(app, "agent/presence") == (200, {"editors": 0, "panes": 1})
    finally:
        page.close()


# ---- the page's picture ----

def test_no_picture_while_the_switch_is_off_nor_without_a_page(app):
    status, answer = ask(app, "agent/frames", {})
    assert status == 403 and answer["reason"] == "switch-off" and "エージェントに映像を渡す" in answer["error"]
    page_ask(app, "agent-frames", {"on": True})
    status, answer = ask(app, "agent/frames", {})
    assert status == 503 and answer["reason"] == "no-pane"


def test_the_open_page_gives_its_picture_now_checked_and_base64_again(app):
    page_ask(app, "agent-frames", {"on": True})
    page = FakePage(app.server)
    try:
        status, answer = ask(app, "agent/frames", {})
        assert status == 200, answer
        assert answer["frames"] == [{"t": None, "width": 64, "height": 48}] and "duration" not in answer
        assert base64.b64decode(answer["images"][0]["data"]) == png(64, 48) and answer["images"][0]["mimeType"] == "image/png"
        assert page.heard[-1]["op"] == "frames" and page.heard[-1]["args"] == {"frames": [{}]}
    finally:
        page.close()


def test_at_stream_times_the_page_is_given_the_states_a_saved_record_replays_then(app):
    page_ask(app, "agent-frames", {"on": True})
    page = FakePage(app.server)
    try:
        assert ask(app, "agent/frames", {"times": [0]})[1]["reason"] == "empty-stream"
        ask(app, "scene/place", {"id": "c", "product": "cart", "xyz": [0, 0]})
        ask(app, "agent/play", {"messages": [state("c", 0, 0), state("c", 100, 1)]})
        import time
        time.sleep(0.3)
        status, answer = ask(app, "agent/frames", {"times": [0.1, 0]})
        assert status == 200, answer
        assert [f["t"] for f in answer["frames"]] == [0.1, 0] and answer["duration"] == 0.1
        asked = page.heard[-1]["args"]["frames"]
        assert [f["t"] for f in asked] == [0.1, 0]
        assert [f["states"][0]["payload"]["position"][0] for f in asked] == [1, 0]
        for bad, reason in (({"times": [-1]}, "bad-times"), ({"times": "x"}, "bad-times"), ({"times": [0] * 7}, "too-many")):
            assert ask(app, "agent/frames", bad)[1]["reason"] == reason
    finally:
        page.close()


def test_a_page_s_refusal_is_told_in_its_words_and_a_wrong_picture_is_not_given(app):
    page_ask(app, "agent-frames", {"on": True})
    page = FakePage(app.server, frames=lambda args: {"ok": False, "error": "ペインが表示されていません / the pane is not shown"})
    try:
        status, answer = ask(app, "agent/frames", {})
        assert status == 409 and answer["reason"] == "pane-refused" and answer["error"] == "ペインが表示されていません / the pane is not shown"
        big = base64.b64encode(png(1281, 2)).decode()
        page.frames = lambda args: {"ok": True, "result": {"frames": [{"type": "image/png", "data": big}]}}
        assert ask(app, "agent/frames", {})[1]["reason"] == "bad-frames"
        page.frames = lambda args: {"ok": True, "result": {"frames": [{"type": "image/gif", "data": "R0lG"}]}}
        assert ask(app, "agent/frames", {})[1]["reason"] == "bad-frames"
    finally:
        page.close()


def test_turned_off_while_the_page_drew_nothing_is_given(app):
    page_ask(app, "agent-frames", {"on": True})

    def drawn_after_off(args):
        app.hub.set_agent_frames(False)
        return {"ok": True, "result": {"frames": [{"type": "image/png", "data": base64.b64encode(png(8, 8)).decode()}]}}
    page = FakePage(app.server, frames=drawn_after_off)
    try:
        assert ask(app, "agent/frames", {})[1]["reason"] == "switch-off"
    finally:
        page.close()


# ---- the agent's messages and the record's hits ----

def test_play_inline_and_collisions_answer_as_the_node_red_tools_take_them(app):
    ask(app, "scene/place", {"id": "c", "product": "cart", "xyz": [0, 0]})
    assert ask(app, "agent/collisions")[1]["reason"] == "no-states"
    status, played = ask(app, "agent/play", {"messages": [state("c", 0), state("c", 33, 1), "x", state("c", 5, site="far")]})
    assert status == 200 and played["count"] == 2 and played["site"] == "local" and played["status"]["playing"]["source"] == "agent"
    assert played["invalid"] == [{"index": 2, "reason": "not an object with a topic (a string)"}] and played["otherSite"] == [{"index": 3, "site": "far"}]
    status, inline = ask(app, "agent/inline", {"messages": [state("c", 0), state("ghost", 0), state("c", 5, site="far"), state("c", 9, site="far")]})
    assert status == 200 and inline["unknownNames"] == ["ghost"] and inline["otherSite"] == {"sites": ["far"], "count": 2}
    assert inline["record"]["traces"][0]["samples"][0]["position"] == [0, 0, 0]
    assert ask(app, "agent/play", {})[1]["reason"] == "bad-messages"
    status, hits = ask(app, "agent/collisions")
    assert status == 200 and hits["collisions"] == [] and hits["stepS"] == 0.1


# ---- robots ----

def test_joints_of_a_product_and_of_a_placed_device_with_its_placement(app):
    status, answer = ask(app, "agent/joints", {"ref": "so101"})
    assert status == 200 and answer["product"] == "so101" and "device" not in answer
    assert [c["name"] for c in answer["chains"]] == ["arm"]
    assert "gripper_frame_joint" not in [j["name"] for j in answer["joints"]]
    ask(app, "scene/place", {"id": "a1", "product": "so101", "xyz": [1, 2], "yaw": 0.5})
    status, answer = ask(app, "agent/joints", {"ref": "a1"})
    assert answer["device"] == "a1" and answer["placement"] == {"xyz": [1, 2, 0], "yaw": 0.5}
    status, answer = ask(app, "agent/joints", {"ref": "t/arm:1"})
    assert status == 200 and answer["chains"] == [{"name": "hand", "baseLink": "base_link", "tipLink": "gripper_frame_link", "joints": SO101["chains"][0]["joints"]}]
    status, answer = ask(app, "agent/joints", {"ref": "nothing-here"})
    assert status == 404 and answer["reason"] == "no-machine" and answer["error"].startswith("nothing-here: ")


def test_ik_reaches_a_point_in_the_base_or_the_site_frame_and_says_what_it_cannot(app):
    from physical_sandbox.kinematics import chain_of, forward
    target = forward(SO101, chain_of(SO101, "arm"), SO101["forwardReference"][1]["joints"])["xyz"]
    status, answer = ask(app, "agent/ik", {"ref": "so101", "chain": "arm", "target": {"xyz": target}})
    assert status == 200 and answer["reached"] is True and "next" not in answer
    status, answer = ask(app, "agent/ik", {"ref": "so101", "chain": "arm", "target": {"xyz": [1 + target[0], 2 + target[1], target[2]]},
                                           "placement": {"xyz": [1, 2, 0]}})
    assert answer["reached"] is True
    status, answer = ask(app, "agent/ik", {"ref": "so101", "chain": "arm", "target": {"xyz": [3, 2, 1]}})
    assert answer["reached"] is False and "out of reach" in answer["next"]
    status, answer = ask(app, "agent/ik", {"ref": "so101", "chain": "leg", "target": {"xyz": [0, 0, 0]}})
    assert status == 404 and answer["reason"] == "no-chain" and "arm" in answer["message"]["en"]
    status, answer = ask(app, "agent/ik", {"ref": "so101", "chain": "arm", "target": {"xyz": [0, 0, 1001]}})
    assert status == 400 and answer["reason"] == "out-of-range"


# ---- who may do what: the page's token opens everything, the agent key only what the MCP's tools need ----

def test_the_switch_takes_only_the_page_s_marks_json_from_its_origin_or_its_header(app):
    status, answer = ask(app, "agent-frames", {"on": True})                     # JSON with no Origin: not the page
    assert status == 403 and answer["reason"] == "not-pane" and app.hub.agent_frames() is False
    status, _, _ = call(app, "agent-frames", {"on": True}, {"Origin": "http://127.0.0.1:1"})
    assert status == 403 and app.hub.agent_frames() is False
    status, _, raw = call(app, "agent-frames", json.dumps({"on": True}).encode(), {"X-PS-Pane": "1", "Content-Type": "application/json"})
    assert status == 200 and app.hub.agent_frames() is True
    assert page_ask(app, "agent-frames", {"on": False})[0] == 200 and app.hub.agent_frames() is False


def test_the_agent_key_cannot_turn_the_switch_sign_in_or_out_or_answer_for_the_page(app):
    for path, body in (("agent-frames", {"on": True}), ("login/start", {}), ("login/logout", {}), ("editor/answer", {"id": "x", "ok": True}),
                       ("unsent/remove", {}), ("scene/floor", {}), ("scene/site", {"site": "x"})):
        status, answer = agent_call(app, "POST", path, body)
        assert status == 403 and answer["reason"] == "not-agent", path
        status, _ = agent_call(app, "POST", path, body, headers={"X-PS-Pane": "1", "Origin": app.server.origin})
        assert status == 403, path
    for path in ("login/poll", "login/status", "comms", "pane"):
        assert agent_call(app, "GET", path)[0] in (403, 404), path
    assert app.hub.agent_frames() is False and not app.hub.scene()["site"] == "x"


def test_the_agent_key_opens_the_calls_the_tools_make(app):
    assert agent_call(app, "GET", "pane/status")[0] == 200
    assert agent_call(app, "GET", "scene")[1]["site"] == "local"
    status, placed = agent_call(app, "POST", "scene/place", {"id": "c", "product": "cart", "xyz": [0, 0]})
    assert status == 200 and placed["device"]["id"] == "c"
    assert agent_call(app, "POST", "agent/play", {"messages": [state("c", 0)]})[0] == 200
    assert agent_call(app, "POST", "stream/stop", {})[0] == 200
    assert agent_call(app, "POST", "agent/joints", {"ref": "so101"})[0] == 200
    assert agent_call(app, "POST", "scene/background-geo", {"lat": 35, "lon": 139})[0] == 200
    assert agent_call(app, "POST", "agent/frames", {})[1]["reason"] == "switch-off"      # reached; the switch says no
    # from a browser page (an Origin), the agent key is no key
    assert agent_call(app, "GET", "scene", headers={"Origin": app.server.origin})[0] == 403


def test_without_the_key_or_with_a_wrong_one_nothing_answers_and_the_page_token_is_no_agent_key(app):
    for key in (None, "wrong", "page"):
        status, answer = agent_call(app, "GET", "scene", key=key)
        assert status == 404 and answer["reason"] == "not-found", key
    assert app.server.agent_key != app.server.token
    # the page's token, in the address, opens everything as before
    assert ask(app, "scene")[0] == 200 and ask(app, "login/status")[0] == 200

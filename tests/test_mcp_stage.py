"""psbx's MCP server and the running stage: the same stage tools as the Node-RED plugin's MCP (but its flow tools),
with the same names, arguments and answers. The server finds the stage by ``stage.json`` and calls its HTTP calls."""
import asyncio
import base64
import json
import sys
import threading
import time

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402

from fake_page import FakePage, png  # noqa: E402
from physical_sandbox.hub import whereabouts  # noqa: E402
from physical_sandbox.hub.app import StageApp  # noqa: E402
from physical_sandbox.mcp import stage_tools  # noqa: E402
from test_hub_machines import BUNDLE, put_bundle  # noqa: E402

SO101 = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "so101-bundle.json").read_text())
STAGE_TOOLS = {"ps_status", "ps_scene_get", "ps_scene_place", "ps_scene_remove", "ps_scene_background", "ps_scene_collision",
               "ps_collisions", "ps_machines_list", "ps_machine_joints", "ps_ik", "ps_stream_play", "ps_stream_stop",
               "ps_stream_resume", "ps_stream_clear", "ps_record_open", "ps_record_save", "ps_record_inline", "ps_pane_frames"}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


@pytest.fixture
def stage(tmp_path, cache, monkeypatch, catalog_server):
    monkeypatch.setenv("PS_CATALOG_URL", f"http://127.0.0.1:{catalog_server.port}")
    so101 = {k: v for k, v in SO101.items() if not k.startswith("_") and k != "forwardReference"}
    put_bundle(tmp_path / "robots" / "so101", {**so101, "kind": "machine", "displayName": "SO-101"})
    put_bundle(tmp_path / "robots" / "cart", {**BUNDLE, "displayName": "Cart", "dimensions": {"lengthM": 1, "widthM": 1, "heightM": 1}})
    app = StageApp(str(tmp_path / "work"), machine_dirs=[str(tmp_path / "robots")])
    app.link.ping_s, app.link.frames_timeout_s, app.link.presence_s = 0.3, 2, 0
    threading.Thread(target=app.serve_forever, daemon=True).start()
    whereabouts.write(f"{app.server.origin}/", app.hub.work, app.server.agent_key)
    yield app
    whereabouts.remove()
    app.shutdown()


def answer(result):
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


def refusal(result):
    assert result.is_error, result.content
    return result.content[0].text


def state(name, at, x=0.0, site="local"):
    return {"topic": f"ps/{site}/{name}/state", "payload": {"at": at, "position": [x, 0, 0]}}


# ---- without a stage ----

def test_with_no_stage_running_every_tool_says_to_start_psbx_stage(cache):
    for result in (stage_tools.ps_status(), stage_tools.ps_scene_get(), stage_tools.ps_pane_frames(),
                   stage_tools.ps_scene_place(product="cart", xyz=[0, 0])):
        said = refusal(result)
        assert "psbx stage" in said and "ステージ" in said and " / " in said


def test_a_stage_that_ended_without_taking_its_file_away_is_not_running(cache, stage):
    stage.shutdown()
    assert "psbx stage" in refusal(stage_tools.ps_status())


# ---- the scene ----

def test_status_scene_place_and_remove_answer_as_node_red_s(stage):
    status = answer(stage_tools.ps_status())
    assert status == {"login": {"signedIn": False, "handle": None}, "scene": {"site": "local", "devices": []},  
                      "agentFrames": False, "unsent": 0, "editors": 0, "panes": 0}
    placed = answer(stage_tools.ps_scene_place(product="cart", xyz=[1, 2], yaw=0.5))
    assert placed["device"]["id"] == "cart-1" and placed["device"]["pose"] == {"xyz": [1, 2, 0], "rpy": [0, 0, 0.5]}
    assert answer(stage_tools.ps_scene_get())["devices"][0]["id"] == "cart-1"
    assert answer(stage_tools.ps_status())["scene"]["devices"] == ["cart-1"]
    taken = refusal(stage_tools.ps_scene_place(product="cart", xyz=[0, 0], id="cart-1x/"))
    assert taken.endswith("give a product and where to place it (xyz: [x, y] in metres)")
    assert answer(stage_tools.ps_scene_remove(id="cart-1")) == {"removed": "cart-1"}
    assert refusal(stage_tools.ps_scene_remove(id="cart-1")).endswith(" / the scene has no device of that id")


def test_a_background_by_latitude_and_longitude_or_by_an_address_searched_at_gsi_and_taken_away(stage, monkeypatch):
    out = answer(stage_tools.ps_scene_background(place="42.65132, 143.18545"))
    assert out == {"background": {"kind": "geo", "lat": 42.65132, "lon": 143.18545, "bearingDeg": 90}}
    asked = []

    def found(url):
        asked.append(url)
        return [{"geometry": {"coordinates": [139.7, 35.6]}, "properties": {"title": "東京都千代田区"}}]
    monkeypatch.setattr(stage_tools, "_gsi_json", found)
    out = answer(stage_tools.ps_scene_background(place="千代田区"))
    assert out == {"background": {"kind": "geo", "lat": 35.6, "lon": 139.7, "bearingDeg": 90}, "found": "東京都千代田区"}
    assert asked[0].startswith("https://msearch.gsi.go.jp/address-search/AddressSearch?q=")
    monkeypatch.setattr(stage_tools, "_gsi_json", lambda url: [])
    assert refusal(stage_tools.ps_scene_background(place="どこにもない")).endswith(" / GSI's address search found no place: try from the municipality, or give the latitude and longitude")
    assert refusal(stage_tools.ps_scene_background()).endswith(' / give place (an address in Japan, or "latitude, longitude"), lat and lon, or off: true')
    assert answer(stage_tools.ps_scene_background(off=True)) == {"background": None}


def test_the_setting_on_a_hit_and_the_record_s_collisions(stage):
    out = answer(stage_tools.ps_scene_collision(mode="stopRobot"))
    assert out["mode"] == "stopRobot" and out["status"]["collision"]["mode"] == "stopRobot"
    assert refusal(stage_tools.ps_collisions()) == "There are no states to check: play or open a record first / チェックできる状態がありません"
    stage_tools.ps_scene_collision(mode="notify")
    answer(stage_tools.ps_scene_place(product="cart", xyz=[0, 0], id="a"))
    answer(stage_tools.ps_scene_place(product="cart", xyz=[5, 0], id="b"))
    answer(stage_tools.ps_stream_play(messages=[state("a", 0), state("b", 0, 5), state("b", 100, 0.5)]))
    time.sleep(0.3)
    assert answer(stage_tools.ps_collisions())["collisions"] == [{"a": "a", "b": "b", "from": 0.1, "to": 0.1}]


# ---- robots ----

def test_machines_joints_and_ik(stage):
    listed = answer(stage_tools.ps_machines_list(q="so"))
    assert {"ref": "so101", "label": "SO-101", "source": "local", "kind": "machine"} in listed["machines"] and "offline" in listed
    assert all(set(m) == {"ref", "label", "source", "kind"} for m in listed["machines"])
    joints = answer(stage_tools.ps_machine_joints(ref="so101"))
    assert joints["product"] == "so101" and joints["chains"][0]["name"] == "arm"
    from physical_sandbox.kinematics import chain_of, forward
    target = forward(SO101, chain_of(SO101, "arm"), SO101["forwardReference"][2]["joints"])["xyz"]
    solved = answer(stage_tools.ps_ik(ref="so101", chain="arm", target={"xyz": target}))
    assert solved["reached"] is True and solved["errorM"] <= 0.002
    assert "No such robot" in refusal(stage_tools.ps_machine_joints(ref="nothing"))
    assert "This robot has no chain leg" in refusal(stage_tools.ps_ik(ref="so101", chain="leg", target={"xyz": [0, 0, 0]}))


# ---- the stream and records ----

def test_play_stop_resume_clear_and_inline(stage):
    answer(stage_tools.ps_scene_place(product="cart", xyz=[0, 0], id="c"))
    nothing = refusal(stage_tools.ps_stream_play(messages=["x", state("c", 0, site="far")]))
    assert nothing.startswith("再生できるメッセージがありません / There is nothing to play (")
    assert "messages[0]: not an object with a topic (a string)" in nothing and "messages[1]: another site (far; the scene's is local)" in nothing
    played = answer(stage_tools.ps_stream_play(messages=[state("c", 0), state("c", 1000, 1), state("ghost", 0)], loop=True))
    assert played["count"] == 3 and played["duration"] == 1 and played["unknownNames"] == ["ghost"] and "next" in played
    assert set(played) == {"count", "duration", "invalid", "otherSite", "unknownNames", "next", "status"}
    assert played["status"]["playing"]["source"] == "agent"
    assert answer(stage_tools.ps_stream_stop())["status"]["playing"] is None
    assert "status" in answer(stage_tools.ps_stream_resume())
    assert answer(stage_tools.ps_stream_clear())["status"]["recorded"] == 0
    inline = answer(stage_tools.ps_record_inline(messages=[state("c", 0), state("c", 33, 1)]))
    assert [s["position"][0] for s in inline["record"]["traces"][0]["samples"]] == [0, 1] and inline["unknownNames"] == [] and inline["invalid"] == []


def test_record_save_signed_out_keeps_it_unsent_and_says_what_comes_next(stage):
    answer(stage_tools.ps_scene_place(product="cart", xyz=[0, 0], id="c"))
    answer(stage_tools.ps_stream_play(messages=[state("c", 0), state("c", 33, 1)]))
    time.sleep(0.2)
    saved = answer(stage_tools.ps_record_save(mode="new", title="try"))
    assert saved["saved"] is False and "reasonWords" not in saved and saved["next"].startswith("Kept on this machine as unsent")
    assert refusal(stage_tools.ps_record_save(mode="over")).endswith(" / only a PS.com record of the signed-in account, open in the pane, can be saved over (mode over)")


# ---- the page's picture ----

def test_frames_need_the_switch_and_the_open_page_and_come_as_images_with_their_times(stage):
    off = refusal(stage_tools.ps_pane_frames())
    assert "エージェントに映像を渡す" in off and "Give the agent the picture" in off
    stage.hub.set_agent_frames(True)
    assert "Open the stage's page" in refusal(stage_tools.ps_pane_frames())
    page = FakePage(stage.server)
    try:
        assert answer(stage_tools.ps_status())["panes"] == 1
        result = stage_tools.ps_pane_frames()
        assert not result.is_error
        info, image = result.content
        assert json.loads(info.text) == {"frames": [{"t": None, "width": 64, "height": 48}]}
        assert image.type == "image" and image.mime_type == "image/png" and base64.b64decode(image.data) == png(64, 48)
        answer(stage_tools.ps_scene_place(product="cart", xyz=[0, 0], id="c"))
        answer(stage_tools.ps_stream_play(messages=[state("c", 0), state("c", 200, 1)]))
        time.sleep(0.4)
        result = stage_tools.ps_pane_frames(times=[0.2, 0])
        info = json.loads(result.content[0].text)
        assert info == {"frames": [{"t": 0.2, "width": 64, "height": 48}, {"t": 0, "width": 64, "height": 48}], "duration": 0.2}
        assert len(result.content) == 3
        assert "times are seconds" in refusal(stage_tools.ps_pane_frames(times=[-1]))
        assert "At most 6 frames" in refusal(stage_tools.ps_pane_frames(times=[0] * 7))
    finally:
        page.close()


# ---- over stdio, as an agent's host starts it ----

def test_the_server_lists_the_stage_tools_beside_its_own_and_ps_site_place_for_the_site_folder(stage, cache):
    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "physical_sandbox.mcp.server"], env={"PS_CACHE_DIR": str(cache)})
        async with Client(params) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            status = await client.call_tool("ps_status", {})
            return tools, status
    tools, status = asyncio.run(asyncio.wait_for(go(), 90))
    assert STAGE_TOOLS <= set(tools) and "ps_site_place" in tools
    assert set(tools["ps_scene_place"].input_schema["properties"]) == {"product", "xyz", "yaw", "id"}
    assert set(tools["ps_ik"].input_schema["properties"]) == {"ref", "chain", "target", "seed", "placement"}
    assert set(tools["ps_stream_play"].input_schema["properties"]) == {"messages", "loop", "speed", "append"}
    assert set(tools["ps_pane_frames"].input_schema["properties"]) == {"times"}
    assert "$ref" not in json.dumps([t.input_schema for t in tools.values()])
    assert not status.is_error and json.loads(status.content[0].text)["scene"]["site"] == "local"


def test_the_tools_hold_no_page_token_and_cannot_turn_the_switch(stage, cache):
    assert stage.server.token not in (cache / "stage.json").read_text()
    from physical_sandbox.mcp.stage_tools import call, Told
    with pytest.raises(Told):
        call("POST", "agent-frames", {"on": True})
    assert stage.hub.agent_frames() is False


def test_the_server_names_the_version_of_psbx():
    """An MCP client is told the server's name and version at the start (serverInfo): the version was empty until 0.2.0."""
    import physical_sandbox
    from physical_sandbox.mcp import server
    assert server.server.version == physical_sandbox.__version__ != ""

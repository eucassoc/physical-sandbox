"""psbx stage --broker: the stage takes a site's states and events from an MQTT broker and sends out its own."""
import json
from types import SimpleNamespace

import pytest
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.reasoncodes import ReasonCode

from physical_sandbox.errors import InputError
from physical_sandbox.hub import mqtt
from physical_sandbox.sim.link import broker_address, parse_broker
from hub_helpers import FakeClock, make_hub


class FakeMqtt:
    """What the bridge asks of a paho client, kept to be looked at."""

    def __init__(self, v5):
        self.v5, self.subs, self.unsubs, self.sent = v5, [], [], []
        self.auth = self.address = None
        self.tls = self.looping = self.disconnected = False

    def username_pw_set(self, username, password=None):
        self.auth = (username, password)

    def tls_set(self):
        self.tls = True

    def reconnect_delay_set(self, min_delay=1, max_delay=120):
        pass

    def connect_async(self, host, port=1883, **kwargs):
        self.address = (host, port)

    def loop_start(self):
        self.looping = True

    def loop_stop(self):
        self.looping = False

    def disconnect(self, *a, **k):
        self.disconnected = True

    def subscribe(self, topics, *a, **k):
        self.subs.append(topics)

    def unsubscribe(self, topics, *a, **k):
        self.unsubs.append(topics)

    def publish(self, topic, payload=None, qos=0, retain=False, **k):
        self.sent.append((topic, payload, retain))

    # the broker's side
    def connected(self, reason="Success"):
        self.on_connect(self, None, None, ReasonCode(PacketTypes.CONNACK, reason) if isinstance(reason, str)
                        else ReasonCode(PacketTypes.CONNACK, identifier=reason), None)

    def lost(self):
        self.on_disconnect(self, None, None, ReasonCode(PacketTypes.DISCONNECT, "Unspecified error"), None)

    def message(self, topic, payload, retain=False):
        self.on_message(self, None, SimpleNamespace(topic=topic, payload=payload if isinstance(payload, bytes) else json.dumps(payload).encode(),
                                                    retain=retain))


class Clients:
    def __init__(self):
        self.made = []

    def __call__(self, v5):
        self.made.append(FakeMqtt(v5))
        return self.made[-1]


@pytest.fixture
def stage(tmp_path):
    clock = FakeClock()
    hub, said = make_hub(tmp_path, clock=clock)
    clients, words, now = Clients(), [], [100.0]
    bridge = mqtt.MqttBridge(hub, "mqtt://broker.local:1884", make_client=clients, say=words.append, sync=True, now=lambda: now[0])
    return SimpleNamespace(hub=hub, said=said, clients=clients, words=words, bridge=bridge, now=now, clock=clock)


def topics_of(subs):
    return sorted(t for t, _ in subs)


def from_mqtt(said):
    return [m for m in said.of("state") if m["from"] == "mqtt"]


# ---- the address and the password ----

def test_an_mqtt_or_mqtts_address_is_read_and_anything_else_is_refused():
    assert broker_address("mqtt://h") == ("h", 1883, False) and broker_address("mqtts://h") == ("h", 8883, True)
    assert broker_address("mqtts://10.0.0.5:9000") == ("10.0.0.5", 9000, True)
    assert parse_broker("mqtt://h:1884") == ("h", 1884)
    with pytest.raises(ValueError, match="mqtt://"):
        parse_broker("mqtts://h")  # psbx sim run speaks plain MQTT only
    for bad in ("h:1883", "http://h", "mqtt://h:port"):
        with pytest.raises(ValueError, match="mqtt"):
            broker_address(bad)


def test_the_password_comes_from_the_environment_or_is_asked_and_only_with_a_user_name():
    asked = []
    ask = lambda prompt: asked.append(prompt) or "typed"  # noqa: E731
    assert mqtt.password_for(None, {"PSBX_MQTT_PASSWORD": "x"}, ask) is None and not asked
    assert mqtt.password_for("ada", {"PSBX_MQTT_PASSWORD": "from-env"}, ask) == "from-env" and not asked
    assert mqtt.password_for("ada", {}, ask) == "typed" and len(asked) == 1 and "ada" in asked[0]


# ---- connecting ----

def test_the_bridge_connects_with_the_user_and_tls_and_says_when_it_is_connected(tmp_path):
    hub, _ = make_hub(tmp_path)
    clients, words = Clients(), []
    bridge = mqtt.MqttBridge(hub, "mqtts://broker.local", username="ada", password="secret", make_client=clients, say=words.append, sync=True)
    bridge.start()
    client = clients.made[0]
    assert client.v5 and client.address == ("broker.local", 8883) and client.tls and client.auth == ("ada", "secret") and client.looping
    assert hub.status()["can"]["mqtt"] is False
    client.connected()
    assert hub.status()["can"]["mqtt"] is True
    assert any("connected" in w and "mqtts://broker.local" in w for w in words) and not any("secret" in w for w in words)
    bridge.stop()
    assert client.disconnected and not client.looping and hub.status()["can"]["mqtt"] is False


def test_it_subscribes_every_sites_states_and_events_without_its_own_on_mqtt_5(stage):
    stage.bridge.start()
    client = stage.clients.made[0]
    client.connected()
    (subs,) = client.subs
    assert topics_of(subs) == ["ps/+/+/event", "ps/+/+/state"]
    assert all(options.noLocal for _, options in subs)


def test_a_site_given_is_the_stages_site_and_a_site_changed_on_the_page_is_followed(tmp_path):
    hub, said = make_hub(tmp_path)
    clients = Clients()
    bridge = mqtt.MqttBridge(hub, "mqtt://b", site="yard", make_client=clients, say=lambda w: None, sync=True)
    bridge.start()
    assert hub.scene()["site"] == "yard"
    client = clients.made[0]
    client.connected()
    hub.set_site("dock")
    assert len(client.subs) == 1 and client.unsubs == [] and bridge.site == "dock"  # every site is listened to already
    client.message("ps/dock/amr-1/state", {"at": 1, "type": "mover", "position": [1, 2, 0]})
    client.message("ps/yard/amr-1/state", {"at": 2, "type": "mover", "position": [3, 4, 0]})
    assert [m["topic"] for m in from_mqtt(said) if m["from"] == "mqtt"] == ["ps/dock/amr-1/state"]


def test_a_lost_or_refused_connection_is_said_and_the_stage_can_no_longer_send(stage):
    stage.bridge.start()
    client = stage.clients.made[0]
    client.connected()
    client.lost()
    assert stage.hub.status()["can"]["mqtt"] is False and any("lost" in w for w in stage.words)
    client.connected("Not authorized")
    assert stage.hub.status()["can"]["mqtt"] is False and any("refused" in w and "Not authorized" in w for w in stage.words)
    assert len(stage.clients.made) == 1  # paho's own loop tries again
    client.connected()
    assert stage.hub.status()["can"]["mqtt"] is True and len(client.subs) == 2  # subscribed again


# ---- taking in, sending out ----

def test_a_state_from_the_broker_is_a_live_mqtt_message_of_the_stage(stage):
    stage.bridge.start()
    client = stage.clients.made[0]
    client.connected()
    client.message("ps/local/amr-1/state", {"at": 1, "type": "mover", "position": [1, 2, 0], "yaw": 0.5})
    client.message("ps/local/amr-1/event", {"at": 2, "event": "arrived"})
    client.message("ps/local/amr-1/state", b"not json")
    got = from_mqtt(stage.said)
    assert [m["topic"] for m in got] == ["ps/local/amr-1/state", "ps/local/amr-1/event"] and got[0]["payload"]["position"] == [1, 2, 0]
    assert stage.hub.status()["recorded"] == 1
    assert client.sent == []  # what came from the broker does not go back


def test_another_sites_live_motion_is_not_shown_but_told_and_its_old_retained_states_are_not(stage):
    stage.bridge.start()
    client = stage.clients.made[0]
    client.connected()
    client.message("ps/yard/amr-1/state", {"at": 1, "type": "mover", "position": [1, 2, 0]}, retain=True)
    assert from_mqtt(stage.said) == [] and stage.hub.status()["otherSite"] is None  # kept on the broker, maybe long ago
    client.message("ps/yard/amr-1/state", {"at": 2, "type": "mover", "position": [1, 2, 0]})
    assert from_mqtt(stage.said) == [] and stage.hub.status()["recorded"] == 0
    assert stage.said.of("status")[-1]["otherSite"] == {"site": "yard", "at": stage.clock.now()}
    client.message("ps/local/amr-1/state", {"at": 3, "type": "mover", "position": [1, 2, 0]}, retain=True)
    assert [m["topic"] for m in from_mqtt(stage.said)] == ["ps/local/amr-1/state"]  # the stage's own retained state is taken


def test_the_hands_moves_and_a_played_records_states_are_sent_states_retained(stage):
    stage.bridge.start()
    client = stage.clients.made[0]
    client.connected()
    stage.hub.place({"product": "cart", "xyz": [0, 0]})
    stage.hub.place({"id": "cart-1", "product": "cart", "xyz": [1, 2], "yaw": 0.5})
    stage.hub.push({"topic": "ps/local/arm-1/state", "payload": {"at": 5, "type": "mover", "position": [3, 0, 0]}}, "record")
    stage.hub.push({"topic": "ps/local/cart-1/event", "payload": {"at": 6, "event": "arrived"}}, "hand")
    stage.hub.push({"topic": "ps/local/arm-1/event", "payload": {"at": 7, "event": "hit"}}, "hub")  # the hub's own words stay
    assert [(t, r) for t, _, r in client.sent] == [("ps/local/cart-1/state", True), ("ps/local/arm-1/state", True), ("ps/local/cart-1/event", False)]
    moved = json.loads(client.sent[0][1])
    assert moved["position"] == [1, 2, 0] and moved["yaw"] == 0.5 and moved["type"] == "mover"


def test_nothing_is_sent_while_the_broker_is_away(stage):
    stage.bridge.start()
    stage.hub.push({"topic": "ps/local/arm-1/state", "payload": {"at": 5, "position": [3, 0, 0]}}, "record")
    assert stage.clients.made[0].sent == []


def test_on_mqtt_3_its_own_messages_coming_back_are_dropped_for_a_few_seconds(stage):
    stage.bridge.start()
    first = stage.clients.made[0]
    first.connected(132)  # Unsupported protocol version: the broker speaks 3.1.1
    assert not first.looping and len(stage.clients.made) == 2
    client = stage.clients.made[1]
    assert not client.v5 and client.address == ("broker.local", 1884) and client.looping
    client.connected()
    assert topics_of(client.subs[-1]) == ["ps/+/+/event", "ps/+/+/state"] and all(q == 0 for _, q in client.subs[-1])
    stage.hub.push({"topic": "ps/local/arm-1/state", "payload": {"at": 5, "type": "mover", "position": [3, 0, 0]}}, "record")
    topic, payload, _ = client.sent[-1]
    client.message(topic, payload)
    assert from_mqtt(stage.said) == []  # its own, back from the broker
    client.message(topic, json.dumps({"at": 6, "type": "mover", "position": [4, 0, 0]}).encode())
    assert len(from_mqtt(stage.said)) == 1  # another's
    stage.hub.push({"topic": "ps/local/arm-1/state", "payload": {"at": 8, "type": "mover", "position": [5, 0, 0]}}, "record")
    stage.now[0] += mqtt.ECHO_S + 1
    client.message(*client.sent[-1][:2])
    assert len(from_mqtt(stage.said)) == 2  # the same bytes long after are another's


# ---- the command ----

def test_the_stage_command_connects_to_the_broker_and_never_shows_the_password(tmp_path, monkeypatch, capsys):
    import webbrowser
    from physical_sandbox.cli import main
    from physical_sandbox.hub.app import StageApp
    clients = Clients()
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PSBX_MQTT_PASSWORD", "s3cret-pw")
    monkeypatch.setattr(mqtt, "paho_client", clients)
    monkeypatch.setattr(webbrowser, "open", lambda url: None)
    monkeypatch.setattr(StageApp, "serve_forever", lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert main(["stage", "--dir", str(tmp_path / "w"), "--no-browser", "--broker", "mqtt://b.local:1884", "--site", "yard", "--username", "ada"]) == 0
    (client,) = clients.made
    assert client.address == ("b.local", 1884) and client.auth == ("ada", "s3cret-pw") and client.disconnected
    out = capsys.readouterr()
    assert "s3cret-pw" not in out.out + out.err and "b.local" in out.out
    assert json.loads((tmp_path / "w" / "stage" / "scene.json").read_text())["site"] == "yard"
    assert not any("s3cret" in p.read_text(errors="ignore") for p in (tmp_path / "w").rglob("*") if p.is_file())


def test_the_stage_command_refuses_a_bad_broker_and_a_site_or_user_without_one(tmp_path, monkeypatch, capsys):
    from physical_sandbox.cli import main
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    assert main(["stage", "--dir", str(tmp_path / "w"), "--no-browser", "--broker", "http://b"]) == 2
    assert "--broker" in capsys.readouterr().err
    assert main(["stage", "--dir", str(tmp_path / "w"), "--no-browser", "--site", "yard"]) == 2
    assert "--broker" in capsys.readouterr().err
    assert main(["stage", "--dir", str(tmp_path / "w"), "--no-browser", "--broker", "mqtt://b", "--site", "a/b"]) == 2


def test_the_mqtt_client_comes_with_psbx_itself():
    from pathlib import Path
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert any(d.startswith("paho-mqtt") for d in project["dependencies"])
    with pytest.raises(InputError):
        mqtt.MqttBridge(None, "ftp://x", make_client=Clients())


def test_a_record_opened_with_another_site_is_followed_too(tmp_path):
    """A record brings its own site (its equipment's): the stage listens on it, as it sends on it."""
    hub, _ = make_hub(tmp_path)
    clients = Clients()
    bridge = mqtt.MqttBridge(hub, "mqtt://b", make_client=clients, say=lambda w: None, sync=True)
    bridge.start()
    client = clients.made[0]
    client.connected()
    hub.replace_scene({**hub.scene(), "site": "site"})
    assert bridge.site == "site" and len(client.subs) == 1 and client.unsubs == []

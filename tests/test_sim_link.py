"""The broker's address, the topics of one site, and a publisher that retains states."""
import json

import pytest

from physical_sandbox.sim.link import Link, parse_broker, parse_topic


def test_an_mqtt_address_is_parsed_and_anything_else_is_refused_plainly():
    assert parse_broker("mqtt://localhost") == ("localhost", 1883) and parse_broker("mqtt://10.0.0.5:1884") == ("10.0.0.5", 1884)
    for bad in ("localhost:1883", "http://localhost", "mqtt://localhost:port"):
        with pytest.raises(ValueError, match="mqtt://"):
            parse_broker(bad)


def test_only_the_topics_of_the_site_are_taken():
    assert parse_topic("yard", "ps/yard/openarm/command") == ("openarm", "command")
    assert parse_topic("yard", "ps/other/openarm/command") is None and parse_topic("yard", "ps/yard/openarm") is None
    assert parse_topic("yard", "x/yard/openarm/command") is None


def test_only_state_is_retained():
    sent = []

    class Client:
        def publish(self, topic, payload, retain=False):
            sent.append((topic, json.loads(payload), retain))
    link = Link(Client(), "yard")
    link.publish("openarm", "state", {"at": 1})
    link.publish("openarm", "event", {"at": 2})
    assert sent == [("ps/yard/openarm/state", {"at": 1}, True), ("ps/yard/openarm/event", {"at": 2}, False)]

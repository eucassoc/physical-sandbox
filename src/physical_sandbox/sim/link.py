"""The broker's address, the topics of one site, and a publisher that retains states."""
from __future__ import annotations

import json
from urllib.parse import urlparse


def broker_address(text: str) -> tuple:
    """``mqtt://host[:port]`` or ``mqtts://host[:port]`` (TLS) → (host, port, tls); the port is 1883, or 8883 with
    TLS, unless given. Anything else is a ValueError that says so."""
    url = urlparse(text)
    if url.scheme not in ("mqtt", "mqtts"):
        raise ValueError(f"'{text}' is not mqtt://host[:port] or mqtts://host[:port]")
    tls = url.scheme == "mqtts"
    try:
        port = url.port or (8883 if tls else 1883)
    except ValueError:
        raise ValueError(f"'{text}' is not {url.scheme}://host[:port]: its port is not a number") from None
    return url.hostname or "localhost", port, tls


def parse_broker(text: str) -> tuple:
    """``mqtt://host[:port]`` → (host, port). Anything else is a ValueError that says so."""
    if urlparse(text).scheme != "mqtt":
        raise ValueError(f"'{text}' is not mqtt://host[:port]")
    host, port, _ = broker_address(text)
    return host, port


def parse_topic(site: str, topic: str):
    """``ps/<site>/<name>/<kind>`` → (name, kind); any other topic → None."""
    parts = topic.split("/")
    if len(parts) != 4 or parts[0] != "ps" or parts[1] != site:
        return None
    return parts[2], parts[3]


class Link:
    """Publishes on ``ps/<site>/<name>/<kind>``; only ``state`` is retained."""

    def __init__(self, client, site: str):
        self.client, self.site = client, site

    def publish(self, device_id: str, kind: str, payload: dict) -> None:
        self.client.publish(f"ps/{self.site}/{device_id}/{kind}", json.dumps(payload), retain=(kind == "state"))

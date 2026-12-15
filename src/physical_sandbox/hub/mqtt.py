"""``psbx stage --broker``: the stage on an MQTT broker.

Connected, the stage listens to every site's states and events (``ps/+/+/state`` and ``ps/+/+/event``) and gives
them to the hub as live messages (``Hub.push`` with source ``mqtt``): the hub shows its own site's, and tells in its
status that another site's motion is coming (``otherSite``) without showing it. Another site's retained states are
not given: they may be long gone. The subscription stays as it is when the stage's site changes. It sends out what it gives out itself: what the hand moves and the
states of a record it plays (a state retained, as ``psbx sim run`` sends them). What it sent is not taken back: on
MQTT 5 it subscribes with "no local"; a broker that speaks only 3.1.1 is connected to again with it, and then what
was sent is remembered for a few seconds (topic and bytes) and dropped when it comes back.

paho's own loop connects again when the connection is lost. Nothing here touches paho while the hub's lock is held:
what the hub gives out is queued and sent from a thread of its own.
"""
from __future__ import annotations

import json
import queue
import threading
import time

from ..errors import InputError
from ..sim.link import broker_address

ECHO_S = 5.0  # how long a message sent is remembered, on MQTT 3.1.1, to drop it when it comes back
PASSWORD_ENV = "PSBX_MQTT_PASSWORD"


def paho_client(v5: bool):
    """A paho client speaking MQTT 5, or 3.1.1."""
    import paho.mqtt.client as mqtt

    return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, protocol=mqtt.MQTTv5 if v5 else mqtt.MQTTv311)


def password_for(username, environ, ask):
    """The broker's password: none without a user name; else ``PSBX_MQTT_PASSWORD``, else asked (``ask(prompt)``,
    as ``getpass`` asks: nothing shown)."""
    if not username:
        return None
    given = environ.get(PASSWORD_ENV)
    return given if given is not None else ask(f"MQTT password for {username}: ")


def _failed(reason) -> bool:
    return bool(getattr(reason, "is_failure", reason))


def _unsupported_protocol(reason) -> bool:
    return getattr(reason, "value", reason) == 132 or "protocol version" in str(reason).lower()


TOPICS = ["ps/+/+/state", "ps/+/+/event"]  # every site's: the hub tells another site's motion without showing it


class MqttBridge:
    """The hub on a broker. ``make_client(v5)`` makes the paho client (a stand-in in the tests); ``say`` tells the
    terminal; ``sync`` sends at once instead of from a thread (the tests); ``now`` is in seconds."""

    def __init__(self, hub, broker: str, site: str | None = None, username: str | None = None, password: str | None = None,
                 make_client=None, say=print, sync: bool = False, now=time.monotonic):
        try:
            self.host, self.port, self.tls = broker_address(broker)
        except ValueError as e:
            raise InputError(f"--broker: {e}") from None
        self.hub, self.broker, self.username, self.password = hub, broker, username, password
        self.make_client = make_client or paho_client
        self.say, self.sync, self.now = say, sync, now
        self.wanted_site = site
        self.site = None
        self.client = None
        self.v5 = True
        self._sent: list = []  # on MQTT 3.1.1: [(until, topic, bytes)] of what was sent lately
        self._sent_lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._worker = None

    # ---- starting and stopping ----

    def start(self) -> None:
        if self.wanted_site:
            self.hub.set_site(self.wanted_site)
        self.site = self.hub.scene()["site"]
        self.hub.on_out = self._out
        self.hub.on_site = self._site_changed
        if not self.sync:
            self._worker = threading.Thread(target=self._work, name="psbx-mqtt", daemon=True)
            self._worker.start()
        self._connect(v5=True)

    def stop(self) -> None:
        self.hub.on_out = self.hub.on_site = None
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=5)
            self._worker = None
        client, self.client = self.client, None
        if client is not None:
            client.loop_stop()
            client.disconnect()
        self._connected(False)

    def _connect(self, v5: bool) -> None:
        self.v5 = v5
        client = self.make_client(v5)
        if self.username:
            client.username_pw_set(self.username, self.password)
        if self.tls:
            client.tls_set()
        client.on_connect, client.on_disconnect, client.on_message = self._on_connect, self._on_disconnect, self._on_message
        client.reconnect_delay_set(min_delay=1, max_delay=30)
        self.client = client
        client.connect_async(self.host, self.port)
        client.loop_start()

    def _connected(self, yes: bool) -> None:
        with self.hub.lock:
            if self.hub.mqtt != yes:
                self.hub.mqtt = yes
                self.hub.publish_status()

    # ---- paho's callbacks (on its thread) ----

    def _on_connect(self, client, userdata, flags, reason, properties=None) -> None:
        if client is not self.client:
            return
        if _failed(reason):
            self._connected(False)
            if self.v5 and _unsupported_protocol(reason):
                self.say(f"the broker {self.broker} speaks MQTT 3.1.1: connecting again with it")
                client.loop_stop()
                client.disconnect()
                self._connect(v5=False)
                return
            self.say(f"the broker {self.broker} refused the connection: {reason}")
            return
        self._subscribe(client)
        self._connected(True)
        self.say(f"connected to the broker {self.broker} (MQTT {'5' if self.v5 else '3.1.1'}); site '{self.site}'")

    def _on_disconnect(self, client, userdata, flags, reason, properties=None) -> None:
        if client is not self.client:
            return
        self._connected(False)
        self.say(f"the connection to the broker {self.broker} was lost ({reason}); trying again")

    def _on_message(self, client, userdata, message) -> None:
        payload = bytes(message.payload)
        if not self.v5 and self._echo(message.topic, payload):
            return
        # Another site's retained state was kept on the broker, maybe long ago: it says nothing of what moves now
        if getattr(message, "retain", False) and not message.topic.startswith(f"ps/{self.site}/"):
            return
        self.hub.push({"topic": message.topic, "payload": payload}, "mqtt")

    def _subscribe(self, client) -> None:
        if self.v5:
            from paho.mqtt.subscribeoptions import SubscribeOptions

            client.subscribe([(t, SubscribeOptions(qos=0, noLocal=True)) for t in TOPICS])
        else:
            client.subscribe([(t, 0) for t in TOPICS])

    # ---- what the hub gives out (with its lock held: queued, unless sync) ----

    def _out(self, message: dict) -> None:
        self._do(("send", message["topic"], message["payload"]))

    def _site_changed(self, site: str) -> None:
        self._do(("site", site))

    def _do(self, job) -> None:
        if self.sync:
            self._run(job)
        else:
            self._queue.put(job)

    def _work(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            try:
                self._run(job)
            except Exception as e:  # noqa: BLE001 - one message that cannot be sent does not stop the rest
                self.say(f"could not send to the broker: {e}")

    def _run(self, job) -> None:
        client = self.client
        if job[0] == "site":
            self.site = job[1]  # every site is listened to already: only which retained states count changes
            return
        _, topic, payload = job
        if client is None or not self.hub.mqtt:
            return  # the broker is away: what flows now is not kept for it
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if not self.v5:
            with self._sent_lock:
                self._sent.append((self.now() + ECHO_S, topic, raw))
        client.publish(topic, raw, qos=0, retain=topic.endswith("/state"))

    def _echo(self, topic: str, raw: bytes) -> bool:
        """Whether ``topic``/``raw`` is one this stage sent a moment ago (it is then forgotten)."""
        now = self.now()
        with self._sent_lock:
            self._sent = [s for s in self._sent if s[0] > now]
            for i, (_, t, r) in enumerate(self._sent):
                if t == topic and r == raw:
                    del self._sent[i]
                    return True
        return False

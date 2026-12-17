"""For the stage's tests: a clock that goes when told, and a hub in a folder with what it published."""
from physical_sandbox.hub.core import Hub


class FakeClock:
    def __init__(self, now=1_000_000):
        self._now, self._timers = now, []

    def now(self):
        return self._now

    def set_timeout(self, fn, ms):
        timer = [self._now + ms, fn]
        self._timers.append(timer)
        return timer

    def clear_timeout(self, timer):
        if timer in self._timers:
            self._timers.remove(timer)

    def go(self, ms):
        """Let ``ms`` pass, running what falls due, in order."""
        end = self._now + ms
        while True:
            due = sorted((t for t in self._timers if t[0] <= end), key=lambda t: t[0])
            if not due:
                break
            self._timers.remove(due[0])
            self._now = max(self._now, due[0][0])
            due[0][1]()
        self._now = end


class Said:
    """What a hub published, in order: ``(topic, data, retain)``."""

    def __init__(self):
        self.all = []

    def __call__(self, topic, data, retain=False):
        self.all.append((topic, data, retain))

    def of(self, topic):
        return [data for t, data, _ in self.all if t == f"ps-pane/{topic}"]

    def topics(self):
        return [t.split("/", 1)[1] for t, _, _ in self.all]

    def clear(self):
        self.all = []


BUNDLES = {
    "t/mini:1": {"displayName": "Mini", "kind": "machine", "links": {}},
    "t/crate:1": {"displayName": "Crate", "kind": "object", "dimensions": [0.4, 0.3, 0.2], "links": {}},
    "t/ball:1": {"displayName": "Ball", "kind": "object", "links": {}},
    "t/statue:1": {"displayName": "Statue", "kind": "object", "dimensions": {"lengthM": 10.3, "widthM": 6.8, "heightM": 4.3},
                   "links": {"base": {"visuals": [{"mesh": "assets/statue.bin"}]}}},
    "t/block:1": {"displayName": "Block", "kind": "object", "dimensions": {"lengthM": 1.2, "widthM": 0.8, "heightM": 0.5}, "links": {}},
    "cart": {"displayName": "Cart", "kind": "machine", "locomotion": "WheeledDifferential", "links": {}},
}


def make_hub(folder, clock=None, bundles=BUNDLES, **more):
    said = Said()
    hub = Hub(str(folder), publish=said, clock=clock or FakeClock(), bundle_of=lambda product: bundles.get(product), **more)
    return hub, said

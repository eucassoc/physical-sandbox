"""What a field writes as a recording: every item a box of its own size, as PS.com needs to open it (no mujoco)."""
from types import SimpleNamespace

from physical_sandbox.sim.record import DEFAULT_ITEM_SIZE_M, RecordWriter

SPEC = SimpleNamespace(machine={"deviceId": "arm", "product": "t/arm:1"})


def positive_three(size) -> bool:
    return isinstance(size, list) and len(size) == 3 and all(isinstance(v, float) and v > 0 for v in size)


def test_every_item_is_written_with_its_size_in_metres():
    writer = RecordWriter(SPEC, sizes={"tray-1": (0.14, 0.14, 0.04), "box-1": [0.04, 0.04, 0.04]})
    writer.item_state(0.0, "tray-1", [0.47, 0.15, 1.025], force=True)
    writer.item_state(0.0, "box-1", [0.45, 0.0, 1.03], force=True)
    items = [d for d in writer.record("t")["equipment"]["devices"] if d.get("type") == "item"]
    assert items == [{"id": "tray-1", "type": "item", "parent": "site", "shape": {"sizeM": [0.14, 0.14, 0.04]}},
                     {"id": "box-1", "type": "item", "parent": "site", "shape": {"sizeM": [0.04, 0.04, 0.04]}}]


def test_an_item_of_no_known_size_or_of_no_size_is_written_as_the_stages_default_box():
    writer = RecordWriter(SPEC, sizes={"flat": [0.3, 0.3, 0.0], "odd": [0.1, float("nan"), 0.1]})
    for item_id in ("unknown", "flat", "odd"):
        writer.item_state(0.0, item_id, [0, 0, 0], force=True)
    items = [d for d in writer.record()["equipment"]["devices"] if d.get("type") == "item"]
    assert [d["shape"]["sizeM"] for d in items] == [list(DEFAULT_ITEM_SIZE_M)] * 3
    assert all(positive_three(d["shape"]["sizeM"]) for d in items)
    assert DEFAULT_ITEM_SIZE_M == (0.2, 0.2, 0.2)

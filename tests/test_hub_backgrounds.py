"""A background's file: what it is by its first bytes, the name it is kept under, where a 3D one stands (its
frame), and the files a USD names that are not in it. The cases are the Node-RED pane's (its
tests/background-kind.test.ts, usd-refs.test.ts, background-frame.test.ts)."""
import gzip
import json
import struct
import zlib
from pathlib import Path

import pytest

from physical_sandbox.hub import backgrounds as b

FIXTURES = Path(__file__).parent / "fixtures"
OCTETS = "application/octet-stream"
SPLAT_FIELDS = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "f_rest_0", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def ply(properties, newline="\n"):
    lines = ["ply", "format binary_little_endian 1.0", "comment made in a test", "element vertex 2", *[f"property float {n}" for n in properties], "end_header"]
    return (newline.join(lines) + newline).encode("latin1") + bytes(16)


def zip_head(name, body=b"#usda 1.0\n"):
    """The first local header of a zip whose first entry is ``name`` (stored, as USDZ requires), then its bytes."""
    raw = name.encode()
    return struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, 0, 0, len(body), len(body), len(raw), 0) + raw + body


def spz(version):
    return b"NGSP" + bytes([version, 0, 0, 0, 0x69, 0x26, 0x11, 0x00, 3, 12, 0, 6]) + bytes(64)


def test_a_3dgs_ply_is_told_by_its_header_fields_a_plain_point_cloud_is_not():
    splat = {"kind": "splat", "type": OCTETS, "format": "ply"}
    assert b.background_kind(ply(SPLAT_FIELDS)) == splat and b.background_kind(ply(SPLAT_FIELDS, "\r\n")) == splat
    assert b.background_kind(ply(["x", "y", "z", "red", "green", "blue"])) is None
    assert b.background_kind(ply(["x", "y", "z"]) + b"f_dc_0 opacity scale_0 rot_0") is None       # after end_header is body
    assert b.background_kind(b"ply\nformat binary_little_endian 1.0\nproperty float f_dc_0\n") is None  # a header that never ends


def test_an_spz_is_told_by_ngsp_bare_or_inside_gzip_other_gzip_is_not():
    splat = {"kind": "splat", "type": OCTETS, "format": "spz"}
    assert b.background_kind(spz(4)) == splat and b.background_kind(gzip.compress(spz(2))) == splat and b.background_kind(gzip.compress(spz(3))) == splat
    big = gzip.compress(spz(2) + bytes((i * 7919) % 251 for i in range(200_000)))
    assert b.background_kind(big[:4096]) == splat                       # only the head of a large gzip is at hand
    assert b.background_kind(gzip.compress(b"hello, this is not a splat")) is None
    assert b.background_kind(bytes([0x1F, 0x8B, 0x08, 0x00, 0xFF, 0xFF])) is None


def test_a_usda_a_usdc_and_a_usdz_whose_first_entry_is_a_layer_are_usd_another_zip_is_not():
    assert b.background_kind(b'#usda 1.0\n(\n    upAxis = "Z"\n)\n') == {"kind": "usd", "type": OCTETS, "format": "usda"}
    assert b.background_kind(b"PXR-USDC" + bytes([0, 8, 0, 0, 0, 0, 0, 0])) == {"kind": "usd", "type": OCTETS, "format": "usdc"}
    for name in ("scene.usda", "scene.usdc", "scene.usd", "deep/in/a/folder.usdc"):
        assert b.background_kind(zip_head(name)) == {"kind": "usd", "type": OCTETS, "format": "usdz"}, name
    for other in (zip_head("textures/floor.png"), zip_head("word/document.xml"), zip_head("scene.usda")[:34], b"#usd 1.0\n", b"PXR-USD"):
        assert b.background_kind(other) is None


def test_stills_and_videos_are_told_by_their_first_bytes():
    cases = {bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0]): ("still", "image/png"), bytes([0xFF, 0xD8, 0xFF, 0xE0, 0, 0]): ("still", "image/jpeg"),
             b"RIFF" + bytes(4) + b"WEBP": ("still", "image/webp"), bytes([0x1A, 0x45, 0xDF, 0xA3, 0, 0]): ("video", "video/webm"),
             bytes(4) + b"ftypisom": ("video", "video/mp4"), bytes(4) + b"ftypqt  ": ("video", "video/quicktime"), bytes(4) + b"moov" + bytes(4): ("video", "video/quicktime")}
    for head, (kind, kind_type) in cases.items():
        assert b.media_kind(head) == {"kind": kind, "type": kind_type} == b.background_kind(head)
    for other in (b"", b"GIF89a", b"<html>", b"%PDF-1.4", bytes([0xFF, 0xD8])):
        assert b.media_kind(other) is None and b.background_kind(other) is None


@pytest.mark.parametrize("given, name", [("desk.jpg", "desk.jpg"), ("C:\\photos\\desk.jpg", "desk.jpg"), ("/home/a/../b/room.ply", "room.ply"), ("..hidden", "hidden"),
                                         ("a..b...c.png", "a.b.c.png"), ("a\x00b\x1f.png", "ab.png"), ("  spaced.png ", "spaced.png"), ("", "background"),
                                         ("...", "background"), (None, "background"), ("床の写真.jpg", "床の写真.jpg"), ("x" * 150 + ".jpg", "x" * 100), ("あ" * 90, "あ" * 66)])
def test_the_name_a_background_is_kept_under(given, name):
    assert b.safe_name(given) == name


def _zip(entries, deflate=False):
    locals_, centrals, offset = [], [], 0
    for name, content in entries:
        raw = content if isinstance(content, bytes) else content.encode()
        data = zlib.compress(raw)[2:-4] if deflate else raw
        n = name.encode()
        method = 8 if deflate else 0
        locals_ += [struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, method, 0, 0, 0, len(data), len(raw), len(n), 0), n, data]
        centrals += [struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, method, 0, 0, 0, len(data), len(raw), len(n), 0, 0, 0, 0, 0, offset), n]
        offset += 30 + len(n) + len(data)
    directory = b"".join(centrals)
    return b"".join(locals_) + directory + struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(entries), len(entries), len(directory), offset, 0)


def layer(body):
    return f'#usda 1.0\n(\n    metersPerUnit = 0.01\n    upAxis = "Z"\n)\n\n{body}\n'


FLAT = layer('def Xform "World" {\n    def Mesh "Box" {\n        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]\n    }\n}')


def test_a_reference_to_another_file_is_found_and_named():
    text = layer('(\n    subLayers = [@./base.usda@]\n)\ndef "Rack" (\n    prepend references = @props/rack.usd@</Rack>\n) {}\ndef "Other" (\n    references = [@@@odd @name.usd@@@]\n) {}')
    assert b.usd_outside_refs(text.encode()) == ["./base.usda", "props/rack.usd", "odd @name.usd"]
    assert b.usd_outside_refs(layer('def "Heavy" (\n    payload = @omniverse://server/props/heavy.usd@\n) {}').encode()) == ["omniverse://server/props/heavy.usd"]


def test_a_texture_inside_the_usdz_is_not_a_reference_one_outside_it_is():
    scene = layer('def Shader "A" {\n    asset inputs:file = @textures/in.png@\n}\ndef Shader "B" {\n    asset inputs:file = @../shared/out.png@\n}\ndef Shader "C" {\n    asset inputs:file = @./textures/in.png@\n}')
    assert b.usd_outside_refs(_zip([("scene.usda", scene), ("textures/in.png", "png bytes")])) == ["../shared/out.png"]
    nested = _zip([("scene/main.usda", layer('def Shader "A" {\n    asset inputs:file = @../textures/in.png@\n}')), ("textures/in.png", "png")])
    assert b.usd_outside_refs(nested) == []                                 # a layer in a folder: its paths are from its folder
    udim = _zip([("scene.usda", layer('def Shader "A" {\n    asset inputs:file = @tex/rack.<UDIM>.png@\n}')), ("tex/rack.1001.png", "png"), ("tex/rack.1002.png", "png")])
    assert b.usd_outside_refs(udim) == []                                   # a UDIM set is inside when its tiles are
    assert b.usd_outside_refs(_zip([("scene.usda", scene), ("textures/in.png", "png bytes")], deflate=True)) == ["../shared/out.png"]
    two = _zip([("scene.usda", layer('def "A" (\n    references = @parts/a.usda@\n) {}')), ("parts/a.usda", layer('def Shader "T" {\n    asset inputs:file = @gone.png@\n}'))])
    assert b.usd_outside_refs(two) == ["gone.png"]                          # another layer of the usdz is looked through as well


def test_an_mdl_source_asset_is_not_a_reference_and_a_flat_usda_names_none():
    text = layer('def Shader "Omni" {\n    uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@\n    uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"\n    asset inputs:diffuse_texture = @T_Albedo.png@\n}')
    assert b.usd_outside_refs(text.encode()) == ["T_Albedo.png"] and b.usd_outside_refs(_zip([("scene.usda", text), ("T_Albedo.png", "png")])) == []
    assert b.usd_outside_refs(FLAT.encode()) == [] and b.usd_outside_refs(_zip([("scene.usda", FLAT)])) == []
    assert b.usd_outside_refs(layer('def Shader "A" {\n    asset inputs:file = @@\n}').encode()) == []


def test_a_usdc_names_what_it_refers_to_from_its_tokens(tmp_path):
    with_refs = (FIXTURES / "usdc-with-reference.usdc").read_bytes()
    assert sorted(b.usd_outside_refs(with_refs)) == ["base_layer.usda", "omniverse://server/props/heavy.usd", "props/rack.usd", "textures/floor.png"]
    assert b.usd_outside_refs((FIXTURES / "usdc-inlined-double3.usdc").read_bytes()) == []
    usdz = _zip([("scene.usdc", with_refs), ("textures/floor.png", "png")])
    assert sorted(b.usd_outside_refs(usdz)) == ["base_layer.usda", "omniverse://server/props/heavy.usd", "props/rack.usd"]
    (tmp_path / "scene.usdz").write_bytes(usdz)
    assert sorted(b.usd_outside_refs_of_file(str(tmp_path / "scene.usdz"))) == sorted(b.usd_outside_refs(usdz))   # read in parts
    assert b.usd_outside_refs(b"PXR-USDC" + bytes(80)) == [] and b.usd_outside_refs(b"PK\x03\x04broken") == []


FRAME = {"v": 1, "matrix": [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 2, 0.5, 3, 1], "points": [{"x": 0, "y": 0, "z": 0}, {"x": 1, "y": 0, "z": 0}, {"x": 1, "y": 2, "z": 0}, {"x": 0, "y": 2, "z": 0}],
         "edgesM": [1, 2], "sha256": "a" * 64, "bytes": 10}


def test_a_frame_is_used_only_for_the_very_file_it_was_made_on(tmp_path):
    b.write_frame(str(tmp_path), "room.ply", FRAME)
    assert json.loads((tmp_path / "room.ply.frame.json").read_text()) == FRAME and b.is_frame_file("room.ply.frame.json") and not b.is_frame_file("room.ply")
    assert b.read_frame(str(tmp_path), "room.ply", {"sha256": "a" * 64, "bytes": 10}) == FRAME
    assert b.read_frame(str(tmp_path), "room.ply", {"sha256": "b" * 64, "bytes": 10}) is None
    assert b.read_frame(str(tmp_path), "room.ply", {"sha256": "a" * 64, "bytes": 11}) is None
    assert b.read_frame(str(tmp_path), "other.ply", {"sha256": "a" * 64, "bytes": 10}) is None
    for bad in ("{", json.dumps({**FRAME, "v": 2}), json.dumps({**FRAME, "matrix": [1] * 15}), json.dumps({**FRAME, "edgesM": [1, 0]}), json.dumps({**FRAME, "points": FRAME["points"][:3]})):
        (tmp_path / "bad.ply.frame.json").write_text(bad)
        assert b.read_frame(str(tmp_path), "bad.ply", {"sha256": "a" * 64, "bytes": 10}) is None


def test_a_frames_floor_is_its_points_through_its_matrix_on_the_ground():
    assert b.floor_of_frame(FRAME) == {"corners": [{"x": 2, "y": 0, "z": 3}, {"x": 3, "y": 0, "z": 3}, {"x": 3, "y": 0, "z": 1}, {"x": 2, "y": 0, "z": 1}], "edgesM": [1, 2]}

"""A background's file: what it is, by its first bytes only (never by its name); the name it is kept under; where a
3D one stands on the site (its ``.frame.json``); and the files a USD refers to that are not in it.

The same rules as the Node-RED pane's server (its ``core/background-kind.ts``, ``core/usd-refs.ts`` and
``plugin/background-frame.ts``), since the page is the same one and the files are kept the same way.
"""
from __future__ import annotations

import json
import os
import posixpath
import re
import struct
import zlib

from .._atomic import write_text_atomic

KIND_HEAD_BYTES = 64 * 1024   # how many first bytes background_kind looks at, at most
BACKGROUND_LIMIT = 50 * 1024 * 1024        # a picture or a video
SCENE_FILE_LIMIT = 1024 * 1024 * 1024      # a 3DGS or a USD
COLLISION_FILE_LIMIT = 200 * 1024 * 1024   # a 3DGS's collision mesh
NAME_MAX_BYTES = 200

_OCTETS = "application/octet-stream"
_SPLAT_FIELDS = ("f_dc_0", "opacity", "scale_0", "rot_0")  # what every 3D Gaussian splat .ply carries; a plain point cloud has none
_GZIP_PEEK_BYTES = 4096


def media_kind(head: bytes) -> dict | None:
    """What a picture or a video is, by its first bytes: PNG, JPEG, WebP, MP4, QuickTime or WebM."""
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return {"kind": "still", "type": "image/png"}
    if head[:3] == b"\xff\xd8\xff":
        return {"kind": "still", "type": "image/jpeg"}
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return {"kind": "still", "type": "image/webp"}
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return {"kind": "video", "type": "video/webm"}
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return {"kind": "video", "type": "video/quicktime" if head[8:12] == b"qt  " else "video/mp4"}
    if len(head) >= 8 and head[4:8] in (b"moov", b"mdat", b"wide", b"free", b"skip"):
        return {"kind": "video", "type": "video/quicktime"}
    return None


def _splat_ply(head: bytes) -> bool:
    """Whether a PLY header, ended within ``head``, has every splat field among its properties."""
    text = head.decode("latin1")
    end = re.search(r"\r?\nend_header\r?\n", text)
    if not end:
        return False
    names = {words[-1] for words in (line.split() for line in re.split(r"\r?\n", text[: end.start()])) if words and words[0] == "property"}
    return all(f in names for f in _SPLAT_FIELDS)


def _gzipped_spz(head: bytes) -> bool:
    """Whether a gzip opens, as far as its head goes, onto ``NGSP``."""
    try:
        return zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(head[:_GZIP_PEEK_BYTES], 64)[:4] == b"NGSP"
    except zlib.error:
        return False


def _usdz_layer_first(head: bytes) -> bool:
    """Whether a zip's first local entry is named as a USD layer."""
    if len(head) < 30:
        return False
    n = struct.unpack_from("<H", head, 26)[0]
    if n == 0 or len(head) < 30 + n:
        return False
    return re.search(r"\.usd[ac]?$", head[30:30 + n].decode("utf-8", "replace").lower()) is not None


def background_kind(head: bytes) -> dict | None:
    """``{kind, type, format?}`` of a background file by its first bytes (``KIND_HEAD_BYTES`` are enough): a
    picture or a video, a 3DGS (``.ply`` with the splat fields, ``.spz``) or a USD (``.usda``, ``.usdc``, a
    ``.usdz`` whose first entry is a layer); None for anything else."""
    media = media_kind(head)
    if media:
        return media
    head = head[:KIND_HEAD_BYTES]
    if head.startswith((b"ply\n", b"ply\r\n")):
        return {"kind": "splat", "type": _OCTETS, "format": "ply"} if _splat_ply(head) else None
    if head.startswith(b"NGSP"):
        return {"kind": "splat", "type": _OCTETS, "format": "spz"}
    if head[:2] == b"\x1f\x8b":
        return {"kind": "splat", "type": _OCTETS, "format": "spz"} if _gzipped_spz(head) else None
    if head.startswith(b"#usda "):
        return {"kind": "usd", "type": _OCTETS, "format": "usda"}
    if head.startswith(b"PXR-USDC"):
        return {"kind": "usd", "type": _OCTETS, "format": "usdc"}
    if head.startswith(b"PK\x03\x04"):
        return {"kind": "usd", "type": _OCTETS, "format": "usdz"} if _usdz_layer_first(head) else None
    return None


def is_glb(head: bytes) -> bool:
    """Whether the first bytes are a binary glTF 2 (its header: ``glTF``, version 2)."""
    return len(head) >= 12 and head[:4] == b"glTF" and struct.unpack_from("<I", head, 4)[0] == 2


def safe_name(given) -> str:
    """A file name to keep a background under: the last part of what was given, without control characters or
    leading dots, at most 100 characters and ``NAME_MAX_BYTES`` bytes (whole characters)."""
    last = re.split(r"[\\/]", given if isinstance(given, str) else "")[-1]
    clean = re.sub(r"^\.+", "", re.sub(r"\.{2,}", ".", re.sub(r"[\x00-\x1f\x7f]", "", last))).strip()[:100]
    while len(clean.encode()) > NAME_MAX_BYTES:
        clean = clean[:-1]
    return clean.strip() or "background"


def collision_file_name(splat_sha256: str) -> str:
    """A 3DGS's collision mesh is kept by the 3DGS file itself (its sha256), not its name, as a frame is."""
    return f"{splat_sha256}.collision.glb"


def is_collision_file(file: str) -> bool:
    return file.endswith(".collision.glb")


# ---- where a 3D background stands: <name>.frame.json beside the file ----

_FRAME_SUFFIX = ".frame.json"


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def is_frame_file(file: str) -> bool:
    return file.endswith(_FRAME_SUFFIX)


def _frame_of(raw) -> dict | None:
    if not isinstance(raw, dict) or raw.get("v") != 1:
        return None
    matrix, points, edges, sha, size = (raw.get(k) for k in ("matrix", "points", "edgesM", "sha256", "bytes"))
    if not (isinstance(matrix, list) and len(matrix) == 16 and all(_finite(v) for v in matrix)):
        return None
    if not (isinstance(points, list) and len(points) == 4 and all(isinstance(p, dict) and all(_finite(p.get(k)) for k in "xyz") for p in points)):
        return None
    if not (isinstance(edges, list) and len(edges) == 2 and all(_finite(e) and e > 0 for e in edges)):
        return None
    if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha) and _finite(size) and size >= 0):
        return None
    return {"v": 1, "matrix": list(matrix), "points": [{k: p[k] for k in "xyz"} for p in points], "edgesM": list(edges), "sha256": sha, "bytes": size}


def read_frame(folder: str, name: str, file: dict) -> dict | None:
    """The frame of ``name`` when it was made on this very file (``file``: its sha256 and size), else None. One
    that cannot be read is treated as none: the background opens with no floor, and the person decides it again."""
    try:
        with open(os.path.join(folder, name + _FRAME_SUFFIX), encoding="utf-8") as f:
            frame = _frame_of(json.load(f))
    except (OSError, ValueError):
        return None
    return frame if frame and frame["sha256"] == file.get("sha256") and frame["bytes"] == file.get("bytes") else None


def write_frame(folder: str, name: str, frame: dict) -> None:
    os.makedirs(folder, exist_ok=True)
    write_text_atomic(os.path.join(folder, name + _FRAME_SUFFIX), json.dumps(frame, indent=1) + "\n")


def floor_of_frame(frame: dict) -> dict:
    """The site's floor a frame gives: its points through its matrix (file → site, column-major), on Y = 0."""
    m = frame["matrix"]

    def clean(v: float) -> float:
        return round(v * 1e9) / 1e9 + 0

    return {"corners": [{"x": clean(m[0] * p["x"] + m[4] * p["y"] + m[8] * p["z"] + m[12]), "y": 0,
                         "z": clean(m[2] * p["x"] + m[6] * p["y"] + m[10] * p["z"] + m[14])} for p in frame["points"]],
            "edgesM": list(frame["edgesM"])}


# ---- the files a USD refers to that are not in it ----
#
# What the page's USD loader would pass over in silence. A USD background must be one file: one that names others
# is refused where it is received, naming them. Looked for: every asset path of a layer (sublayers, references,
# payloads, a material's textures) that is not inside the .usdz. Not looked for: MDL modules, which a browser never
# uses (refusing them would refuse every Isaac Sim export).

_ASSET_FILE = re.compile(r"\.(usd[acz]?|png|jpe?g|exr|hdr|tiff?|ktx2?|webp|bmp|tga|vdb|abc|obj|gltf|glb|mtlx|osl)$", re.I)
_ADDRESS = re.compile(r"^[a-z][a-z0-9+.-]*://", re.I)


def _is_mdl(path: str) -> bool:
    return re.search(r"\.mdl$", path, re.I) is not None or path.startswith("::")


def _usda_paths(text: str) -> list:
    """The asset paths written in a .usda's text (``@...@``, ``@@@...@@@``), in order."""
    return [m.group(1) if m.group(1) is not None else m.group(2) or "" for m in re.finditer(r"@@@([\s\S]*?)@@@|@([^@\n]*)@", text)]


def _lz4_block(data: bytes, limit: int) -> bytes:
    """One LZ4 block, opened (at most ``limit`` bytes out)."""
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        token = data[i]
        i += 1
        length = token >> 4
        if length == 15:
            while True:
                more = data[i]
                i += 1
                length += more
                if more != 255:
                    break
        out += data[i:i + length]
        i += length
        if i >= n:
            break
        offset = data[i] | (data[i + 1] << 8)
        i += 2
        if offset == 0 or offset > len(out):
            raise ValueError("not an LZ4 block")
        length = token & 15
        if length == 15:
            while True:
                more = data[i]
                i += 1
                length += more
                if more != 255:
                    break
        length += 4
        if len(out) + length > limit:
            raise ValueError("an LZ4 block larger than it says")
        for _ in range(length):  # the copy may run over what it is writing
            out.append(out[-offset])
    return bytes(out)


def _usdc_tokens(data: bytes) -> list:
    """The tokens of a .usdc (its strings: names, and the paths it refers to), by its table of contents."""
    if len(data) < 88 or data[:8] != b"PXR-USDC":
        return []
    version = tuple(data[8:11])
    toc = struct.unpack_from("<q", data, 16)[0]
    count = struct.unpack_from("<Q", data, toc)[0]
    for k in range(min(count, 64)):
        at = toc + 8 + k * 32
        name = data[at:at + 16].split(b"\0", 1)[0]
        start, _size = struct.unpack_from("<qq", data, at + 16)
        if name != b"TOKENS":
            continue
        n_tokens = struct.unpack_from("<Q", data, start)[0]
        if version < (0, 4, 0):
            size = struct.unpack_from("<Q", data, start + 8)[0]
            raw = data[start + 16:start + 16 + size]
        else:
            plain, packed = struct.unpack_from("<QQ", data, start + 8)
            body = data[start + 24:start + 24 + packed]
            if plain > 256 * 1024 * 1024 or not body:
                return []
            chunks = body[0]  # USD's framing of LZ4: how many chunks, 0 for one block
            if chunks == 0:
                raw = _lz4_block(body[1:], plain)
            else:
                raw, at2 = b"", 1
                for _ in range(chunks):
                    size = struct.unpack_from("<i", body, at2)[0]
                    raw += _lz4_block(body[at2 + 4:at2 + 4 + size], plain)
                    at2 += 4 + size
        return [t.decode("utf-8", "replace") for t in raw.split(b"\0")[:n_tokens]]
    return []


def _usdc_paths(data: bytes) -> list:
    """The tokens of a .usdc that are file paths or addresses."""
    try:
        tokens = _usdc_tokens(data)
    except (struct.error, ValueError, IndexError):
        return []
    return [t for t in tokens if t and not re.search(r"\s", t) and (_ADDRESS.search(t) or _ASSET_FILE.search(t.replace("<UDIM>", "1001")))]


def _layer_paths(data: bytes) -> list:
    return _usdc_paths(data) if data[:8] == b"PXR-USDC" else _usda_paths(data.decode("utf-8", "replace"))


def _zip_entries(size: int, read) -> list:
    """``(name, method, size, data at)`` of a zip's entries, by its central directory."""
    tail_length = min(size, 65557)
    tail = read(size - tail_length, tail_length)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0 or end + 22 > len(tail):
        return []
    count, dir_size, dir_at = struct.unpack_from("<HII", tail, end + 10)
    directory = read(dir_at, dir_size)
    entries, at = [], 0
    for _ in range(count):
        if at + 46 > len(directory) or directory[at:at + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", directory, at + 10)[0]
        packed = struct.unpack_from("<I", directory, at + 20)[0]
        n_name, n_extra, n_comment = struct.unpack_from("<HHH", directory, at + 28)
        local_at = struct.unpack_from("<I", directory, at + 42)[0]
        name = directory[at + 46:at + 46 + n_name].decode("utf-8", "replace")
        local = read(local_at, 30)
        if len(local) == 30:
            entries.append((name, method, packed, local_at + 30 + struct.unpack_from("<H", local, 26)[0] + struct.unpack_from("<H", local, 28)[0]))
        at += 46 + n_name + n_extra + n_comment
    return entries


def _outside_refs(size: int, read) -> list:
    found: list = []

    def add(path: str) -> None:
        if path and not _is_mdl(path) and path not in found:
            found.append(path)

    if read(0, min(size, 4)) != b"PK\x03\x04":
        for path in _layer_paths(read(0, size)):
            add(path)
        return found
    entries = _zip_entries(size, read)
    names = {posixpath.normpath(e[0]) for e in entries}

    def inside(layer: str, path: str) -> bool:
        if _ADDRESS.search(path) or path.startswith("/"):
            return False
        full = posixpath.normpath(posixpath.join(posixpath.dirname(layer), path))
        if full.startswith("../"):
            return False
        if "<UDIM>" in full:
            pattern = re.compile("^" + r"\d{4}".join(re.escape(part) for part in full.split("<UDIM>")) + "$")
            return any(pattern.search(name) for name in names)
        return full in names

    for name, method, packed, data_at in entries:
        if not re.search(r"\.usd[ac]?$", name, re.I):
            continue
        data = read(data_at, packed)
        if method == 8:
            try:
                data = zlib.decompress(data, -zlib.MAX_WBITS)
            except zlib.error:
                continue
        elif method != 0:
            continue
        for path in _layer_paths(data):
            if path and not _is_mdl(path) and not inside(name, path):
                add(path)
    return found


def usd_outside_refs(data: bytes) -> list:
    """The files a USD's bytes refer to that are not in it: each once, as written, in the order met."""
    return _outside_refs(len(data), lambda offset, length: data[max(0, offset):max(0, offset) + length])


def usd_outside_refs_of_file(path: str) -> list:
    """The same for a USD file on disk, reading a .usdz in parts (its directory and its layers only)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        def read(offset: int, length: int) -> bytes:
            f.seek(max(0, offset))
            return f.read(max(0, min(length, size - offset)))
        return _outside_refs(size, read)

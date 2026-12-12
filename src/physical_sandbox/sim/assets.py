"""The files of a field's scene (MJCF, meshes): not shipped, downloaded on first use from a fixed commit.

A list (``fields/<name>-assets.json``) names every file with its size and sha256. ``ensure_assets`` downloads them
into a temporary folder beside the cache folder, checks every one, and only then puts the folder in place: a folder
that is there is whole. With every file kept the network is not used.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from ..errors import InputError

FORMAT = "physical-sandbox.sim-assets/1"
_TIMEOUT_S = 60


class AssetError(InputError):
    """The assets cannot be had: which file, and what is wrong with it."""


def asset_list(name: str) -> dict:
    path = Path(__file__).parent / "fields" / f"{name}-assets.json"
    if not path.is_file():
        raise AssetError(f"there is no asset list named {name!r}")
    listed = json.loads(path.read_text(encoding="utf-8"))
    if listed.get("format") != FORMAT:
        raise AssetError(f"{path.name}: format must be {FORMAT!r}")
    return listed


def assets_dir(name: str, commit: str) -> Path:
    root = Path(os.environ.get("PS_CACHE_DIR", "~/.cache/physical-sandbox")).expanduser()
    return root / "sim" / name / commit


def kept(name: str) -> Path | None:
    """The folder of the assets when they are already here, else None. No network."""
    listed = asset_list(name)
    folder = assets_dir(name, listed["commit"])
    return folder if (folder / "SOURCE.json").is_file() else None


def _fetch(url: str, size: int, sha256: str, what: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as r:  # noqa: S310 - the url is the list's own
            body = r.read()
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:  # a cut-off body too
        raise AssetError(f"could not download {what} from {url} ({e}); the scene's files are downloaded once, "
                         "on first use, and need the network then") from None
    if len(body) != size:
        raise AssetError(f"{what}: downloaded {len(body)} bytes, the list says {size} (cut off, or not the listed file)")
    if hashlib.sha256(body).hexdigest() != sha256:
        raise AssetError(f"{what}: its sha256 does not match the list (not the listed file)")
    return body


def ensure_assets(name: str, say=None) -> Path:
    """The folder that holds the assets named ``name``, downloading them when they are not here yet.
    ``say(text)`` is told what is being downloaded (once)."""
    listed = asset_list(name)
    folder = assets_dir(name, listed["commit"])
    if (folder / "SOURCE.json").is_file():
        return folder
    tmp = folder.with_name(f".{folder.name}.partial-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    total = sum(f["bytes"] for f in listed["files"])
    if say:
        say(f"downloading the scene's files ({len(listed['files'])} files, {total / 1e6:.0f} MB) from {listed['source']}")
    try:
        for item in listed["files"]:
            rel = Path(item["path"])
            if rel.is_absolute() or ".." in rel.parts:
                raise AssetError(f"the list has an unsafe path {item['path']!r}")
            body = _fetch(listed["source"] + item["path"], item["bytes"], item["sha256"], item["path"])
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / rel).write_bytes(body)
        licence = listed["license_file"]
        (tmp / "MESH_LICENSE").write_bytes(_fetch(licence["url"], licence["bytes"], licence["sha256"], "the licence file"))
        # written last: a folder with this file has every file of the list, checked
        (tmp / "SOURCE.json").write_text(json.dumps({
            "source": listed["source"], "commit": listed["commit"], "origin": listed["origin"],
            "license": listed["license"], "fetched": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2) + "\n")
        folder.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(tmp, folder)
        except OSError:
            if not (folder / "SOURCE.json").is_file():  # not there because another run finished first
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return folder

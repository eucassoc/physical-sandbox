"""Records of PS.com on the stage: one opened by its name (``handle/name[:version]``), and the signed-in person's
own, listed. A record is pulled into psbx's cache as any catalog item is (checked by its sha256), so one opened
before opens again with PS.com away."""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path

from .. import catalog, push
from ..errors import CatalogError, InputError
from .server import Answer

QUICK_S = 5  # seconds a PS.com request may wait: the page waits on it

WORDS = {
    "offline": {"ja": "PS.com に接続できませんでした", "en": "PS.com could not be reached"},
    "not-found": {"ja": "記録が見つかりませんでした（{ref}）。非公開の記録は、ターミナルで psbx login を実行してから開いてください",
                  "en": "The record was not found ({ref}). For a private record, run psbx login in a terminal first"},
    "not-a-record": {"ja": "{ref} は記録ではありません", "en": "{ref} is not a record"},
    "bad-ref": {"ja": "記録は handle/name で指定してください", "en": "Give the record as handle/name"},
    "refused": {"ja": "PS.com から記録を取得できませんでした（{ref}）", "en": "The record could not be had from PS.com ({ref})"},
}


def _answer(status: int, reason: str, ref: str, detail: str = "") -> Answer:
    return Answer(status, reason, {lang: text.format(ref=ref) for lang, text in WORDS[reason].items()}, {"detail": detail} if detail else None)


def own_records(base: str) -> dict:
    """``{signedIn, rows: [{ref, version, title?}]}``: the signed-in person's records, newest first. Signed out,
    PS.com away or refusing: none."""
    token, handle = push.kept_token(base), push.login_status(base)["handle"]
    if not token or not handle:
        return {"signedIn": False, "rows": []}
    try:
        items = catalog.search(kind="record", owner="me", limit=500, base=base, token=token, timeout=QUICK_S)
    except (CatalogError, InputError):
        return {"signedIn": True, "rows": []}
    rows = []
    for item in items:
        ref, version = f"{item.get('handle')}/{item.get('name')}", item.get("latest_version")
        if item.get("handle") != handle or item.get("kind") != "record" or not isinstance(version, str):
            continue
        try:
            catalog.parse_ref(f"{ref}:{version}")
        except InputError:
            continue
        display = item.get("display") if isinstance(item.get("display"), dict) else {}
        title = display.get("ja") or display.get("en")
        rows.append({"ref": ref, "version": version, **({"title": title} if isinstance(title, str) and title else {})})
    return {"signedIn": True, "rows": rows}


def open_record(ref, base: str) -> dict:
    """``{record, ref, version, latest, own}`` of ``handle/name[:version]`` (no version: the latest). Refused in
    the page's words: ``bad-ref``, ``not-found`` (also another person's private one), ``not-a-record``, ``offline``."""
    try:
        handle, name, version = catalog.parse_ref(ref.strip() if isinstance(ref, str) else "")
    except InputError:
        raise _answer(400, "bad-ref", str(ref)) from None
    shown = f"{handle}/{name}" + ("" if version == "latest" else f":{version}")
    token, login = push.kept_token(base), push.login_status(base)
    try:
        folder = catalog.pull(shown, base=base, token=token, timeout=QUICK_S)
    except catalog._Offline as e:
        raise _answer(503, "offline", shown, str(e)) from None
    except CatalogError as e:
        if isinstance(e.__cause__, catalog._Offline):
            raise _answer(503, "offline", shown, str(e)) from None
        if isinstance(e.__cause__, urllib.error.HTTPError) and e.__cause__.code == 404:
            raise _answer(404, "not-found", shown) from None
        raise _answer(400, "refused", shown, str(e)) from None
    try:
        kind = json.loads((folder / "manifest.json").read_text(encoding="utf-8")).get("kind")
        path = (folder / "record.json").resolve()
        path.relative_to((catalog.cache_root() / "catalog").resolve())  # only a file of the catalog cache
        record = json.loads(path.read_text(encoding="utf-8")) if kind == "record" else None
    except (OSError, ValueError, AttributeError):
        record = None
    if not isinstance(record, dict):
        raise _answer(400, "not-a-record", shown)
    read = Path(folder).name
    return {"record": record, "ref": f"{handle}/{name}", "version": read, "latest": read if version == "latest" else read,
            "own": bool(login["signedIn"]) and login["handle"] == handle}

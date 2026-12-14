"""PS.com's lists from psbx (2026-12-14; the design is growth's drafts/2026-12-12-asset-lists/README.md
§7): read the account's lists, show one, put an item in or take it out, and pull a list's items into
the cache.

A list is named by its id, its name, ``default`` (the account's default list), ``own`` (the items
the account registered) or ``records`` (the items its records name). The last two are worked out by
PS.com and are not changed by hand.

The API is PS.com's ``/api/lists`` (functions/api/lists/ there), signed in as ``psbx push`` is.
"""

from __future__ import annotations

import json

from . import catalog
from .errors import InputError
from .push import PushError, _call, _signed_in

AUTO = {"own": "auto:own", "records": "auto:records"}


def signed_in_token(base: str) -> str:
    """A token for PS.com, signing in with a code the first time (as push does)."""
    token, _ = _signed_in(base, log=print)
    return token


def all_lists(base: str, token: str) -> list[dict]:
    """The account's lists, then the automatic ones (``auto: True``)."""
    got = _call("GET", f"{base}/api/lists", token=token)
    own = [l for l in got.get("lists") or [] if isinstance(l, dict) and isinstance(l.get("id"), str)]
    auto = [{**l, "auto": True} for l in got.get("auto") or [] if isinstance(l, dict) and isinstance(l.get("id"), str)]
    return own + auto


def find_list(lists: list[dict], name: str) -> dict:
    """The list ``name`` names: an id, a name, ``default``, ``own`` or ``records``."""
    if name == "default":
        for l in lists:
            if l.get("default") and not l.get("auto"):
                return l
    wanted = AUTO.get(name, name)
    for l in lists:
        if l["id"] == wanted:
            return l
    named = [l for l in lists if l.get("name") == name]
    if len(named) > 1:
        raise InputError(f"two lists are named {name!r}: use the id ({', '.join(l['id'] for l in named)})")
    if named:
        return named[0]
    raise InputError(f"no list named {name!r} (see `psbx lists`)")


def label(lst: dict) -> str:
    if lst["id"] == "auto:own":
        return "own"
    if lst["id"] == "auto:records":
        return "records"
    return lst.get("name") or "default list"


def show(base: str, token: str, list_id: str) -> dict:
    """``{list, items}``: each item with its status, the version held and its light data."""
    return _call("GET", f"{base}/api/lists/{list_id}", token=token)


def _refuse_auto(list_id: str) -> None:
    if list_id.startswith("auto:"):
        raise InputError("an automatic list (own, records) is worked out by PS.com and not changed by hand")


_REFUSED = {
    "version": "that version of the item is not in the catalog",
    "item": "no such item in the catalog, or it is private",
    "full": "the list holds 200 items already",
    "not-found": "no such list",
}


def _said(call):
    """A refusal of PS.com's, said in words (an InputError: something given cannot be used)."""
    try:
        return call()
    except PushError as e:
        words = _REFUSED.get(getattr(e, "code", None))
        if words:
            raise InputError(words) from e
        raise


def add(base: str, token: str, list_id: str, ref: str) -> None:
    """Put ``handle/name[:version]`` in a list. No version: the latest as it is now; ``latest``: always the newest."""
    _refuse_auto(list_id)
    text = ref.strip()
    version = text.split(":", 1)[1] if ":" in text else None
    handle, name, _ = catalog.parse_ref(text.split(":", 1)[0])
    body = {} if version is None else {"version": version}
    _said(lambda: _call("PUT", f"{base}/api/lists/{list_id}/entries/{handle}/{name}", token=token,
                        body=json.dumps(body).encode(), content_type="application/json"))


def remove(base: str, token: str, list_id: str, item: str) -> None:
    """Take ``handle/name`` out of a list (the item stays in the catalog)."""
    _refuse_auto(list_id)
    handle, name, _ = catalog.parse_ref(item.split(":", 1)[0])
    _said(lambda: _call("DELETE", f"{base}/api/lists/{list_id}/entries/{handle}/{name}", token=token))


def pull_list(base: str, token: str, list_id: str, *, force: bool = False) -> dict:
    """Each usable item pulled into the cache at the version the list holds it at."""
    out = {"pulled": [], "skipped": []}
    for item in show(base, token, list_id).get("items") or []:
        if item.get("status") == "ok" and isinstance(item.get("ref"), str):
            out["pulled"].append(str(catalog.pull(item["ref"], base=base, force=force, token=token)))
        else:
            out["skipped"].append(item.get("item"))
    return out


def show_lines(opened: dict, *, lang: str = "en") -> list[str]:
    """One line per item: reference, name, size, and why it cannot be used when it cannot."""
    lines = []
    for item in opened.get("items") or []:
        ref = item.get("ref") or f"{item.get('item')}:{item.get('version')}"
        if item.get("status") != "ok":
            lines.append(f"{ref}  ({item.get('status')})")
            continue
        display = item.get("display") or {}
        name = display.get(lang) or display.get("en") or display.get("ja") or ""
        size = item.get("sizeMm")
        size_text = f"  {size['length']} x {size['width']} x {size['height']} mm" if isinstance(size, dict) else ""
        held = "  (always the latest)" if item.get("version") == "latest" else ""
        lines.append(f"{ref}  {name}{size_text}{held}")
    return lines

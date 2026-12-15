"""Records of PS.com on the stage: one opened by its name (``handle/name[:version]``), and the signed-in person's
own, listed. A record is pulled into psbx's cache as any catalog item is (checked by its sha256), so one opened
before opens again with PS.com away."""
from __future__ import annotations

import re

import http.client
import json
import threading
import time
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
    "login-refused": {"ja": "PS.com がログインを受け付けませんでした", "en": "PS.com did not take the sign-in"},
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


def public_records(q: str, base: str) -> dict:
    """``{rows: [{ref, version, title?, updated}]}``: PS.com's public records found by ``q`` (a name, a title, a tag),
    newest first, 20 at most (2026-12-15, the owner: PS.com の公開記録 takes a name as well as handle/name). Asked as
    no one in particular, so one's own private records are not among them; no words, PS.com is not asked; PS.com
    away: none, ``offline``."""
    q = (q or "").strip()[:100]
    if not q:
        return {"rows": []}
    try:
        items = catalog.search(q, kind="record", limit=20, base=base, token=None, timeout=QUICK_S)
    except CatalogError:
        return {"rows": [], "offline": True}
    except InputError:
        return {"rows": []}
    rows = []
    for item in items:
        ref, version = f"{item.get('handle')}/{item.get('name')}", item.get("latest_version")
        if item.get("kind") != "record" or not isinstance(version, str):
            continue
        try:
            catalog.parse_ref(f"{ref}:{version}")
        except InputError:
            continue
        display = item.get("display") if isinstance(item.get("display"), dict) else {}
        title = display.get("ja") or display.get("en")
        updated = str(item.get("updated_at") or "")
        rows.append({"ref": ref, "version": version, **({"title": title} if isinstance(title, str) and title else {}),
                     "updated": updated[:10] if re.match(r"\d{4}-\d{2}-\d{2}", updated) else ""})
    return {"rows": rows}


# PS.com's API, as push calls it (the tests put a stand-in here)
_call = push._call


def account_lists(base: str) -> dict:
    """``{signedIn, lists, auto}``: the signed-in person's PS.com lists of catalog items (2026-12-14; the pane
    page's 配置 opens one first). Signed out: none; PS.com away: none, ``offline``."""
    token = push.kept_token(base)
    if not token:
        return {"signedIn": False, "lists": [], "auto": []}
    try:
        got = _call("GET", f"{base}/api/lists", token=token)
    except push.PushError as e:
        if e.status == 401:
            return {"signedIn": False, "lists": [], "auto": []}
        return {"signedIn": True, "lists": [], "auto": [], "offline": True}
    except CatalogError:
        return {"signedIn": True, "lists": [], "auto": [], "offline": True}
    return {"signedIn": True, "lists": got.get("lists") or [], "auto": got.get("auto") or []}


def open_list(list_id: str, base: str) -> dict:
    """One list opened: ``{list, items}`` (each item's status and the ref it is placed by)."""
    import re

    if not re.fullmatch(r"[a-z0-9:]+", list_id or ""):
        raise Answer(400, "bad-list", {"ja": "リストの名前が正しくありません", "en": "That is not a list"})
    token = push.kept_token(base)
    if not token:
        raise Answer(401, "signin", {"ja": "PS.com にログインしていません", "en": "Not signed in to PS.com"})
    try:
        got = _call("GET", f"{base}/api/lists/{list_id}", token=token)
    except push.PushError as e:
        raise Answer(404 if e.status == 404 else 401 if e.status == 401 else 502, str(e.code or "refused"), {"ja": "リストを読めませんでした", "en": "The list could not be read"}) from e
    except CatalogError:
        return {"items": [], "offline": True}
    return {"list": got.get("list") or {"id": list_id}, "items": got.get("items") or []}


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


class Login:
    """Signing in from the stage's page, as the Node-RED pane's: ``start`` asks PS.com for a code, ``poll`` asks
    again whether it was approved (sooner than ``push.POLL_S`` after the start or the previous poll it answers
    ``pending`` without a request; after ``push.GIVE_UP_S`` the login is over), ``logout`` forgets the token. The
    token is kept where ``psbx login`` keeps it. PS.com away is a 503 ``offline``; a refusal a 502 ``refused``."""

    def __init__(self, base: str, now=time.monotonic):
        self.base, self.now = base.rstrip("/"), now
        self._lock = threading.Lock()  # one poll at a time
        self._login = None  # the login under way: {deviceCode, startedAt, lastPollAt}

    def status(self) -> dict:
        return push.login_status(self.base)

    def start(self) -> dict:
        got = self._asked(push.login_start, self.base)
        now = self.now()
        with self._lock:
            self._login = {"deviceCode": got["deviceCode"], "startedAt": now, "lastPollAt": now}
        return {"userCode": got["userCode"], "url": got["url"]}

    def poll(self) -> str:
        with self._lock:
            login = self._login
            if login is None:
                return "approved" if self.status()["signedIn"] else "expired"
            if self.now() - login["startedAt"] >= push.GIVE_UP_S:
                self._login = None
                return "expired"
            if self.now() - login["lastPollAt"] < push.POLL_S:
                return "pending"  # too soon: answered without a request
            login["lastPollAt"] = self.now()
            status = self._asked(push.login_poll, self.base, login["deviceCode"])
            if status != "pending":
                self._login = None
        if status == "approved":
            self._remember_handle()
        return status

    def logout(self) -> None:
        with self._lock:
            self._login = None
        push._forget(self.base)

    def _remember_handle(self) -> None:
        """The account's handle beside the token (the status shows it); asked again when it is needed if not had."""
        token = push.kept_token(self.base)
        try:
            handle = _call("GET", f"{self.base}/api/handle", token=token).get("handle") if token else None
        except CatalogError:
            return
        if isinstance(handle, str) and handle:
            push.remember_handle(self.base, handle)

    @staticmethod
    def _asked(fn, *args):
        try:
            return fn(*args)
        except push.PushError as e:
            raise Answer(502, "refused", WORDS["login-refused"], {"detail": str(e)}) from None
        except CatalogError as e:
            if isinstance(e.__cause__, (urllib.error.URLError, OSError, http.client.HTTPException)):
                raise Answer(503, "offline", WORDS["offline"], {"detail": str(e)}) from None
            raise Answer(502, "refused", WORDS["login-refused"], {"detail": str(e)}) from None

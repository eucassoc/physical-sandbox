"""Saving the stage's record to PS.com, and the copies kept on this computer while PS.com cannot be had.

A save that cannot reach PS.com (signed out, offline, PS.com failing on its side) is no failure: the record is kept
in the work folder's ``unsent/`` (``physical_sandbox.unsent``, the same place the earlier stage keeps its own) and
sent again later. The answers have the shape the Node-RED pane's server gives, since the page is the same one.
"""
from __future__ import annotations

import json
import math
import random
import re
import tempfile
import threading
import time
from pathlib import Path

from .. import catalog, push, unsent
from ..errors import CatalogError, InputError
from ..push import PushError
from .server import Answer

WORDS = {
    "sign-in": {"ja": "psbx login でログインすると送れます", "en": "It is sent once you sign in with psbx login"},
    "offline": {"ja": "PS.com に接続できませんでした。接続できるようになったら「再送信する」を押してください",
                "en": "PS.com could not be reached. Press Send again once it can be reached"},
    "server-down": {"ja": "PS.com が応答できませんでした。しばらくしてから「再送信する」を押してください", "en": "PS.com could not answer. Press Send again after a while"},
    "local": {"ja": "このパソコンだけにあるロボット（{names}）は PS.com に無いので、このパソコンに残しました。"
                    "ダウンロードして psbx push に --machine-dir でロボットのフォルダを付けて上げると、ロボットも一緒に上がります",
              "en": "A robot only this computer has ({names}) is not on PS.com, so the record was kept on this computer. "
                    "Download it and upload it with psbx push and --machine-dir (the robot's folder): the robot goes up with it"},
    "taken": {"ja": "{ref} はもうあります。別の名前を指定してください", "en": "{ref} exists already. Give another name"},
    "not-saved": {"ja": "PS.com に保存できませんでした（{words}）", "en": "Could not save to PS.com ({words})"},
    "bad-name": {"ja": "名前は英小文字・数字・ハイフン（-）の 2〜39 文字で、先頭と末尾は英小文字か数字にしてください",
                 "en": "A name is 2–39 of a-z, 0-9 and -, starting and ending with a letter or digit"},
    "bad-mode": {"ja": "送られた内容を読み込めませんでした", "en": "The content sent could not be read"},
    "not-own": {"ja": "上書き保存できるのは、ログイン中のアカウントの PS.com の記録だけです", "en": "Only a PS.com record of the signed-in account can be saved over"},
    "busy": {"ja": "保存中です。終わるまでお待ちください", "en": "A save is under way. Please wait until it finishes"},
    "no-unsent": {"ja": "その名前の PS.com 未保存の記録はありません", "en": "There is no record of that name that is not on PS.com"},
}
_ID_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789"


def auto_catalog_name(at_ms: float) -> str:
    """``rec-r-<ms>-<six of a-z0-9>``: a catalog name for a new record."""
    return f"rec-r-{math.floor(at_ms + 0.5)}-" + "".join(random.choice(_ID_CHARS) for _ in range(6))


def clean_title(typed) -> str | None:
    """The name people typed: trimmed, at most 80 characters; None when there is none."""
    return (typed.strip()[:80].strip() or None) if isinstance(typed, str) else None


def auto_title(at_ms: float, devices: list) -> str:
    """The name of a record nobody named: the time and the first robot (``12/09 10:05 g1``, ``+2`` for two more)."""
    stamp = time.strftime("%m/%d %H:%M", time.localtime(at_ms / 1000))
    robots = [r for r in (d["product"].split(":")[0].split("/")[-1] if isinstance(d.get("product"), str) else "" for d in devices) if r]
    return stamp if not robots else f"{stamp} {robots[0]}" + (f" +{len(robots) - 1}" if len(robots) > 1 else "")


def _filled(words: dict, **params) -> dict:
    return {lang: text.format(**params) for lang, text in words.items()}


def _local_products(record) -> list:
    """The robots a record names that only this computer has (a bare product name, not an item), sorted."""
    devices = ((record or {}).get("equipment") or {}).get("devices") if isinstance(record, dict) else None
    return sorted({d["product"] for d in devices or []
                   if isinstance(d, dict) and isinstance(d.get("product"), str) and d["product"] and "/" not in d["product"]
                   and d.get("type") != "item"})


class Saves:
    def __init__(self, hub, base: str):
        self.hub, self.base = hub, base
        self._lock = threading.Lock()  # one save at a time

    # ---- the kept copies ----

    def shown(self) -> list:
        """The kept copies as the page lists them: ``[{name, ref, mode, file, title?, local?}]`` (``title``: the
        record's own name, when it is another than the copy's; ``local``: the robots only this computer has that it
        names, which keep it here; ``file``: where it is). As the Node-RED pane's (2026-12-23, growth pending 39)."""
        out = []
        for p in unsent.pending(self.hub.work):
            file = Path(self.hub.work) / unsent.FOLDER / f"{p['name']}.record.json"
            row = {"name": p["name"], "ref": p["ref"], "mode": p["mode"], "file": str(file)}
            try:
                record = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = None
            title = record.get("name") if isinstance(record, dict) else None
            if isinstance(title, str) and title and title != p["name"]:
                row["title"] = title
            local = _local_products(record)
            if local:
                row["local"] = local
            out.append(row)
        return out

    def copy(self, name) -> dict:
        """One kept copy as it would have gone, for the page's 「ダウンロード」: ``{name, file, record}``. The name is
        matched against the copies, never used as a path on its own."""
        copy = next((p for p in unsent.pending(self.hub.work) if isinstance(name, str) and p["name"] == name), None)
        try:
            record = json.loads((Path(self.hub.work) / unsent.FOLDER / f"{copy['name']}.record.json").read_text(encoding="utf-8")) if copy else None
        except (OSError, ValueError):
            record = None
        if record is None:
            raise Answer(404, "no-unsent", WORDS["no-unsent"])
        return {"name": copy["name"], "file": f"{copy['name']}.record.json", "record": record}

    def _sender(self, path: Path, ref: str, mode: str, base) -> str:
        """``unsent``'s sender: the record at ``path`` to ``ref`` (a ref kept while signed out has no handle: the
        signed-in one's), private, never starting a login; the ref written."""
        if "/" not in ref:
            handle = push.login_status(self.base)["handle"]
            if not handle:
                raise PushError("signin", 401)
            ref = f"{handle}/{ref}"
        try:
            result = push.push(ref, path, private=True, log=lambda _: None, interactive=False, over=mode == "over",
                               over_base=base if mode == "over" else None, companions=False, joint_motion=False, base=self.base)
        except push.RecordExists as e:
            raise PushError("taken", 409, note=f"{ref} はもうあります") from e
        return result.ref

    def _signed_in(self) -> bool:
        login = push.login_status(self.base)
        return bool(login["signedIn"] and login["handle"])

    def send_pending(self) -> dict:
        """「再送信する」: ``{sent, left, notes}`` (signed out: none is tried)."""
        with self._lock:
            waiting = unsent.pending(self.hub.work)
            if not waiting:
                out = {"sent": [], "left": [], "notes": []}
            elif not self._signed_in():
                out = {"sent": [], "left": waiting, "notes": [WORDS["sign-in"]["ja"]]}
            else:
                sent, left, notes = unsent.send_all(self.hub.work, self._sender)
                out = {"sent": sent, "left": left, "notes": notes}
                self.hub.note_sent(sent)
        self.hub.publish_status()
        return out

    def remove(self, body: dict) -> dict:
        name = body.get("name")
        if not self._lock.acquire(blocking=False):
            raise Answer(409, "busy", WORDS["busy"])
        try:
            folder = Path(self.hub.work) / unsent.FOLDER
            if not isinstance(name, str) or not any(p["name"] == name for p in unsent.pending(self.hub.work)):
                raise Answer(404, "no-unsent", WORDS["no-unsent"])
            (folder / f"{name}.send.json").unlink(missing_ok=True)
            (folder / f"{name}.record.json").unlink(missing_ok=True)
        finally:
            self._lock.release()
        self.hub.publish_status()
        return {"removed": name, "status": self.hub.status()}

    # ---- saving ----

    def save(self, body: dict) -> dict:
        """``{mode: 'new' | 'over', name?, title?}``. Saved: ``{saved: True, ref, version, mode, unchanged, note?,
        skipped}``; kept on this computer: ``{saved: False, unsent, reason, reasonWords, skipped}``."""
        mode, name = body.get("mode"), body.get("name")
        given = name not in (None, "")
        if mode == "new" and given and not (isinstance(name, str) and re.fullmatch(catalog._NAME, name)):
            raise Answer(400, "bad-name", WORDS["bad-name"])
        if mode not in ("new", "over"):
            raise Answer(400, "bad-mode", WORDS["bad-mode"])
        if not self._lock.acquire(blocking=False):
            raise Answer(409, "busy", WORDS["busy"])
        try:
            now = self.hub.clock.now()
            opened = self.hub.opened_record()
            typed = clean_title(body.get("title"))
            if mode == "new":
                ref, base = (name if given else auto_catalog_name(now)), None
                title = typed or auto_title(now, self.hub.scene()["devices"])
            else:
                if not opened or "ref" not in opened or opened.get("own") is not True:
                    raise Answer(409, "not-own", WORDS["not-own"])
                ref, base, title = opened["ref"], opened.get("latest"), typed
            made = self.hub.record_now(title=title, based_on=mode == "new")
            record, skipped = made["record"], made["skipped"]

            def kept(words: dict) -> dict:
                return {"saved": False, "unsent": unsent.keep(self.hub.work, record, ref=ref, mode=mode, base=base),
                        "reason": words["ja"], "reasonWords": words, "skipped": skipped}

            local = _local_products(record)
            if not self._signed_in():
                return kept(WORDS["sign-in"])
            if local:
                return kept(_filled(WORDS["local"], names=", ".join(local)))
            with tempfile.TemporaryDirectory(prefix="psbx-save-") as tmp:
                path = Path(tmp) / "record.json"
                path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
                try:
                    written, written_mode, note = unsent.send_one(path, ref, mode, base, self._sender)
                except PushError as e:
                    if e.code == "signin":
                        return kept(WORDS["sign-in"])
                    if unsent.server_down(e):
                        return kept(WORDS["server-down"])
                    if e.code == "taken":
                        raise Answer(409, "taken", _filled(WORDS["taken"], ref=ref)) from None
                    words = unsent.refusal_words(e)
                    raise Answer(e.status if 400 <= e.status < 500 else 400, e.code, _filled(WORDS["not-saved"], words=words)) from None
                except InputError as e:  # what push itself refuses (another handle's name, a record it cannot send)
                    raise Answer(400, "not-saved", _filled(WORDS["not-saved"], words=str(e))) from None
                except CatalogError:  # not a PushError: PS.com could not be reached
                    return kept(WORDS["offline"])
            saved_ref, _, version = written.partition(":")
            out = {"saved": True, "ref": saved_ref, "version": version, "mode": written_mode, "unchanged": False, "skipped": skipped}
            if note:
                out["note"] = note
            if mode == "over" and written_mode == "over":
                unsent.drop_over(self.hub.work, saved_ref)
            # The saved record is the opened one from now on, unless another was opened meanwhile
            if self.hub.opened_record() is opened:
                self.hub.rebase({"ref": saved_ref, "version": version, "latest": version, "own": True}, record)
            return out
        finally:
            self._lock.release()
            self.hub.publish_status()

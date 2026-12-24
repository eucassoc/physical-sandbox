"""``psbx push``: put a machine, an object or a record into the PS.com catalog.

A machine folder (URDF, meshes, ``product.json``, ``profile.json``) or an object (one mesh and ``object.json``)
is checked with ``machine check``, turned into a display bundle, and uploaded with its manifest: POST the
manifest, PUT every file, POST finish. A record (schemaVersion 3) is PUT as one JSON body; the machines it
names by a bare local name (``so101``) go up with it, privately, as ``<handle>/<name>:<version>`` when the
catalog does not have them yet, and the record's ``devices[].product`` is rewritten to those names. A record
version is never written over: without a version the record is saved as a new item, or (``over``) as the next
version of the item that is there; the server numbers it, and the same bytes as the latest make no version.

Signing in uses the headset's device-code flow (``/api/vr/start`` and ``/api/vr/poll``) and keeps the token in
``~/.config/physical-sandbox/ps-com-token.json``, the same file ps-com's ``tools/catalog-login.mjs`` keeps.
Standard library only.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import catalog
from .errors import CatalogError, InputError

FORMAT = "physical-sandbox-catalog/1"
CATEGORIES = ("arm", "mobile", "humanoid", "quadruped", "drone", "end-effector", "vehicle", "fixture", "figure")
POLL_S = 3.0
GIVE_UP_S = 10 * 60
_TIMEOUT = 120
_BUNDLE = "bundle.json"


@dataclass
class PushResult:
    ref: str  # handle/name:version as uploaded
    bytes: int
    companions: list[str] = field(default_factory=list)  # machines uploaded along with a record
    visibility: str = "private"  # what the item really is: a new version inherits an existing item's
    companion_visibility: dict = field(default_factory=dict)  # companion ref -> its real visibility
    version: str = ""  # the version written (for an unchanged record: the latest, which has these bytes)
    unchanged: bool = False  # a record equal to the latest version: nothing was written


class PushError(CatalogError):
    """The server said no: ``code`` is the API's ``error`` (``taken``, ``bad-manifest``, ...), ``status`` the HTTP code."""

    def __init__(self, code: str, status: int = 0, problems=(), note: str = "", latest: str | None = None):
        self.code, self.status, self.problems, self.note = code, status, list(problems), note
        self.latest = latest  # with ``moved``: the item's latest version
        super().__init__(code + (": " + "; ".join(self.problems) if self.problems else "")
                         + (f" ({note})" if note else ""))


class RecordExists(InputError):
    """A record saved as new under a name that is already there (``over`` was not given). The message is the same
    one the CLI and the MCP tool show; callers that save in their own words check the type."""


def _noted(e: CatalogError, note: str) -> CatalogError:
    """The same failure with a sentence added on what was left behind."""
    if isinstance(e, PushError):
        both = f"{e.note}; {note}" if e.note else note
        return PushError(e.code, e.status, e.problems, both, e.latest)
    return CatalogError(f"{e} ({note})")


# ---- HTTP ----

def _call(method: str, url: str, *, token: str | None = None, body: bytes | None = None,
          content_type: str | None = None):
    headers = {"User-Agent": catalog._user_agent()}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if content_type:
        headers["Content-Type"] = content_type
    if body is not None:
        headers["Content-Length"] = str(len(body))
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        info = {}
        try:
            info = json.loads(e.read().decode())
        except Exception:  # noqa: BLE001 - the body is only a hint
            pass
        if not isinstance(info, dict):
            info = {}
        latest = info.get("latest")
        raise PushError(str(info.get("error") or f"HTTP {e.code}"), e.code, info.get("problems") or (),
                        latest=str(latest) if latest else None) from e
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise CatalogError(f"{url}: {getattr(e, 'reason', None) or e}") from e
    try:
        return json.loads(raw.decode()) if raw else {}
    except ValueError as e:
        raise CatalogError(f"{url}: not JSON") from e


# ---- login ----

def token_file() -> Path:
    return Path.home() / ".config" / "physical-sandbox" / "ps-com-token.json"


def _parse_time(text: str) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def kept_token(base: str) -> str | None:
    """The kept token, while it is for ``base`` and has not expired."""
    try:
        kept = json.loads(token_file().read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(kept, dict) or kept.get("base") != base or not kept.get("token"):
        return None
    expires = _parse_time(kept.get("expiresAt", ""))
    return kept["token"] if expires and expires > datetime.now(timezone.utc) else None


def _forget(base: str) -> None:
    try:
        if json.loads(token_file().read_text()).get("base") == base:
            token_file().unlink()
    except (OSError, ValueError, AttributeError):
        pass


def _write_kept(kept: dict) -> None:
    path = token_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(kept))
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _keep(base: str, token: str, expires_in, handle: str | None = None) -> None:
    expires = datetime.now(timezone.utc) + timedelta(seconds=float(expires_in or 3600))
    kept = {"base": base, "token": token,
            "expiresAt": expires.isoformat(timespec="milliseconds").replace("+00:00", "Z")}
    if handle:
        kept["handle"] = handle
    _write_kept(kept)


def remember_handle(base: str, handle: str) -> None:
    """Add the account's handle to the kept token (a screen shows it without asking the network)."""
    try:
        kept = json.loads(token_file().read_text())
    except (OSError, ValueError):
        return
    if isinstance(kept, dict) and kept.get("base") == base:
        _write_kept({**kept, "handle": handle})


def login_status(base: str) -> dict:
    """{"signedIn", "handle"} from the token file alone (no request): signedIn is False without a valid token."""
    if kept_token(base) is None:
        return {"signedIn": False, "handle": None}
    try:
        handle = json.loads(token_file().read_text()).get("handle")
    except (OSError, ValueError, AttributeError):
        handle = None
    return {"signedIn": True, "handle": handle if isinstance(handle, str) and handle else None}


def login_start(base: str) -> dict:
    """The first step of signing in: ``{deviceCode, userCode, url}``, the code to enter at ``url`` (the PS.com app,
    ``{base}/app/?new``, "Connect a VR headset": a bare ``/app/`` is sent on to the catalog; ``/vr`` only shows a
    headset's own code). Nothing is kept yet."""
    base = base.rstrip("/")
    start = _call("POST", f"{base}/api/vr/start")
    try:
        device_code, user_code = start["deviceCode"], start["userCode"]
    except (KeyError, TypeError) as e:
        raise CatalogError(f"{base}/api/vr/start: unexpected answer") from e
    return {"deviceCode": device_code, "userCode": user_code, "url": f"{base}/app/?new"}


def login_poll(base: str, device_code: str) -> str:
    """One poll of a login started by ``login_start``: ``pending``, ``approved`` (the token is kept, where ``psbx
    login`` keeps it) or ``expired``."""
    return _poll(base.rstrip("/"), device_code)[0]


def _poll(base: str, device_code: str) -> tuple[str, str | None]:
    body = _call("POST", f"{base}/api/vr/poll", body=json.dumps({"deviceCode": device_code}).encode(),
                 content_type="application/json")
    status = body.get("status") if isinstance(body, dict) else None
    if status == "approved" and body.get("token"):
        _keep(base, body["token"], body.get("expiresIn"))
        return "approved", body["token"]
    return ("expired" if status == "expired" else "pending"), None


def login(base: str, *, log=print) -> str:
    """base -> token. Reuses the kept token while it is valid; otherwise shows a code to enter in the PS.com app
    and waits for it to be approved (``login_start``, then ``login_poll`` every few seconds)."""
    base = base.rstrip("/")
    token = kept_token(base)
    if token:
        return token
    start = login_start(base)
    # The address stands alone between spaces: a terminal that opens addresses on a click takes just it
    log(f'Open {start["url"]} and sign in. Then choose "Connect a VR headset" from the icon at the top right, '
        f'enter the code {start["userCode"]} and press "Allow".')
    deadline = time.monotonic() + GIVE_UP_S
    while time.monotonic() < deadline:
        time.sleep(POLL_S)
        status, token = _poll(base, start["deviceCode"])
        if status == "approved":
            return token
        if status == "expired":
            raise CatalogError("the code expired before it was approved; run again")
    raise CatalogError("gave up waiting for approval after 10 minutes; run again")


_SIGNIN = "not signed in to PS.com: run `psbx login` in a terminal"


def _signed_in(base: str, log, interactive: bool = True) -> tuple[str, str]:
    """(token, the account's handle). A kept token the server rejects is dropped and the login runs again;
    when not ``interactive`` (no one would see the code) it is PushError("signin") instead of a login."""
    for attempt in (0, 1):
        if interactive:
            token = login(base, log=log)
        else:
            token = kept_token(base)
            if token is None:
                raise PushError("signin", 401, note=_SIGNIN)
        try:
            handle = _call("GET", f"{base}/api/handle", token=token).get("handle")
        except PushError as e:
            if e.status == 401:
                _forget(base)
                if attempt == 0 and interactive:
                    continue
                raise PushError("signin", 401, note=_SIGNIN) from e
            raise
        if not handle:
            raise InputError("decide your handle on PS.com first (/catalog/me)")
        remember_handle(base, handle)
        return token, handle
    raise PushError("signin", 401)


# ---- what is already in the catalog ----

def _item(base: str, token: str, handle: str, name: str) -> dict | None:
    try:
        return _call("GET", f"{base}/api/catalog/{handle}/{name}", token=token)
    except PushError as e:
        if e.status == 404:
            return None
        raise


def _real_visibility(item: dict | None, private: bool, what: str, log) -> str:
    """The visibility the upload will really have: an existing item keeps its own (the server applies
    ``?visibility`` only when it creates the item). Warns when that is not what was asked for."""
    asked = "private" if private else "public"
    has = ((item or {}).get("item") or {}).get("visibility")
    if has not in ("private", "public") or has == asked:
        return asked
    log(f"warning: {what} is already {has}; the new version is {has} too (asked for {asked}). "
        f"Change it on /catalog/me")
    return has


def _numbers(item: dict | None) -> list[int]:
    versions = (item or {}).get("versions") or []
    return [int(v["version"]) for v in versions if isinstance(v, dict) and str(v.get("version", "")).isdigit()]


def _next_version(item: dict | None) -> str:
    numbers = _numbers(item)
    return str(max(numbers) + 1) if numbers else "1"


def _latest(item: dict) -> str | None:
    v = (item.get("item") or {}).get("latest_version")
    if v:
        return str(v)
    numbers = _numbers(item)
    return str(max(numbers)) if numbers else None


# ---- building an upload ----

@dataclass
class _Upload:
    manifest: dict
    sources: dict  # published path -> local file

    @property
    def bytes(self) -> int:
        return sum(f["bytes"] for f in self.manifest["files"])

    def content(self) -> set:
        """(path, sha256) of every file but the bundle, whose ``version`` stamp changes on every build."""
        return {(f["path"], f["sha256"]) for f in self.manifest["files"] if f["path"] != self.manifest["bundle"]}


def _file_entry(path: str, source: Path) -> dict:
    data = source.read_bytes()
    return {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _walk(folder: Path, log=print) -> dict:
    """Every file under ``folder`` by its POSIX path, leaving out hidden files and folders, and links that lead
    outside the folder (with a warning: they would upload a file the person did not put there)."""
    out = {}
    inside = folder.resolve()
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder)
        if not p.is_file() or any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if not p.resolve().is_relative_to(inside):
            log(f"warning: {rel.as_posix()} links outside {folder}; left out")
            continue
        out[rel.as_posix()] = p
    return out


# The names PS.com's item page shows under 「ライセンスと出典」
_LICENCE_NAME = re.compile(r"(LICEN[SC]E|COPYING|NOTICE|SOURCE|.+[_-](LICEN[SC]E|SOURCE)|LICEN[SC]E[_-].+)(\.(md|txt))?", re.I)


def _licence_files(folder: Path, log=print) -> dict:
    """The licence and source notes at the top of ``folder``, which go up with an object: its page shows them."""
    return {path: p for path, p in _walk(folder, log).items() if "/" not in path and _LICENCE_NAME.fullmatch(path)}


def _add(sources: dict, more: dict) -> None:
    for path, source in more.items():
        if path in sources:
            raise InputError(f"{source}: the path {path!r} is also a file of the display bundle; rename it")
        sources[path] = source


def _bundle_files(result, out_dir: Path) -> dict:
    files = {_BUNDLE: result.bundle_path}
    for p in result.mesh_paths:
        files[p.relative_to(out_dir).as_posix()] = p
    return files


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise InputError(f"{path}: does not read as JSON ({e})") from e
    if not isinstance(data, dict):
        raise InputError(f"{path}: is not a JSON object")
    return data


def _category(given: str | None, own) -> str:
    category = given or (own if isinstance(own, str) and own and own != "<fill>" else None)
    if not category:
        raise InputError(f"category: give --category ({', '.join(CATEGORIES)}) or set it in the folder's file")
    if category not in CATEGORIES:
        raise InputError(f"category {category!r} is not one of {', '.join(CATEGORIES)}")
    return category


def _tags(category: str, tags) -> list[str]:
    return list(dict.fromkeys([category, *tags]))


def _kind_of(path: Path) -> str:
    from .machine_tools import OBJECT_SUFFIXES, _find_model, _meshes_in

    if path.is_file() and path.suffix.lower() == ".json":
        return "record"
    if path.is_file():
        return "object" if path.suffix.lower() in OBJECT_SUFFIXES else "machine"
    if path.is_dir() and _find_model(path) is None and ((path / "object.json").is_file()
                                                        or len(_meshes_in(path)) == 1):
        return "object"
    return "machine"


def _checked(path: Path) -> None:
    from .machine_tools import check

    result = check(path)
    if not result.ok:
        raise InputError("; ".join(text for ok, text in result.items if not ok))


def _machine_upload(path: Path, handle: str, name: str, version: str, *, category, tags, work: Path,
                    log, checked: bool = False) -> _Upload:
    from .bundle import make_bundle
    from .machine_tools import _find_model

    if not checked:
        _checked(path)
    folder, model = (path.parent, path) if path.is_file() else (path, _find_model(path))
    product = _read(folder / "product.json")
    profile = _read(folder / "profile.json") if (folder / "profile.json").is_file() else None
    category = _category(category, product.get("category"))
    out = work / "bundle"
    result = make_bundle(model, product=product, profile=profile, name=name, out_dir=out)
    for w in result.warnings:
        log(f"warning: {w}")
    sources = _bundle_files(result, out)
    _add(sources, _walk(folder, log))
    manifest = {
        "format": FORMAT, "name": f"{handle}/{name}", "version": version, "kind": "machine",
        "category": category, "license": product.get("licenseId") or "unknown",
        "display": product["displayName"], "tags": _tags(category, tags),
        "origin": "C" if product.get("generic") is True else "A",
        "product": product, "bundle": _BUNDLE,
    }
    for key, value in (("description", product.get("description")), ("maker", product.get("maker")),
                       ("sourceUrl", (profile or {}).get("urdfSourceUrl"))):
        if isinstance(value, str) and value.strip():
            manifest[key] = value
    if profile is not None:
        manifest["profile"] = profile
    _add_look(manifest, sources, model, work, log)
    manifest["files"] = [_file_entry(p, s) for p, s in sources.items()]
    return _Upload(manifest, sources)


def _object_upload(path: Path, handle: str, name: str, version: str, *, category, tags, work: Path,
                   log, checked: bool = False) -> _Upload:
    from .bundle import make_bundle
    from .machine_tools import _meshes_in, attribution, object_size, wrap_object

    if not checked:
        _checked(path)
    folder = path.parent if path.is_file() else path
    mesh = path if path.is_file() else _meshes_in(folder)[0]
    obj = _read(folder / "object.json")
    category = _category(category, obj.get("category"))
    src = work / "object"
    urdf = wrap_object(mesh, unit=obj["unit"], size=object_size(obj), out_dir=src, physics=obj, folder=folder)
    out = work / "bundle"
    profile = {"totalMassKg": obj["massKg"]} if "massKg" in obj else None
    result = make_bundle(urdf, product={"displayName": obj["display"], "licenseId": obj["license"]},
                         profile=profile, name=name, out_dir=out)
    for w in result.warnings:
        log(f"warning: {w}")
    sources = _bundle_files(result, out)
    _add(sources, _walk(src, log))
    _add(sources, {"object.json": folder / "object.json"})
    _add(sources, _licence_files(folder, log))
    manifest = {
        "format": FORMAT, "name": f"{handle}/{name}", "version": version, "kind": "object",
        "category": category, "license": obj["license"], "display": obj["display"],
        "tags": _tags(category, tags), "unit": obj["unit"], "product": {}, "bundle": _BUNDLE,
    }
    works = attribution(obj)
    if works:  # where a machine's product.json has it too: the item's page reads one place, manifest.product
        manifest["product"] = {"attribution": works}
    for key in ("description", "sourceUrl", "maker", "origin"):
        if isinstance(obj.get(key), str) and obj[key].strip():
            manifest[key] = obj[key]
    _add_look(manifest, sources, urdf, work, log)
    manifest["files"] = [_file_entry(p, s) for p, s in sources.items()]
    return _Upload(manifest, sources)


def _add_look(manifest: dict, sources: dict, urdf: Path, work: Path, log) -> None:
    """The item's outside size (``sizeMm``) and a small picture (``thumbnail.png``) for PS.com's lists
    (2026-12-14). Either that cannot be worked out is left out, and the push goes on saying why."""
    from . import look as look_module

    look = look_module.look_of(urdf)
    for problem in look.problems:
        log(f"warning: {problem} (it is uploaded without it)")
    if look.size_mm:
        manifest["sizeMm"] = look.size_mm
    if look.thumbnail:
        path = work / "thumbnail.png"
        path.write_bytes(look.thumbnail)
        sources["thumbnail.png"] = path
        manifest["thumbnail"] = "thumbnail.png"


def _send(base: str, token: str, upload: _Upload, *, private: bool) -> None:
    handle, name = upload.manifest["name"].split("/")
    root = f"{base}/api/catalog/{handle}/{name}/{upload.manifest['version']}"
    visibility = "private" if private else "public"
    answer = _call("POST", f"{root}?visibility={visibility}", token=token,
                   body=json.dumps(upload.manifest, ensure_ascii=False).encode(), content_type="application/json")
    wanted = answer.get("upload") if isinstance(answer, dict) else None
    try:
        for path in (wanted if isinstance(wanted, list) else list(upload.sources)):
            if path not in upload.sources:
                raise CatalogError(f"the server asked for {path!r}, which the manifest does not list")
            try:
                _call("PUT", f"{root}/files/{urllib.parse.quote(path)}", token=token,
                      body=upload.sources[path].read_bytes(), content_type="application/octet-stream")
            except PushError as e:
                raise _noted(e, f"at {path}") from e
        _call("POST", f"{root}/finish", token=token)
    except CatalogError as e:
        raise _noted(e, f"version {upload.manifest['version']} of {handle}/{name} is left unfinished; push again "
                        f"with the next version (or finish it later)") from e


# ---- records ----

def _machine_folder(product: str, machine_dir: Path | None, only_one: bool) -> Path:
    candidates = []
    if machine_dir is not None:
        candidates.append(machine_dir / product)
        if only_one:
            candidates.append(machine_dir)
    candidates.append(catalog.cache_root() / "machines" / product)
    from .machine_tools import _find_model

    for c in candidates:
        if c.is_dir() and _find_model(c) is not None:
            return c
    raise InputError(f"no machine {product!r} here ({', '.join(str(c) for c in candidates)}): "
                     f"--machine-dir でロボットの URDF の場所を指定してください")


def _companion(base, token, handle, product, folder, *, work: Path, log) -> tuple[str, bool, str]:
    """(the catalog name for ``product``, whether it was uploaded now, its real visibility)."""
    item = _item(base, token, handle, product)
    if item is not None:
        latest = _latest(item)
        if latest:
            mine = _machine_upload(folder, handle, product, latest, category=None, tags=(), work=work, log=log)
            there = _call("GET", f"{base}/api/catalog/{handle}/{product}/{latest}/manifest", token=token)
            theirs = {(f.get("path"), str(f.get("sha256", "")).lower()) for f in there.get("files") or []
                      if f.get("path") != there.get("bundle", _BUNDLE)}
            if theirs == mine.content():
                return f"{handle}/{product}:{latest}", False, _real_visibility(item, True, "", lambda _: None)
            work = work / "next"
    version = _next_version(item)
    ref = f"{handle}/{product}:{version}"
    log(f"{ref} として非公開で一緒に上げます")
    upload = _machine_upload(folder, handle, product, version, category=None, tags=(), work=work, log=log)
    shown = _real_visibility(item, True, f"{handle}/{product}", log)
    _send(base, token, upload, private=True)
    return ref, True, shown


_TAKEN = "そのバージョンはもうあります。バージョンを変えてください"
_EXISTS = ("{ref} はもうあります。上書き保存するときは --over を付けてください。"
           "新しい記録にするときは別の名前にしてください")


def _record_url(base, handle, name, version, existing, *, private, over, over_base) -> str:
    """Where a record goes: exactly ``version``, or the next version of a new item, or over the existing one."""
    query = {}
    if version != "latest":
        root = f"{base}/api/catalog/{handle}/{name}/{version}/record"
    else:
        root = f"{base}/api/catalog/{handle}/{name}/record"
        if existing is None:
            query["new"] = "1"  # saving over nothing is a first save, and the server refuses it if one appeared
        elif not over:
            raise RecordExists(_EXISTS.format(ref=f"{handle}/{name}"))
        elif over_base is not None:
            query["base"] = over_base
    query["visibility"] = "private" if private else "public"
    return f"{root}?{urllib.parse.urlencode(query)}"


def _moved(handle, name, latest) -> str:
    shown = f"バージョン {latest} " if latest else "別のバージョン"  # a number is set off by spaces on both sides
    again = f"--over {latest}" if latest else "--over"
    return (f"{handle}/{name} はほかの所で保存され、最新は{shown}になっています。何も保存していません。"
            f"最新を確かめてから上書き保存するときは {again} を付けてください。"
            f"新しい記録にするときは別の名前にしてください")


def _push_record(base, token, handle, name, version, path: Path, url: str, *, machine_dir, work, log,
                 companions_too: bool = True, joint_motion: bool = True):
    """(bytes, companions, their visibility, the version written, unchanged). Without ``companions_too`` the
    products the record names are sent as they are (a record made from a PS.com record: its bare names are
    PS.com's own products, not local machines). Without ``joint_motion`` a record no device of which has a trace
    of joint angles goes too (the stage's: robots placed, a robot that only drives)."""
    from .motion import load_record

    if joint_motion:
        try:
            load_record(path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise InputError(f"{path}: not a record psbx can read ({e})") from e
    record = _read(path)
    if record.get("schemaVersion") != 3:
        raise InputError(f"{path}: schemaVersion must be 3, not {record.get('schemaVersion')!r}")
    devices = (record.get("equipment") or {}).get("devices") or []
    local = list(dict.fromkeys(d["product"] for d in devices
                               if isinstance(d, dict) and isinstance(d.get("product"), str)
                               and d["product"] and "/" not in d["product"])) if companions_too else []
    names, companions, seen = {}, [], {}
    for i, product in enumerate(local):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,37}[a-z0-9]", product):
            raise InputError(f"the machine {product!r} cannot be a catalog name (a-z 0-9 -, 2 to 39 characters)")
        folder = _machine_folder(product, machine_dir, len(local) == 1)
        try:
            names[product], uploaded, how = _companion(base, token, handle, product, folder, work=work / f"m{i}",
                                                  log=log)
        except CatalogError as e:
            done = ", ".join(companions) or "none"
            raise _noted(e, f"the machine {handle}/{product} failed; companions finished: {done}; "
                            f"the record was not uploaded") from e
        if uploaded:
            companions.append(names[product])
            seen[names[product]] = how
    for d in devices:
        if isinstance(d, dict) and d.get("product") in names:
            d["product"] = names[d["product"]]
    body = json.dumps(record, ensure_ascii=False).encode()
    try:
        answer = _call("PUT", url, token=token, body=body, content_type="application/json")
    except PushError as e:
        if e.code == "taken":
            note = _TAKEN if version != "latest" else _EXISTS.format(ref=f"{handle}/{name}")
            raise PushError("taken", e.status, e.problems, note) from e
        if e.code == "moved":
            raise PushError("moved", e.status, e.problems, _moved(handle, name, e.latest), e.latest) from e
        raise
    answer = answer if isinstance(answer, dict) else {}
    written = str(answer.get("version") or version)
    size = answer.get("bytes") if isinstance(answer.get("bytes"), int) else len(body)
    return size, companions, seen, written, answer.get("unchanged") is True


# ---- push ----

def push(ref: str, path: Path, *, private: bool = True, category: str | None = None, tags=(),
         machine_dir: Path | None = None, base: str | None = None, log=print,
         interactive: bool = True, over: bool = False, over_base: str | None = None,
         companions: bool = True, joint_motion: bool = True) -> PushResult:
    """Upload a machine folder, an object (mesh + object.json) or a record to ``ref`` (handle/name[:version]).

    A machine or an object without a version is ``1``, or one more than the highest number already there.
    A record is never written over: with a version it is exactly that version (``taken`` when it is there);
    without one it is a new item, and when the item is there only ``over`` saves it, as the next version the
    server numbers. ``over_base`` (with ``over``) is the version the record was made from: when the item's
    latest is another one nothing is written (PushError ``moved``, naming the latest). A record equal to the
    latest version writes nothing (``unchanged``). ``interactive=False`` (the MCP tool) never starts a login:
    without a usable kept token it raises PushError("signin"). ``companions=False`` sends a record's bare
    product names as they are instead of uploading those machines along with it. ``joint_motion=False`` (the
    stage's saves) lets a record go whose devices have no trace of joint angles: robots placed, or one that drives.
    """
    base = (base or catalog._base()).rstrip("/")
    path = Path(path).expanduser()
    if not path.exists():
        raise InputError(f"{path}: no such file or folder")
    handle, name, version = catalog.parse_ref(ref)
    kind = _kind_of(path)
    if over_base is not None and not over:
        raise InputError("元にしたバージョンは --over と一緒に指定してください")
    if over and kind != "record":
        raise InputError("--over は記録（.json）を保存するときだけ使えます")
    if over and version != "latest":
        raise InputError(f"--over はバージョンを付けない名前と一緒に使ってください（{ref}）")
    if over_base is not None and not re.fullmatch(catalog._VERSION, over_base):
        raise InputError(f"{over_base!r} はバージョンとして使えません")
    if kind != "record":
        _checked(path)  # before signing in: a folder that cannot go up should not ask for a code
    token, mine = _signed_in(base, log, interactive)
    if handle != mine:
        raise InputError(f"you can push only under your handle {mine!r}, not {handle!r}")
    existing = _item(base, token, handle, name)
    if kind == "record":
        url = _record_url(base, handle, name, version, existing, private=private, over=over, over_base=over_base)
    elif version == "latest":
        version = _next_version(existing)
    shown = _real_visibility(existing, private, f"{handle}/{name}", log)
    tags = list(tags or ())
    with tempfile.TemporaryDirectory(prefix="psbx-push-") as tmp:
        work = Path(tmp)
        if kind == "record":
            size, companions, seen, written, unchanged = _push_record(
                base, token, handle, name, version, path, url, work=work, log=log,
                machine_dir=Path(machine_dir).expanduser() if machine_dir else None, companions_too=companions,
                joint_motion=joint_motion)
            return PushResult(f"{handle}/{name}:{written}", size, companions, shown, seen, written, unchanged)
        build = _object_upload if kind == "object" else _machine_upload
        upload = build(path, handle, name, version, category=category, tags=tags, work=work, log=log,
                       checked=True)
        _send(base, token, upload, private=private)
        return PushResult(f"{handle}/{name}:{version}", upload.bytes, [], shown, version=version)

"""The robots the stage can place, from three places: the PS.com catalog, psbx's cache and local folders; and where
a product's drawing (``bundle.json`` and the meshes and pictures it names) is served from.

The same rules as the Node-RED pane's server (its ``core/machines.ts``): a bare name is a local robot first, then
the cache's ``physical-sandbox/<name>``, never the catalog; ``handle/name[:version]`` is the cache when it holds
that version, else the catalog. Only ``bundle.json`` and the files it names are served, and only from inside the
bundle's own folder (links resolved), so a bundle cannot have a page or a script served from the stage's address.
"""
from __future__ import annotations

import json
import os
import re
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .. import catalog
from ..errors import CatalogError, InputError

BUNDLE_ROUTE = "/physical-sandbox/bundles"
SELF = "@"  # in a local path: the configured folder itself holds bundle.json
_ASSET = re.compile(r"\.(bin|png|jpe?g|webp)$", re.I)
_TYPES = {"json": "application/json", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}


@dataclass
class Roots:
    cache_root: str
    local_dirs: list = field(default_factory=list)


def content_type_of(file: str) -> str:
    """The type a bundle's file is served with: bundle.json, a picture, else bytes (a mesh)."""
    return _TYPES.get(file.rsplit(".", 1)[-1].lower(), "application/octet-stream")


def _read_json(file: str):
    try:
        with open(file, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _subdirs(folder: str) -> list:
    # names starting with `.` are skipped: psbx downloads into `<name>/.<version>.partial-<pid>`
    try:
        return sorted(e.name for e in os.scandir(folder) if not e.name.startswith(".") and e.is_dir())
    except OSError:
        return []


def _local_entries(local_dirs: list) -> list:
    """``(name, slot, folder)`` of each ``<dir>/<name>/bundle.json`` and ``<dir>/bundle.json``."""
    out = []
    for i, folder in enumerate(local_dirs):
        if os.path.isfile(os.path.join(folder, "bundle.json")):
            out.append((os.path.basename(os.path.normpath(folder)), f"{i}/{SELF}", folder))
        for sub in _subdirs(folder):
            if sub != SELF and os.path.isfile(os.path.join(folder, sub, "bundle.json")):
                out.append((sub, f"{i}/{sub}", os.path.join(folder, sub)))
    return out


def _cache_entries(cache_root: str) -> list:
    base = os.path.join(cache_root, "catalog")
    out = []
    for handle in _subdirs(base):
        for name in _subdirs(os.path.join(base, handle)):
            for version in _subdirs(os.path.join(base, handle, name)):
                folder = os.path.join(base, handle, name, version)
                if os.path.isfile(os.path.join(folder, "bundle.json")):
                    out.append((handle, name, version, folder))
    return out


def _latest_marker(cache_root: str, handle: str, name: str) -> str | None:
    try:
        with open(os.path.join(cache_root, "catalog", handle, name, "latest"), encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def _kind(value) -> str:
    return "object" if value == "object" else "machine"


def _searched(category, maker, display) -> dict:
    """What the 配置 filter searches besides the label: the category, the maker, every display name (when given);
    and the names by language, which the page lists a robot by."""
    display = display if isinstance(display, dict) else {}
    names = [v for v in display.values() if isinstance(v, str) and v]
    by_lang = {k: display[k] for k in ("ja", "en") if isinstance(display.get(k), str) and display[k]}
    out = {}
    if isinstance(category, str) and category:
        out["category"] = category
    if isinstance(maker, str) and maker:
        out["maker"] = maker
    if names:
        out["names"] = names
    if by_lang:
        out["display"] = by_lang
    return out


def list_machines(roots: Roots, base: str, token: str | None, timeout: float = 5) -> tuple:
    """``(rows, offline)``: every robot and thing the stage can place, tagged with where it came from.
    ``offline``: PS.com did not answer (the cache and the local folders are listed all the same)."""
    queries = [("machine", None), ("object", None)] + ([("machine", token), ("object", token)] if token else [])

    def ask(query):
        kind, tok = query
        try:
            return catalog.search("", kind=kind, owner="me" if tok else None, limit=500, base=base, token=tok, timeout=timeout), False
        except catalog._Offline:
            return [], True
        except CatalogError as e:
            return [], " HTTP 401" not in str(e)  # signed out is not PS.com being away

    with ThreadPoolExecutor(len(queries)) as pool:
        answers = list(pool.map(ask, queries))
    rows, seen = [], set()
    offline = any(away for _, away in answers)
    for (kind, _), (items, _) in zip(queries, answers):
        for item in items:
            version = item.get("latest_version", item.get("version"))
            if not isinstance(item.get("handle"), str) or not isinstance(item.get("name"), str) or version is None:
                continue
            ref = f"{item['handle']}/{item['name']}:{version}"
            if ref in seen:
                continue
            seen.add(ref)
            display = item.get("display") if isinstance(item.get("display"), dict) else {}
            maker = item.get("maker") or (item.get("product") or {}).get("maker") if isinstance(item.get("product"), dict) else item.get("maker")
            rows.append({"ref": ref, "label": display.get("ja") or display.get("en") or item["name"], "source": "catalog",
                         "kind": _kind(item.get("kind") or kind), **_searched(item.get("category"), maker, display)})
    for handle, name, version, folder in _cache_entries(roots.cache_root):
        bundle = _read_json(os.path.join(folder, "bundle.json")) or {}
        manifest = _read_json(os.path.join(folder, "manifest.json")) or {}
        display = manifest.get("display") if isinstance(manifest.get("display"), dict) else {}
        product = manifest.get("product") if isinstance(manifest.get("product"), dict) else {}
        rows.append({"ref": f"{handle}/{name}:{version}", "label": display.get("ja") or display.get("en") or bundle.get("displayName") or name,
                     "source": "cache", "kind": _kind(manifest.get("kind") or bundle.get("kind")),
                     **_searched(manifest.get("category") or bundle.get("category"), manifest.get("maker") or product.get("maker"), display)})
    for name, _, folder in _local_entries(roots.local_dirs):
        bundle = _read_json(os.path.join(folder, "bundle.json")) or {}
        rows.append({"ref": name, "label": bundle.get("displayName") or name, "source": "local", "kind": _kind(bundle.get("kind")),
                     **_searched(bundle.get("category"), None, None)})
    return rows, offline


def is_local_machine(name: str, local_dirs: list) -> bool:
    """Whether a bare product name is a robot of a local folder (one PS.com does not have)."""
    return isinstance(name, str) and "/" not in name and any(n == name for n, _, _ in _local_entries(local_dirs))


def _resolved_at(source: str, path: str) -> dict:
    prefix = f"{BUNDLE_ROUTE}/{source}/" + "/".join(urllib.parse.quote(p, safe="") for p in path.split("/"))
    return {"source": source, "bundleUrl": f"{prefix}/bundle.json", "meshBase": f"{prefix}/"}


def _ref(product: str):
    try:
        return catalog.parse_ref(product)
    except InputError:
        return None


def resolve_listed(row: dict, roots: Roots) -> dict | None:
    """Where a row of ``list_machines`` is served from, without asking the catalog again."""
    if row.get("source") == "local":
        local = next((slot for name, slot, _ in _local_entries(roots.local_dirs) if name == row.get("ref")), None)
        return _resolved_at("local", local) if local else None
    parts = _ref(str(row.get("ref")))
    if not parts or parts[2] == "latest":
        return None
    return _resolved_at(row["source"], "/".join(parts))


def bundle_path_of(resolved: dict) -> str:
    """A resolved bundle's path after ``/bundles/<source>/``, decoded."""
    inner = resolved["bundleUrl"][len(f"{BUNDLE_ROUTE}/{resolved['source']}/"):-len("/bundle.json")]
    return "/".join(urllib.parse.unquote(p) for p in inner.split("/"))


def _has_bundle(roots: Roots, handle: str, name: str, version: str) -> bool:
    return os.path.isfile(os.path.join(roots.cache_root, "catalog", handle, name, version, "bundle.json"))


def resolve_bundle(product: str, roots: Roots, base: str, token: str | None, files: "CatalogFiles | None" = None) -> dict:
    """``{source, bundleUrl, meshBase}``. LookupError when a bare name is nothing local or cached, when the
    product is not a name or a reference, or when the catalog has no such robot (or it is private and signed out)."""
    if not isinstance(product, str) or not product:
        raise LookupError("no product")
    if "/" not in product:
        local = next((slot for name, slot, _ in _local_entries(roots.local_dirs) if name == product), None)
        if local:
            return _resolved_at("local", local)
        version = _latest_marker(roots.cache_root, "physical-sandbox", product) if _ref(f"physical-sandbox/{product}") else None
        if version and _has_bundle(roots, "physical-sandbox", product, version):
            return _resolved_at("cache", f"physical-sandbox/{product}/{version}")
        raise LookupError(f"{product}: no local folder or cached robot of that name")
    parts = _ref(product)
    if not parts:
        raise LookupError(f"{product} is not a catalog reference")
    handle, name, version = parts
    held = _latest_marker(roots.cache_root, handle, name) if version == "latest" else version
    if held and _has_bundle(roots, handle, name, held):
        return _resolved_at("cache", f"{handle}/{name}/{held}")
    (files or CatalogFiles(base)).manifest_bundle(parts, token)  # LookupError when absent, or private and signed out
    return _resolved_at("catalog", f"{handle}/{name}/{version}")


def _asset_path(rel) -> str | None:
    """A path as bundle.json may name it: a mesh (``.bin``) or a picture, relative, with no ``.``/``..``/empty part."""
    if not isinstance(rel, str) or not _ASSET.search(rel):
        return None
    return None if any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in rel.split("/")) else rel


def _named_files(bundle) -> set:
    """The files a bundle names: each visual's mesh and texture."""
    out = set()
    links = bundle.get("links") if isinstance(bundle, dict) and isinstance(bundle.get("links"), dict) else {}
    for link in links.values():
        visuals = link.get("visuals") if isinstance(link, dict) and isinstance(link.get("visuals"), list) else []
        for visual in visuals:
            for key in ("mesh", "texture"):
                p = _asset_path(visual.get(key) if isinstance(visual, dict) else None)
                if p:
                    out.add(p)
    return out


def _real(path: str) -> str | None:
    try:
        return os.path.realpath(path, strict=True)
    except OSError:
        return None


def _inside(root: str, real: str) -> bool:
    return real == root or real.startswith(root if root.endswith(os.sep) else root + os.sep)


def serve_bundle_file(source: str, rel_path: str, roots: Roots) -> str | None:
    """The file the bundle route may serve, or None. ``source`` is ``cache`` (``<handle>/<name>/<version>/<file>``)
    or ``local`` (``<folder index>/<name or @>/<file>``)."""
    if not isinstance(rel_path, str) or "\0" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        return None
    parts = rel_path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    if source == "cache":
        if len(parts) < 4:
            return None
        root_dir = os.path.join(roots.cache_root, "catalog")
        bundle_dir, file = os.path.join(root_dir, *parts[:3]), "/".join(parts[3:])
    elif source == "local":
        if len(parts) < 3 or not re.fullmatch(r"[0-9]+", parts[0]) or int(parts[0]) >= len(roots.local_dirs):
            return None
        root_dir = roots.local_dirs[int(parts[0])]
        bundle_dir, file = (root_dir if parts[1] == SELF else os.path.join(root_dir, parts[1])), "/".join(parts[2:])
    else:
        return None
    real_root, real_bundle = _real(root_dir), _real(bundle_dir)
    if not real_root or not real_bundle or not _inside(real_root, real_bundle) or not os.path.isdir(real_bundle):
        return None
    bundle_file = _real(os.path.join(real_bundle, "bundle.json"))
    if not bundle_file or not _inside(real_bundle, bundle_file) or not os.path.isfile(bundle_file):
        return None
    if file == "bundle.json":
        return bundle_file
    wanted = _asset_path(file)
    if not wanted or wanted not in _named_files(_read_json(bundle_file)):
        return None
    target = _real(os.path.join(real_bundle, *wanted.split("/")))
    return target if target and _inside(real_bundle, target) and os.path.isfile(target) else None


class CatalogFiles:
    """The catalog side of the bundle route: a robot's files fetched from PS.com (with the kept token, so one's
    own private robots load), under the same allow-list. A version never changes, so its manifest and its
    bundle.json are kept while the stage runs (by who asked: a private robot's are not given to the signed out)."""

    def __init__(self, base: str, timeout: float = 15):
        self.base, self.timeout = base.rstrip("/"), timeout
        self._kept: dict = {}
        self._lock = threading.Lock()

    def _root(self, parts) -> str:
        handle, name, version = parts
        return f"{self.base}/api/catalog/{handle}/{name}/{urllib.parse.quote(version, safe='')}"

    def _once(self, key, make):
        with self._lock:
            if key in self._kept:
                return self._kept[key]
        value = make()
        with self._lock:
            if len(self._kept) > 200:
                self._kept.clear()
            self._kept[key] = value
        return value

    def manifest_bundle(self, parts, token) -> str:
        """The manifest's bundle path (``bundle.json`` or ``dir/bundle.json``); LookupError when there is none."""
        def make():
            try:
                manifest = catalog._get_json(f"{self._root(parts)}/manifest", token, self.timeout)
            except CatalogError as e:
                raise LookupError(f"{parts[0]}/{parts[1]}: the catalog has no such robot ({e})") from e
            bundle = manifest.get("bundle") if isinstance(manifest, dict) else None
            if not isinstance(bundle, str) or any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in bundle.split("/")):
                raise LookupError(f"{parts[0]}/{parts[1]}: the manifest names no usable bundle")
            return bundle
        return self._once(("manifest", parts, token), make)

    def _file(self, parts, path: str, token) -> bytes:
        return catalog._get(f"{self._root(parts)}/files/" + "/".join(urllib.parse.quote(p, safe="") for p in path.split("/")), token, self.timeout)

    def get(self, ref: str, rel_path: str, token) -> tuple | None:
        """``(bytes, content type)`` of ``rel_path`` of ``<handle>/<name>/<version>``, or None for anything refused
        or missing."""
        try:
            if not isinstance(ref, str) or not isinstance(rel_path, str) or "\0" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
                return None
            seg = ref.split("/")
            if len(seg) != 3 or not seg[2] or any(p in ("", ".", "..") for p in rel_path.split("/")):
                return None
            parts = _ref(f"{seg[0]}/{seg[1]}:{seg[2]}")
            if not parts:
                return None
            bundle_path = self.manifest_bundle(parts, token)
            folder = bundle_path[: bundle_path.rfind("/") + 1]
            bundle_bytes = self._once(("bundle", parts, token), lambda: self._file(parts, bundle_path, token))
            if rel_path == "bundle.json":
                return bundle_bytes, content_type_of(rel_path)
            asset = _asset_path(rel_path)
            if not asset or asset not in _named_files(json.loads(bundle_bytes)):
                return None
            return self._file(parts, folder + asset, token), content_type_of(rel_path)
        except (LookupError, CatalogError, ValueError):
            return None


def read_bundle_json(product: str, roots: Roots, files: CatalogFiles, token: str | None):
    """A product's bundle.json, parsed, from where ``resolve_bundle`` finds it (LookupError as it raises); None
    when the file cannot be had."""
    resolved = resolve_bundle(product, roots, files.base, token, files)
    path = bundle_path_of(resolved)
    if resolved["source"] == "catalog":
        got = files.get(path, "bundle.json", token)
        try:
            return json.loads(got[0]) if got else None
        except ValueError:
            return None
    file = serve_bundle_file(resolved["source"], f"{path}/bundle.json", roots)
    return _read_json(file) if file else None


def read_profile(product: str, roots: Roots, files: CatalogFiles, token: str | None):
    """A catalog robot's profile (its manifest's ``profile``: the chains, when the bundle names none), from the cache
    or from PS.com; None for a local robot, or when there is none (LookupError as ``resolve_bundle`` raises)."""
    resolved = resolve_bundle(product, roots, files.base, token, files)
    path = bundle_path_of(resolved)
    manifest = None
    if resolved["source"] == "cache":
        seg = path.split("/")
        root = _real(os.path.join(roots.cache_root, "catalog"))
        file = _real(os.path.join(roots.cache_root, "catalog", *seg, "manifest.json"))
        if len(seg) == 3 and root and file and _inside(root, file):
            manifest = _read_json(file)
    elif resolved["source"] == "catalog":
        parts = tuple(path.split("/"))
        if len(parts) == 3:
            try:
                manifest = catalog._get_json(f"{files._root(parts)}/manifest", token, files.timeout)
            except CatalogError:
                manifest = None
    profile = manifest.get("profile") if isinstance(manifest, dict) else None
    return profile if isinstance(profile, dict) else None

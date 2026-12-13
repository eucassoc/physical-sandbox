"""The robots the stage can place (the catalog, the cache, local folders), and where their drawings are served from."""
import json
import os

import pytest

import conftest
from physical_sandbox.hub import machines as m

def base(fake):
    return f"http://127.0.0.1:{fake.port}"


BUNDLE = {"displayName": "Mini", "kind": "machine", "links": {"base": {"visuals": [{"mesh": "assets/base.bin", "texture": "assets/skin.png"}]}}}


def put_bundle(folder, bundle=BUNDLE, manifest=None, **files):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bundle.json").write_text(json.dumps(bundle))
    if manifest is not None:
        (folder / "manifest.json").write_text(json.dumps(manifest))
    for rel, data in {"assets/base.bin": b"\x01\x02", "assets/skin.png": b"png", **files}.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(data)
    return folder


@pytest.fixture
def roots(tmp_path):
    cache, local = tmp_path / "cache", tmp_path / "robots"
    put_bundle(cache / "catalog" / "t" / "mini" / "1", manifest={"kind": "machine", "category": "arm", "display": {"ja": "ミニ", "en": "Mini arm"}})
    (cache / "catalog" / "t" / "mini" / "latest").write_text("1\n")
    (cache / "catalog" / "t" / "mini" / ".2.partial-9").mkdir()
    put_bundle(local / "cart", {**BUNDLE, "displayName": "Cart", "category": "mobile"})
    put_bundle(local / "crate", {"displayName": "Crate", "kind": "object", "links": {}})
    (local / "notes").mkdir()
    return m.Roots(str(cache), [str(local)])


def test_the_list_is_the_catalog_then_the_cache_then_local_folders(roots, catalog_server):
    rows, offline = m.list_machines(roots, base(catalog_server), None)
    assert offline is False
    assert [(r["source"], r["ref"], r["label"], r["kind"]) for r in rows] == [
        ("catalog", "t/mini:1", "ミニ", "machine"), ("cache", "t/mini:1", "ミニ", "machine"),
        ("local", "cart", "Cart", "machine"), ("local", "crate", "Crate", "object")]
    assert rows[0]["display"] == {"ja": "ミニ", "en": "Mini arm"} and rows[0]["category"] == "arm" and rows[0]["names"] == ["ミニ", "Mini arm"]
    assert rows[1]["display"] == {"ja": "ミニ", "en": "Mini arm"} and rows[2]["category"] == "mobile" and "display" not in rows[2]


def test_signed_in_ones_own_private_items_are_listed_once(roots, catalog_server):
    catalog_server.items[("ada", "own-arm")] = {"kind": "machine", "visibility": "private", "display": {"en": "Own arm"},
                                               "versions": {"3": {"finished": True, "bytes": 1}}}
    refs = [r["ref"] for r in m.list_machines(roots, base(catalog_server), catalog_server.token)[0] if r["source"] == "catalog"]
    assert refs == ["t/mini:1", "ada/own-arm:3"]
    assert [r["ref"] for r in m.list_machines(roots, base(catalog_server), None)[0] if r["source"] == "catalog"] == ["t/mini:1"]


def test_with_ps_com_away_the_cache_and_local_folders_are_still_listed(roots):
    rows, offline = m.list_machines(roots, "http://127.0.0.1:9", None, timeout=1)
    assert offline is True and [r["source"] for r in rows] == ["cache", "local", "local"]


def test_where_a_products_drawing_is_served_from(roots, catalog_server):
    P = "/physical-sandbox/bundles"
    assert m.resolve_bundle("cart", roots, base(catalog_server), None) == {"source": "local", "bundleUrl": f"{P}/local/0/cart/bundle.json", "meshBase": f"{P}/local/0/cart/"}
    assert m.resolve_bundle("t/mini:1", roots, base(catalog_server), None)["bundleUrl"] == f"{P}/cache/t/mini/1/bundle.json"
    assert m.resolve_bundle("t/mini", roots, base(catalog_server), None)["source"] == "cache"      # the latest pulled
    os.rename(os.path.join(roots.cache_root, "catalog", "t", "mini", "1"), os.path.join(roots.cache_root, "catalog", "t", "mini", "0"))
    assert m.resolve_bundle("t/mini:1", roots, base(catalog_server), None) == {"source": "catalog", "bundleUrl": f"{P}/catalog/t/mini/1/bundle.json", "meshBase": f"{P}/catalog/t/mini/1/"}
    for product in ("nothing", "t/nothing:1", "", "../x", "a/b/c"):
        with pytest.raises(LookupError):
            m.resolve_bundle(product, roots, base(catalog_server), None)


def test_a_bare_name_is_a_local_robot_then_the_caches_physical_sandbox_one_never_the_catalog(roots, catalog_server, tmp_path):
    put_bundle(tmp_path / "cache" / "catalog" / "physical-sandbox" / "so101" / "2")
    (tmp_path / "cache" / "catalog" / "physical-sandbox" / "so101" / "latest").write_text("2")
    assert m.resolve_bundle("so101", roots, base(catalog_server), None)["bundleUrl"].endswith("/cache/physical-sandbox/so101/2/bundle.json")
    before = catalog_server.hits
    with pytest.raises(LookupError):
        m.resolve_bundle("mini", roots, base(catalog_server), None)
    assert catalog_server.hits == before


def test_a_folder_that_is_itself_a_robot_is_listed_under_its_own_name(tmp_path):
    put_bundle(tmp_path / "walker")
    roots = m.Roots(str(tmp_path / "none"), [str(tmp_path / "walker")])
    rows, _ = m.list_machines(roots, "http://127.0.0.1:9", None, timeout=1)
    assert [r["ref"] for r in rows] == ["walker"]
    assert m.resolve_listed(rows[0], roots)["bundleUrl"] == "/physical-sandbox/bundles/local/0/%40/bundle.json"
    assert m.serve_bundle_file("local", "0/@/assets/base.bin", roots) == os.path.realpath(tmp_path / "walker" / "assets" / "base.bin")


def test_only_the_bundle_and_the_files_it_names_are_served(roots, tmp_path):
    here = os.path.realpath(tmp_path / "cache" / "catalog" / "t" / "mini" / "1")
    assert m.serve_bundle_file("cache", "t/mini/1/bundle.json", roots) == os.path.join(here, "bundle.json")
    assert m.serve_bundle_file("cache", "t/mini/1/assets/base.bin", roots) == os.path.join(here, "assets", "base.bin")
    assert m.serve_bundle_file("local", "0/cart/assets/skin.png", roots).endswith(os.path.join("cart", "assets", "skin.png"))
    (tmp_path / "cache" / "catalog" / "t" / "mini" / "1" / "assets" / "other.bin").write_bytes(b"x")
    (tmp_path / "secret.bin").write_bytes(b"s")
    os.symlink(tmp_path / "secret.bin", tmp_path / "robots" / "cart" / "assets" / "base.bin.link")
    for source, rel in [("cache", "t/mini/1/manifest.json"), ("cache", "t/mini/1/assets/other.bin"), ("cache", "t/mini/1/../1/bundle.json"),
                        ("cache", "t/mini/bundle.json"), ("cache", "/t/mini/1/bundle.json"), ("cache", "t/mini/1/assets\\base.bin"),
                        ("local", "1/cart/bundle.json"), ("local", "x/cart/bundle.json"), ("local", "0/notes/bundle.json"),
                        ("local", "0/../cache/catalog/t/mini/1/bundle.json"), ("catalog", "t/mini/1/bundle.json"), ("other", "0/cart/bundle.json")]:
        assert m.serve_bundle_file(source, rel, roots) is None, (source, rel)


def test_a_named_file_that_is_a_link_out_of_the_bundle_is_not_served(roots, tmp_path):
    cart = tmp_path / "robots" / "cart"
    (tmp_path / "secret.bin").write_bytes(b"s")
    os.remove(cart / "assets" / "base.bin")
    os.symlink(tmp_path / "secret.bin", cart / "assets" / "base.bin")
    assert m.serve_bundle_file("local", "0/cart/assets/base.bin", roots) is None


def test_a_catalog_robots_files_come_through_with_the_same_allow_list(roots, catalog_server, monkeypatch):
    monkeypatch.setitem(conftest.FILES, "bundle.json", json.dumps(BUNDLE).encode())
    monkeypatch.setitem(conftest.FILES, "assets/base.bin", b"\x01\x02\x03")
    files = m.CatalogFiles(base(catalog_server))
    assert files.get("t/mini/1", "bundle.json", None) == (json.dumps(BUNDLE).encode(), "application/json")
    assert files.get("t/mini/1", "assets/base.bin", None) == (b"\x01\x02\x03", "application/octet-stream")
    hits = catalog_server.hits
    assert files.get("t/mini/1", "assets/base.bin", None)[0] == b"\x01\x02\x03" and catalog_server.hits == hits + 1  # the manifest and the bundle are kept
    for ref, rel in [("t/mini/1", "mini.urdf"), ("t/mini/1", "notes.txt"), ("t/mini/1", "assets/skin.png"), ("t/mini/1", "../1/bundle.json"),
                     ("t/mini", "bundle.json"), ("t/nothing/1", "bundle.json"), ("t/mini/1", "/bundle.json")]:
        assert files.get(ref, rel, None) is None, (ref, rel)
    assert m.read_bundle_json("cart", roots, files, None)["displayName"] == "Cart"
    os.rename(os.path.join(roots.cache_root, "catalog", "t"), os.path.join(roots.cache_root, "catalog", "moved"))
    assert m.read_bundle_json("t/mini:1", roots, files, None) == BUNDLE

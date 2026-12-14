"""psbx's side of PS.com's lists (2026-12-14): read them, show one, put in, take out, and pull a list's
items into the cache."""

import json

import pytest

from physical_sandbox import lists
from physical_sandbox.errors import InputError

LISTS = {
    "lists": [{"id": "a1", "name": "", "default": True, "count": 2}, {"id": "b2", "name": "倉庫", "default": False, "count": 1}],
    "auto": [{"id": "auto:own", "count": 1}, {"id": "auto:records", "count": 0}],
}
ITEMS = {
    "a1": [{"item": "physical-sandbox/ur5", "version": "2", "status": "ok", "ref": "physical-sandbox/ur5:2",
            "display": {"ja": "UR5", "en": "UR5"}, "sizeMm": {"length": 671, "width": 315, "height": 571}},
           {"item": "jiro/gone", "version": "1", "status": "missing"}],
    "b2": [{"item": "taro/cart", "version": "latest", "status": "ok", "ref": "taro/cart:4", "display": {"en": "Cart"}}],
}


@pytest.fixture
def server(monkeypatch):
    calls = []

    def fake(method, url, *, token=None, body=None, content_type=None):
        path = url.split("://", 1)[-1].split("/", 1)[-1]
        calls.append((method, "/" + path, json.loads(body) if body else None))
        if method == "GET" and path == "api/lists":
            return LISTS
        if method == "GET" and path.startswith("api/lists/"):
            return {"list": {"id": path.rsplit("/", 1)[-1]}, "items": ITEMS.get(path.rsplit("/", 1)[-1], [])}
        return {}

    monkeypatch.setattr(lists, "_call", fake)
    return calls


def test_the_lists_are_read_with_the_automatic_ones_after(server):
    got = lists.all_lists("https://x", "tok")
    assert [l["id"] for l in got] == ["a1", "b2", "auto:own", "auto:records"]
    assert got[2]["auto"] is True


def test_a_list_is_named_by_its_id_its_name_default_own_or_records(server):
    got = lists.all_lists("https://x", "tok")
    assert lists.find_list(got, "b2")["id"] == "b2"
    assert lists.find_list(got, "倉庫")["id"] == "b2"
    assert lists.find_list(got, "default")["id"] == "a1"
    assert lists.find_list(got, "own")["id"] == "auto:own"
    assert lists.find_list(got, "records")["id"] == "auto:records"
    with pytest.raises(InputError, match="no list"):
        lists.find_list(got, "nope")


def test_a_name_two_lists_share_is_refused(server):
    two = [{"id": "a", "name": "x"}, {"id": "b", "name": "x"}]
    with pytest.raises(InputError, match="two lists"):
        lists.find_list(two, "x")


def test_putting_in_sends_the_version_given_or_none(server):
    lists.add("https://x", "tok", "b2", "physical-sandbox/so101:1")
    lists.add("https://x", "tok", "b2", "physical-sandbox/so101")
    lists.add("https://x", "tok", "b2", "physical-sandbox/so101:latest")
    assert server == [
        ("PUT", "/api/lists/b2/entries/physical-sandbox/so101", {"version": "1"}),
        ("PUT", "/api/lists/b2/entries/physical-sandbox/so101", {}),
        ("PUT", "/api/lists/b2/entries/physical-sandbox/so101", {"version": "latest"}),
    ]


def test_an_automatic_list_is_not_changed_by_hand(server):
    with pytest.raises(InputError, match="automatic"):
        lists.add("https://x", "tok", "auto:own", "a/b")
    with pytest.raises(InputError, match="automatic"):
        lists.remove("https://x", "tok", "auto:records", "a/b")


def test_taking_out_sends_a_delete(server):
    lists.remove("https://x", "tok", "b2", "taro/cart")
    assert server == [("DELETE", "/api/lists/b2/entries/taro/cart", None)]


def test_pulling_a_list_pulls_each_usable_item_at_the_version_held(server, monkeypatch):
    pulled = []
    monkeypatch.setattr(lists.catalog, "pull", lambda ref, **kw: pulled.append(ref) or f"/cache/{ref}")
    done = lists.pull_list("https://x", "tok", "a1")
    assert pulled == ["physical-sandbox/ur5:2"]
    assert done == {"pulled": ["/cache/physical-sandbox/ur5:2"], "skipped": ["jiro/gone"]}


def test_show_lines_name_the_item_its_version_its_size_and_a_missing_one(server):
    lines = lists.show_lines(lists.show("https://x", "tok", "a1"), lang="en")
    assert lines[0].startswith("physical-sandbox/ur5:2") and "UR5" in lines[0] and "671 x 315 x 571 mm" in lines[0]
    assert lines[1].startswith("jiro/gone:1") and "missing" in lines[1]


def test_the_cli_lists_and_shows(server, monkeypatch, capsys):
    from physical_sandbox import cli

    monkeypatch.setattr(lists, "signed_in_token", lambda base: "tok")
    assert cli.main(["lists"]) == 0
    out = capsys.readouterr().out
    assert "* default list" in out and "倉庫" in out and "(own, automatic)" in out
    assert cli.main(["list", "show", "倉庫"]) == 0
    assert "taro/cart:4" in capsys.readouterr().out


def test_the_mcp_tools_answer_and_say_signin_without_a_kept_token(server, monkeypatch):
    from physical_sandbox.mcp import server as mcp_server

    monkeypatch.setattr(mcp_server, "_list_token", lambda: "tok")
    got = json.loads(mcp_server.ps_lists())
    assert [l["id"] for l in got["lists"]] == ["a1", "b2", "auto:own", "auto:records"]
    shown = json.loads(mcp_server.ps_list_show("倉庫"))
    assert shown["items"][0]["ref"] == "taro/cart:4"
    assert json.loads(mcp_server.ps_list_add("default", "taro/cart:4")) == {"ok": True, "list": "a1", "ref": "taro/cart:4"}
    assert ("PUT", "/api/lists/a1/entries/taro/cart", {"version": "4"}) in server
    monkeypatch.setattr(mcp_server, "_list_token", lambda: None)
    assert json.loads(mcp_server.ps_lists())["error"] == "signin"


def test_a_refusal_is_said_in_words(monkeypatch):
    from physical_sandbox.push import PushError

    def refuse(*_a, **_k):
        raise PushError("version", 404)

    monkeypatch.setattr(lists, "_call", refuse)
    with pytest.raises(InputError, match="not in the catalog"):
        lists.add("https://x", "tok", "b2", "a1b/c2:9")

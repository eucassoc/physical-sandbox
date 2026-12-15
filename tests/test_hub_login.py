"""Signing in to PS.com from the stage's page: login/start, login/poll and login/logout, as the Node-RED pane's."""
import json
import threading

import pytest

from physical_sandbox import push
from physical_sandbox.hub.app import StageApp
from test_hub_app import ask, call


@pytest.fixture
def app(tmp_path, monkeypatch, catalog_server):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", catalog_server.url)
    monkeypatch.setattr(push, "POLL_S", 0)
    a = StageApp(str(tmp_path / "work"))
    told = []
    publish = a.hub._publish_out
    a.hub._publish_out = lambda topic, data, retain: (told.append((topic, data)), publish(topic, data, retain))
    a.told = told
    threading.Thread(target=a.serve_forever, daemon=True).start()
    yield a
    a.shutdown()


def statuses(app):
    return [data for topic, data in app.told if topic == "ps-pane/status"]


def test_starting_a_login_gives_the_code_and_where_to_enter_it(app, catalog_server):
    status, body = ask(app, "login/start", {})
    assert status == 200 and body["userCode"] == "123456" and body["url"] == f"{catalog_server.url}/app/?new"
    assert "deviceCode" not in body and catalog_server.vr_starts == 1


def test_a_poll_answers_pending_then_approved_and_the_status_says_who_signed_in(app, catalog_server):
    catalog_server.vr_answers = [{"status": "pending"}]
    ask(app, "login/start", {})
    assert ask(app, "login/poll") == (200, {"status": "pending", "login": {"signedIn": False, "handle": None}})
    app.told.clear()
    assert ask(app, "login/poll") == (200, {"status": "approved", "login": {"signedIn": True, "handle": "ada"}})
    assert statuses(app) and statuses(app)[-1]["login"] == {"signedIn": True, "handle": "ada"}
    assert push.kept_token(catalog_server.url) == "tok-1"  # where psbx login keeps it
    assert ask(app, "pane/status")[1]["status"]["login"] == {"signedIn": True, "handle": "ada"}


def test_a_code_that_expired_is_said_and_nobody_is_signed_in(app, catalog_server):
    catalog_server.vr_answers = [{"status": "expired"}]
    ask(app, "login/start", {})
    assert ask(app, "login/poll") == (200, {"status": "expired", "login": {"signedIn": False, "handle": None}})


def test_a_poll_with_no_login_under_way_answers_from_the_kept_token(app, catalog_server):
    assert ask(app, "login/poll") == (200, {"status": "expired", "login": {"signedIn": False, "handle": None}})
    push._keep(catalog_server.url, "tok-1", 3600, handle="ada")
    assert ask(app, "login/poll") == (200, {"status": "approved", "login": {"signedIn": True, "handle": "ada"}})
    assert catalog_server.vr_starts == 0


def test_a_poll_sooner_than_the_interval_answers_pending_without_asking(app, catalog_server, monkeypatch):
    monkeypatch.setattr(push, "POLL_S", 3600)
    ask(app, "login/start", {})
    assert ask(app, "login/poll")[1]["status"] == "pending"
    assert not [p for _, p in catalog_server.calls if p == "/api/vr/poll"]


def test_logging_out_forgets_the_token_and_the_status_says_so(app, catalog_server):
    push._keep(catalog_server.url, "tok-1", 3600, handle="ada")
    app.told.clear()
    assert ask(app, "login/logout", {}) == (200, {"login": {"signedIn": False, "handle": None}})
    assert push.kept_token(catalog_server.url) is None and not push.token_file().exists()
    assert statuses(app)[-1]["login"] == {"signedIn": False, "handle": None}


def test_the_login_calls_are_taken_from_the_page_only(app):
    for path in ("login/start", "login/logout"):
        status, _, raw = call(app, path, b"")  # neither JSON nor the page's own header
        assert (status, json.loads(raw)["reason"]) == (403, "not-pane")


def test_with_ps_com_away_a_login_is_said_to_be_out_of_reach(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PS_CATALOG_URL", "http://127.0.0.1:9")
    a = StageApp(str(tmp_path / "work"))
    threading.Thread(target=a.serve_forever, daemon=True).start()
    try:
        status, body = ask(a, "login/start", {})
        assert (status, body["reason"]) == (503, "offline") and body["message"]["ja"] and body["message"]["en"]
    finally:
        a.shutdown()


def test_a_refusal_of_ps_com_is_told_as_one(app, catalog_server, monkeypatch):
    monkeypatch.setattr(push, "_call", lambda *a, **k: (_ for _ in ()).throw(push.PushError("HTTP 500", 500)))
    status, body = ask(app, "login/start", {})
    assert (status, body["reason"]) == (502, "refused") and body["message"]["en"]

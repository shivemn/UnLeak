"""The Slack bot, against a stand-in for Slack's Web API (with its upload flow) and requests
signed as Slack signs them."""

import hashlib
import hmac
import json
import time
import urllib.parse
from dataclasses import replace

import httpx
import pymupdf
import pytest
from fastapi import FastAPI, Header, Request
from fastapi.responses import Response
from fastapi.testclient import TestClient
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

SECRET = "slack-signing-secret"  # noqa: S105 - a test value


def fake_slack():
    app = FastAPI()
    app.state.calls, app.state.uploads, app.state.files = [], {}, {}

    def auth(authorization):
        assert authorization == "Bearer xoxb-test"

    async def args(request: Request) -> dict:
        if request.headers.get("content-type", "").startswith("application/json"):
            return await request.json()
        return dict(await request.form())

    @app.post("/api/{method}")
    async def api(method: str, request: Request, authorization: str = Header(None)):
        auth(authorization)
        a = await args(request)
        app.state.calls.append((method, a))
        base = str(request.base_url)
        if method == "auth.test":
            return {"ok": True, "user_id": "UBOT"}
        if method == "conversations.open":
            return {"ok": True, "channel": {"id": "D-" + a["users"]}}
        if method == "files.getUploadURLExternal":
            fid = f"F{len(app.state.uploads) + 1}"
            return {"ok": True, "upload_url": f"{base}upload/{fid}", "file_id": fid}
        return {"ok": True}

    @app.post("/upload/{fid}")
    async def upload(fid: str, request: Request):
        app.state.uploads[fid] = await request.body()
        return Response("OK - 1")

    @app.get("/files/{name}")
    def download(name: str, authorization: str = Header(None)):
        auth(authorization)
        return Response(app.state.files[name])

    return app


@pytest.fixture
def world(settings):  # noqa: F811 - the imported fixture
    fake = fake_slack()
    server, slack_url = _serve(fake)
    app = create_app(replace(settings, slack_bot_token="xoxb-test", slack_signing_secret=SECRET,
                             slack_api=slack_url + "/api"))
    app.state.slack.http = httpx.Client(trust_env=False, timeout=60)
    yield TestClient(app), fake, slack_url
    server.should_exit = True


def _signed(body: bytes, ts: int | None = None, secret: str = SECRET) -> dict:
    ts = int(time.time()) if ts is None else ts
    sig = "v0=" + hmac.new(secret.encode(), f"v0:{ts}:".encode() + body, hashlib.sha256).hexdigest()
    return {"X-Slack-Request-Timestamp": str(ts), "X-Slack-Signature": sig, "Content-Type": "application/json"}


def _event(c, event: dict, event_id: str = "Ev1"):
    body = json.dumps({"type": "event_callback", "event_id": event_id, "event": event}).encode()
    return c.post("/v1/integrations/slack/events", content=body, headers=_signed(body))


def _file(fake, url: str, name: str, data: bytes) -> dict:
    fake.state.files[name] = data
    return {"id": "F0", "name": name, "size": len(data), "url_private_download": f"{url}/files/{name}"}


def _calls(fake, method: str) -> list[dict]:
    return [a for m, a in fake.state.calls if m == method]


def _text(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc)


def test_slack_checks_every_request_is_signed(world):
    c, _, _ = world
    body = json.dumps({"type": "url_verification", "challenge": "abc"}).encode()
    assert c.post("/v1/integrations/slack/events", content=body, headers=_signed(body)).json() == {"challenge": "abc"}
    assert c.post("/v1/integrations/slack/events", content=body,
                  headers=_signed(body, secret="wrong")).status_code == 401
    assert c.post("/v1/integrations/slack/events", content=body,
                  headers=_signed(body, ts=int(time.time()) - 3600)).status_code == 401  # replayed


def test_a_file_sent_in_a_direct_message_comes_back_redacted_in_the_thread(world):
    c, fake, url = world
    f = _file(fake, url, "Lease.pdf", corpus.clean_pdf().data)
    r = _event(c, {"type": "message", "subtype": "file_share", "channel_type": "im", "channel": "D1",
                   "user": "U1", "ts": "111.222", "files": [f]})
    assert r.status_code == 200
    [done] = _calls(fake, "files.completeUploadExternal")
    assert done["channel_id"] == "D1" and done["thread_ts"] == "111.222"
    assert done["files"][0]["title"] == "Lease-redacted.pdf" and "removed" in done["initial_comment"]
    text = _text(fake.state.uploads[done["files"][0]["id"]])
    assert corpus.PAN not in text and corpus.AADHAAR not in text


def test_text_our_own_uploads_and_repeats_are_handled_once(world):
    c, fake, url = world
    _event(c, {"type": "message", "channel_type": "im", "channel": "D1", "user": "U1", "ts": "1", "text": "hi"})
    assert "Send me a document" in _calls(fake, "chat.postMessage")[-1]["text"]
    f = _file(fake, url, "a.pdf", corpus.clean_pdf().data)
    mine = {"type": "message", "subtype": "file_share", "channel_type": "im", "channel": "D1", "user": "UBOT",
            "ts": "2", "files": [f]}
    _event(c, mine, "Ev2")
    other = {**mine, "user": "U1", "ts": "3"}
    _event(c, other, "Ev3")
    _event(c, other, "Ev3")  # Slack delivering again
    assert len(_calls(fake, "files.completeUploadExternal")) == 1


def test_the_shortcut_sends_redacted_copies_in_a_direct_message(world):
    c, fake, url = world
    f = _file(fake, url, "id.pdf", corpus.clean_pdf().data)
    payload = {"type": "message_action", "callback_id": "unleak_redact", "user": {"id": "U7"},
               "channel": {"id": "C9"}, "message": {"ts": "5", "files": [f]}}
    body = urllib.parse.urlencode({"payload": json.dumps(payload)}).encode()
    headers = {**_signed(body), "Content-Type": "application/x-www-form-urlencoded"}
    assert c.post("/v1/integrations/slack/interactions", content=body, headers=headers).status_code == 200
    [done] = _calls(fake, "files.completeUploadExternal")
    assert done["channel_id"] == "D-U7" and done["initial_comment"].startswith("From a message in <#C9>.")
    assert corpus.PAN not in _text(fake.state.uploads[done["files"][0]["id"]])


def test_watching_warns_only_the_person_who_shared_and_only_when_needed(world):
    c, fake, url = world
    risky = _file(fake, url, "pay.pdf", corpus.clean_pdf().data)
    event = {"type": "message", "subtype": "file_share", "channel_type": "channel", "channel": "C1", "user": "U1",
             "ts": "9", "files": [risky]}
    _event(c, event, "Ev10")
    assert not _calls(fake, "chat.postEphemeral")  # watching is off by default
    c.app.state.slack.settings = replace(c.app.state.slack.settings, slack_watch=True)
    _event(c, event, "Ev11")
    [warning] = _calls(fake, "chat.postEphemeral")
    assert warning["channel"] == "C1" and warning["user"] == "U1" and "pan ••••••••••" in warning["text"]
    assert corpus.PAN not in warning["text"]
    clean = _file(fake, url, "notes.txt", b"Nothing personal here.\n")
    _event(c, {**event, "files": [clean]}, "Ev12")
    assert len(_calls(fake, "chat.postEphemeral")) == 1


def test_a_file_unleak_does_not_read_is_answered_plainly(world):
    c, fake, url = world
    f = _file(fake, url, "data.bin", b"\x00\x01\x02 opaque")
    _event(c, {"type": "message", "subtype": "file_share", "channel_type": "im", "channel": "D1", "user": "U1",
               "ts": "4", "files": [f]})
    assert "does not read this kind of file" in _calls(fake, "chat.postMessage")[-1]["text"]
    assert not _calls(fake, "files.completeUploadExternal")


def test_off_until_configured(settings):  # noqa: F811
    r = TestClient(create_app(settings)).post("/v1/integrations/slack/events", content=b"{}")
    assert r.status_code in (404, 405)  # no such route: the page's static files answer


def test_the_slack_manifest_matches_the_server():
    from pathlib import Path

    import yaml

    from unleak.service.integrations import slack as slack_module

    m = yaml.safe_load((Path(__file__).resolve().parent.parent / "integrations/slack/manifest.yaml").read_text())
    assert m["features"]["shortcuts"][0]["callback_id"] == slack_module.SHORTCUT
    assert m["settings"]["event_subscriptions"]["request_url"].endswith(slack_module.PATH + "/events")
    assert m["settings"]["interactivity"]["request_url"].endswith(slack_module.PATH + "/interactions")
    assert {"files:read", "files:write", "chat:write", "im:history", "im:write"} <= set(m["oauth_config"]["scopes"]["bot"])

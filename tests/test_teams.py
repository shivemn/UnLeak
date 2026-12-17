"""The Teams bot, against stand-ins for Microsoft: the Bot Framework's signing keys and token
endpoint, the Bot Connector that takes replies, and the OneDrive upload slot Teams hands over
when a person allows a file. Incoming tokens are signed with a test key, as Microsoft signs them."""

import json
import time
from dataclasses import replace

import httpx
import jwt
import pymupdf
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.testclient import TestClient
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app
from unleak.service.integrations import teams as teams_module

APP_ID = "00000000-1111-2222-3333-444444444444"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def fake_microsoft():
    app = FastAPI()
    app.state.replies, app.state.uploads, app.state.files = [], {}, {}

    @app.get("/openid")
    def openid(request: Request):
        return {"jwks_uri": str(request.base_url) + "jwks"}

    @app.get("/jwks")
    def jwks():
        public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key()))
        return {"keys": [{**public, "kid": "k1", "use": "sig", "alg": "RS256"}]}

    @app.post("/botframework.com/oauth2/v2.0/token")
    async def token(request: Request):
        form = await request.form()
        assert form["client_id"] == APP_ID and form["client_secret"] == "bot-secret"
        return {"access_token": "bot-token", "expires_in": 3600}

    @app.post("/connector/v3/conversations/{conversation}/activities/{reply_to}")
    async def reply(conversation: str, reply_to: str, request: Request):
        assert request.headers["authorization"] == "Bearer bot-token"
        app.state.replies.append((conversation, await request.json()))
        return {"id": "r1"}

    @app.get("/files/{name}")
    def file(name: str):
        return Response(app.state.files[name])

    @app.put("/onedrive/{slot}")
    async def upload(slot: str, request: Request):
        app.state.uploads[slot] = (await request.body(), request.headers.get("content-range"))
        return {"id": slot}

    return app


@pytest.fixture
def world(settings):  # noqa: F811 - the imported fixture
    fake = fake_microsoft()
    server, ms = _serve(fake)
    app = create_app(replace(settings, teams_app_id=APP_ID, teams_app_password="bot-secret",  # noqa: S106
                             teams_openid=ms + "/openid", teams_login=ms))
    app.state.teams.http = httpx.Client(trust_env=False, timeout=60)
    yield TestClient(app), fake, ms
    server.should_exit = True


def _token(service_url: str, key=KEY, aud=APP_ID, kid="k1", exp=None) -> str:
    claims = {"iss": "https://api.botframework.com", "aud": aud, "exp": exp or int(time.time()) + 600,
              "serviceurl": service_url}
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})


def _activity(ms: str, **extra) -> dict:
    return {"type": "message", "id": "a1", "serviceUrl": ms + "/connector", "channelId": "msteams",
            "from": {"id": "29:user"}, "recipient": {"id": "28:bot"}, "conversation": {"id": "conv1"}, **extra}


def _send(c, ms: str, activity: dict, **token):
    return c.post(teams_module.PATH, json=activity,
                  headers={"Authorization": "Bearer " + _token(activity["serviceUrl"], **token)})


def _file(fake, ms: str, name: str, data: bytes) -> dict:
    fake.state.files[name] = data
    return {"contentType": teams_module.FILE, "name": name,
            "content": {"downloadUrl": f"{ms}/files/{name}", "uniqueId": "u1", "fileType": name.rsplit(".", 1)[-1]}}


def _consent(ms: str, context: dict, action: str = "accept", conversation: str = "conv1") -> dict:
    return _activity(ms, type="invoke", name="fileConsent/invoke", id="a2", conversation={"id": conversation},
                     value={"type": "fileUpload", "action": action, "context": context,
                            "uploadInfo": {"name": "Lease-redacted.pdf", "uploadUrl": f"{ms}/onedrive/slot1",
                                           "contentUrl": "https://onedrive.example/Lease-redacted.pdf",
                                           "uniqueId": "x1", "fileType": "pdf"}})


def _text(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc)


def test_only_tokens_signed_for_this_bot_are_taken(world):
    c, _, ms = world
    a = _activity(ms, text="hi")
    assert _send(c, ms, a).status_code == 200
    assert _send(c, ms, a, key=OTHER_KEY).status_code == 401  # not Microsoft's key
    assert _send(c, ms, a, aud="another-bot").status_code == 401
    assert _send(c, ms, a, exp=int(time.time()) - 3600).status_code == 401
    assert c.post(teams_module.PATH, json=a).status_code == 401
    forged = c.post(teams_module.PATH, json={**a, "serviceUrl": "https://evil.example"},
                    headers={"Authorization": "Bearer " + _token(a["serviceUrl"])})
    assert forged.status_code == 401  # the token names where replies may go


def test_a_file_is_offered_back_and_saved_to_onedrive_when_allowed(world):
    c, fake, ms = world
    _send(c, ms, _activity(ms, attachments=[_file(fake, ms, "Lease.pdf", corpus.clean_pdf().data)]))
    [(conversation, offer)] = fake.state.replies
    [card] = offer["attachments"]
    assert conversation == "conv1" and card["contentType"] == teams_module.CONSENT
    assert card["name"] == "Lease-redacted.pdf" and "removed" in card["content"]["description"]
    job = card["content"]["acceptContext"]["job"]
    assert c.app.state.service.store.get(job).state == "ready"  # waiting for the person, encrypted
    r = _send(c, ms, _consent(ms, card["content"]["acceptContext"]))
    assert r.json() == {"status": 200}
    data, content_range = fake.state.uploads["slot1"]
    assert content_range == f"bytes 0-{len(data) - 1}/{len(data)}"
    assert corpus.PAN not in _text(data) and corpus.AADHAAR not in _text(data)
    _, saved = fake.state.replies[-1]
    assert saved["attachments"][0]["contentType"] == teams_module.INFO and "Saved to your OneDrive" in saved["text"]
    job_now = c.app.state.service.store.get(job)
    assert job_now is None or job_now.state in ("delivered", "destroyed")


def test_declining_deletes_the_copy_and_a_copy_is_only_for_its_own_chat(world):
    c, fake, ms = world
    for _ in range(2):
        _send(c, ms, _activity(ms, attachments=[_file(fake, ms, "Lease.pdf", corpus.clean_pdf().data)]))
    first, second = (r["attachments"][0]["content"]["acceptContext"] for _, r in fake.state.replies)
    _send(c, ms, _consent(ms, first, action="decline"))
    assert fake.state.replies[-1][1]["text"] == "Not saved. The copy is deleted."
    job = c.app.state.service.store.get(first["job"])
    assert job is None or job.state == "destroyed"
    _send(c, ms, _consent(ms, second, conversation="someone-else"))
    assert "expired" in fake.state.replies[-1][1]["text"] and "slot1" not in fake.state.uploads


def test_text_and_unknown_files_are_answered(world):
    c, fake, ms = world
    _send(c, ms, _activity(ms, text="hello"))
    assert "Send me a document" in fake.state.replies[-1][1]["text"]
    _send(c, ms, _activity(ms, attachments=[_file(fake, ms, "data.bin", b"\x00\x01\x02 opaque")]))
    assert "does not read this kind of file" in fake.state.replies[-1][1]["text"]
    added = _activity(ms, type="conversationUpdate", membersAdded=[{"id": "28:bot"}])
    _send(c, ms, added)
    assert "Send me a document" in fake.state.replies[-1][1]["text"]


def test_the_teams_manifest_lets_the_bot_take_files_in_personal_chats():
    from pathlib import Path

    from PIL import Image

    folder = Path(__file__).resolve().parent.parent / "integrations" / "teams"
    m = json.loads((folder / "manifest.json").read_text())
    [bot] = m["bots"]
    assert bot["supportsFiles"] is True and bot["scopes"] == ["personal"]
    assert Image.open(folder / m["icons"]["color"]).size == (192, 192)
    assert Image.open(folder / m["icons"]["outline"]).size == (32, 32)

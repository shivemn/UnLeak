"""The WhatsApp bot, with Meta's Graph API simulated: a forwarded file comes back redacted,
as a reply to that message, and only to deliveries signed with the app secret."""

import hashlib
import hmac
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import corpus
from unleak.service.api import create_app
from unleak.service.settings import Settings

SECRET, VERIFY, PHONE = "app-secret", "verify-me", "1234567890"
SENDER = "919876543210"


class Meta:
    """Meta's Graph API, as far as the bot uses it."""

    def __init__(self, files: dict[str, tuple[bytes, str]]):
        self.files = files
        self.uploaded: list[tuple[str, bytes]] = []
        self.sent: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.startswith("/v23.0/media-"):
            media = path.rsplit("/", 1)[1]
            data, mime = self.files[media]
            return httpx.Response(200, json={"url": f"https://lookaside.example/{media}", "mime_type": mime,
                                             "file_size": len(data)})
        if request.method == "GET" and request.url.host == "lookaside.example":
            assert request.headers["authorization"] == "Bearer token"
            return httpx.Response(200, content=self.files[path.strip("/")][0])
        if request.method == "POST" and path == f"/v23.0/{PHONE}/media":
            body = request.read()
            self.uploaded.append((request.headers["content-type"], body))
            return httpx.Response(200, json={"id": f"up-{len(self.uploaded)}"})
        if request.method == "POST" and path == f"/v23.0/{PHONE}/messages":
            self.sent.append(json.loads(request.read()))
            return httpx.Response(200, json={"messages": [{"id": "wamid.out"}]})
        return httpx.Response(404)


@pytest.fixture
def bot(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                        token_key="k", rate_salt="s", whatsapp_token="token", whatsapp_phone_id=PHONE,
                        whatsapp_verify_token=VERIFY, whatsapp_app_secret=SECRET)
    app = create_app(settings)
    meta = Meta({"media-pdf": (corpus.clean_pdf().data, "application/pdf"),
                 "media-txt": (b"Call me on +91 98765 43210, PAN ABCPE1234F\n", "text/plain"),
                 "media-zip": (b"PK\x03\x04not an office file", "application/zip")})
    app.state.whatsapp.http = httpx.Client(transport=httpx.MockTransport(meta),
                                           base_url="https://graph.facebook.com/v23.0",
                                           headers={"Authorization": "Bearer token"})
    return TestClient(app), meta, app.state.service


def _deliver(client, messages, secret=SECRET):
    body = json.dumps({"object": "whatsapp_business_account", "entry": [{"id": "x", "changes": [
        {"field": "messages", "value": {"messaging_product": "whatsapp", "messages": messages}}]}]}).encode()
    sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return client.post("/v1/integrations/whatsapp/webhook", content=body,
                       headers={"content-type": "application/json", "x-hub-signature-256": sig})


def _doc(mid: str, media: str, filename: str) -> dict:
    return {"from": SENDER, "id": mid, "type": "document", "document": {"id": media, "filename": filename}}


def test_meta_can_verify_the_webhook(bot):
    client, _, _ = bot
    ok = client.get("/v1/integrations/whatsapp/webhook",
                    params={"hub.mode": "subscribe", "hub.verify_token": VERIFY, "hub.challenge": "42"})
    assert ok.status_code == 200 and ok.text == "42"
    bad = client.get("/v1/integrations/whatsapp/webhook",
                     params={"hub.mode": "subscribe", "hub.verify_token": "guess", "hub.challenge": "42"})
    assert bad.status_code == 403


def test_an_unsigned_delivery_is_refused(bot):
    client, meta, _ = bot
    r = _deliver(client, [_doc("wamid.1", "media-pdf", "statement.pdf")], secret="wrong")
    assert r.status_code == 401 and not meta.sent


def test_a_document_comes_back_redacted_as_a_reply(bot):
    client, meta, service = bot
    assert _deliver(client, [_doc("wamid.1", "media-pdf", "statement.pdf")]).status_code == 200
    ((ctype, body),) = meta.uploaded
    assert b"application/pdf" in body and corpus.PAN.encode() not in body
    (msg,) = meta.sent
    assert msg["to"] == SENDER and msg["type"] == "document" and msg["context"] == {"message_id": "wamid.1"}
    assert msg["document"]["filename"] == "statement-redacted.pdf"
    assert "removed" in msg["document"]["caption"]
    assert not list(service.scratch.root.iterdir())  # nothing kept


def test_a_photo_comes_back_as_a_document(bot):
    client, meta, _ = bot
    import corpus_images

    meta.files["media-jpg"] = (corpus_images.jpeg_photo().data, "image/jpeg")
    _deliver(client, [{"from": SENDER, "id": "wamid.2", "type": "image", "image": {"id": "media-jpg"}}])
    (msg,) = meta.sent
    assert msg["type"] == "document" and msg["document"]["filename"] == "image-redacted.jpg"


def test_each_message_is_answered_once(bot):
    client, meta, _ = bot
    message = _doc("wamid.3", "media-txt", "note.txt")
    _deliver(client, [message])
    _deliver(client, [message])  # Meta delivers again
    assert len(meta.sent) == 1
    (_, body), = meta.uploaded
    assert b"98765" not in body and b"[redacted]" in body


def test_a_text_message_gets_the_help(bot):
    client, meta, _ = bot
    _deliver(client, [{"from": SENDER, "id": "wamid.4", "type": "text", "text": {"body": "hi"}}])
    (msg,) = meta.sent
    assert msg["type"] == "text" and "Send me a document" in msg["text"]["body"]


def test_a_file_unleak_cannot_read_gets_a_clear_answer_and_no_file(bot):
    client, meta, _ = bot
    _deliver(client, [_doc("wamid.5", "media-zip", "archive.zip")])
    assert not meta.uploaded
    (msg,) = meta.sent
    assert msg["type"] == "text" and "cannot clean" in msg["text"]["body"]


def test_without_settings_there_is_no_webhook(tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                        token_key="k", rate_salt="s")
    client = TestClient(create_app(settings))
    assert client.post("/v1/integrations/whatsapp/webhook", content=b"{}").status_code in (404, 405)

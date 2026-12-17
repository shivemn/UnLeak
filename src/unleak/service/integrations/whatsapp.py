"""WhatsApp: forward a document or a photo to Unleak's number, get the redacted copy back.

Uses Meta's WhatsApp Cloud API. Meta posts each message to the webhook, signed with the
app's secret (``X-Hub-Signature-256``, checked before anything is read); Unleak downloads
the file, cleans it as a job, and replies to that message with the result as a document.
A photo is sent back as a document too, never as an image: WhatsApp recompresses images.
The job is deleted as soon as the reply is sent, and phone numbers never reach the logs.

Settings (all four, or the webhook is not there): ``UNLEAK_WHATSAPP_TOKEN`` (a permanent
system-user token), ``UNLEAK_WHATSAPP_PHONE_ID``, ``UNLEAK_WHATSAPP_VERIFY_TOKEN`` (any
string you also give Meta) and ``UNLEAK_WHATSAPP_APP_SECRET``.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import time

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from unleak.core.sniff import UnsupportedFile, sniff
from unleak.service.integrations import clean, summary, who
from unleak.trace import takedown

log = logging.getLogger("unleak.whatsapp")
PATH = "/v1/integrations/whatsapp/webhook"
_MEDIA = ("document", "image", "video", "audio")
_EXT = {"pdf": "pdf", "docx": "docx", "xlsx": "xlsx", "pptx": "pptx", "jpeg": "jpg", "png": "png",
        "webp": "webp", "tiff": "tif", "heic": "png", "mp4": "mp4", "mov": "mov", "mkv": "mkv",
        "webm": "webm", "wav": "wav", "mp3": "mp3", "flac": "flac", "ogg": "ogg", "m4a": "m4a",
        "eml": "eml", "text": "txt", "csv": "csv"}
_MIME = {"pdf": "application/pdf", "jpg": "image/jpeg", "png": "image/png", "webp": "image/webp",
         "tif": "image/tiff", "mp4": "video/mp4", "mov": "video/quicktime", "mkv": "video/x-matroska",
         "webm": "video/webm", "mp3": "audio/mpeg", "ogg": "audio/ogg", "m4a": "audio/mp4", "wav": "audio/wav",
         "flac": "audio/flac", "txt": "text/plain", "csv": "text/csv", "eml": "message/rfc822",
         "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
         "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation"}
HELP = ("Send me a document or a photo (as a file, or forwarded) and I will send it back with the "
        "personal data removed: Aadhaar and PAN numbers, phone numbers, faces, signatures and more. "
        "Nothing is kept: each file is deleted as soon as the clean copy is sent.\n\n"
        "If an intimate photo or video of you is being shared, write \"leaked\" and I will tell you how "
        "to stop it spreading.")

# Someone writing about an intimate image or video that is out, or a threat to share one.
_LEAKED = re.compile(r"\b(leak|leaked|nude|nudes|intimate|morph|morphed|sextortion|blackmail|stopncii|"
                     r"private (photo|pic|picture|video)s?)\b", re.IGNORECASE)
_STEPS = takedown.steps(takedown.Case(intimate=True), in_report=False)
SPREAD = ("I'm sorry this is happening. You can stop it spreading, and you don't have to send the image "
          "to anyone, including me.\n\n" + "\n\n".join(f"{n}. {step}" for n, step in enumerate(_STEPS, 1)))


def configured(settings) -> bool:
    return all((settings.whatsapp_token, settings.whatsapp_phone_id, settings.whatsapp_verify_token,
                settings.whatsapp_app_secret))


class WhatsApp:
    def __init__(self, settings, service, http: httpx.Client | None = None):
        self.settings, self.service = settings, service
        self.http = http or httpx.Client(
            base_url=f"https://graph.facebook.com/{settings.whatsapp_graph_version}",
            headers={"Authorization": f"Bearer {settings.whatsapp_token}"}, timeout=60.0)
        self.seen: dict[str, float] = {}  # message IDs answered lately: Meta delivers some twice

    # ---- Graph API ----------------------------------------------------------------------

    def download(self, media_id: str) -> bytes:
        meta = self.http.get(f"/{media_id}")
        meta.raise_for_status()
        info = meta.json()
        if int(info.get("file_size") or 0) > self.settings.max_upload_mb << 20:
            raise ValueError(f"the file is over {self.settings.max_upload_mb} MB")
        got = self.http.get(info["url"])  # Meta's media host, with the same token
        got.raise_for_status()
        return got.content

    def send_text(self, to: str, body: str, reply_to: str | None = None) -> None:
        msg = {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": body}}
        if reply_to:
            msg["context"] = {"message_id": reply_to}
        self.http.post(f"/{self.settings.whatsapp_phone_id}/messages", json=msg).raise_for_status()

    def send_file(self, to: str, data: bytes, filename: str, caption: str, reply_to: str) -> None:
        mime = _MIME.get(filename.rsplit(".", 1)[-1], "application/octet-stream")
        up = self.http.post(f"/{self.settings.whatsapp_phone_id}/media",
                            data={"messaging_product": "whatsapp", "type": mime},
                            files={"file": (filename, data, mime)})
        up.raise_for_status()
        msg = {"messaging_product": "whatsapp", "to": to, "type": "document", "context": {"message_id": reply_to},
               "document": {"id": up.json()["id"], "filename": filename, "caption": caption}}
        self.http.post(f"/{self.settings.whatsapp_phone_id}/messages", json=msg).raise_for_status()

    # ---- one message ----------------------------------------------------------------------

    def handle(self, message: dict) -> None:
        sender, mid, kind = message.get("from", ""), message.get("id", ""), message.get("type", "")
        if kind not in _MEDIA:
            text = ((message.get("text") or {}).get("body") or "") if kind == "text" else ""
            self.send_text(sender, SPREAD if _LEAKED.search(text) else HELP, mid)
            return
        media = message.get(kind) or {}
        log.info("whatsapp %s from %s", kind, who(sender))
        try:
            data = self.download(media["id"])
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            self.send_text(sender, f"Unleak could not fetch the file: {exc}", mid)
            return
        try:
            out_kind = sniff(data).value
        except UnsupportedFile as exc:
            self.send_text(sender, f"Unleak cannot clean this file: {exc}.", mid)
            return
        result = clean(self.service, data)
        if not result.ok:
            self.send_text(sender, f"Unleak could not clean this file, so it was not sent back: {result.error}", mid)
            return
        out_kind = sniff(result.output).value
        name = media.get("filename") or f"{kind}"
        stem = name.rsplit(".", 1)[0] if "." in name else name
        filename = f"{stem}-redacted.{_EXT.get(out_kind, 'bin')}"
        self.send_file(sender, result.output, filename,
                       summary(result.edits) + " Unleak has already deleted its copy.", mid)

    def first_time(self, mid: str) -> bool:
        now = time.monotonic()
        self.seen = {k: t for k, t in self.seen.items() if now - t < 3600}
        if mid in self.seen:
            return False
        self.seen[mid] = now
        return True


def router(settings, service) -> APIRouter:
    wa = WhatsApp(settings, service)
    api = APIRouter()
    api.whatsapp = wa  # tests reach the Graph API client through it

    @api.get(PATH)
    def verify(mode: str = Query("", alias="hub.mode"), token: str = Query("", alias="hub.verify_token"),
               challenge: str = Query("", alias="hub.challenge")):
        if mode == "subscribe" and hmac.compare_digest(token, settings.whatsapp_verify_token):
            return PlainTextResponse(challenge)
        raise HTTPException(403, "verification failed")

    @api.post(PATH)
    async def receive(request: Request, background: BackgroundTasks):
        body = await request.body()
        signed = request.headers.get("x-hub-signature-256", "")
        expected = "sha256=" + hmac.new(settings.whatsapp_app_secret.encode(), body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signed, expected):
            raise HTTPException(401, "bad signature")
        payload = await request.json()
        for entry in payload.get("entry", []):
            for change in entry.get("changes", []):
                for message in (change.get("value") or {}).get("messages", []):
                    if wa.first_time(message.get("id", "")):
                        background.add_task(_safe, wa, message)
        return {"ok": True}  # at once: Meta retries a webhook that is slow to answer

    return api


def _safe(wa: WhatsApp, message: dict) -> None:
    try:
        wa.handle(message)
    except Exception as exc:  # noqa: BLE001 - one message's failure must not stop the others
        log.warning("whatsapp message failed: %s", type(exc).__name__)

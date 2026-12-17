"""Slack: redacted copies of files, in a direct message or from any message's menu.

- Send the Unleak app a file in a direct message: the redacted copy comes back in the thread.
- On any message with files, the "Redact with Unleak" shortcut (the message's ⋯ menu) sends
  the person redacted copies in a direct message.
- With UNLEAK_SLACK_WATCH on, a file shared in a channel the app is in is checked, and whoever
  shared it is told privately (only they see it) if it holds personal data. Nothing in the
  channel changes.

Every request is checked against Slack's signing secret. Files go through a job like an
upload and are gone once the copy is sent; logs carry hashed IDs only.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
import urllib.parse

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from unleak.core.sniff import UnsupportedFile, sniff
from unleak.service.integrations import clean, summary, who

log = logging.getLogger("unleak.slack")
PATH = "/v1/integrations/slack"
SHORTCUT = "unleak_redact"
HELP = ("Send me a document or a photo here and I will send back a copy with the personal data removed: "
        "Aadhaar and PAN numbers, phone numbers, faces, signatures and more. On any message with files, "
        "use ⋯ → Redact with Unleak. Nothing is kept.")


def configured(settings) -> bool:
    return bool(settings.slack_bot_token and settings.slack_signing_secret)


class SlackError(Exception):
    pass


class Slack:
    def __init__(self, settings, service, http: httpx.Client | None = None):
        self.settings, self.service = settings, service
        self.http = http or httpx.Client(timeout=60.0)
        self.seen: dict[str, float] = {}
        self._bot_user: str | None = None

    # ---- Slack's Web API ------------------------------------------------------------------

    def api(self, method: str, form: bool = False, **args) -> dict:
        headers = {"Authorization": f"Bearer {self.settings.slack_bot_token}"}
        url = f"{self.settings.slack_api}/{method}"
        if form:  # some methods take form fields only
            r = self.http.post(url, data={k: str(v) for k, v in args.items() if v is not None}, headers=headers)
        else:
            r = self.http.post(url, json={k: v for k, v in args.items() if v is not None}, headers=headers)
        r.raise_for_status()
        body = r.json()
        if not body.get("ok"):
            raise SlackError(body.get("error", "unknown error"))
        return body

    def bot_user(self) -> str:
        if self._bot_user is None:
            self._bot_user = self.api("auth.test")["user_id"]
        return self._bot_user

    def download(self, file: dict) -> bytes:
        if int(file.get("size") or 0) > self.settings.max_upload_mb << 20:
            raise ValueError(f"the file is over {self.settings.max_upload_mb} MB")
        url = file.get("url_private_download") or file.get("url_private")
        if not url:
            raise ValueError("Slack did not give a link to the file")
        r = self.http.get(url, headers={"Authorization": f"Bearer {self.settings.slack_bot_token}"},
                          follow_redirects=True)
        r.raise_for_status()
        return r.content

    def upload(self, channel: str, data: bytes, filename: str, comment: str, thread_ts: str | None = None) -> None:
        """Slack's upload flow: ask for an upload address, send the bytes, then share the file."""
        slot = self.api("files.getUploadURLExternal", form=True, filename=filename, length=len(data))
        self.http.post(slot["upload_url"], content=data).raise_for_status()
        self.api("files.completeUploadExternal", files=[{"id": slot["file_id"], "title": filename}],
                 channel_id=channel, initial_comment=comment, thread_ts=thread_ts)

    def say(self, channel: str, text: str, thread_ts: str | None = None) -> None:
        self.api("chat.postMessage", channel=channel, text=text, thread_ts=thread_ts)

    # ---- the work -------------------------------------------------------------------------

    def redact_to(self, channel: str, file: dict, thread_ts: str | None = None, where: str = "") -> None:
        name = file.get("name") or "file"
        try:
            data = self.download(file)
            sniff(data)
        except UnsupportedFile:
            self.say(channel, f"{name}: Unleak does not read this kind of file.", thread_ts)
            return
        except (ValueError, httpx.HTTPError) as exc:
            self.say(channel, f"{name}: Unleak could not fetch the file ({exc}).", thread_ts)
            return
        result = clean(self.service, data)
        if not result.ok:
            self.say(channel, f"{name}: not redacted, so nothing was sent: {result.error}", thread_ts)
            return
        stem, dot, ext = name.rpartition(".")
        out_name = f"{stem}-redacted.{ext}" if dot else f"{name}-redacted"
        kind = sniff(result.output).value
        if dot and kind in ("jpeg", "png", "pdf") and ext.lower() not in (kind, "jpg"):
            out_name = f"{stem}-redacted.{'jpg' if kind == 'jpeg' else kind}"
        self.upload(channel, result.output, out_name, f"{where}{summary(result.edits)}", thread_ts)

    def check_and_warn(self, channel: str, user: str, file: dict) -> None:
        from unleak import pipeline

        try:
            data = self.download(file)
            report = pipeline.audit(data)
        except (UnsupportedFile, ValueError, LookupError, httpx.HTTPError):
            return  # a kind Unleak does not read, or unreadable: nothing to say in a channel
        seen = [f"{f.detail.removeprefix('visible ')} {f.preview}".strip() for f in report.findings
                if f.type.value == "remaining_pii" and f.severity.value in ("info", "low")]
        hidden = [f.detail for f in report.findings if f.severity.value not in ("info", "low")]
        if not seen and not hidden:
            return
        parts = (["it shows " + ", ".join(seen[:8])] if seen else []) + (["hidden: " + "; ".join(hidden[:4])]
                                                                         if hidden else [])
        name = file.get("name", "Your file")
        self.api("chat.postEphemeral", channel=channel, user=user,
                 text=f"Only you can see this. {name} holds personal data ({'; '.join(parts)}). To share a clean "
                      "copy, use the message's ⋯ menu → Redact with Unleak, then share that.")

    def on_event(self, event: dict) -> None:
        if event.get("type") != "message" or event.get("subtype") not in (None, "file_share"):
            return
        if event.get("bot_id") or event.get("user") in (None, self.bot_user()):
            return  # our own uploads, and other bots
        files = event.get("files") or []
        channel, user, ts = event["channel"], event["user"], event.get("ts")
        if event.get("channel_type") == "im":
            log.info("slack dm with %d file(s) from %s", len(files), who(user))
            if not files:
                self.say(channel, HELP)
            for f in files:
                self.redact_to(channel, f, thread_ts=ts)
        elif self.settings.slack_watch and files:
            for f in files:
                self.check_and_warn(channel, user, f)

    def on_shortcut(self, payload: dict) -> None:
        if payload.get("type") != "message_action" or payload.get("callback_id") != SHORTCUT:
            return
        user = payload["user"]["id"]
        dm = self.api("conversations.open", users=user)["channel"]["id"]
        files = (payload.get("message") or {}).get("files") or []
        if not files:
            self.say(dm, "That message has no files for Unleak to redact.")
            return
        where = f"From a message in <#{payload['channel']['id']}>. " if payload.get("channel") else ""
        for f in files:
            self.redact_to(dm, f, where=where)

    def first_time(self, key: str) -> bool:
        """False for an event already taken: Slack delivers again when an answer is slow."""
        now = time.monotonic()
        self.seen = {k: t for k, t in self.seen.items() if now - t < 3600}
        if key in self.seen:
            return False
        if key:
            self.seen[key] = now
        return True


def verify(settings, request: Request, body: bytes) -> None:
    """Slack's request signing: v0=HMAC-SHA256(secret, "v0:{timestamp}:{body}"), recent."""
    ts = request.headers.get("x-slack-request-timestamp", "")
    if not ts.isdigit() or abs(time.time() - int(ts)) > 300:
        raise HTTPException(401, "stale or missing timestamp")
    expected = "v0=" + hmac.new(settings.slack_signing_secret.encode(), f"v0:{ts}:".encode() + body,
                                hashlib.sha256).hexdigest()
    if not hmac.compare_digest(request.headers.get("x-slack-signature", ""), expected):
        raise HTTPException(401, "bad signature")


def router(settings, service) -> APIRouter:
    slack = Slack(settings, service)
    api = APIRouter()
    api.slack = slack

    @api.post(PATH + "/events")
    async def events(request: Request, background: BackgroundTasks):
        body = await request.body()
        verify(settings, request, body)
        payload = json.loads(body)
        if payload.get("type") == "url_verification":
            return {"challenge": payload.get("challenge", "")}
        if payload.get("type") == "event_callback" and slack.first_time(payload.get("event_id", "")):
            background.add_task(_safe, slack.on_event, payload.get("event") or {})
        return Response(status_code=200)  # at once: Slack retries an event that is slow to answer

    @api.post(PATH + "/interactions")
    async def interactions(request: Request, background: BackgroundTasks):
        body = await request.body()
        verify(settings, request, body)
        payload = json.loads(urllib.parse.parse_qs(body.decode()).get("payload", ["{}"])[0])
        background.add_task(_safe, slack.on_shortcut, payload)
        return JSONResponse({}, status_code=200)

    return api


def _safe(fn, arg) -> None:
    try:
        fn(arg)
    except Exception as exc:  # noqa: BLE001 - one event's failure must not stop the others
        log.warning("slack event failed: %s", type(exc).__name__)

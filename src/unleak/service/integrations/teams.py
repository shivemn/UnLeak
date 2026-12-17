"""Microsoft Teams: send the Unleak bot a file in a personal chat, get back a redacted copy.

Teams lets a bot send a file only with the person's consent: the bot offers the copy on a
consent card, Teams asks the person, and on Allow hands the bot a place in their OneDrive to
put it. So the redacted copy waits, encrypted in its job's scratch space, until the person
answers or the job expires; on Decline it is destroyed at once.

Every request from Teams carries a token signed by the Bot Framework, checked here against
Microsoft's published keys, for this bot's app ID. Replies use the bot's own token.
"""

from __future__ import annotations

import logging
import time

import httpx
import jwt
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from unleak.core.sniff import UnsupportedFile, sniff
from unleak.service.integrations import clean, summary, who

log = logging.getLogger("unleak.teams")
PATH = "/v1/integrations/teams/messages"
ISSUER = "https://api.botframework.com"
FILE = "application/vnd.microsoft.teams.file.download.info"
CONSENT = "application/vnd.microsoft.teams.card.file.consent"
INFO = "application/vnd.microsoft.teams.card.file.info"
HELP = ("Send me a document or a photo and I will send back a copy with the personal data removed: Aadhaar and "
        "PAN numbers, phone numbers, faces, signatures and more. Teams will ask you before I save the copy to your "
        "OneDrive. Nothing else is kept.")


def configured(settings) -> bool:
    return bool(settings.teams_app_id and settings.teams_app_password)


class Teams:
    def __init__(self, settings, service, http: httpx.Client | None = None):
        self.settings, self.service = settings, service
        self.http = http or httpx.Client(timeout=60.0)
        self._keys: tuple[float, dict] = (0.0, {})
        self._token: tuple[float, str] = (0.0, "")
        self.pending: dict[str, tuple[float, str]] = {}  # job ID -> (when, conversation ID)

    # ---- incoming: the Bot Framework's signature -------------------------------------------

    def keys(self, refresh: bool = False) -> dict:
        fetched, keys = self._keys
        if refresh or not keys or time.monotonic() - fetched > 86400:
            config = self.http.get(self.settings.teams_openid).raise_for_status().json()
            jwks = self.http.get(config["jwks_uri"]).raise_for_status().json()
            keys = {k.key_id: k for k in jwt.PyJWKSet.from_dict(jwks).keys}
            self._keys = (time.monotonic(), keys)
        return keys

    def check(self, authorization: str, activity: dict) -> None:
        if not authorization.startswith("Bearer "):
            raise HTTPException(401, "no token")
        token = authorization[7:]
        try:
            kid = jwt.get_unverified_header(token).get("kid", "")
            key = self.keys().get(kid) or self.keys(refresh=True).get(kid)
            if key is None:
                raise HTTPException(401, "unknown signing key")
            claims = jwt.decode(token, key.key, algorithms=["RS256"], audience=self.settings.teams_app_id,
                                issuer=ISSUER, options={"require": ["exp", "iss", "aud"]}, leeway=300)
        except jwt.PyJWTError as exc:
            raise HTTPException(401, "bad token") from exc
        if claims.get("serviceurl") and claims["serviceurl"] != activity.get("serviceUrl"):
            raise HTTPException(401, "token is for another service")

    # ---- outgoing: the bot's own token, and replies ----------------------------------------

    def token(self) -> str:
        until, token = self._token
        if token and time.monotonic() < until:
            return token
        tenant = self.settings.teams_tenant or "botframework.com"
        r = self.http.post(f"{self.settings.teams_login}/{tenant}/oauth2/v2.0/token", data={
            "grant_type": "client_credentials", "client_id": self.settings.teams_app_id,
            "client_secret": self.settings.teams_app_password, "scope": "https://api.botframework.com/.default"})
        r.raise_for_status()
        body = r.json()
        self._token = (time.monotonic() + int(body.get("expires_in", 3600)) - 120, body["access_token"])
        return body["access_token"]

    def reply(self, activity: dict, text: str = "", attachments: list | None = None) -> None:
        base = activity["serviceUrl"].rstrip("/")
        conversation = activity["conversation"]["id"]
        message = {"type": "message", "from": activity.get("recipient"), "recipient": activity.get("from"),
                   "conversation": activity["conversation"], "replyToId": activity.get("id"), "text": text,
                   **({"attachments": attachments} if attachments else {})}
        self.http.post(f"{base}/v3/conversations/{conversation}/activities/{activity.get('id', '')}", json=message,
                       headers={"Authorization": f"Bearer {self.token()}"}).raise_for_status()

    # ---- the work -------------------------------------------------------------------------

    def files(self, activity: dict) -> list[tuple[str, str, bool]]:
        """(name, link, needs the bot's token) for each file in a message."""
        out = []
        for a in activity.get("attachments") or []:
            if a.get("contentType") == FILE:
                out.append((a.get("name") or "file", (a.get("content") or {}).get("downloadUrl", ""), False))
            elif str(a.get("contentType", "")).startswith("image/") and a.get("contentUrl"):
                out.append((a.get("name") or "picture.png", a["contentUrl"], True))  # pasted into the chat
        return [f for f in out if f[1]]

    def on_message(self, activity: dict) -> None:
        files = self.files(activity)
        log.info("teams message with %d file(s) from %s", len(files), who(str((activity.get("from") or {}).get("id"))))
        if not files:
            self.reply(activity, HELP)
            return
        for name, link, signed in files:
            self.offer(activity, name, link, signed)

    def offer(self, activity: dict, name: str, link: str, signed: bool) -> None:
        try:
            headers = {"Authorization": f"Bearer {self.token()}"} if signed else {}
            got = self.http.get(link, headers=headers, follow_redirects=True)
            got.raise_for_status()
            if len(got.content) > self.settings.max_upload_mb << 20:
                raise ValueError(f"the file is over {self.settings.max_upload_mb} MB")
            sniff(got.content)
        except UnsupportedFile:
            self.reply(activity, f"{name}: Unleak does not read this kind of file.")
            return
        except (ValueError, httpx.HTTPError) as exc:
            self.reply(activity, f"{name}: Unleak could not fetch the file ({exc}).")
            return
        result = clean(self.service, got.content, keep=True)
        if not result.ok:
            self.reply(activity, f"{name}: not redacted, so nothing was sent: {result.error}")
            return
        stem, dot, ext = name.rpartition(".")
        out_name = f"{stem}-redacted.{ext}" if dot else f"{name}-redacted"
        now = time.monotonic()
        self.pending = {k: v for k, v in self.pending.items() if now - v[0] < self.settings.ready_ttl_s}
        self.pending[result.job_id] = (now, activity["conversation"]["id"])
        card = {"contentType": CONSENT, "name": out_name, "content": {
            "description": summary(result.edits), "sizeInBytes": len(result.output),
            "acceptContext": {"job": result.job_id, "edits": result.edits}, "declineContext": {"job": result.job_id}}}
        self.reply(activity, attachments=[card])

    def on_consent(self, activity: dict) -> None:
        value = activity.get("value") or {}
        context = value.get("context") or {}
        job_id = str(context.get("job", ""))
        sent = self.pending.pop(job_id, None)
        if sent is None or sent[1] != activity["conversation"]["id"]:
            self.reply(activity, "That copy has expired. Send the file again.")
            return
        if value.get("action") != "accept":
            self.service.destroy(job_id)
            self.reply(activity, "Not saved. The copy is deleted.")
            return
        upload = value.get("uploadInfo") or {}
        try:
            data = self.service.scratch.read(job_id, "output.bin")
        except (FileNotFoundError, OSError, KeyError):
            self.reply(activity, "That copy has expired. Send the file again.")
            return
        size = len(data)
        self.http.put(upload["uploadUrl"], content=data, headers={
            "Content-Length": str(size), "Content-Range": f"bytes 0-{size - 1}/{size}"}).raise_for_status()
        self.service.delivered(job_id)
        info = {"contentType": INFO, "contentUrl": upload.get("contentUrl"), "name": upload.get("name"),
                "content": {"uniqueId": upload.get("uniqueId"), "fileType": upload.get("fileType")}}
        self.reply(activity, f"Saved to your OneDrive. {summary(int(context.get('edits', 0)))}", attachments=[info])


def router(settings, service) -> APIRouter:
    teams = Teams(settings, service)
    api = APIRouter()
    api.teams = teams

    @api.post(PATH)
    async def messages(request: Request, background: BackgroundTasks):
        activity = await request.json()
        teams.check(request.headers.get("authorization", ""), activity)
        kind = activity.get("type")
        if kind == "message":
            background.add_task(_safe, teams.on_message, activity)
        elif kind == "invoke" and activity.get("name") == "fileConsent/invoke":
            background.add_task(_safe, teams.on_consent, activity)
            return JSONResponse({"status": 200})  # Teams waits for this answer to the invoke
        elif kind == "conversationUpdate" and any(m.get("id") == (activity.get("recipient") or {}).get("id")
                                                   for m in activity.get("membersAdded") or []):
            background.add_task(_safe, lambda a: teams.reply(a, HELP), activity)
        return Response(status_code=200)

    return api


def _safe(fn, arg) -> None:
    try:
        fn(arg)
    except Exception as exc:  # noqa: BLE001 - one activity's failure must not stop the others
        log.warning("teams activity failed: %s", type(exc).__name__)

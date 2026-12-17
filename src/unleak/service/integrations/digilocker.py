"""DigiLocker: masked copies of documents straight from a person's DigiLocker.

A person signs in with DigiLocker (OAuth 2.0 with PKCE, as a registered Requester partner),
picks one of their issued documents (Aadhaar, PAN, driving licence, marksheets...), and gets
back a copy with personal data removed. For Aadhaar, the last four digits can stay, as in
UIDAI's own masked Aadhaar.

Nothing is stored on the server. The DigiLocker access token lives only in an encrypted,
HTTP-only cookie that expires within minutes; each document is fetched, redacted in a job,
handed back and deleted. A masked copy is a copy for sharing: it no longer carries the
issuer's signature, so anyone who must verify the original does so in DigiLocker.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
from typing import Annotated
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse, Response

from unleak.core.contracts import JobOptions
from unleak.service.integrations import addins, clean

PREFIX = "/v1/integrations/digilocker"
PAGE = "/digilocker.html"
LOGIN_COOKIE, TOKEN_COOKIE = "unleak_dl_login", "unleak_dl"
LOGIN_TTL, TOKEN_TTL = 600, 900  # seconds: a sign-in to finish, then a session to use
# Issued documents come as PDFs, sometimes as pictures; others (XML) are left out.
TAKES = ("application/pdf", "image/jpeg", "image/png")


def configured(settings) -> bool:
    return bool(settings.digilocker_client_id and settings.digilocker_client_secret)


class Sealed:
    """Small values kept in a cookie, encrypted and bound to their purpose (AES-GCM)."""

    def __init__(self, secret: str):
        self.key = hashlib.sha256(b"unleak digilocker cookie\0" + secret.encode()).digest()

    def seal(self, purpose: str, value: dict, ttl: int) -> str:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = secrets.token_bytes(12)
        body = json.dumps({**value, "exp": int(time.time()) + ttl}).encode()
        return base64.urlsafe_b64encode(nonce + AESGCM(self.key).encrypt(nonce, body, purpose.encode())).decode()

    def open(self, purpose: str, sealed: str | None) -> dict | None:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not sealed:
            return None
        try:
            raw = base64.urlsafe_b64decode(sealed.encode())
            value = json.loads(AESGCM(self.key).decrypt(raw[:12], raw[12:], purpose.encode()))
        except (InvalidTag, ValueError, TypeError):
            return None
        return value if value.get("exp", 0) > time.time() else None


class DigiLocker:
    """DigiLocker's partner API, as a Requester: sign-in, the list of issued documents, and
    one document's file."""

    def __init__(self, settings, http: httpx.Client | None = None):
        self.settings = settings
        self.base = settings.digilocker_base.rstrip("/")
        self.http = http or httpx.Client(timeout=60.0)

    def authorize_url(self, redirect_uri: str, state: str, verifier: str) -> str:
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        query = {"response_type": "code", "client_id": self.settings.digilocker_client_id,
                 "redirect_uri": redirect_uri, "state": state, "code_challenge": challenge,
                 "code_challenge_method": "S256"}
        if self.settings.digilocker_scope:
            query["scope"] = self.settings.digilocker_scope
        return f"{self.base}/oauth2/1/authorize?{urlencode(query)}"

    def token(self, code: str, redirect_uri: str, verifier: str) -> tuple[str, int]:
        r = self.http.post(f"{self.base}/oauth2/1/token", data={
            "grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
            "client_id": self.settings.digilocker_client_id,
            "client_secret": self.settings.digilocker_client_secret, "code_verifier": verifier})
        r.raise_for_status()
        body = r.json()
        return body["access_token"], int(body.get("expires_in") or TOKEN_TTL)

    def issued(self, token: str) -> list[dict]:
        r = self.http.get(f"{self.base}/oauth2/2/files/issued", headers={"Authorization": f"Bearer {token}"})
        if r.status_code == 401:
            raise PermissionError("DigiLocker sign-in expired")
        r.raise_for_status()
        items = r.json().get("items", [])
        return [{"uri": i["uri"], "name": i.get("name") or i.get("description") or i["uri"],
                 "issuer": i.get("issuer", ""), "type": i.get("doctype", ""), "mime": i.get("mime", "")}
                for i in items if i.get("uri") and (i.get("mime") or "application/pdf") in TAKES]

    def file(self, token: str, uri: str) -> bytes:
        limit = self.settings.max_upload_mb << 20
        with self.http.stream("GET", f"{self.base}/oauth2/1/file/{uri}",
                              headers={"Authorization": f"Bearer {token}"}) as r:
            if r.status_code == 401:
                raise PermissionError("DigiLocker sign-in expired")
            r.raise_for_status()
            data = bytearray()
            for chunk in r.iter_bytes():
                data += chunk
                if len(data) > limit:
                    raise ValueError(f"the document is over {self.settings.max_upload_mb} MB")
        return bytes(data)


def router(settings, service) -> APIRouter:
    dl = DigiLocker(settings)
    sealed = Sealed(settings.token_key)
    api = APIRouter()
    api.digilocker = dl  # tests reach DigiLocker's client through it

    def redirect_uri(request: Request) -> str:
        return settings.digilocker_redirect_uri or addins.public_url(settings, request) + PREFIX + "/callback"

    def cookie(resp: Response, request: Request, name: str, value: str, ttl: int) -> None:
        resp.set_cookie(name, value, max_age=ttl, path=PREFIX, httponly=True, samesite="lax",
                        secure=redirect_uri(request).startswith("https://"))

    def session(request: Request) -> str:
        value = sealed.open("token", request.cookies.get(TOKEN_COOKIE))
        if value is None:
            raise HTTPException(401, "sign in with DigiLocker first")
        return value["token"]

    @api.get(PREFIX + "/start")
    def start(request: Request):
        state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
        resp = RedirectResponse(dl.authorize_url(redirect_uri(request), state, verifier), status_code=303)
        cookie(resp, request, LOGIN_COOKIE, sealed.seal("login", {"state": state, "verifier": verifier}, LOGIN_TTL),
               LOGIN_TTL)
        return resp

    @api.get(PREFIX + "/callback")
    def callback(request: Request, code: str = "", state: str = "", error: str = ""):
        login = sealed.open("login", request.cookies.get(LOGIN_COOKIE))
        if error or not code:
            resp = RedirectResponse(PAGE + "?signin=cancelled", status_code=303)
        elif login is None or not secrets.compare_digest(state, login["state"]):
            resp = RedirectResponse(PAGE + "?signin=expired", status_code=303)
        else:
            try:
                token, expires = dl.token(code, redirect_uri(request), login["verifier"])
            except (httpx.HTTPError, KeyError, ValueError):
                resp = RedirectResponse(PAGE + "?signin=failed", status_code=303)
            else:
                ttl = max(60, min(expires, TOKEN_TTL))
                resp = RedirectResponse(PAGE, status_code=303)
                cookie(resp, request, TOKEN_COOKIE, sealed.seal("token", {"token": token}, ttl), ttl)
        resp.delete_cookie(LOGIN_COOKIE, path=PREFIX)
        return resp

    @api.get(PREFIX + "/documents")
    def documents(request: Request):
        token = session(request)
        try:
            return {"documents": dl.issued(token)}
        except PermissionError as exc:
            raise HTTPException(401, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "DigiLocker did not answer; try again shortly") from exc

    @api.post(PREFIX + "/masked")
    async def masked(request: Request, uri: Annotated[str, Body(max_length=500)],
                     name: Annotated[str, Body(max_length=200)] = "document",
                     keep_last_four: Annotated[bool, Body()] = True):
        # A JSON body: a page on another site cannot send one with this site's cookie
        # without the browser first asking this server (which says no).
        token = session(request)
        try:
            data = await run_in_threadpool(dl.file, token, uri)
        except PermissionError as exc:
            raise HTTPException(401, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(413, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "DigiLocker did not hand over the document; try again shortly") from exc
        result = await run_in_threadpool(clean, service, data, JobOptions(partial_aadhaar=keep_last_four))
        if not result.ok:
            raise HTTPException(422, result.error)
        from unleak.core.sniff import sniff
        from unleak.service.api import EXT, MEDIA, _attachment

        kind = sniff(result.output)
        return Response(result.output, media_type=MEDIA[kind], headers={
            "Content-Disposition": _attachment(name, "masked", EXT[kind]),
            "X-Unleak-Edits": str(result.edits)})

    @api.post(PREFIX + "/signout")
    def signout():
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(TOKEN_COOKIE, path=PREFIX)
        return resp

    return api

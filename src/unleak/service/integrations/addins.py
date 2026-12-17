"""Office add-ins served by this server: the Outlook add-in's task pane, its on-send check,
and a manifest that points Outlook at this server. Its pages live under /addins/ with their
own headers, because Outlook frames them and they must load Microsoft's Office.js."""

from __future__ import annotations

import uuid
from pathlib import Path
from xml.sax.saxutils import quoteattr

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from unleak.service.settings import Settings

OUTLOOK = Path(__file__).resolve().parent / "outlook"
OFFICE_JS = "https://appsforoffice.microsoft.com"
# Where Outlook on the web, new Outlook and Microsoft 365 frame add-ins from.
FRAMED_BY = ("https://outlook.office.com https://outlook.office365.com https://outlook.live.com "
             "https://*.outlook.com https://*.office.com https://*.office365.com https://*.officeapps.live.com "
             "https://*.cloud.microsoft")

HEADERS = {
    "Content-Security-Policy": (
        f"default-src 'self'; script-src 'self' {OFFICE_JS}; style-src 'self'; img-src 'self' data: blob:; "
        f"connect-src 'self'; frame-src {OFFICE_JS}; object-src 'none'; base-uri 'none'; form-action 'self'; "
        f"frame-ancestors 'self' {FRAMED_BY}"),
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), interest-cohort=()",
}

_SERVED = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
           ".css": "text/css; charset=utf-8", ".png": "image/png"}


def public_url(settings: Settings, request: Request) -> str:
    """The address people reach this server at: UNLEAK_PUBLIC_URL, else what the request was
    sent to (behind Caddy, its Host and X-Forwarded-Proto)."""
    if settings.public_url:
        return settings.public_url.rstrip("/")
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}"


def manifest(base: str) -> str:
    """The Outlook add-in manifest for the server at `base`. Its id is derived from the
    address, so add-ins for two Unleak servers never clash."""
    text = (OUTLOOK / "manifest.xml").read_text()
    addin_id = str(uuid.uuid5(uuid.NAMESPACE_URL, base + "/addins/outlook"))
    return text.replace("{ID}", addin_id).replace("{BASE}", quoteattr(base)[1:-1])


def router(settings: Settings) -> APIRouter:
    r = APIRouter(include_in_schema=False)

    @r.get("/addins/outlook/manifest.xml")
    def outlook_manifest(request: Request):
        base = public_url(settings, request)
        return Response(manifest(base), media_type="application/xml", headers={
            "Content-Disposition": 'attachment; filename="unleak-outlook.xml"'})

    @r.get("/addins/outlook/launchevent.js")
    def outlook_send_check(request: Request):
        base = public_url(settings, request)
        text = (OUTLOOK / "launchevent.js").read_text().replace("{UNLEAK_ORIGIN}", base.replace('"', ""))
        return Response(text, media_type=_SERVED[".js"])

    @r.get("/addins/outlook/{name}")
    def outlook_file(name: str):
        path = OUTLOOK / name
        kind = _SERVED.get(path.suffix)
        if kind is None or name != path.name or name == "manifest.xml" or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type=kind)

    return r

"""Shared by Unleak's Paperless-ngx scripts: calls to the Unleak server with Python's
standard library only (Paperless's image needs nothing installed)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid

TIMEOUT = float(os.environ.get("UNLEAK_TIMEOUT", "600"))


class Refused(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def server() -> str:
    url = os.environ.get("UNLEAK_SERVER", "").strip().rstrip("/")
    if not url:
        raise SystemExit("unleak: set UNLEAK_SERVER to your Unleak server's address")
    return url


def _headers(extra: dict | None = None) -> dict:
    h = {"User-Agent": "unleak-paperless/0.1"}
    if os.environ.get("UNLEAK_TOKEN"):
        h["Authorization"] = "Bearer " + os.environ["UNLEAK_TOKEN"]
    return {**h, **(extra or {})}


def _call(method: str, url: str, body: bytes | None = None, headers: dict | None = None):
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"not a web address: {url}")
    req = urllib.request.Request(url, data=body, method=method, headers=_headers(headers))  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:  # noqa: S310 - checked above
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _detail(status: int, body: bytes) -> str:
    try:
        d = json.loads(body).get("detail")
    except (ValueError, AttributeError):
        d = None
    return d if isinstance(d, str) else f"the Unleak server answered {status}"


def multipart(data: bytes, name: str, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    safe = name.replace('"', "_").replace("\r", "_").replace("\n", "_")
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{safe}"\r\n'
                 "Content-Type: application/octet-stream\r\n\r\n".encode() + data + f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def redact(data: bytes, name: str, keep_last_four: bool = False) -> tuple[bytes, str, int | None]:
    """The redacted file, its content type, and how many items were removed."""
    fields = {"partial_aadhaar": "true" if keep_last_four else "false"}
    body, kind = multipart(data, name, fields)
    status, headers, out = _call("POST", server() + "/v1/quick", body, {"Content-Type": kind})
    headers = {k.lower(): v for k, v in headers.items()}
    if status == 200:
        return out, headers.get("content-type", "").split(";")[0], int(headers.get("x-unleak-edits", 0))
    if not (status == 422 and "POST /v1/jobs" in _detail(status, out)):
        raise Refused(status, _detail(status, out))
    status, _, out = _call("POST", server() + "/v1/jobs", body, {"Content-Type": kind})
    if status != 202:
        raise Refused(status, _detail(status, out))
    job, until, wait = json.loads(out), time.monotonic() + TIMEOUT, 1.0
    while job["state"] not in ("ready", "failed", "expired", "destroyed"):
        if time.monotonic() > until:
            _call("DELETE", f"{server()}/v1/jobs/{job['id']}")
            raise Refused(0, "the Unleak server took too long")
        time.sleep(wait)
        wait = min(wait * 1.5, 5.0)
        job = json.loads(_call("GET", f"{server()}/v1/jobs/{job['id']}")[2])
    if job["state"] != "ready":
        raise Refused(0, job.get("error") or f"the job {job['state']}")
    status, headers, out = _call("GET", server() + job["download"])
    if status != 200:
        raise Refused(status, _detail(status, out))
    headers = {k.lower(): v for k, v in headers.items()}
    return out, headers.get("content-type", "").split(";")[0], (job.get("summary") or {}).get("edits")


def check(data: bytes, name: str) -> dict:
    """/v1/verify's report: {"leaks": n, "findings": [...]}, values masked."""
    body, kind = multipart(data, name, {})
    status, _, out = _call("POST", server() + "/v1/verify", body, {"Content-Type": kind})
    if status != 200:
        raise Refused(status, _detail(status, out))
    return json.loads(out)

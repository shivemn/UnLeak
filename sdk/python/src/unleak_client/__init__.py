"""A small client for an Unleak server (https://github.com/shivemn/UnLeak).

    from unleak_client import Unleak

    unleak = Unleak("https://unleak.example.org")
    unleak.redact("lease.pdf").save("lease.redacted.pdf")

Every operation is written once, as a series of requests (`_ops`), and run by the
synchronous `Unleak` or the asynchronous `AsyncUnleak`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Callable, Union

import httpx

__all__ = ["Unleak", "AsyncUnleak", "Redacted", "Report", "Finding", "Marked", "UnleakError", "Unsupported",
           "TooLarge", "RateLimited", "JobFailed", "TimedOut", "Unreachable"]
__version__ = "0.1.0"

FileInput = Union[str, os.PathLike, bytes, IO[bytes]]
EXT = {"application/pdf": "pdf", "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/tiff": "tif",
       "video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm", "video/x-matroska": "mkv",
       "audio/wav": "wav", "audio/mpeg": "mp3", "audio/flac": "flac", "audio/ogg": "ogg", "audio/mp4": "m4a"}
DONE = ("ready", "failed", "expired", "destroyed")


# ---- errors ----------------------------------------------------------------------------------

class UnleakError(Exception):
    """The Unleak server refused or could not do what was asked."""

    def __init__(self, detail: str, status: int | None = None):
        super().__init__(detail)
        self.detail, self.status = detail, status


class Unsupported(UnleakError):
    """A kind of file Unleak does not take (HTTP 415)."""


class TooLarge(UnleakError):
    """Larger than the server takes (HTTP 413)."""


class RateLimited(UnleakError):
    """Too many requests (HTTP 429); try again after `retry_after` seconds."""

    def __init__(self, detail: str, status: int | None = 429, retry_after: float | None = None):
        super().__init__(detail, status)
        self.retry_after = retry_after


class JobFailed(UnleakError):
    """A job ended without a result (failed, expired)."""


class TimedOut(UnleakError):
    """The server took longer than the client was told to wait."""


class Unreachable(UnleakError):
    """The Unleak server could not be reached (a network error, or it is down)."""


# ---- results ---------------------------------------------------------------------------------

@dataclass
class Redacted:
    data: bytes
    content_type: str
    filename: str
    removed: int | None  # items removed; None when the server did not say
    still_found: int = 0
    sha256: str = ""
    receipt: dict | None = None  # when a Trace mark was added: keep it

    def save(self, path: str | os.PathLike) -> Path:
        p = Path(path)
        p.write_bytes(self.data)
        return p

    def save_receipt(self, path: str | os.PathLike) -> Path | None:
        if self.receipt is None:
            return None
        p = Path(path)
        p.write_text(json.dumps(self.receipt, indent=2))
        return p


@dataclass
class Marked(Redacted):
    mark_id: str = ""


@dataclass
class Finding:
    type: str
    severity: str
    detail: str
    where: str
    preview: str  # masked: never the value itself

    @property
    def visible(self) -> bool:
        return self.type == "remaining_pii" and self.severity in ("info", "low")


@dataclass
class Report:
    kind: str
    hidden_leaks: int
    findings: list[Finding] = field(default_factory=list)

    @property
    def visible(self) -> list[Finding]:
        return [f for f in self.findings if f.visible]

    @property
    def clean(self) -> bool:
        return self.hidden_leaks == 0 and not self.visible


# ---- requests, independent of how they are sent --------------------------------------------

@dataclass
class _Req:
    method: str
    path: str  # under the server, e.g. /v1/quick, or a download link the server gave
    files: dict | None = None
    data: dict | None = None
    params: dict | None = None


@dataclass
class _Sleep:
    seconds: float


@dataclass
class _Resp:
    status: int
    headers: httpx.Headers
    content: bytes

    def json(self) -> Any:
        try:
            return json.loads(self.content)
        except ValueError:
            return {}


Op = Generator[Union[_Req, _Sleep], Any, Any]


def _read(file: FileInput, name: str | None) -> tuple[bytes, str]:
    if isinstance(file, (bytes, bytearray)):
        return bytes(file), name or "file"
    if isinstance(file, (str, os.PathLike)):
        p = Path(file)
        return p.read_bytes(), name or p.name
    data = file.read()
    return data, name or Path(getattr(file, "name", "") or "file").name


def _raise(r: _Resp) -> None:
    body = r.json()
    detail = body.get("detail") if isinstance(body, dict) else None
    detail = detail if isinstance(detail, str) else f"the Unleak server answered {r.status}"
    if r.status == 415:
        raise Unsupported(detail, 415)
    if r.status == 413:
        raise TooLarge(detail, 413)
    if r.status == 429:
        after = r.headers.get("retry-after")
        raise RateLimited(detail, 429, float(after) if after and after.isdigit() else None)
    raise UnleakError(detail, r.status)


def _bools(**values) -> dict[str, str]:
    return {k: "true" if v else "false" for k, v in values.items()}


def _receipt(headers: httpx.Headers) -> dict | None:
    raw = headers.get("x-unleak-receipt")
    if not raw:
        return None
    return json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))


def _renamed(name: str, content_type: str, what: str) -> str:
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    return f"{stem}.{what}.{EXT.get(content_type, ext or 'bin')}"


def _where(location: dict | None) -> str:
    return str((location or {}).get("part") or "").replace(":", " ").replace("_", " ")


class _ops:
    """The operations, as series of requests."""

    @staticmethod
    def job(data: bytes, name: str, form: dict, timeout: float, on_progress: Callable[[str], None] | None,
            path: str = "/v1/jobs") -> Op:
        r = yield _Req("POST", path, files={"file": (name, data)}, data=form)
        if r.status not in (200, 202):
            _raise(r)
        job = r.json()
        until, wait = time.monotonic() + timeout, 1.0
        while job["state"] not in DONE:
            if on_progress:
                on_progress(job["state"])
            if time.monotonic() > until:
                yield _Req("DELETE", f"/v1/jobs/{job['id']}")  # do not leave it waiting on the server
                raise TimedOut(f"the job was not ready after {timeout:.0f} s", None)
            yield _Sleep(wait)
            wait = min(wait * 1.5, 5.0)
            r = yield _Req("GET", f"/v1/jobs/{job['id']}")
            if r.status != 200:
                _raise(r)
            job = r.json()
        if job["state"] != "ready":
            raise JobFailed(job.get("error") or f"the job {job['state']}", None)
        if on_progress:
            on_progress("ready")
        got = yield _Req("GET", job["download"])
        if got.status != 200:
            _raise(got)
        return job, got

    @staticmethod
    def redact(file: FileInput, name: str | None, keep_last_four_aadhaar: bool, names: bool, blur_faces: bool,
               hide_length: bool, trace_to: str | None, trace_purpose: str | None, timeout: float,
               on_progress) -> Op:
        data, name = _read(file, name)
        form = {**_bools(partial_aadhaar=keep_last_four_aadhaar, blur_faces=blur_faces, hide_length=hide_length),
                **({"trace_to": trace_to, "trace_purpose": trace_purpose or ""} if trace_to else {})}
        if not names:  # /v1/quick has no name search: that goes through a job
            r = yield _Req("POST", "/v1/quick", files={"file": (name, data)}, data=form)
            if r.status == 200:
                kind = r.headers.get("content-type", "").split(";")[0]
                return Redacted(r.content, kind, _renamed(name, kind, "redacted"),
                                int(r.headers.get("x-unleak-edits", 0)), int(r.headers.get("x-unleak-leaks", 0)),
                                r.headers.get("x-unleak-sha256", ""), _receipt(r.headers))
            if not (r.status == 422 and "POST /v1/jobs" in str(r.json().get("detail", ""))):
                _raise(r)
        job, got = yield from _ops.job(data, name, {**form, **_bools(names=names)}, timeout, on_progress)
        kind = got.headers.get("content-type", "").split(";")[0]
        return Redacted(got.content, kind, _renamed(name, kind, "redacted"), (job.get("summary") or {}).get("edits"),
                        0, "", job.get("receipt"))

    @staticmethod
    def check(file: FileInput, name: str | None) -> Op:
        data, name = _read(file, name)
        r = yield _Req("POST", "/v1/verify", files={"file": (name, data)})
        if r.status != 200:
            _raise(r)
        body = r.json()
        findings = [Finding(f["type"], f["severity"], f.get("detail", ""), _where(f.get("location")),
                            f.get("preview", "")) for f in body.get("findings", []) if f["type"] != "not_checked"]
        return Report(body.get("kind", ""), int(body.get("leaks", 0)), findings)

    @staticmethod
    def shield(file: FileInput, name: str | None, strength: str, faces_only: bool, timeout: float,
               on_progress) -> Op:
        data, name = _read(file, name)
        form = {"strength": strength, **_bools(faces_only=faces_only)}
        job, got = yield from _ops.job(data, name, form, timeout, on_progress, path="/v1/shield")
        kind = got.headers.get("content-type", "").split(";")[0]
        return Redacted(got.content, kind, _renamed(name, kind, "shielded"), None)

    @staticmethod
    def trace_mark(file: FileInput, name: str | None, recipient: str | None, purpose: str,
                   label_sha256: str | None) -> Op:
        data, name = _read(file, name)
        form = {"purpose": purpose, **({"recipient": recipient} if recipient else {}),
                **({"label_sha256": label_sha256} if label_sha256 else {})}
        r = yield _Req("POST", "/v1/trace/mark", files={"file": (name, data)}, data=form)
        if r.status != 200:
            _raise(r)
        kind = r.headers.get("content-type", "").split(";")[0]
        return Marked(r.content, kind, _renamed(name, kind, "marked"), None, receipt=_receipt(r.headers),
                      mark_id=r.headers.get("x-unleak-mark-id", ""))

    @staticmethod
    def trace_read(file: FileInput, name: str | None, receipts: list[dict] | None) -> Op:
        data, name = _read(file, name)
        form = {"receipt": [json.dumps(x) for x in receipts]} if receipts else None
        r = yield _Req("POST", "/v1/trace/decode", files={"file": (name, data)}, data=form)
        if r.status != 200:
            _raise(r)
        return r.json()

    @staticmethod
    def evidence(file: FileInput, name: str | None, receipts: list[dict] | None, **case: Any) -> Op:
        data, name = _read(file, name)
        form: dict[str, Any] = {k: v for k, v in case.items() if isinstance(v, str)}
        form["intimate"] = "true" if case.get("intimate") else "false"
        if receipts:
            form["receipt"] = [json.dumps(x) for x in receipts]
        r = yield _Req("POST", "/v1/trace/evidence", files={"file": (name, data)}, data=form)
        if r.status != 200:
            _raise(r)
        return r.content


# ---- the clients -----------------------------------------------------------------------------

class _Base:
    def __init__(self, server: str, token: str | None = None, timeout: float = 600.0):
        self.server = server.rstrip("/")
        self.headers = {"User-Agent": f"unleak-client/{__version__}"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return path if path.startswith(("http://", "https://")) else self.server + path


class Unleak(_Base):
    """A client for an Unleak server. Pass `http` to use your own httpx.Client."""

    def __init__(self, server: str, token: str | None = None, timeout: float = 600.0,
                 http: httpx.Client | None = None):
        super().__init__(server, token, timeout)
        self.http = http or httpx.Client(timeout=timeout)

    def _run(self, op: Op) -> Any:
        try:
            step = next(op)
            while True:
                if isinstance(step, _Sleep):
                    time.sleep(step.seconds)
                    step = op.send(None)
                    continue
                try:
                    r = self.http.request(step.method, self._url(step.path), files=step.files, data=step.data,
                                          params=step.params, headers=self.headers)
                except httpx.TransportError as exc:
                    raise Unreachable(f"could not reach the Unleak server: {exc}") from exc
                step = op.send(_Resp(r.status_code, r.headers, r.content))
        except StopIteration as done:
            return done.value

    def health(self) -> bool:
        return self.http.get(self._url("/healthz"), headers=self.headers).status_code == 200

    def redact(self, file: FileInput, *, filename: str | None = None, keep_last_four_aadhaar: bool = False,
               names: bool = False, blur_faces: bool = False, hide_length: bool = False,
               trace_to: str | None = None, trace_purpose: str | None = None, timeout: float | None = None,
               on_progress: Callable[[str], None] | None = None) -> Redacted:
        """Remove personal data from a file and check the result."""
        return self._run(_ops.redact(file, filename, keep_last_four_aadhaar, names, blur_faces, hide_length,
                                     trace_to, trace_purpose, timeout or self.timeout, on_progress))

    def redact_text(self, text: str, *, keep_last_four_aadhaar: bool = False) -> str:
        """Remove personal data from text."""
        if not text.strip():
            return text
        done = self.redact(text.encode("utf-8"), filename="text.txt", keep_last_four_aadhaar=keep_last_four_aadhaar)
        return done.data.decode("utf-8")

    def check(self, file: FileInput, *, filename: str | None = None) -> Report:
        """What a file gives away, visible or hidden, without changing it."""
        return self._run(_ops.check(file, filename))

    def shield(self, file: FileInput, *, filename: str | None = None, strength: str = "standard",
               faces_only: bool = False, timeout: float | None = None, on_progress=None) -> Redacted:
        """Protect a photo against AI editing."""
        return self._run(_ops.shield(file, filename, strength, faces_only, timeout or self.timeout, on_progress))

    def trace_mark(self, file: FileInput, *, recipient: str | None = None, purpose: str = "",
                   label_sha256: str | None = None, filename: str | None = None) -> Marked:
        """An invisibly marked copy for one recipient, and its receipt (keep the receipt)."""
        return self._run(_ops.trace_mark(file, filename, recipient, purpose, label_sha256))

    def trace_read(self, file: FileInput, *, receipts: list[dict] | None = None, filename: str | None = None) -> dict:
        """Read the mark in a leaked copy; with receipts, say whose copy it was."""
        return self._run(_ops.trace_read(file, filename, receipts))

    def evidence(self, file: FileInput, *, receipts: list[dict] | None = None, platform: str = "[platform name]",
                 content_url: str = "[link]", complainant: str = "[your name]", contact: str = "[contact]",
                 intimate: bool = False, filename: str | None = None) -> bytes:
        """An evidence report (PDF) for a leaked copy, with takedown templates."""
        return self._run(_ops.evidence(file, filename, receipts, platform=platform, content_url=content_url,
                                       complainant=complainant, contact=contact, intimate=intimate))

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> Unleak:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class AsyncUnleak(_Base):
    """The same client, for asyncio. Pass `http` to use your own httpx.AsyncClient."""

    def __init__(self, server: str, token: str | None = None, timeout: float = 600.0,
                 http: httpx.AsyncClient | None = None):
        super().__init__(server, token, timeout)
        self.http = http or httpx.AsyncClient(timeout=timeout)

    async def _run(self, op: Op) -> Any:
        try:
            step = next(op)
            while True:
                if isinstance(step, _Sleep):
                    await asyncio.sleep(step.seconds)
                    step = op.send(None)
                    continue
                try:
                    r = await self.http.request(step.method, self._url(step.path), files=step.files,
                                                data=step.data, params=step.params, headers=self.headers)
                except httpx.TransportError as exc:
                    raise Unreachable(f"could not reach the Unleak server: {exc}") from exc
                step = op.send(_Resp(r.status_code, r.headers, r.content))
        except StopIteration as done:
            return done.value

    async def health(self) -> bool:
        return (await self.http.get(self._url("/healthz"), headers=self.headers)).status_code == 200

    async def redact(self, file: FileInput, *, filename: str | None = None, keep_last_four_aadhaar: bool = False,
                     names: bool = False, blur_faces: bool = False, hide_length: bool = False,
                     trace_to: str | None = None, trace_purpose: str | None = None, timeout: float | None = None,
                     on_progress: Callable[[str], None] | None = None) -> Redacted:
        return await self._run(_ops.redact(file, filename, keep_last_four_aadhaar, names, blur_faces, hide_length,
                                           trace_to, trace_purpose, timeout or self.timeout, on_progress))

    async def redact_text(self, text: str, *, keep_last_four_aadhaar: bool = False) -> str:
        if not text.strip():
            return text
        done = await self.redact(text.encode("utf-8"), filename="text.txt",
                                 keep_last_four_aadhaar=keep_last_four_aadhaar)
        return done.data.decode("utf-8")

    async def check(self, file: FileInput, *, filename: str | None = None) -> Report:
        return await self._run(_ops.check(file, filename))

    async def shield(self, file: FileInput, *, filename: str | None = None, strength: str = "standard",
                     faces_only: bool = False, timeout: float | None = None, on_progress=None) -> Redacted:
        return await self._run(_ops.shield(file, filename, strength, faces_only, timeout or self.timeout,
                                           on_progress))

    async def trace_mark(self, file: FileInput, *, recipient: str | None = None, purpose: str = "",
                         label_sha256: str | None = None, filename: str | None = None) -> Marked:
        return await self._run(_ops.trace_mark(file, filename, recipient, purpose, label_sha256))

    async def trace_read(self, file: FileInput, *, receipts: list[dict] | None = None,
                         filename: str | None = None) -> dict:
        return await self._run(_ops.trace_read(file, filename, receipts))

    async def evidence(self, file: FileInput, *, receipts: list[dict] | None = None,
                       platform: str = "[platform name]", content_url: str = "[link]",
                       complainant: str = "[your name]", contact: str = "[contact]", intimate: bool = False,
                       filename: str | None = None) -> bytes:
        return await self._run(_ops.evidence(file, filename, receipts, platform=platform, content_url=content_url,
                                             complainant=complainant, contact=contact, intimate=intimate))

    async def aclose(self) -> None:
        await self.http.aclose()

    async def __aenter__(self) -> AsyncUnleak:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

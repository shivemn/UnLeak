"""HTTP API. Bytes in and out; nothing about a file outlives its job.

POST /v1/quick          redact a small file in one request (held in memory only)
POST /v1/jobs           start a job (mode=auto or review)
GET  /v1/jobs/{id}      job state, with a signed download link once ready
GET  /v1/jobs/{id}/detections   masked previews for review
POST /v1/jobs/{id}/approve      apply the plan, optionally keeping some items
GET  /v1/jobs/{id}/report       verification report
GET  /v1/jobs/{id}/download     the output, once; the job is destroyed after
DELETE /v1/jobs/{id}            destroy now
POST /v1/verify         check a file redacted elsewhere
POST /v1/shield         protect a photo against AI editing (one at a time; slow)
GET  /v1/config          limits the web page needs (upload size)
GET  /healthz, /metrics
GET  /                  the web page (unleak/web), which uses only the endpoints above
"""

from __future__ import annotations

import base64
import json
import mimetypes
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from unleak import pipeline
from unleak.core.contracts import FileKind, ImageMode, JobMode, JobOptions
from unleak.core.sniff import UnsupportedFile, sniff
from unleak.service.app_state import build_service
from unleak.service.integrations import addins, digilocker, slack, teams, whatsapp
from unleak.service.jobs import JobError, JobService, kind_is_image, kind_is_media
from unleak.service.security import BadToken, RateLimiter, check_token, ip_key, sign_token
from unleak.service.settings import Settings
from unleak.service.store import State
from unleak.trace import core as trace_core
from unleak.trace import evidence, takedown

MEDIA = {
    FileKind.PDF: "application/pdf",
    FileKind.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    FileKind.XLSX: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    FileKind.PPTX: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    FileKind.TEXT: "text/plain",
    FileKind.CSV: "text/csv",
    FileKind.EML: "message/rfc822",
    FileKind.JPEG: "image/jpeg",
    FileKind.PNG: "image/png",
    FileKind.WEBP: "image/webp",
    FileKind.TIFF: "image/tiff",
    FileKind.HEIC: "image/heic",
    FileKind.MP4: "video/mp4",
    FileKind.MOV: "video/quicktime",
    FileKind.WEBM: "video/webm",
    FileKind.MKV: "video/x-matroska",
    FileKind.WAV: "audio/wav",
    FileKind.MP3: "audio/mpeg",
    FileKind.FLAC: "audio/flac",
    FileKind.OGG: "audio/ogg",
    FileKind.M4A: "audio/mp4",
}
EXT = {FileKind.PDF: "pdf", FileKind.DOCX: "docx", FileKind.XLSX: "xlsx", FileKind.PPTX: "pptx",
       FileKind.TEXT: "txt", FileKind.CSV: "csv", FileKind.EML: "eml", FileKind.JPEG: "jpg",
       FileKind.PNG: "png", FileKind.WEBP: "webp", FileKind.TIFF: "tif", FileKind.HEIC: "heic",
       FileKind.MP4: "mp4", FileKind.MOV: "mov", FileKind.WEBM: "webm", FileKind.MKV: "mkv",
       FileKind.WAV: "wav", FileKind.MP3: "mp3", FileKind.FLAC: "flac", FileKind.OGG: "ogg", FileKind.M4A: "m4a"}


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def _b64json(obj) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode()


class Approval(BaseModel):
    keep: list[int] = []


WEB = Path(__file__).resolve().parent.parent / "web"
mimetypes.add_type("application/manifest+json", ".webmanifest")  # the installable app's manifest
# The page loads only its own script, style and icon: no inline code, nothing from elsewhere.
_PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob:; object-src 'none'; base-uri 'none'; "
                               "form-action 'self'; frame-ancestors 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), interest-cohort=()",
}


def _attachment(name: str | None, what: str, ext: str) -> str:
    """Content-Disposition for a download: "<stem>-redacted.<ext>" when the caller says what the
    file was called (add-ins and bots do), else "redacted.<ext>". The extension always follows
    the content."""
    stem = Path(name or "").stem.strip()[:120] if name else ""
    if not stem:
        return f'attachment; filename="{what}.{ext}"'
    full = f"{stem}-{what}.{ext}"
    plain = "".join(c if c.isascii() and (c.isalnum() or c in " ._-()") else "_" for c in full)
    return f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(full, safe='')}"


def _no_store(resp: Response) -> Response:
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


# Where other services post to Unleak. Integrations that people use from a browser
# (DigiLocker) count against the limit like any upload.
WEBHOOKS = ("/v1/integrations/whatsapp/", "/v1/integrations/slack/", "/v1/integrations/teams/")


def _rate_limited(request: Request) -> bool:
    """Uploads and changes count against a client's limit. Reading a job's state, its
    findings or report does not: the page checks on a job every few seconds, and a job ID
    is an unguessable random UUID."""
    path = request.url.path
    if not path.startswith("/v1/"):
        return False
    if request.method in ("GET", "HEAD") and (path.startswith("/v1/jobs/") or path == "/v1/config"):
        return False
    if path.startswith(WEBHOOKS):
        return False  # webhooks: each is authenticated by its sender's signature, from a few addresses
    return True



QUICK_MAX_PAGES = 5  # pages or pictures read with OCR in one /v1/quick request


def _refused(exc: ValueError, cors: bool = False) -> HTTPException:
    """A format Unleak does not take: 415. One it takes but could not read (damaged, too
    large, password-protected): 422."""
    return HTTPException(415 if type(exc) is UnsupportedFile else 422, str(exc)[:300],
                         headers={"Access-Control-Allow-Origin": "*"} if cors else None)


def create_app(settings: Settings | None = None, service: JobService | None = None) -> FastAPI:
    settings = settings or Settings()
    service = service or build_service(settings)
    limiter = RateLimiter(settings.requests_per_minute)
    metrics: Counter[str] = Counter()
    max_bytes = settings.max_upload_mb << 20
    app = FastAPI(title="Unleak", version="0.1.0", docs_url="/docs", redoc_url=None)
    app.state.service = service
    last_reap = [0.0]

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Expire overdue jobs from the request path too, so inline mode (no
        # worker process) still destroys unclaimed files on time.
        if time.monotonic() - last_reap[0] > 30:
            last_reap[0] = time.monotonic()
            service.reap()
        if request.url.path.startswith("/v1/"):
            client = request.headers.get("x-real-ip") or (request.client.host if request.client else "-")
            if _rate_limited(request) and not limiter.allow(ip_key(client, settings.rate_salt)):
                metrics["rate_limited"] += 1
                return JSONResponse({"detail": "too many requests"}, status_code=429)
            length = request.headers.get("content-length")
            if length and int(length) > max_bytes + 4096:
                return JSONResponse({"detail": "file too large"}, status_code=413)
        metrics["requests"] += 1
        resp = _no_store(await call_next(request))
        if request.url.path.startswith("/addins/"):
            resp.headers.update(addins.HEADERS)  # framed by Outlook, and loads Office.js
        elif not request.url.path.startswith("/v1/"):
            resp.headers.update(_PAGE_HEADERS)
        return resp

    async def _read(upload: UploadFile) -> bytes:
        data = await upload.read(max_bytes + 1)
        await upload.close()
        if len(data) > max_bytes:
            raise HTTPException(413, "file too large")
        if not data:
            raise HTTPException(400, "empty file")
        return data

    def _job(job_id: str):
        job = service.store.get(job_id)
        if job is None or job.state == State.DESTROYED.value:
            raise HTTPException(404, "no such job")
        return job

    def _options(mode: JobMode, image_mode: ImageMode, blur_faces: bool, partial_aadhaar: bool,
                 stamp: str | None, trace_to: str | None = None, trace_purpose: str | None = None,
                 **shield) -> JobOptions:
        try:
            return JobOptions(mode=mode, image_mode=image_mode, blur_faces=blur_faces,
                              partial_aadhaar=partial_aadhaar, stamp=stamp or None,
                              trace_to=trace_to or None, trace_purpose=trace_purpose or None, **shield)
        except ValueError as exc:
            raise HTTPException(422, "invalid options") from exc

    @app.post("/v1/quick")
    async def quick(file: UploadFile = File(...), image_mode: ImageMode = Form(ImageMode.AUTO),
                    blur_faces: bool = Form(False), partial_aadhaar: bool = Form(False),
                    stamp: str | None = Form(None), trace_to: str | None = Form(None),
                    trace_purpose: str | None = Form(None), hide_length: bool = Form(False)):
        options = _options(JobMode.AUTO, image_mode, blur_faces, partial_aadhaar, stamp, trace_to, trace_purpose,
                           hide_length=hide_length)
        data = await _read(file)
        if kind_is_media(data):
            raise HTTPException(422, "audio and video take a while: submit them with POST /v1/jobs")
        try:
            # Runs in the request, with no stage limits: only a few pages or pictures to read.
            long_scan = pipeline.work_units(data) > QUICK_MAX_PAGES
        except ValueError as exc:
            raise _refused(exc) from exc
        if long_scan:
            raise HTTPException(422, f"files with more than {QUICK_MAX_PAGES} pages or pictures to read "
                                     "take a while: submit them with POST /v1/jobs")
        t0 = time.perf_counter()
        try:
            if options.trace_to:
                result = pipeline.remove(data, options.model_copy(update={"trace_to": None}))
                if trace_core.traceable(sniff(result.output)):
                    out, rec, note = pipeline.trace_output(result.output, options, service.keyring)
                    result.output, result.receipt = out, rec
            else:
                result = pipeline.remove(data, options)
        except ValueError as exc:  # UnsupportedFile, a damaged file, or another refusal
            raise _refused(exc) from exc
        except pipeline.LeakRemains as exc:
            metrics["leak_remains"] += 1
            return JSONResponse({"detail": "verification found leaks after redaction",
                                 "report": exc.report.model_dump(mode="json")}, status_code=422)
        finally:
            del data
        metrics[f"quick_{result.kind.value}"] += 1
        out_kind = sniff(result.output)  # HEIC comes back as PNG
        extra = {"X-Unleak-Receipt": _b64json(result.receipt)} if result.receipt else {}
        return Response(result.output, media_type=MEDIA[out_kind], headers={
            **extra,
            "Content-Disposition": f'attachment; filename="redacted.{EXT[out_kind]}"',
            "X-Unleak-Edits": str(len(result.plan.edits)),
            "X-Unleak-Leaks": str(result.verify.leak_count),
            "X-Unleak-Sha256": result.sha256,
            "X-Unleak-Ms": f"{(time.perf_counter() - t0) * 1000:.0f}",
        })

    @app.post("/v1/jobs", status_code=202)
    async def create_job(file: UploadFile = File(...), mode: JobMode = Form(JobMode.AUTO),
                         image_mode: ImageMode = Form(ImageMode.AUTO), blur_faces: bool = Form(False),
                         partial_aadhaar: bool = Form(False), stamp: str | None = Form(None),
                         trace_to: str | None = Form(None), trace_purpose: str | None = Form(None),
                         shield: bool = Form(False), shield_strength: str = Form("standard"),
                         shield_faces_only: bool = Form(False), drop_audio: bool = Form(False),
                         names: bool = Form(False), hide_length: bool = Form(False)):
        options = _options(mode, image_mode, blur_faces, partial_aadhaar, stamp, trace_to, trace_purpose,
                           shield=shield, shield_strength=shield_strength, shield_faces_only=shield_faces_only,
                           drop_audio=drop_audio, use_ner=names, hide_length=hide_length)
        data = await _read(file)
        if options.shield and not kind_is_image(data):
            raise HTTPException(415, "Shield protects images only")
        try:
            job_id = service.submit(data, options)
        except JobError as exc:
            raise HTTPException(415, str(exc)) from exc
        metrics["jobs"] += 1
        return _status(job_id)

    def _job_options(job_id: str) -> JobOptions:
        return JobOptions.model_validate_json(service.scratch.read(job_id, "options.json"))

    def _status(job_id: str) -> dict:
        job = _job(job_id)
        out = {"id": job.id, "state": job.state, "kind": job.kind, "mode": job.mode}
        if job.error:
            out["error"] = job.error
        if job.state == State.READY.value:
            exp = int(time.time()) + settings.ready_ttl_s
            out["download"] = f"/v1/jobs/{job.id}/download?token={sign_token(settings.token_key, job.id, exp)}"
            out["summary"] = service.scratch.read_json(job.id, "summary.json")
            if service.scratch.has(job.id, "shield.json"):
                out["shield"] = service.scratch.read_json(job.id, "shield.json")
            if service.scratch.has(job.id, "receipt.json"):
                # Keep this: it is the only record linking the mark to the recipient.
                out["receipt"] = service.scratch.read_json(job.id, "receipt.json")
        return out

    @app.get("/v1/jobs/{job_id}")
    def job_status(job_id: str):
        return _status(job_id)

    @app.get("/v1/jobs/{job_id}/detections")
    def detections(job_id: str):
        job = _job(job_id)
        if not service.scratch.has(job.id, "detections.json"):
            raise HTTPException(409, "detection has not finished")
        return {"id": job.id, "detections": service.scratch.read_json(job.id, "detections.json")}

    @app.post("/v1/jobs/{job_id}/approve", status_code=202)
    def approve(job_id: str, body: Approval):
        _job(job_id)
        try:
            service.approve(job_id, body.keep)
        except JobError as exc:
            raise HTTPException(409, str(exc)) from exc
        return _status(job_id)

    @app.get("/v1/jobs/{job_id}/report")
    def report(job_id: str):
        job = _job(job_id)
        if not service.scratch.has(job.id, "report.json"):
            raise HTTPException(409, "no report yet")
        return Response(service.scratch.read(job.id, "report.json"), media_type="application/json")

    @app.get("/v1/jobs/{job_id}/download")
    def download(job_id: str, token: str = Query(...), name: str | None = Query(None, max_length=200)):
        try:
            check_token(settings.token_key, token, job_id)
        except BadToken as exc:
            raise HTTPException(403, "invalid or expired link") from exc
        job = _job(job_id)
        if job.state != State.READY.value:
            raise HTTPException(409, f"job is {job.state}")
        data = service.scratch.read(job.id, "output.bin")
        kind = sniff(data)
        what = "shielded" if _job_options(job.id).shield_only else "redacted"
        service.delivered(job.id)  # one download, then the bytes are gone
        metrics["delivered"] += 1
        return Response(data, media_type=MEDIA[kind], headers={
            "Content-Disposition": _attachment(name, what, EXT[kind])})

    @app.delete("/v1/jobs/{job_id}", status_code=204)
    def delete(job_id: str):
        _job(job_id)
        service.destroy(job_id)
        return Response(status_code=204)

    @app.post("/v1/verify")
    async def verify(response: Response, file: UploadFile = File(...)):
        # Readable from any origin: Outlook's check at Send runs outside any page of this
        # server. The answer holds masked previews only, never the file or what it says.
        response.headers["Access-Control-Allow-Origin"] = "*"
        data = await _read(file)
        try:
            rep = pipeline.audit(data)
        except ValueError as exc:  # UnsupportedFile, a damaged file, or another refusal
            raise _refused(exc, cors=True) from exc
        return {"leaks": rep.leak_count, "clean": rep.clean, **rep.model_dump(mode="json")}

    # ---- Shield --------------------------------------------------------------

    # In inline mode a shield runs inside the request: one at a time. With workers it
    # is queued like any job, and the worker gives it its own memory and CPU limits.
    shield_slot = threading.Semaphore(1)

    @app.post("/v1/shield", status_code=202)
    async def shield_image(file: UploadFile = File(...), strength: str = Form("standard"),
                           faces_only: bool = Form(False)):
        """Protect a photo against AI editing, without removing anything from it.
        Returns a job; poll it and download the result like any other."""
        options = _options(JobMode.AUTO, ImageMode.AUTO, False, False, None, shield=True,
                           shield_strength=strength, shield_faces_only=faces_only, shield_only=True)
        data = await _read(file)
        inline = service.queue is None
        if inline and not shield_slot.acquire(blocking=False):
            metrics["shield_busy"] += 1
            return JSONResponse({"detail": "Shield is busy; try again shortly"}, status_code=503,
                                headers={"Retry-After": "60"})
        try:
            job_id = await run_in_threadpool(service.submit, data, options)
        except JobError as exc:
            raise HTTPException(415, str(exc)) from exc
        finally:
            if inline:
                shield_slot.release()
            del data
        metrics["shield_jobs"] += 1
        return _status(job_id)

    # ---- Trace ---------------------------------------------------------------

    @app.get("/v1/trace/public-key")
    def trace_public_key():
        ring = service.keyring
        return {"key_id": ring.current.key_id, "public_key": _b64(ring.current.public_key_raw),
                "previous": [{"key_id": k.key_id, "public_key": _b64(k.public_key_raw)} for k in ring.previous]}

    @app.get("/v1/trace/stopncii")
    def stopncii(kind: str | None = Query(None, pattern="^(image|video)$")):
        """What to do when an intimate image or video is shared without consent: StopNCII.org,
        which copy to make its case from, and where to report. For pages, bots and apps."""
        case = takedown.Case(intimate=True, suspect_kind=kind)
        return {"as_of": takedown.AS_OF, "steps": takedown.steps(case, in_report=False),
                "text": takedown.stopncii_guidance(case, in_report=False), "links": takedown.LINKS}

    @app.post("/v1/trace/mark")
    async def trace_mark(file: UploadFile = File(...), recipient: str | None = Form(None),
                         purpose: str = Form(""), label_sha256: str | None = Form(None)):
        """Mark an image, PDF or Office file for one recipient. Send ``recipient`` (and ``purpose``), or only
        ``label_sha256`` to keep the names on your device. Nothing is stored."""
        if not recipient and not (label_sha256 and len(label_sha256) == 64):
            raise HTTPException(422, "recipient or a 64-character label_sha256 is required")
        data = await _read(file)
        try:
            marked = trace_core.mark(data, service.keyring, recipient=(recipient or "")[:120] or None,
                                     purpose=purpose[:200], label_sha256=label_sha256)
        except ValueError as exc:  # UnsupportedFile, a damaged file, or another refusal
            raise _refused(exc) from exc
        except trace_core.TraceError as exc:
            raise HTTPException(422, str(exc)) from exc
        metrics["trace_marked"] += 1
        kind = sniff(marked.data)
        return Response(marked.data, media_type=MEDIA[kind], headers={
            "Content-Disposition": f'attachment; filename="marked.{EXT[kind]}"',
            "X-Unleak-Receipt": _b64json(marked.receipt),
            "X-Unleak-Mark-Id": f"{marked.mark_id:016x}",
            "X-Unleak-Psnr": str(marked.psnr_db) if marked.psnr_db is not None else "",
        })

    def _receipts(raw: list[str] | None) -> list[dict]:
        out = []
        for item in raw or []:
            try:
                out.append(json.loads(item))
            except ValueError as exc:
                raise HTTPException(422, "a receipt is not valid JSON") from exc
        return out

    @app.post("/v1/trace/decode")
    async def trace_decode(file: UploadFile = File(...), receipt: list[str] | None = Form(None)):
        """Read the mark from a suspect file; with receipts, say which copy it is."""
        data = await _read(file)
        try:
            result = trace_core.read(data, service.keyring)
        except ValueError as exc:  # UnsupportedFile, a damaged file, or another refusal
            raise _refused(exc) from exc
        out = result.as_dict()
        hit = trace_core.match(result, _receipts(receipt))
        if hit:
            rec, chk = hit
            out["receipt"] = {"matched": True, "signature_valid": chk.signature_valid, "label_valid": chk.label_valid,
                              "issued_at": chk.issued_at, "label": rec.get("label")}
        elif receipt:
            out["receipt"] = {"matched": False}
        metrics["trace_decoded"] += 1
        return out

    @app.post("/v1/trace/evidence")
    async def trace_evidence(file: UploadFile = File(...), receipt: list[str] | None = Form(None),
                             platform: str = Form("[platform name]"), content_url: str = Form("[link]"),
                             complainant: str = Form("[your name]"), contact: str = Form("[contact]"),
                             intimate: bool = Form(False)):
        """Evidence report (PDF) for a suspect copy, with takedown templates."""
        data = await _read(file)
        try:
            result = trace_core.read(data, service.keyring)
        except ValueError as exc:  # UnsupportedFile, a damaged file, or another refusal
            raise _refused(exc) from exc
        hit = trace_core.match(result, _receipts(receipt))
        case = takedown.Case(platform=platform[:120], content_url=content_url[:500], complainant=complainant[:120],
                             contact=contact[:120], intimate=intimate)
        pdf = evidence.build(suspect_sha256=trace_core.sha256(data), suspect_size=len(data),
                             suspect_type=MEDIA[sniff(data)], result=result, receipt=hit[0] if hit else None,
                             check=hit[1] if hit else None, keys=service.keyring.current, case=case)
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": 'attachment; filename="unleak-evidence.pdf"'})

    @app.get("/healthz")
    def health():
        return {"ok": True}

    @app.get("/v1/config")
    def config():
        return {"max_upload_mb": settings.max_upload_mb, "ready_ttl_s": settings.ready_ttl_s,
                "digilocker": digilocker.configured(settings)}

    @app.get("/metrics")
    def metrics_text():
        lines = [f"unleak_{k}_total {v}" for k, v in sorted(metrics.items())]
        if service.queue is not None:
            lines.append(f"unleak_queue_depth {service.queue.depth()}")
        return PlainTextResponse("\n".join(lines) + "\n")

    app.include_router(addins.router(settings))

    if whatsapp.configured(settings):
        app.include_router(wa := whatsapp.router(settings, service))
        app.state.whatsapp = wa.whatsapp
    if slack.configured(settings):
        app.include_router(sl := slack.router(settings, service))
        app.state.slack = sl.slack
    if teams.configured(settings):
        app.include_router(tm := teams.router(settings, service))
        app.state.teams = tm.teams
    if digilocker.configured(settings):
        app.include_router(dl := digilocker.router(settings, service))
        app.state.digilocker = dl.digilocker

    @app.post("/share", include_in_schema=False)
    def shared_before_install():
        # The phone's share sheet posts here only if Unleak's service worker (sw.js) is not running
        # yet. The worker keeps shared files on the device; the server never reads this body.
        return RedirectResponse("/?shared=unsupported", status_code=303)

    # Last, so every API route above wins: the page and its files at /.
    if WEB.is_dir():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app

"""The Python SDK (sdk/python, `unleak-client`), sync and async, against a real Unleak server."""

import asyncio
import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest
from fastapi.responses import JSONResponse
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sdk" / "python" / "src"))
import unleak_client  # noqa: E402
from unleak_client import AsyncUnleak, Unleak  # noqa: E402


def _server(config, **state):
    app = create_app(config)
    app.state.seen = []
    app.state.flags = state

    @app.middleware("http")
    async def note(request, call_next):
        app.state.seen.append((request.method, request.url.path, request.headers.get("authorization")))
        if app.state.flags.get("jobs_only") and request.url.path == "/v1/quick":
            return JSONResponse({"detail": "this file takes longer: use POST /v1/jobs"}, status_code=422)
        response = await call_next(request)
        if app.state.flags.get("slow") and request.url.path.startswith("/v1/jobs") and request.method != "DELETE":
            body = json.loads(b"".join([c async for c in response.body_iterator]))
            return JSONResponse({**body, "state": "detecting"}, status_code=response.status_code)
        return response

    server, url = _serve(app)
    return server, url, app


@pytest.fixture
def site(settings):  # noqa: F811 - the imported fixture
    server, url, app = _server(settings)
    yield url, app
    server.should_exit = True


def _text(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc)


def test_redact_a_path_bytes_or_an_open_file(site, tmp_path):
    url, app = site
    pdf = corpus.clean_pdf().data
    (tmp_path / "Lease.pdf").write_bytes(pdf)
    with Unleak(url, token="t0ken") as unleak:
        assert unleak.health()
        for given in (tmp_path / "Lease.pdf", str(tmp_path / "Lease.pdf"), pdf, io.BytesIO(pdf)):
            done = unleak.redact(given)
            assert done.removed >= 6 and done.still_found == 0 and done.content_type == "application/pdf"
            assert corpus.PAN not in _text(done.data) and len(done.sha256) == 64
        assert unleak.redact(tmp_path / "Lease.pdf").filename == "Lease.redacted.pdf"
        out = done.save(tmp_path / "out.pdf")
        assert out.read_bytes() == done.data
    assert ("POST", "/v1/quick", "Bearer t0ken") in app.state.seen


def test_check_and_redact_text(site):
    url, _ = site
    unleak = Unleak(url)
    report = unleak.check(corpus.clean_pdf().data, filename="lease.pdf")
    assert not report.clean and {f.detail for f in report.visible} >= {"visible pan", "visible aadhaar"}
    assert all(f.where == "page 1" for f in report.visible)
    assert corpus.PAN not in json.dumps([f.__dict__ for f in report.findings])
    covered = unleak.check(corpus.overlay_pdf().data)
    assert covered.hidden_leaks >= 1 and not covered.clean
    assert unleak.check(b"Nothing personal here.\n").clean
    text = unleak.redact_text(f"PAN {corpus.PAN} and Aadhaar {corpus.AADHAAR}", keep_last_four_aadhaar=True)
    assert corpus.PAN not in text and corpus.AADHAAR.replace(" ", "")[-4:] in text.replace(" ", "")
    assert unleak.redact_text("   ") == "   "


def test_long_files_and_name_search_go_through_a_job(settings):  # noqa: F811
    server, url, app = _server(settings, jobs_only=True)
    try:
        progress = []
        done = Unleak(url).redact(corpus.clean_pdf().data, on_progress=progress.append)
        assert done.removed >= 6 and corpus.PAN not in _text(done.data)
        assert progress[-1] == "ready"
        paths = [p for _, p, _ in app.state.seen]
        assert "/v1/jobs" in paths and any(p.endswith("/download") for p in paths)
    finally:
        server.should_exit = True


def test_a_job_that_outlasts_the_wait_is_cancelled(settings):  # noqa: F811
    server, url, app = _server(settings, jobs_only=True, slow=True)
    try:
        with pytest.raises(unleak_client.TimedOut):
            Unleak(url).redact(corpus.clean_pdf().data, timeout=1.5)
        assert any(m == "DELETE" for m, _, _ in app.state.seen)
    finally:
        server.should_exit = True


def test_refusals_are_typed(settings):  # noqa: F811
    server, url, _ = _server(replace(settings, requests_per_minute=3))
    try:
        unleak = Unleak(url)
        with pytest.raises(unleak_client.Unsupported) as e:
            unleak.redact(b"\x00\x01\x02 opaque")
        assert e.value.status == 415
        with pytest.raises(unleak_client.RateLimited):
            for _ in range(5):
                unleak.check(b"Nothing personal here.\n")
    finally:
        server.should_exit = True


def test_trace_mark_read_and_evidence(site):
    url, _ = site
    import cv2
    import skimage.data

    photo = cv2.imencode(".jpg", cv2.cvtColor(cv2.resize(skimage.data.chelsea(), (800, 600)), cv2.COLOR_RGB2BGR))[1]
    unleak = Unleak(url)
    marked = unleak.trace_mark(photo.tobytes(), recipient="HDFC Bank", purpose="KYC", filename="cat.jpg")
    assert marked.filename == "cat.marked.jpg" and len(marked.mark_id) == 16
    assert marked.receipt["label"]["recipient"] == "HDFC Bank"
    read = unleak.trace_read(marked.data, receipts=[marked.receipt])
    assert read["receipt"]["matched"] is True and read["receipt"]["label"]["recipient"] == "HDFC Bank"
    pdf = unleak.evidence(marked.data, receipts=[marked.receipt], platform="Instagram", intimate=True)
    assert pdf.startswith(b"%PDF") and "First: stop it spreading" in _text(pdf).replace("\ufb01", "fi")


def test_the_async_client_does_the_same(site):
    url, app = site

    async def run():
        async with AsyncUnleak(url, token="t0ken") as unleak:
            assert await unleak.health()
            done, report, text = await asyncio.gather(
                unleak.redact(corpus.clean_pdf().data, filename="a.pdf"),
                unleak.check(corpus.clean_pdf().data),
                unleak.redact_text(f"mail {corpus.EMAIL}"))
            return done, report, text

    done, report, text = asyncio.run(run())
    assert done.removed >= 6 and corpus.PAN not in _text(done.data)
    assert not report.clean and corpus.EMAIL not in text
    assert ("POST", "/v1/verify", "Bearer t0ken") in app.state.seen


def test_the_sdk_needs_only_httpx():
    toml = (Path(__file__).resolve().parent.parent / "sdk" / "python" / "pyproject.toml").read_text()
    assert 'dependencies = ["httpx>=0.25"]' in toml
    source = Path(unleak_client.__file__).read_text()
    imports = {line.split()[1].split(".")[0] for line in source.splitlines() if line.startswith(("import ", "from "))}
    assert imports <= {"__future__", "asyncio", "base64", "collections", "json", "os", "time", "dataclasses",
                       "pathlib", "typing", "httpx"}


def test_an_unreachable_server_is_a_typed_error():
    with pytest.raises(unleak_client.Unreachable):
        Unleak("http://127.0.0.1:9").check(b"x")
    with pytest.raises(unleak_client.UnleakError):
        asyncio.run(AsyncUnleak("http://127.0.0.1:9").check(b"x"))

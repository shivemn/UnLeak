"""The web page: how it is served, and the whole flow in a real browser (Playwright).

The browser tests run when the Python Playwright package and a Chromium it can launch
are installed (CI has a job for them); otherwise they are skipped.
"""

import re
import socket
import threading
import time
from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

import corpus
from unleak.service.api import WEB, create_app
from unleak.service.settings import Settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_TRACE_SECRET", "ab" * 32)
    return Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                    token_key="k" * 32, rate_salt="s" * 16)


# ---- served as it should be --------------------------------------------------------------

def test_the_page_and_its_files_are_served_with_strict_headers(settings):
    c = TestClient(create_app(settings))
    page = c.get("/")
    assert page.status_code == 200 and "<title>Unleak" in page.text
    csp = page.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert page.headers["x-frame-options"] == "DENY" and page.headers["referrer-policy"] == "no-referrer"
    for name, kind in (("/app.js", "javascript"), ("/style.css", "css"), ("/favicon.svg", "svg"),
                       ("/noise.svg", "svg"), ("/fonts/inter-latin.woff2", "font")):
        r = c.get(name)
        assert r.status_code == 200 and kind in r.headers["content-type"]
    assert c.get("/v1/config").json()["max_upload_mb"] == settings.max_upload_mb


def test_no_inline_code_and_nothing_loaded_from_elsewhere():
    html = (WEB / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)  # every script is a file of ours
    assert not re.search(r"\son\w+=", html)  # no inline event handlers
    for f in WEB.iterdir():
        if f.suffix not in (".html", ".js", ".css", ".svg"):
            continue
        text = f.read_text()
        assert not re.search(r"(src|href)=\"https?://", text), f.name
        assert "fetch(\"http" not in text and "fetch('http" not in text, f.name
    js = (WEB / "app.js").read_text()
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js  # server text goes in as text only


def test_the_installable_app_is_described_and_shared_files_need_its_worker(settings):
    import json

    c = TestClient(create_app(settings))
    r = c.get("/manifest.webmanifest")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/manifest+json")
    manifest = json.loads(r.text)
    target = manifest["share_target"]
    assert target["action"] == "/share" and target["method"] == "POST"
    assert target["enctype"] == "multipart/form-data" and target["params"]["files"][0]["name"] == "file"
    for icon in manifest["icons"]:
        assert c.get("/" + icon["src"]).headers["content-type"] == "image/png"
    assert any(i.get("purpose") == "maskable" for i in manifest["icons"])
    assert "javascript" in c.get("/sw.js").headers["content-type"]
    # Before the worker runs, the server takes nothing: it points the person back to the page.
    r = c.post("/share", files={"file": ("a.pdf", b"%PDF-1.4")}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/?shared=unsupported"


def test_checking_on_a_job_does_not_use_up_the_rate_limit(settings):
    c = TestClient(create_app(replace(settings, requests_per_minute=2)))
    for _ in range(5):
        assert c.get("/v1/config").status_code == 200
        assert c.get("/v1/jobs/00000000-0000-0000-0000-000000000000").status_code == 404
    pdf = corpus.clean_pdf().data
    codes = [c.post("/v1/verify", files={"file": ("a.pdf", pdf)}).status_code for _ in range(3)]
    assert codes[:2] == [200, 200] and codes[2] == 429


# ---- in a browser ---------------------------------------------------------------------------

@pytest.fixture
def browser_page():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001 - no browser on this machine
            pytest.skip(f"no browser: {exc}")
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        yield page, errors
        browser.close()


def _serve(app):
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


@pytest.fixture
def site(settings):
    server, url = _serve(create_app(settings))
    yield url
    server.should_exit = True


def _pdf_text(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return " ".join(p.get_text() for p in doc)


def test_review_keep_one_item_and_download(browser_page, site, tmp_path):
    page, errors = browser_page
    src = tmp_path / "lease.pdf"
    src.write_bytes(corpus.clean_pdf().data)
    page.goto(site)
    page.set_input_files("#redact-file", str(src))
    page.click("#redact-form button[type=submit]")
    page.wait_for_selector("#redact-review .findings li", timeout=60_000)
    items = page.locator("#redact-review .findings li")
    assert items.count() >= 6
    assert "ABCPE" not in page.inner_text("#redact-review")  # values are shown masked
    items.filter(has_text="Email address").first.locator("input").uncheck()  # keep the email
    page.click("#redact-review .apply")
    page.wait_for_selector("#redact-result:not(.hidden)", timeout=60_000)
    assert "removed" in page.inner_text("#redact-result .result-title")
    with page.expect_download() as dl:
        page.click("#redact-result .download")
    out = tmp_path / "out.pdf"
    dl.value.save_as(out)
    text = _pdf_text(out)
    assert corpus.PAN not in text and corpus.AADHAAR not in text
    assert corpus.EMAIL in text  # the item the reviewer kept
    page.wait_for_selector("#redact-result .download.disabled")
    assert not errors, errors


def test_check_a_file_someone_else_redacted(browser_page, site, tmp_path):
    page, errors = browser_page
    src = tmp_path / "boxes.pdf"
    src.write_bytes(corpus.overlay_pdf().data)
    page.goto(site)
    page.click("#tab-check")
    page.set_input_files("#check-file", str(src))
    page.click("#check-form button[type=submit]")
    page.wait_for_selector("#check-result:not(.hidden)", timeout=60_000)
    assert "problem" in page.inner_text("#check-result .result-title")
    assert "under a drawn box" in page.inner_text("#check-result .report")
    assert not errors, errors


def test_trace_a_copy_back_to_its_recipient(browser_page, site, tmp_path):
    page, errors = browser_page
    src = tmp_path / "lease.pdf"
    src.write_bytes(corpus.clean_pdf().data)
    page.goto(site)
    page.click("#redact-form summary")
    page.uncheck("#redact-form input[name=review]")
    page.fill("#redact-form input[name=trace_to]", "SPECIMEN Bank")
    page.fill("#redact-form input[name=trace_purpose]", "KYC")
    page.set_input_files("#redact-file", str(src))
    page.click("#redact-form button[type=submit]")
    page.wait_for_selector("#redact-result:not(.hidden)", timeout=90_000)
    with page.expect_download() as rec:
        page.click("#redact-result .receipt")
    receipt = tmp_path / "receipt.json"
    rec.value.save_as(receipt)
    with page.expect_download() as dl:
        page.click("#redact-result .download")
    copy = tmp_path / "copy.pdf"
    dl.value.save_as(copy)

    page.click("#tab-trace")
    page.set_input_files("#trace-file", str(copy))
    page.set_input_files("#trace-receipts", str(receipt))
    page.click("#trace-form button[type=submit]")
    page.wait_for_selector("#trace-result:not(.hidden)", timeout=60_000)
    assert "SPECIMEN Bank" in page.inner_text("#trace-result .result-title")
    assert "signature is valid" in page.inner_text("#trace-result .result-text")
    with page.expect_download() as ev:
        page.click("#trace-result .evidence summary")
        page.fill("#evidence-form input[name=platform]", "Example site")
        page.click("#evidence-form button[type=submit]")
    assert ev.value.suggested_filename == "unleak-evidence.pdf"
    assert not errors, errors


def test_a_file_over_the_limit_is_stopped_before_upload(browser_page, settings, tmp_path):
    page, _ = browser_page
    server, url = _serve(create_app(replace(settings, max_upload_mb=1)))
    try:
        big = tmp_path / "big.pdf"
        big.write_bytes(b"%PDF-1.7\n" + b"0" * (2 << 20))
        page.goto(url)
        page.wait_for_function("document.querySelector('.max-mb').textContent === '1'")
        page.set_input_files("#redact-file", str(big))
        page.click("#redact-form button[type=submit]")
        page.wait_for_selector("#error:not(.hidden)")
        assert "limit is 1 MB" in page.inner_text("#error")
    finally:
        server.should_exit = True


def test_fits_a_phone_screen(browser_page, site):
    page, errors = browser_page
    page.set_viewport_size({"width": 360, "height": 740})
    page.goto(site)
    assert page.evaluate("document.scrollingElement.scrollWidth <= window.innerWidth")
    page.click("#redact-form summary")
    assert page.evaluate("document.scrollingElement.scrollWidth <= window.innerWidth")
    assert not errors, errors


def test_a_file_shared_from_the_phone_lands_in_the_redact_box_without_reaching_the_server(browser_page, settings):
    page, errors = browser_page
    app = create_app(settings)
    posted = []

    @app.middleware("http")
    async def note(request, call_next):
        if request.method == "POST":
            posted.append(request.url.path)
        return await call_next(request)

    server, url = _serve(app)
    try:
        page.goto(url)
        page.evaluate("navigator.serviceWorker.ready")  # installed, as after "Add to Home screen"
        page.reload()
        page.wait_for_function("navigator.serviceWorker.controller !== null")
        # What the share sheet does: POST the file to the manifest's share_target action.
        with page.expect_navigation():
            page.evaluate("""() => {
                const form = document.createElement("form");
                form.method = "POST"; form.action = "/share"; form.enctype = "multipart/form-data";
                const input = document.createElement("input");
                input.type = "file"; input.name = "file";
                const list = new DataTransfer();
                list.items.add(new File(["Call me on 98765 43210"], "note \u2013 \u0928\u093e\u092e.txt", {type: "text/plain"}));
                input.files = list.files;
                form.append(input); document.body.append(form); form.submit();
            }""")
        page.wait_for_function("document.querySelector('#redact-file').files.length === 1")
        assert page.evaluate("document.querySelector('#redact-file').files[0].name") == "note \u2013 \u0928\u093e\u092e.txt"
        assert page.evaluate("document.querySelector('#redact-file').files[0].size") == 22
        assert "note" in page.inner_text("#panel-redact .drop-name")
        assert page.url.rstrip("/") == url  # the ?shared=1 is tidied away
        assert page.get_attribute("#tab-redact", "aria-selected") == "true"
        assert posted == []  # held on the device; nothing went to the server
        # Picked up once: a reload does not bring it back.
        page.goto(url + "/?shared=1")
        assert page.evaluate("document.querySelector('#redact-file').files.length") == 0
        assert not errors, errors
    finally:
        server.should_exit = True

"""The Outlook add-in, against a real Unleak server.

Outlook itself cannot run here, so a stand-in for Office.js plays the mailbox: it holds the
message's attachments and records what the add-in does to them. The task pane runs in
Chromium (Playwright), as in Outlook on the web. The check at Send runs in Node with nothing
but fetch and timers, as in Outlook for Windows' bare JavaScript runtime.
"""

import base64
import json
import shutil
import socket
import subprocess
import threading
import time
import uuid
import xml.dom.minidom
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

import corpus
from unleak.service.api import create_app
from unleak.service.integrations import addins
from unleak.service.settings import Settings

NOTE = b"Meeting moved to ten. Bring the printed agenda.\n"


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_TRACE_SECRET", "ab" * 32)
    return Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                    token_key="k" * 32, rate_salt="s" * 16)


def _serve(app):
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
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


def _text(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc)


# ---- the manifest and the files Outlook loads ----------------------------------------------

def test_the_manifest_points_outlook_at_this_server(settings):
    c = TestClient(create_app(settings))
    r = c.get("/addins/outlook/manifest.xml", headers={"host": "unleak.example.org", "x-forwarded-proto": "https"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/xml")
    doc = xml.dom.minidom.parseString(r.text)  # noqa: S318 - our own server's manifest
    urls = [e.getAttribute("DefaultValue") for e in doc.getElementsByTagName("bt:Url")]
    urls += [e.getAttribute("DefaultValue") for e in doc.getElementsByTagName("bt:Image")]
    urls += [e.getAttribute("DefaultValue") for tag in ("IconUrl", "HighResolutionIconUrl", "SourceLocation")
             for e in doc.getElementsByTagName(tag)]
    urls = [u for u in urls if u]  # the rest refer to these by resid
    assert len(urls) >= 9 and all(u.startswith("https://unleak.example.org/addins/outlook/") for u in urls)
    for u in urls:  # every file it names is served
        assert c.get(u.removeprefix("https://unleak.example.org")).status_code == 200, u
    addin_id = doc.getElementsByTagName("Id")[0].firstChild.data
    assert uuid.UUID(addin_id) == uuid.uuid5(uuid.NAMESPACE_URL, "https://unleak.example.org/addins/outlook")
    events = doc.getElementsByTagName("LaunchEvent")
    assert [(e.getAttribute("Type"), e.getAttribute("FunctionName")) for e in events] == [("OnMessageSend", "onMessageSend")]
    # Buttons the check at Send can open are ones the manifest declares.
    assert "unleakComposeButton" in r.text
    assert "{" not in r.text  # nothing left unfilled


def test_the_set_address_wins_and_is_escaped(settings):
    from dataclasses import replace

    c = TestClient(create_app(replace(settings, public_url="https://mail.example.org/unleak?a=1&b=2/")))
    text = c.get("/addins/outlook/manifest.xml").text
    xml.dom.minidom.parseString(text)  # noqa: S318 - our own server's manifest
    assert "https://mail.example.org/unleak?a=1&amp;b=2/addins/outlook/taskpane.html" in text
    js = c.get("/addins/outlook/launchevent.js").text
    assert 'origin: "https://mail.example.org/unleak?a=1&b=2"' in js


def test_add_in_pages_may_be_framed_by_outlook_and_load_office_js_but_nothing_else(settings):
    c = TestClient(create_app(settings))
    page = c.get("/addins/outlook/taskpane.html")
    csp = page.headers["content-security-policy"]
    assert "frame-ancestors 'self' https://outlook.office.com" in csp and "frame-ancestors 'none'" not in csp
    assert "script-src 'self' https://appsforoffice.microsoft.com;" in csp and "connect-src 'self'" in csp
    assert "x-frame-options" not in page.headers
    assert c.get("/").headers["x-frame-options"] == "DENY"  # the page itself still is never framed
    for name in ("..%2Fapi.py", "nothing.js", "addins.py", "%2e%2e%2fsettings.py"):
        assert c.get(f"/addins/outlook/{name}").status_code == 404


def test_verify_can_be_read_from_outlooks_send_check(settings):
    c = TestClient(create_app(settings))
    r = c.post("/v1/verify", files={"file": ("a.pdf", corpus.clean_pdf().data)})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"
    r = c.post("/v1/verify", files={"file": ("a.bin", b"\x00\x01 not a file Unleak reads")})
    assert r.status_code == 415 and r.headers["access-control-allow-origin"] == "*"


def test_a_download_can_carry_the_original_name(settings):
    c = TestClient(create_app(settings))
    job = c.post("/v1/jobs", files={"file": ("x.pdf", corpus.clean_pdf().data)}).json()
    for _ in range(200):
        job = c.get(f"/v1/jobs/{job['id']}").json()
        if job["state"] == "ready":
            break
        time.sleep(0.1)
    r = c.get(job["download"] + "&name=" + "Lease – फ़्लैट 4.docx")
    cd = r.headers["content-disposition"]
    assert 'filename="Lease _ ' in cd and ' 4-redacted.pdf"' in cd  # the extension follows the content
    assert "filename*=UTF-8''Lease%20%E2%80%93%20" in cd


# ---- the task pane, in a browser ------------------------------------------------------------

OFFICE_STUB = r"""
(() => {
  const seed = window.__seed || [];
  let next = 100;
  const list = seed.map((a, i) => ({id: "att" + i, attachmentType: a.type || "file", isInline: !!a.inline,
                                    name: a.name, contentType: a.contentType || "", content: a.content,
                                    size: Math.floor(a.content.length * 3 / 4)}));
  window.__list = list;
  window.__opened = [];
  const ok = (cb, value) => setTimeout(() => cb({status: "succeeded", value}), 0);
  const fail = (cb, message) => setTimeout(() => cb({status: "failed", error: {message}}), 0);
  const view = (a) => ({id: a.id, name: a.name, size: a.size, attachmentType: a.attachmentType,
                        isInline: a.isInline, contentType: a.contentType});
  const item = {
    getAttachmentContentAsync(id, cb) {
      const a = list.find((x) => x.id === id);
      return a ? ok(cb, {format: "base64", content: a.content}) : fail(cb, "no such attachment");
    },
  };
  if (window.__mode === "compose") {
    item.getAttachmentsAsync = (cb) => ok(cb, list.map(view));
    item.addFileAttachmentFromBase64Async = (content, name, options, cb) => {
      const a = {id: "att" + next++, attachmentType: "file", isInline: false, name, contentType: "",
                 content, size: Math.floor(content.length * 3 / 4)};
      list.push(a);
      ok(cb, a.id);
    };
    item.removeAttachmentAsync = (id, cb) => {
      const i = list.findIndex((x) => x.id === id);
      if (i < 0) return fail(cb, "no such attachment");
      list.splice(i, 1);
      ok(cb, undefined);
    };
  } else {
    item.attachments = list.map(view);
  }
  window.Office = {
    AsyncResultStatus: {Succeeded: "succeeded", Failed: "failed"},
    context: {mailbox: {item}, ui: {openBrowserWindow: (url) => window.__opened.push(url)}},
    onReady(cb) { setTimeout(cb, 0); return Promise.resolve({host: "Outlook"}); },
    actions: {associate() {}},
  };
})();
"""


@pytest.fixture
def pane():
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # noqa: BLE001 - no browser on this machine
            pytest.skip(f"no browser: {exc}")
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("https://appsforoffice.microsoft.com/**",
                   lambda route: route.fulfill(body=OFFICE_STUB, content_type="text/javascript"))

        def open_pane(url, mode, seed):
            page.add_init_script(f"window.__mode = {json.dumps(mode)}; window.__seed = {json.dumps(seed)};")
            page.goto(url + "/addins/outlook/taskpane.html")
            _until(page, "document.querySelector('#intro').textContent !== 'Loading…'", 30)
            return page

        yield open_pane, errors
        browser.close()


def _until(page, js: str, timeout: float = 120.0):
    """Wait until `js` (an expression) is true in the page. The pane's CSP refuses eval, which
    Playwright's wait_for_function uses, so poll with evaluate instead."""
    deadline = time.monotonic() + timeout
    while not page.evaluate(f"() => Boolean({js})"):
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {js}")
        time.sleep(0.1)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_writing_a_message_swaps_attachments_for_redacted_copies(pane, site):
    open_pane, errors = pane
    lease = corpus.clean_pdf().data
    page = open_pane(site, "compose", [
        {"name": "lease.pdf", "contentType": "application/pdf", "content": _b64(lease)},
        {"name": "agenda.txt", "contentType": "text/plain", "content": _b64(NOTE)},
        {"name": "logo.png", "inline": True, "content": _b64(b"\x89PNG")},
        {"name": "Fwd: offer", "type": "item", "content": ""},
    ])
    assert "2 attachments" in page.inner_text("#intro")
    assert "picture in the message itself" in page.inner_text("#files")
    page.click("#go")
    _until(page, "document.querySelector('#status').textContent.startsWith('Done')", 120)
    rows = page.locator("#files li")
    assert "removed" in rows.nth(0).inner_text() and "Nothing to remove" in rows.nth(1).inner_text()
    after = page.evaluate("window.__list.map((a) => ({id: a.id, name: a.name, content: a.content}))")
    names = [a["name"] for a in after]
    assert sorted(names) == ["Fwd: offer", "agenda.txt", "lease.pdf", "logo.png"]
    swapped = next(a for a in after if a["name"] == "lease.pdf")
    assert swapped["id"] != "att0"  # a new attachment in place of the old one
    text = _text(base64.b64decode(swapped["content"]))
    assert corpus.PAN not in text and corpus.AADHAAR not in text and corpus.EMAIL not in text
    kept = next(a for a in after if a["name"] == "agenda.txt")
    assert kept["id"] == "att1" and base64.b64decode(kept["content"]) == NOTE  # nothing found: left alone
    assert "Check the attachments" in page.inner_text("#status")
    assert not errors, errors


def test_a_file_unleak_does_not_read_stays_attached(pane, site):
    open_pane, errors = pane
    page = open_pane(site, "compose", [{"name": "data.bin", "content": _b64(b"\x00\x01\x02 opaque")}])
    page.click("#go")
    _until(page, "document.querySelector('#status').textContent.startsWith('Done')", 60)
    assert "does not read this kind of file" in page.inner_text("#files")
    assert page.evaluate("window.__list.map((a) => a.id)") == ["att0"]
    assert not errors, errors


def test_reading_a_message_gives_a_one_time_link_to_a_redacted_copy(pane, site):
    open_pane, errors = pane
    page = open_pane(site, "read", [{"name": "Lease.pdf", "contentType": "application/pdf",
                                     "content": _b64(corpus.clean_pdf().data)}])
    page.click("#files li button")
    _until(page, "document.querySelector('#files li button').textContent === 'Download'", 120)
    assert "The copy is ready" in page.inner_text("#files")
    page.click("#files li button")
    [url] = page.evaluate("window.__opened")
    assert url.startswith(site + "/v1/jobs/") and "name=Lease.pdf" in url
    r = httpx.get(url)
    assert r.status_code == 200 and 'filename="Lease-redacted.pdf"' in r.headers["content-disposition"]
    text = _text(r.content)
    assert corpus.PAN not in text and corpus.AADHAAR not in text
    assert httpx.get(url).status_code in (403, 404, 409)  # one download, then the copy is gone
    assert "gone from the server" in page.inner_text("#files")
    assert not errors, errors


# ---- the check at Send, as Outlook for Windows runs it --------------------------------------

SEND_RUNNER = r"""
// Runs launchevent.js the way Outlook for Windows does: no page, no DOM, no FormData, Blob,
// atob or TextEncoder; only the language itself, fetch and timers.
const vm = require("vm");
const [code, attachmentsJson] = [process.argv[2], process.argv[3]];
const list = JSON.parse(attachmentsJson);
const ok = (cb, value) => setTimeout(() => cb({status: "succeeded", value}), 0);
const item = {
  getAttachmentsAsync: (cb) => ok(cb, list.map(({content, ...rest}) => rest)),
  getAttachmentContentAsync: (id, cb) => ok(cb, {format: "base64", content: list.find((a) => a.id === id).content}),
};
const sandbox = {
  fetch, setTimeout, clearTimeout,
  Office: {AsyncResultStatus: {Succeeded: "succeeded"}, context: {mailbox: {item}},
           actions: {associate: (name, fn) => { sandbox.associated = name; }}},
};
vm.createContext(sandbox);
vm.runInContext(require("fs").readFileSync(code, "utf8"), sandbox);
for (const missing of ["atob", "FormData", "Blob", "TextEncoder", "document", "window"]) {
  if (vm.runInContext(`typeof ${missing}`, sandbox) !== "undefined") throw new Error(missing + " is there");
}
vm.runInContext("onMessageSend", sandbox)({
  completed: (options) => console.log(JSON.stringify({associated: sandbox.associated, ...options})),
});
"""


def _send(tmp_path: Path, script: str, attachments: list[dict]) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    (tmp_path / "launchevent.js").write_text(script)
    (tmp_path / "run.js").write_text(SEND_RUNNER)
    out = subprocess.run([node, str(tmp_path / "run.js"), str(tmp_path / "launchevent.js"),  # noqa: S603
                          json.dumps(attachments)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def _attachment(i, name, data, **extra):
    return {"id": f"a{i}", "name": name, "size": len(data), "attachmentType": "file", "isInline": False,
            "content": _b64(data), **extra}


def test_send_is_held_when_an_attachment_shows_personal_data(site, tmp_path):
    script = httpx.get(site + "/addins/outlook/launchevent.js").text
    result = _send(tmp_path, script, [_attachment(0, "agenda.txt", NOTE),
                                      _attachment(1, "Lease – flat 4.pdf", corpus.clean_pdf().data)])
    assert result["associated"] == "onMessageSend"
    assert result["allowEvent"] is False
    assert "Lease – flat 4.pdf" in result["errorMessage"] and "agenda.txt" not in result["errorMessage"]
    assert "pan" in result["errorMessage"].lower()
    assert result["commandId"] == "unleakComposeButton"


def test_send_goes_ahead_when_attachments_are_clean_or_unleak_is_down(site, tmp_path):
    script = httpx.get(site + "/addins/outlook/launchevent.js").text
    clean = [_attachment(0, "agenda.txt", NOTE), _attachment(1, "inline.png", b"\x89PNG", isInline=True)]
    assert _send(tmp_path, script, clean)["allowEvent"] is True
    assert _send(tmp_path, script, [])["allowEvent"] is True
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    down = script.replace(f'origin: "{site}"', f'origin: "{dead}"')
    assert down != script
    assert _send(tmp_path, down, [_attachment(0, "lease.pdf", corpus.clean_pdf().data)])["allowEvent"] is True


def test_the_send_check_runs_without_a_page(settings):
    # Its helpers work from bytes alone (Outlook for Windows has no atob or TextEncoder).
    text = "\n".join(line for line in (addins.OUTLOOK / "launchevent.js").read_text().splitlines()
                     if not line.strip().startswith("//"))
    for page_only in ("atob(", "FormData", "new Blob", "TextEncoder", "document.", "window."):
        assert page_only not in text, page_only

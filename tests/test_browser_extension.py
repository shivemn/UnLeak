"""The browser extension, loaded into Chromium as a user would load it: a file picked or
dropped on a page reaches the page redacted, through a real Unleak server."""

import json
import shutil
import socket
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")

EXTENSION = Path(__file__).resolve().parents[1] / "integrations" / "browser"
SECRET = "PAN ABCPE1234F, mobile +91 98765 43210"

PAGE = """<!doctype html><meta charset=utf-8><title>an AI chat</title>
<input id=pick type=file>
<div id=zone style="width:300px;height:200px;border:1px solid">drop here</div>
<pre id=got></pre>
<script>
  const show = (f) => f.text().then((t) => { document.getElementById("got").textContent = f.name + "|" + t; });
  document.getElementById("pick").addEventListener("change", (e) => e.target.files[0] && show(e.target.files[0]));
  const zone = document.getElementById("zone");
  zone.addEventListener("dragover", (e) => e.preventDefault());
  zone.addEventListener("drop", (e) => { e.preventDefault(); show(e.dataTransfer.files[0]); });
</script>"""


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def unleak_server(tmp_path_factory):
    import uvicorn

    from unleak.service.api import create_app
    from unleak.service.settings import Settings

    tmp = tmp_path_factory.mktemp("server")
    settings = Settings(database_url=f"sqlite:///{tmp}/jobs.db", scratch_root=str(tmp / "scratch"),
                        token_key="k", rate_salt="s", requests_per_minute=1000)
    port = _port()
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("site")
    (root / "chat.html").write_text(PAGE)

    class Quiet(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", _port()), Quiet)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/chat.html"
    httpd.shutdown()


@pytest.fixture
def browser(tmp_path, unleak_server):
    """Chromium with the extension. The test page counts as one of its sites."""
    ext = tmp_path / "extension"
    shutil.copytree(EXTENSION, ext)
    manifest = json.loads((ext / "manifest.json").read_text())
    manifest["content_scripts"][0]["matches"].append("http://127.0.0.1/*")
    (ext / "manifest.json").write_text(json.dumps(manifest))
    with playwright.sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            str(tmp_path / "profile"), headless=True, channel="chromium",
            args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}"])
        worker = context.service_workers[0] if context.service_workers else context.wait_for_event("serviceworker")
        worker.evaluate("s => chrome.storage.sync.set(s)", {"server": unleak_server, "onError": "block"})
        yield context, worker
        context.close()


def _got(page) -> str:
    page.wait_for_function("document.getElementById('got').textContent.length > 0", timeout=30000)
    return page.locator("#got").text_content()


def test_a_picked_file_reaches_the_page_redacted(browser, site, tmp_path):
    context, _ = browser
    page = context.new_page()
    page.goto(site)
    upload = tmp_path / "statement.txt"
    upload.write_text(SECRET + "\n")
    page.set_input_files("#pick", str(upload))
    got = _got(page)
    assert got.startswith("statement.txt|")
    assert "ABCPE1234F" not in got and "98765" not in got and "[redacted]" in got


def test_a_dropped_file_reaches_the_page_redacted(browser, site, tmp_path):
    context, _ = browser
    page = context.new_page()
    page.goto(site)
    upload = tmp_path / "dropped.txt"
    upload.write_text(SECRET + "\n")
    cdp = context.new_cdp_session(page)
    box = page.locator("#zone").bounding_box()
    x, y = box["x"] + 50, box["y"] + 50
    data = {"items": [], "files": [str(upload)], "dragOperationsMask": 1}
    for kind in ("dragEnter", "dragOver", "drop"):
        cdp.send("Input.dispatchDragEvent", {"type": kind, "x": x, "y": y, "data": data})
    got = _got(page)
    assert got.startswith("dropped.txt|") and "ABCPE1234F" not in got and "[redacted]" in got


def test_without_the_server_the_upload_is_stopped_not_leaked(browser, site, tmp_path):
    context, worker = browser
    worker.evaluate("s => chrome.storage.sync.set(s)", {"server": f"http://127.0.0.1:{_port()}"})  # nothing there
    page = context.new_page()
    page.goto(site)
    upload = tmp_path / "statement.txt"
    upload.write_text(SECRET + "\n")
    page.set_input_files("#pick", str(upload))
    page.wait_for_timeout(3000)
    assert page.locator("#got").text_content() == ""  # the page never saw the file
    assert page.evaluate("document.getElementById('pick').files.length") == 0

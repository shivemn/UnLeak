"""The Gmail add-on (integrations/gmail/Code.gs), against a real Unleak server.

Apps Script cannot run here, so Node runs Code.gs with stand-ins for what Google provides:
GmailApp holds an email's attachments, CardService records the cards the add-on builds, and
UrlFetchApp makes real (synchronous) HTTP requests to the Unleak server.
"""

import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pymupdf
import pytest
from test_outlook_addin import NOTE, _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

CODE = Path(__file__).resolve().parent.parent / "integrations" / "gmail" / "Code.gs"

HARNESS = r"""
const vm = require("vm");
const fs = require("fs");
const {execFileSync} = require("child_process");
const [code, configJson] = [process.argv[2], process.argv[3]];
const config = JSON.parse(configJson);

// UrlFetchApp.fetch is synchronous in Apps Script: do each request in a child Node.
const CHILD = `
  const req = JSON.parse(require("fs").readFileSync(0, "utf8"));
  (async () => {
    const init = {method: (req.method || "get").toUpperCase()};
    if (req.file) {
      const form = new FormData();
      form.append("file", new Blob([Buffer.from(req.file.data, "base64")], {type: req.file.type}), req.file.name);
      init.body = form;
    }
    try {
      const r = await fetch(req.url, init);
      const body = Buffer.from(await r.arrayBuffer()).toString("base64");
      process.stdout.write(JSON.stringify({code: r.status, body}));
    } catch (e) {
      process.stdout.write(JSON.stringify({unreachable: String(e)}));
    }
  })();
`;
const requests = [];
const UrlFetchApp = {
  fetch(url, options = {}) {
    const req = {url, method: options.method};
    const file = options.payload && options.payload.file;
    if (file) req.file = {name: file.getName(), type: file.getContentType(), data: file.data};
    requests.push({url, method: options.method || "get"});
    const out = JSON.parse(execFileSync(process.execPath, ["-e", CHILD], {input: JSON.stringify(req)}).toString());
    if (out.unreachable) throw new Error("Address unavailable: " + url);
    const text = Buffer.from(out.body, "base64").toString("utf8");
    return {getResponseCode: () => out.code, getContentText: () => text};
  },
};

function blob(a) {
  return {data: a.data, getName: () => a.name, getContentType: () => a.type,
          getSize: () => Buffer.from(a.data, "base64").length};
}
let token = null;
const GmailApp = {
  setCurrentMessageAccessToken(t) { token = t; },
  getMessageById(id) {
    if (token !== "token-1" || id !== "msg-1") throw new Error("no access to " + id);
    return {getAttachments: (opts) => config.attachments.filter((a) => opts.includeInlineImages || !a.inline).map(blob)};
  },
};
const PropertiesService = {getScriptProperties: () => ({getProperty: (k) => (k in config.properties ? config.properties[k] : null)})};
const Utilities = {sleep: (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)};

// CardService: every builder records its calls, so the cards can be read back.
function builder(kind) {
  const node = {kind, calls: []};
  return new Proxy(node, {
    get(target, prop) {
      if (prop in target) return target[prop];
      if (prop === "build") return () => target;
      return (...args) => { target.calls.push([prop, ...args]); return new Proxy(target, this); };
    },
  });
}
const CardService = new Proxy({}, {
  get(_, prop) {
    if (String(prop).startsWith("new")) return () => builder(String(prop).slice(3));
    return new Proxy({}, {get: (_, name) => String(name)});  // enums
  },
});

const sandbox = {UrlFetchApp, GmailApp, PropertiesService, Utilities, CardService, console, JSON, Date, Math};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(code, "utf8"), sandbox);

// Read a card back: its texts, download links and actions.
function read(node, out = {texts: [], links: [], actions: []}) {
  if (!node || typeof node !== "object") return out;
  if (node.kind === "Action") {
    const fn = node.calls.find((c) => c[0] === "setFunctionName");
    const params = node.calls.find((c) => c[0] === "setParameters");
    out.actions.push({fn: fn && fn[1], params: params ? params[1] : {}});
    return out;
  }
  if (node.kind === "OpenLink") {
    out.links.push(node.calls.find((c) => c[0] === "setUrl")[1]);
    return out;
  }
  for (const [name, ...args] of node.calls || []) {
    if (["setText", "setTopLabel", "setBottomLabel"].includes(name)) out.texts.push(args[0]);
    args.forEach((a) => read(a, out));
  }
  if (Array.isArray(node)) node.forEach((n) => read(n, out));
  return out;
}

const event = {gmail: {messageId: "msg-1", accessToken: "token-1"}, parameters: {}};
const steps = [];
const opened = read(vm.runInContext("onGmailMessage", sandbox)(event));
steps.push(opened);
let action = opened.actions.find((a) => a.fn === "redactAttachments");
for (let round = 0; action && round < 200; round++) {
  const result = read(vm.runInContext(action.fn, sandbox)({...event, parameters: action.params}));
  steps.push(result);
  action = result.actions.find((a) => a.fn === "checkAgain");
  if (action) Utilities.sleep(250);
}
console.log(JSON.stringify({steps, requests}));
"""


def _run(tmp_path: Path, server: str, attachments: list[dict], wait: str | None = None) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    (tmp_path / "harness.js").write_text(HARNESS)
    properties = {"UNLEAK_SERVER": server + "/"}
    if wait is not None:
        properties["UNLEAK_WAIT_SECONDS"] = wait
    out = subprocess.run([node, str(tmp_path / "harness.js"), str(CODE),  # noqa: S603 - our own harness
                          json.dumps({"attachments": attachments, "properties": properties})],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def _file(name, data, kind="application/octet-stream", inline=False):
    import base64

    return {"name": name, "type": kind, "data": base64.b64encode(data).decode(), "inline": inline}


@pytest.fixture
def site(settings):  # noqa: F811 - the imported fixture
    server, url = _serve(create_app(settings))
    yield url
    server.should_exit = True


def test_redacted_copies_of_an_emails_attachments_come_back_as_one_time_links(site, tmp_path):
    run = _run(tmp_path, site, [_file("Lease – flat 4.pdf", corpus.clean_pdf().data, "application/pdf"),
                                _file("agenda.txt", NOTE, "text/plain"),
                                _file("logo.png", b"\x89PNG", "image/png", inline=True),
                                _file("data.bin", b"\x00\x01\x02 opaque")])
    opened, *pressed = run["steps"]
    assert "Lease – flat 4.pdf" in opened["texts"] and "logo.png" not in opened["texts"]  # inline pictures are left
    assert [a["fn"] for a in opened["actions"]] == ["redactAttachments"]
    final = pressed[-1]
    texts = " | ".join(final["texts"])
    assert "removed" in texts and "Nothing to remove was found" in texts
    assert "Unleak does not read this kind of file" in texts
    assert not final["actions"]  # everything settled: no "Check again"
    assert len(final["links"]) == 2
    lease = next(u for u in final["links"] if "Lease" in u)
    assert lease.startswith(site + "/v1/jobs/")
    r = httpx.get(lease)
    assert r.status_code == 200 and "-redacted.pdf" in r.headers["content-disposition"]
    with pymupdf.open(stream=r.content, filetype="pdf") as doc:
        text = " ".join(p.get_text() for p in doc)
    assert corpus.PAN not in text and corpus.AADHAAR not in text and corpus.EMAIL not in text
    assert httpx.get(lease).status_code in (403, 404, 409)  # each link works once
    # Only this server was ever asked; the add-in itself keeps nothing.
    assert all(req["url"].startswith(site + "/v1/jobs") for req in run["requests"])


@pytest.fixture
def slow_site(settings):  # noqa: F811 - the imported fixture
    """A server whose first answer about each job is "still working", as for a long video."""
    from fastapi.responses import JSONResponse

    app = create_app(settings)
    asked = set()

    @app.middleware("http")
    async def slow(request, call_next):
        parts = request.url.path.split("/")
        if request.method == "GET" and len(parts) == 4 and parts[1:3] == ["v1", "jobs"] and parts[3] not in asked:
            asked.add(parts[3])
            return JSONResponse({"id": parts[3], "state": "detecting"})
        return await call_next(request)

    server, url = _serve(app)
    yield url
    server.should_exit = True


def test_slow_files_offer_check_again_until_they_are_ready(slow_site, tmp_path):
    run = _run(tmp_path, slow_site, [_file("lease.pdf", corpus.clean_pdf().data, "application/pdf")], wait="0")
    first = run["steps"][1]
    assert "Still working…" in first["texts"] and first["actions"][0]["fn"] == "checkAgain"
    assert run["steps"][-1]["links"] and not run["steps"][-1]["actions"]


def test_an_unreachable_server_is_said_plainly(tmp_path):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    run = _run(tmp_path, dead, [_file("lease.pdf", corpus.clean_pdf().data, "application/pdf")])
    assert "Not redacted: your Unleak server could not be reached." in run["steps"][-1]["texts"]
    assert not run["steps"][-1]["links"]


def test_the_manifest_asks_only_for_the_current_email_and_outbound_requests():
    manifest = json.loads((CODE.parent / "appsscript.json").read_text())
    assert sorted(manifest["oauthScopes"]) == [
        "https://www.googleapis.com/auth/gmail.addons.current.message.readonly",
        "https://www.googleapis.com/auth/gmail.addons.execute",
        "https://www.googleapis.com/auth/script.external_request",
    ]
    assert manifest["addOns"]["gmail"]["contextualTriggers"][0]["onTriggerFunction"] == "onGmailMessage"
    code = CODE.read_text()
    for fn in ("onHomepage", "onGmailMessage", "redactAttachments", "checkAgain"):
        assert f"function {fn}(" in code

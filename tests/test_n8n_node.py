"""The n8n community node (integrations/n8n), against a real Unleak server.

n8n itself is not installed here: Node runs the compiled node with a stand-in for n8n's
execution context, whose httpRequestWithAuthentication behaves as n8n's does (the
credential's token as a bearer header, the full response with a Buffer body, status errors
ignored when asked). Build it first: cd integrations/n8n && npm ci && npm run build.
"""

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pymupdf
import pytest
from fastapi.responses import JSONResponse
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

NODE_DIR = Path(__file__).resolve().parent.parent / "integrations" / "n8n"
DIST = NODE_DIR / "dist" / "nodes" / "Unleak" / "Unleak.node.js"

HARNESS = r"""
const [dist, configJson] = [process.argv[2], process.argv[3]];
const config = JSON.parse(configJson);
const {Unleak} = require(dist);

const items = config.items.map((f) => f ? {json: {}, binary: {data: {data: f.data, fileName: f.fileName,
                                                                      mimeType: f.mimeType}}} : {json: {}});
const context = {
  getInputData: () => items,
  getNodeParameter: (name, i, fallback) => (name in config.params ? config.params[name] : fallback),
  getCredentials: async (type) => {
    if (type !== "unleakApi") throw new Error("unknown credential " + type);
    return {server: config.server, token: config.token || ""};
  },
  getNode: () => ({name: "Unleak", type: "n8n-nodes-unleak.unleak", typeVersion: 1}),
  continueOnFail: () => Boolean(config.continueOnFail),
  helpers: {
    // As n8n's: the credential's generic authentication, then the request.
    async httpRequestWithAuthentication(type, opts) {
      const creds = await context.getCredentials(type);
      const headers = {...(opts.headers || {}), Authorization: creds.token ? "Bearer " + creds.token : ""};
      const r = await fetch(opts.url, {method: opts.method || "GET", headers, body: opts.body});
      const body = Buffer.from(await r.arrayBuffer());
      if (!opts.ignoreHttpStatusErrors && r.status >= 400) throw new Error("Request failed: " + r.status);
      const lower = {};
      r.headers.forEach((v, k) => { lower[k.toLowerCase()] = v; });
      return opts.returnFullResponse ? {body, headers: lower, statusCode: r.status} : body;
    },
    assertBinaryData(i, field) {
      const b = items[i].binary && items[i].binary[field];
      if (!b) throw new Error(`no binary field "${field}"`);
      return b;
    },
    getBinaryDataBuffer: async (i, field) => Buffer.from(items[i].binary[field].data, "base64"),
    prepareBinaryData: async (buffer, fileName, mimeType) => ({data: buffer.toString("base64"), fileName, mimeType}),
  },
};
const node = new Unleak();
node.execute.call(context).then(
  (out) => console.log(JSON.stringify({out: out[0], description: node.description})),
  (e) => console.log(JSON.stringify({error: e.message, name: e.constructor.name})),
);
"""


def _run(tmp_path: Path, server: str, params: dict, files: list | None = None, **extra) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    if not DIST.is_file():
        pytest.skip("the n8n node is not built (cd integrations/n8n && npm ci && npm run build)")
    (tmp_path / "harness.js").write_text(HARNESS)
    items = [None] if files is None else [
        {"fileName": name, "mimeType": kind, "data": base64.b64encode(data).decode()} for name, kind, data in files]
    config = {"server": server + "/", "params": params, "items": items, **extra}
    out = subprocess.run([node, str(tmp_path / "harness.js"), str(DIST), json.dumps(config)],  # noqa: S603
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture
def site(settings):  # noqa: F811 - the imported fixture
    app = create_app(settings)
    app.state.seen = []

    @app.middleware("http")
    async def note(request, call_next):
        app.state.seen.append((request.method, request.url.path, request.headers.get("authorization")))
        if getattr(app.state, "jobs_only", False) and request.url.path == "/v1/quick":
            return JSONResponse({"detail": "this file takes longer: use POST /v1/jobs"}, status_code=422)
        return await call_next(request)

    server, url = _serve(app)
    yield url, app
    server.should_exit = True


def _pdf_text(data: bytes) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc)


def test_the_node_redacts_a_file_into_the_output_field(site, tmp_path):
    url, app = site
    run = _run(tmp_path, url, {"operation": "redactFile", "binaryPropertyName": "data",
                               "outputBinaryPropertyName": "clean"},
               [("Lease.pdf", "application/pdf", corpus.clean_pdf().data)], token="t0ken")
    [item] = run["out"]
    assert item["json"]["fileName"] == "Lease.redacted.pdf" and item["json"]["removed"] >= 6
    assert item["json"]["stillFound"] == 0 and item["pairedItem"] == {"item": 0}
    assert set(item["binary"]) == {"data", "clean"}  # the original stays alongside
    text = _pdf_text(base64.b64decode(item["binary"]["clean"]["data"]))
    assert corpus.PAN not in text and corpus.AADHAAR not in text
    assert ("POST", "/v1/quick", "Bearer t0ken") in app.state.seen


def test_video_audio_and_long_files_go_through_a_job(site, tmp_path):
    url, app = site
    app.state.jobs_only = True
    run = _run(tmp_path, url, {"operation": "redactFile", "binaryPropertyName": "data"},
               [("Lease.pdf", "application/pdf", corpus.clean_pdf().data)])
    [item] = run["out"]
    assert item["json"]["removed"] >= 6
    assert corpus.PAN not in _pdf_text(base64.b64decode(item["binary"]["data"]["data"]))
    paths = [p for _, p, _ in app.state.seen]
    assert "/v1/jobs" in paths and any(p.endswith("/download") for p in paths)


def test_the_node_checks_a_file_and_shows_only_masked_values(site, tmp_path):
    url, _ = site
    run = _run(tmp_path, url, {"operation": "checkFile", "binaryPropertyName": "data"},
               [("Lease.pdf", "application/pdf", corpus.clean_pdf().data)])
    [item] = run["out"]
    assert item["json"]["clean"] is False and item["json"]["visiblePersonalData"] >= 4
    assert any(f["where"] == "page 1" for f in item["json"]["findings"])
    said = json.dumps(item["json"])
    assert corpus.PAN not in said and corpus.EMAIL not in said


def test_the_node_redacts_text(site, tmp_path):
    url, _ = site
    run = _run(tmp_path, url, {"operation": "redactText", "text": f"PAN {corpus.PAN}, mail {corpus.EMAIL}",
                               "options": {"keepLastFourAadhaar": True}})
    [item] = run["out"]
    assert corpus.PAN not in item["json"]["text"] and "[redacted]" in item["json"]["text"]
    assert item["json"]["removed"] == 2


def test_a_file_unleak_does_not_read_fails_the_item_plainly(site, tmp_path):
    url, _ = site
    files = [("data.bin", "application/octet-stream", b"\x00\x01\x02 opaque")]
    run = _run(tmp_path, url, {"operation": "redactFile", "binaryPropertyName": "data"}, files)
    assert run["name"] == "NodeOperationError" and "does not read this kind of file" in run["error"]
    run = _run(tmp_path, url, {"operation": "redactFile", "binaryPropertyName": "data"}, files, continueOnFail=True)
    assert "does not read this kind of file" in run["out"][0]["json"]["error"]


def test_the_node_describes_itself_as_n8n_expects(site, tmp_path):
    url, _ = site
    d = _run(tmp_path, url, {"operation": "redactText", "text": ""})["description"]
    assert d["name"] == "unleak" and d["credentials"] == [{"name": "unleakApi", "required": True}]
    ops = next(p for p in d["properties"] if p["name"] == "operation")
    assert [o["value"] for o in ops["options"]] == ["redactFile", "checkFile", "redactText"]
    package = json.loads((NODE_DIR / "package.json").read_text())
    assert "n8n-community-node-package" in package["keywords"]
    for path in package["n8n"]["nodes"] + package["n8n"]["credentials"]:
        assert (NODE_DIR / path).is_file(), path

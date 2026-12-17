"""The Zapier app (integrations/zapier), against a real Unleak server.

Zapier's own platform runs the app (zapier-platform-core's handler, the same code Zapier runs
in its cloud), with stand-ins for the two Zapier services it calls: the RPC that hands out an
upload slot for z.stashFile, and the storage that slot points to. Files come in as URLs, as
Zapier gives them. Install it first: cd integrations/zapier && npm ci.
"""

import json
import shutil
import subprocess
import uuid
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

APP_DIR = Path(__file__).resolve().parent.parent / "integrations" / "zapier"

HARNESS = r"""
const [appDir, configJson] = [process.argv[2], process.argv[3]];
const config = JSON.parse(configJson);
const zapier = require(require.resolve("zapier-platform-core", {paths: [appDir]}));
const App = require(appDir + "/index.js");
// Not among the package's exports: the file itself, as the CLI's `zapier validate` uses it.
const schema = require(appDir + "/node_modules/zapier-platform-core/src/tools/schema.js");
const handler = zapier.createAppHandler(App);
const event = {
  command: "execute", method: config.method, rpc_base: config.rpc, token: "test-token",
  bundle: {authData: config.authData, inputData: config.inputData},
};
handler(event, {}, (err, resp) => {
  if (err) return console.log(JSON.stringify({error: err.message || String(err)}));
  console.log(JSON.stringify({results: resp.results, invalid: schema.validateApp(schema.compileApp(App))}));
});
"""


def fake_zapier():
    """Zapier's RPC (an upload slot for z.stashFile), the storage behind it, and files as URLs."""
    app = FastAPI()
    app.state.stored, app.state.files = {}, {}

    @app.post("/rpc")
    async def rpc(request: Request):
        call = await request.json()
        assert request.headers["x-token"] == "test-token"
        assert call["method"] == "get_presigned_upload_post_data"
        base = str(request.base_url)
        return {"id": call["id"], "result": {"url": base + "s3/", "fields": {"key": f"stash/{uuid.uuid4().hex}/"}}}

    @app.post("/s3/")
    async def upload(request: Request):
        form = await request.form()
        upload = form["file"]
        app.state.stored[form["key"]] = (await upload.read(), upload.filename, form["Content-Type"])
        return Response(status_code=204)

    @app.get("/s3/{key:path}")
    def stored(key: str):
        data, name, kind = app.state.stored[key]
        return Response(data, media_type=kind, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/files/{name}")
    def file(name: str):
        return Response(app.state.files[name], media_type="application/octet-stream")

    return app


@pytest.fixture
def services(settings):  # noqa: F811 - the imported fixture
    unleak = create_app(settings)
    unleak.state.seen = []
    unleak.state.slow = False

    @unleak.middleware("http")
    async def note(request, call_next):
        unleak.state.seen.append((request.method, request.url.path, request.headers.get("authorization")))
        if unleak.state.slow and request.method == "GET" and request.url.path.count("/") == 3:
            return JSONResponse({"id": request.url.path.rsplit("/", 1)[1], "state": "detecting"})
        if unleak.state.slow and request.url.path == "/v1/quick":
            return JSONResponse({"detail": "this file takes longer: use POST /v1/jobs"}, status_code=422)
        response = await call_next(request)
        if unleak.state.slow and request.method == "POST" and request.url.path == "/v1/jobs":
            body = json.loads(b"".join([chunk async for chunk in response.body_iterator]))
            return JSONResponse({**body, "state": "detecting"}, status_code=response.status_code)
        return response

    fake = fake_zapier()
    s1, unleak_url = _serve(unleak)
    s2, zapier_url = _serve(fake)
    yield unleak_url, unleak, zapier_url, fake
    s1.should_exit = s2.should_exit = True


def _run(tmp_path: Path, method: str, services, input_data: dict, token: str = "") -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    if not (APP_DIR / "node_modules" / "zapier-platform-core").is_dir():
        pytest.skip("the Zapier app's packages are not installed (cd integrations/zapier && npm ci)")
    unleak_url, _, zapier_url, _ = services
    (tmp_path / "harness.js").write_text(HARNESS)
    config = {"method": method, "rpc": zapier_url + "/rpc", "inputData": input_data,
              "authData": {"server": unleak_url + "/", "token": token}}
    out = subprocess.run([node, str(tmp_path / "harness.js"), str(APP_DIR), json.dumps(config)],  # noqa: S603
                         capture_output=True, text=True, timeout=300, env={"PATH": "/usr/bin:/bin", "NO_PROXY": "*"})
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def _offer(services, name: str, data: bytes) -> str:
    _, _, zapier_url, fake = services
    fake.state.files[name] = data
    return f"{zapier_url}/files/{name}"


def test_the_app_redacts_a_file_and_hands_it_back_through_zapier(services, tmp_path):
    url = _offer(services, "Lease.pdf", corpus.clean_pdf().data)
    run = _run(tmp_path, "creates.redact_file.operation.perform", services, {"file": url}, token="t0ken")
    assert run.get("invalid") == [], run
    result = run["results"]
    assert result["filename"] == "Lease.redacted.pdf" and result["removed"] >= 6 and result["still_found"] == 0
    got = httpx.get(result["file"], trust_env=False)  # the copy Zapier stored
    assert 'filename="Lease.redacted.pdf"' in got.headers["content-disposition"]
    with pymupdf.open(stream=got.content, filetype="pdf") as doc:
        text = " ".join(p.get_text() for p in doc)
    assert corpus.PAN not in text and corpus.AADHAAR not in text
    assert ("POST", "/v1/quick", "Bearer t0ken") in services[1].state.seen


def test_the_app_checks_a_file(services, tmp_path):
    url = _offer(services, "Lease.pdf", corpus.clean_pdf().data)
    result = _run(tmp_path, "creates.check_file.operation.perform", services, {"file": url})["results"]
    assert result["clean"] is False and result["visible_personal_data"] >= 4 and "page 1" in result["summary"]
    said = json.dumps(result)
    assert corpus.PAN not in said and corpus.EMAIL not in said


def test_the_app_redacts_text(services, tmp_path):
    result = _run(tmp_path, "creates.redact_text.operation.perform", services,
                  {"text": f"PAN {corpus.PAN}, mail {corpus.EMAIL}"})["results"]
    assert corpus.PAN not in result["text"] and result["removed"] == 2


def test_a_file_too_slow_for_zapier_is_said_plainly_and_not_left_on_the_server(services, tmp_path):
    services[1].state.slow = True
    url = _offer(services, "talk.pdf", corpus.clean_pdf().data)
    run = _run(tmp_path, "creates.redact_file.operation.perform", services, {"file": url})
    assert "longer than Zapier lets an action run" in run["error"]
    assert any(m == "DELETE" for m, _, _ in services[1].state.seen)  # the job is cancelled


def test_a_file_unleak_does_not_read_is_refused_plainly(services, tmp_path):
    url = _offer(services, "data.bin", b"\x00\x01\x02 opaque")
    run = _run(tmp_path, "creates.redact_file.operation.perform", services, {"file": url})
    assert "does not read this kind of file" in run["error"]


def test_the_connection_test_reaches_the_server(services, tmp_path):
    result = _run(tmp_path, "authentication.test", services, {})["results"]
    assert result["server"] == services[0]

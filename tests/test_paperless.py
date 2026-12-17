"""The Paperless-ngx scripts (integrations/paperless), run as Paperless runs them (a fresh
process, settings in the environment), against a real Unleak server and a stand-in for
Paperless's REST API."""

import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest
from fastapi import FastAPI, Header, Request
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

SCRIPTS = Path(__file__).resolve().parent.parent / "integrations" / "paperless"


@pytest.fixture
def unleak_url(settings):  # noqa: F811 - the imported fixture
    server, url = _serve(create_app(settings))
    yield url
    server.should_exit = True


def fake_paperless():
    app = FastAPI()
    app.state.tags, app.state.edits, app.state.notes = {"inbox": 1}, [], []

    def auth(authorization):
        assert authorization == "Token pl-token"

    @app.get("/api/tags/")
    def tags(name__iexact: str, authorization: str = Header(None)):
        auth(authorization)
        found = [{"id": i, "name": n} for n, i in app.state.tags.items() if n.lower() == name__iexact.lower()]
        return {"count": len(found), "results": found}

    @app.post("/api/tags/")
    async def new_tag(request: Request, authorization: str = Header(None)):
        auth(authorization)
        body = await request.json()
        app.state.tags[body["name"]] = len(app.state.tags) + 1
        return {"id": app.state.tags[body["name"]], **body}

    @app.post("/api/documents/bulk_edit/")
    async def bulk(request: Request, authorization: str = Header(None)):
        auth(authorization)
        app.state.edits.append(await request.json())
        return {"result": "OK"}

    @app.post("/api/documents/{doc}/notes/")
    async def note(doc: int, request: Request, authorization: str = Header(None)):
        auth(authorization)
        app.state.notes.append((doc, (await request.json())["note"]))
        return [{"id": 1}]

    return app


def _run(script: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / script)], env={"PATH": "/usr/bin:/bin", **env},  # noqa: S603
                          capture_output=True, text=True, timeout=300)


def _text(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return " ".join(p.get_text() for p in doc)


def test_pre_consume_redacts_the_working_copy_in_place(unleak_url, tmp_path):
    working = tmp_path / "scan.pdf"
    working.write_bytes(corpus.clean_pdf().data)
    r = _run("unleak_pre_consume.py", {"UNLEAK_SERVER": unleak_url, "DOCUMENT_WORKING_PATH": str(working),
                                       "DOCUMENT_SOURCE_PATH": "/consume/scan.pdf",
                                       "UNLEAK_KEEP_LAST_FOUR_AADHAAR": "true"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "item(s) removed" in r.stdout
    text = _text(working)
    assert corpus.PAN not in text and corpus.AADHAAR.replace(" ", "") not in text.replace(" ", "")
    assert corpus.AADHAAR.replace(" ", "")[-4:] in text.replace(" ", "")


def test_pre_consume_leaves_unknown_files_and_follows_the_policy_when_unleak_is_down(unleak_url, tmp_path):
    opaque = tmp_path / "data.bin"
    opaque.write_bytes(b"\x00\x01\x02 opaque")
    r = _run("unleak_pre_consume.py", {"UNLEAK_SERVER": unleak_url, "DOCUMENT_WORKING_PATH": str(opaque)})
    assert r.returncode == 0 and "not a kind of file Unleak reads" in r.stdout
    assert opaque.read_bytes() == b"\x00\x01\x02 opaque"

    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(corpus.clean_pdf().data)
    down = {"UNLEAK_SERVER": "http://127.0.0.1:9", "DOCUMENT_WORKING_PATH": str(pdf)}
    r = _run("unleak_pre_consume.py", down)
    assert r.returncode == 0 and "Paperless takes it as it is" in r.stdout
    r = _run("unleak_pre_consume.py", {**down, "UNLEAK_REQUIRED": "true"})
    assert r.returncode == 1 and "refusing it" in r.stdout  # Paperless then does not take the document


def test_post_consume_tags_a_document_with_personal_data_and_notes_what_masked(unleak_url, tmp_path):
    fake = fake_paperless()
    server, paperless_url = _serve(fake)
    try:
        archived = tmp_path / "0000042.pdf"
        archived.write_bytes(corpus.clean_pdf().data)
        env = {"UNLEAK_SERVER": unleak_url, "PAPERLESS_API": paperless_url, "PAPERLESS_API_TOKEN": "pl-token",
               "DOCUMENT_ID": "42", "DOCUMENT_ARCHIVE_PATH": str(archived)}
        r = _run("unleak_post_consume.py", env)
        assert r.returncode == 0, r.stdout + r.stderr
        assert fake.state.tags["personal data"] == 2  # created once
        assert fake.state.edits == [{"documents": [42], "method": "add_tag", "parameters": {"tag": 2}}]
        [(doc, note)] = fake.state.notes
        assert doc == 42 and "pan ••••••••••" in note and "aadhaar ••••••••••0124" in note
        assert corpus.PAN not in note and corpus.EMAIL not in note
        _run("unleak_post_consume.py", env)  # the tag is found, not made again
        assert list(fake.state.tags) == ["inbox", "personal data"]

        notes = tmp_path / "notes.txt"
        notes.write_text("Nothing personal here.\n")
        r = _run("unleak_post_consume.py", {**env, "DOCUMENT_ID": "43", "DOCUMENT_ARCHIVE_PATH": str(notes)})
        assert "no personal data found" in r.stdout and len(fake.state.edits) == 2
    finally:
        server.should_exit = True


def test_the_scripts_need_only_the_standard_library():
    allowed = {"__future__", "json", "os", "sys", "time", "uuid", "urllib", "pathlib", "unleak_common"}
    for f in SCRIPTS.glob("*.py"):
        imports = {line.split()[1].split(".")[0] for line in f.read_text().splitlines()
                   if line.startswith(("import ", "from "))}
        assert imports <= allowed, (f.name, imports - allowed)

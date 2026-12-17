"""The Nextcloud ExApp (integrations/nextcloud), against a real Unleak server, with a stand-in for
Nextcloud: the user's files, notifications and the Files app's menu, as nc_py_api offers them."""

import importlib
import sys
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

pytest.importorskip("nc_py_api")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sdk" / "python" / "src"))
sys.path.insert(0, str(ROOT / "integrations" / "nextcloud" / "ex_app" / "lib"))


class FakeNextcloud:
    """The parts of nc_py_api's NextcloudApp the app uses."""

    def __init__(self, files: dict[str, bytes]):
        self.stored, self.notes, self.logs, self.menu = dict(files), [], [], {}
        outer = self

        class Files:  # paths are relative to the user's home; a leading slash is the same path
            def download(self, path):
                return outer.stored[path.lstrip("/")]

            def upload(self, path, content):
                outer.stored[path.lstrip("/")] = content

            def by_path(self, path):
                return path if path.lstrip("/") in outer.stored else None

        class Notifications:
            def create(self, subject, message=""):
                outer.notes.append((subject, message))

        class Menu:
            def register_ex(self, name, display_name, callback_url, **kw):
                outer.menu[name] = (display_name, callback_url, kw.get("mime"))

            def unregister(self, name, not_fail=True):
                outer.menu.pop(name, None)

        class Ui:
            files_dropdown_menu = Menu()

        self.files, self.notifications, self.ui = Files(), Notifications(), Ui()

    def log(self, level, content, fast_send=False):
        self.logs.append(content)


@pytest.fixture
def main(settings, monkeypatch):  # noqa: F811 - the imported fixture
    server, url = _serve(create_app(settings))
    monkeypatch.setenv("UNLEAK_SERVER", url)
    yield importlib.import_module("main")
    server.should_exit = True


def _text(data: bytes) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc)


def test_enabling_adds_two_entries_to_the_files_menu_and_disabling_removes_them(main):
    nc = FakeNextcloud({})
    main.enabled_handler(True, nc)
    assert nc.menu == {"unleak_redact": ("Redact with Unleak", "/redact", "file"),
                       "unleak_check": ("Check with Unleak", "/check", "file")}
    main.enabled_handler(False, nc)
    assert nc.menu == {}


def test_redacting_saves_a_copy_beside_the_original(main):
    original = corpus.clean_pdf().data
    nc = FakeNextcloud({"Documents/Lease.pdf": original, "Documents/Lease.redacted.pdf": b"an older copy"})
    message = main.redact_one(nc, "Documents/Lease.pdf", "Lease.pdf")
    copy = nc.stored["Documents/Lease.redacted (2).pdf"]  # the first name was taken
    assert corpus.PAN not in _text(copy) and corpus.AADHAAR not in _text(copy)
    assert nc.stored["Documents/Lease.pdf"] == original and nc.stored["Documents/Lease.redacted.pdf"] == b"an older copy"
    assert "items removed" in message and nc.notes[-1][0] == "Redacted copy saved"


def test_checking_tells_what_a_file_gives_away_masked(main):
    nc = FakeNextcloud({"a.pdf": corpus.clean_pdf().data, "b.txt": b"Nothing personal here.\n",
                        "c.bin": b"\x00\x01\x02 opaque"})
    assert "pan ••••••••••" in main.check_one(nc, "a.pdf", "a.pdf")
    assert main.check_one(nc, "b.txt", "b.txt") == "b.txt: no personal data found."
    assert "does not read this kind of file" in main.check_one(nc, "c.bin", "c.bin")
    said = " ".join(m for _, m in nc.notes)
    assert corpus.PAN not in said and corpus.EMAIL not in said


def test_a_refusal_changes_nothing_and_says_so(main, monkeypatch):
    nc = FakeNextcloud({"c.bin": b"\x00\x01\x02 opaque"})
    assert "Nothing was changed" in main.redact_one(nc, "c.bin", "c.bin")
    monkeypatch.setenv("UNLEAK_SERVER", "http://127.0.0.1:9")
    nc = FakeNextcloud({"a.pdf": corpus.clean_pdf().data})
    assert "not redacted" in main.redact_one(nc, "a.pdf", "a.pdf") and list(nc.stored) == ["a.pdf"]
    assert nc.notes[-1][0] == "Not redacted"


def test_the_menu_actions_queue_one_task_per_file(main):
    from nc_py_api.ex_app import nc_app

    nc = FakeNextcloud({"Docs/a.pdf": corpus.clean_pdf().data, "Docs/b.pdf": corpus.clean_pdf().data})
    app = main.create_app(auth=False)  # AppAPI's signature check is nc_py_api's own, tested there
    app.dependency_overrides[nc_app] = lambda: nc

    def info(name, kind="file"):
        return {"fileId": 1, "name": name, "directory": "/Docs", "etag": "e", "mime": "application/pdf",
                "fileType": kind, "size": 1, "favorite": "false", "permissions": 31, "mtime": 0, "userId": "asha"}

    with TestClient(app) as c:
        r = c.post("/redact", json={"files": [info("a.pdf"), info("b.pdf"), info("sub", "dir")]})
    assert r.status_code == 200
    assert {"Docs/a.redacted.pdf", "Docs/b.redacted.pdf"} <= set(nc.stored)
    assert len([n for n in nc.notes if n[0] == "Redacted copy saved"]) == 2


def test_production_requires_appapis_signature():
    import main as m

    assert any(mw.cls.__name__ == "AppAPIAuthMiddleware" for mw in m.APP.user_middleware)

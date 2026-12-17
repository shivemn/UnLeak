"""Unleak's MCP server: what an AI assistant can do with it, and what it never gets to see.

One test starts `unleak mcp` as Claude Desktop would (a subprocess over stdio); the rest run
the same server in-process. Remote mode runs against a real Unleak server.
"""

import json
import logging
import sys
from pathlib import Path

import anyio
import pymupdf
import pytest

import corpus

mcp = pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters  # noqa: E402

from unleak import mcp_server  # noqa: E402

SECRETS = (corpus.PAN, corpus.AADHAAR, corpus.AADHAAR.replace(" ", ""), corpus.EMAIL)
NOTE = "Meeting moved to ten. Bring the printed agenda."


def _text(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return " ".join(p.get_text() for p in doc)


def _never_shows_a_value(result) -> None:
    said = json.dumps(result.structured_content) + " ".join(getattr(c, "text", "") for c in result.content)
    for value in SECRETS:
        assert value not in said


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "lease.pdf").write_bytes(corpus.clean_pdf().data)
    (tmp_path / "agenda.txt").write_text(NOTE)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "contacts.txt").write_text(f"Write to {corpus.EMAIL} or call +91 98765 43210.")
    return tmp_path


def _call(server, *calls):
    logging.getLogger("mcp").setLevel(logging.CRITICAL)  # tool refusals are logged; they are expected here

    async def run():
        async with Client(server) as c:
            return [await c.call_tool(name, args) for name, args in calls]

    return anyio.run(run)


def test_an_assistant_can_redact_a_file_and_sees_only_masked_values(folder):
    original = (folder / "lease.pdf").read_bytes()
    [r] = _call(mcp_server.build([folder]), ("redact_file", {"path": str(folder / "lease.pdf")}))
    assert not r.is_error
    out = r.structured_content
    assert out["output_path"] == str(folder / "lease.redacted.pdf") and out["removed"] >= 6
    assert out["still_found"] == 0
    assert {"type": "pan", "where": "page 1", "preview": "••••••••••"} in out["found"]
    _never_shows_a_value(r)
    text = _text(folder / "lease.redacted.pdf")
    assert corpus.PAN not in text and corpus.EMAIL not in text
    assert (folder / "lease.pdf").read_bytes() == original  # the original is untouched


def test_checking_tells_a_clean_file_from_one_that_gives_data_away(folder):
    (folder / "covered.pdf").write_bytes(corpus.overlay_pdf().data)  # text under a black box
    before, clean, covered = _call(
        mcp_server.build([folder]),
        ("check_file", {"path": "lease.pdf"}),  # relative to the first allowed folder
        ("check_file", {"path": "agenda.txt"}),
        ("check_file", {"path": "covered.pdf"}),
    )
    assert before.structured_content["clean"] is False and before.structured_content["visible_personal_data"] >= 4
    assert clean.structured_content["clean"] is True
    assert covered.structured_content["hidden_leaks"] >= 1
    assert any(f["type"] == "text_under_overlay" for f in covered.structured_content["findings"])
    for r in (before, covered):
        _never_shows_a_value(r)


def test_text_can_be_cleaned_before_it_is_pasted_anywhere(folder):
    text = f"Hi, my PAN is {corpus.PAN} and Aadhaar {corpus.AADHAAR}; mail me at {corpus.EMAIL}."
    [r, kept, empty] = _call(mcp_server.build([folder]),
                             ("redact_text", {"text": text}),
                             ("redact_text", {"text": text, "keep_last_four_aadhaar": True}),
                             ("redact_text", {"text": "  "}))
    out = r.structured_content["text"]
    assert out.startswith("Hi, my PAN is ") and "[redacted]" in out
    for value in SECRETS:
        assert value not in out
    assert corpus.AADHAAR.replace(" ", "")[-4:] in kept.structured_content["text"].replace(" ", "")
    assert empty.structured_content == {"text": "  ", "removed": 0, "still_found": 0}


def test_a_folder_can_be_searched_for_files_that_give_data_away(folder):
    [top, deep, capped] = _call(mcp_server.build([folder]),
                                ("find_personal_data", {"folder": str(folder)}),
                                ("find_personal_data", {"folder": str(folder), "recursive": True}),
                                ("find_personal_data", {"folder": str(folder), "recursive": True, "limit": 1}))
    found = [Path(f["path"]).name for f in top.structured_content["with_personal_data"]]
    assert found == ["lease.pdf"] and top.structured_content["checked"] == 2
    assert {"pan", "aadhaar", "email"} <= set(top.structured_content["with_personal_data"][0]["types"])
    assert sorted(Path(f["path"]).name for f in deep.structured_content["with_personal_data"]) == [
        "contacts.txt", "lease.pdf"]
    assert capped.structured_content["checked"] == 1 and "past the limit" in json.dumps(capped.structured_content)
    _never_shows_a_value(deep)


def test_nothing_outside_the_allowed_folders(folder, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret.pdf").write_bytes(corpus.clean_pdf().data)
    (folder / "link.pdf").symlink_to(outside / "secret.pdf")  # a way out through a link
    calls = [("check_file", {"path": str(outside / "secret.pdf")}),
             ("check_file", {"path": "link.pdf"}),
             ("check_file", {"path": "../" + outside.name + "/secret.pdf"}),
             ("redact_file", {"path": "lease.pdf", "output_path": str(outside / "copy.pdf")}),
             ("find_personal_data", {"folder": str(outside)})]
    for r in _call(mcp_server.build([folder]), *calls):
        assert r.is_error and "outside the folders Unleak may use" in r.content[0].text
    assert not (outside / "copy.pdf").exists()


def test_a_redacted_copy_never_replaces_the_original_or_another_file(folder):
    first, again, onto = _call(mcp_server.build([folder]),
                               ("redact_file", {"path": "lease.pdf"}),
                               ("redact_file", {"path": "lease.pdf"}),
                               ("redact_file", {"path": "lease.pdf", "output_path": "lease.pdf"}))
    assert not first.is_error
    assert again.is_error and "already exists" in again.content[0].text
    assert onto.is_error and "must not replace the original" in onto.content[0].text


def test_unreadable_and_unknown_files_are_refused_plainly(folder):
    (folder / "data.bin").write_bytes(b"\x00\x01\x02 opaque")
    [r, missing] = _call(mcp_server.build([folder]), ("redact_file", {"path": "data.bin"}),
                         ("check_file", {"path": "nope.pdf"}))
    assert r.is_error and "Error executing tool redact_file:" in r.content[0].text and len(r.content[0].text) > 40
    assert missing.is_error and "not a file" in missing.content[0].text


def test_unleak_mcp_runs_over_stdio_as_an_assistant_starts_it(folder):
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "unleak.cli", "mcp", "--allow", str(folder)])

    async def run():
        async with Client(params, read_timeout_seconds=300) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            result = await c.call_tool("redact_file", {"path": "lease.pdf"})
            return tools, c.server_capabilities, result

    tools, _, result = anyio.run(run)
    assert set(tools) == {"redact_file", "check_file", "redact_text", "find_personal_data"}
    assert tools["check_file"].annotations.read_only_hint is True
    assert tools["redact_file"].annotations.destructive_hint is False
    assert not result.is_error and (folder / "lease.redacted.pdf").is_file()


# ---- remote: the work done by an Unleak server -------------------------------------------------

@pytest.fixture
def unleak_server(tmp_path, monkeypatch):
    from test_outlook_addin import _serve

    from unleak.service.api import create_app
    from unleak.service.settings import Settings

    monkeypatch.setenv("UNLEAK_TRACE_SECRET", "ab" * 32)
    server, url = _serve(create_app(Settings(database_url=f"sqlite:///{tmp_path}/j.db",
                                             scratch_root=str(tmp_path / "s"), token_key="k" * 32,
                                             rate_salt="s" * 16)))
    yield url
    server.should_exit = True


def test_with_a_server_the_files_go_there_and_answers_look_the_same(folder, unleak_server):
    import httpx

    http = httpx.Client(timeout=120, trust_env=False)
    redacted, checked, text = _call(mcp_server.build([folder], server=unleak_server, http=http),
                                    ("redact_file", {"path": "lease.pdf"}),
                                    ("check_file", {"path": "lease.pdf"}),
                                    ("redact_text", {"text": f"PAN {corpus.PAN}"}))
    assert not redacted.is_error and redacted.structured_content["removed"] >= 6
    assert corpus.PAN not in _text(folder / "lease.redacted.pdf")
    assert checked.structured_content["visible_personal_data"] >= 4
    assert any(f["where"] == "page 1" for f in checked.structured_content["findings"])
    assert corpus.PAN not in text.structured_content["text"]
    # Through a job, as for video, audio, long scans and names.
    remote = mcp_server.Remote(unleak_server, http)
    done = remote._job(corpus.clean_pdf().data, {"partial_aadhaar": "false"})
    assert done["removed"] >= 6 and done["kind"].value == "pdf"

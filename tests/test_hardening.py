"""Broken and hostile files: refused quickly and clearly, never a crash, a hang or a retry."""

import io
import time
import zipfile
from pathlib import Path

import fakeredis
import pytest
from typer.testing import CliRunner

import corpus
import fuzzing
from unleak import pipeline
from unleak.core.contracts import JobOptions
from unleak.core.guard import ServerProblem, UnreadableFile, reading
from unleak.core.sniff import UnsupportedFile

# Bombs that must be refused, and a phrase the refusal must contain.
REFUSED = {
    "png-400M-pixels": "too large",
    "png-150M-pixels-rgba16": "too large",
    "jpeg-claims-60000px": "too large",
    "jpeg-claims-15000px": "too large",
    "docx-lying-zip-size": "could not read",
    "docx-billion-laughs": "could not read",
    "docx-deep-xml": "could not read",
    "docx-image-bomb": "too large",
    "pdf-100k-pages": "100000 pages",
    "pdf-page-tree-loop": "could not read",
    "eml-nested-2000": "nested too deeply",
    "video-8192x8192": "larger than 4K",
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_bombs_are_refused_quickly(name):
    data = fuzzing.bomb_makers()[name]()
    t0 = time.perf_counter()
    with pytest.raises(ValueError) as caught:  # UnsupportedFile, or a refusal such as VideoError
        pipeline.remove(data, JobOptions())
    assert REFUSED[name] in str(caught.value)
    assert time.perf_counter() - t0 < 10


def test_tiff_pages_are_limited_together():
    data = fuzzing._tiff_pages(11, 10000)  # 1.1 gigapixels in a few hundred kilobytes
    with pytest.raises(UnsupportedFile, match="together are too large"):
        pipeline.remove(data, JobOptions())


def test_email_nesting_is_limited_before_the_parser_recurses():
    with pytest.raises(UnsupportedFile, match="nested more than"):
        pipeline.remove(fuzzing._eml_nested(40), JobOptions())


def test_pdf_page_limit_follows_the_setting(monkeypatch):
    monkeypatch.setenv("UNLEAK_PDF_MAX_PAGES", "10")
    with pytest.raises(UnsupportedFile, match="11 pages: the limit is 10"):
        pipeline.remove(fuzzing._pdf_many_pages(11), JobOptions())
    monkeypatch.setenv("UNLEAK_PDF_MAX_PAGES", "11")
    assert pipeline.remove(fuzzing._pdf_many_pages(11), JobOptions()).verify.clean


def test_many_revisions_are_reported_not_silently_skipped():
    base = corpus.clean_pdf().data
    data = base + b"\n%%EOF\n" * 60
    report = pipeline.audit(data)
    assert any("only the last 50 were checked" in f.detail for f in report.findings)
    assert not report.clean


# ---- the contract ------------------------------------------------------------------------------

def test_a_library_failure_becomes_a_clear_refusal_without_the_files_content():
    from lxml import etree

    with pytest.raises(UnreadableFile) as caught, reading("docx"):
        etree.fromstring(b"<a>ABCPE1234F</b>")
    msg = str(caught.value)
    assert "could not read this Word file" in msg and "XMLSyntaxError" in msg
    assert "ABCPE1234F" not in msg
    assert isinstance(caught.value.__cause__, etree.XMLSyntaxError)


def test_memory_and_recursion_become_refusals():
    with pytest.raises(UnreadableFile, match="more memory"), reading("pdf"):
        raise MemoryError
    with pytest.raises(UnreadableFile, match="nested too deeply"), reading("eml"):
        raise RecursionError


def test_unleaks_own_errors_pass_through():
    with pytest.raises(ServerProblem), reading("png"):
        raise ServerProblem("model missing")
    with pytest.raises(pipeline.LeakRemains), reading("pdf"):
        raise pipeline.LeakRemains(pipeline.audit(corpus.clean_pdf().data))
    # A refusal Unleak raises on purpose keeps its own message.
    import pymupdf

    doc = pymupdf.open(stream=corpus.clean_pdf().data, filetype="pdf")
    locked = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    with pytest.raises(ValueError, match="password-protected") as caught:
        pipeline.remove(locked, JobOptions())
    assert not isinstance(caught.value, UnreadableFile)


def test_a_missing_model_is_not_blamed_on_the_file():
    from unleak.formats.image.models import ModelUnavailable

    assert issubclass(ModelUnavailable, ServerProblem)


def _broken_docx() -> bytes:
    data = corpus.docx_with_split_runs().data
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        parts = {n: zf.read(n) for n in zf.namelist()}
    parts["word/document.xml"] = parts["word/document.xml"][:-40]  # cut off mid-element
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        for n, b in parts.items():
            zf.writestr(n, b)
    return out.getvalue()


def test_cli_prints_the_refusal_not_a_traceback(tmp_path):
    from unleak.cli import app

    src = tmp_path / "broken.docx"
    src.write_bytes(_broken_docx())
    result = CliRunner().invoke(app, ["redact", str(src), "-o", str(tmp_path / "out.docx")])
    assert result.exit_code != 0
    assert "could not read this Word file" in result.output
    assert "Traceback" not in result.output


@pytest.fixture
def settings(tmp_path):
    from unleak.service.settings import Settings

    return Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                    token_key="test-key", rate_salt="salt", requests_per_minute=1000)


def test_api_refuses_a_damaged_file_with_422_and_a_foreign_one_with_415(settings):
    from fastapi.testclient import TestClient

    from unleak.service.api import create_app

    client = TestClient(create_app(settings))
    r = client.post("/v1/quick", files={"file": ("broken.docx", _broken_docx(), "application/octet-stream")})
    assert r.status_code == 422 and "could not read this Word file" in r.json()["detail"]
    r = client.post("/v1/verify", files={"file": ("bomb.png", fuzzing._png(20000, 20000), "image/png")})
    assert r.status_code == 422 and "too large" in r.json()["detail"]
    r = client.post("/v1/quick", files={"file": ("x.bin", bytes(range(256)) * 4, "application/octet-stream")})
    assert r.status_code == 415


def test_a_damaged_file_fails_its_job_at_once(settings):
    from unleak.service.jobs import JobService
    from unleak.service.queue import DEAD, StreamQueue
    from unleak.service.scratch import Scratch
    from unleak.service.store import JobStore
    from unleak.service.worker import process

    r = fakeredis.FakeRedis()
    queue = StreamQueue(r, max_deliveries=3)
    service = JobService(settings, JobStore(settings.database_url), Scratch(settings.scratch_root), queue)
    job_id = service.submit(_broken_docx(), JobOptions())
    (d,) = queue.consume("w1")
    process(service, queue, d, isolate=False, settings=settings)
    job = service.store.get(job_id)
    assert job.state == "failed" and "could not read this Word file" in job.error
    assert queue.depth() == 0 and r.xlen(DEAD) == 0  # one attempt, no retries, nothing dead-lettered


def test_a_stage_that_hits_its_limits_fails_at_once(settings, monkeypatch):
    from unleak.service import worker
    from unleak.service.jobs import JobService
    from unleak.service.queue import DEAD, StreamQueue
    from unleak.service.scratch import Scratch
    from unleak.service.store import JobStore

    r = fakeredis.FakeRedis()
    queue = StreamQueue(r, max_deliveries=3)
    service = JobService(settings, JobStore(settings.database_url), Scratch(settings.scratch_root), queue)
    job_id = service.submit(corpus.clean_pdf().data, JobOptions())

    def over_time(task, *a, **k):
        raise worker.StageLimit(f"stage {task.stage} exceeded 1 s")

    monkeypatch.setattr(worker, "run_isolated", over_time)
    (d,) = queue.consume("w1")
    worker.process(service, queue, d, isolate=True, settings=settings)
    job = service.store.get(job_id)
    assert job.state == "failed" and job.error == worker.StageLimit.MESSAGE
    assert r.xlen(DEAD) == 1 and queue.depth() == 0


def test_a_stage_killed_for_cpu_time_counts_as_a_limit():
    import signal

    from unleak.service.worker import _LIMIT_CODES

    assert -signal.SIGXCPU in _LIMIT_CODES and 128 + signal.SIGKILL in _LIMIT_CODES
    assert -signal.SIGSEGV not in _LIMIT_CODES  # a crash is retried, as before


# ---- a short fuzzing round ---------------------------------------------------------------------

FAST_SEEDS = ("pdf", "pdf-annots", "docx", "xlsx", "pptx", "text", "csv", "eml", "png")


def test_a_short_fuzzing_round_finds_nothing_bad(tmp_path):
    """The same 12 mutated files per format every run (fixed seed). ``scripts/fuzz.py`` runs
    longer rounds, over every format."""
    makers = fuzzing.seed_makers()
    campaign = fuzzing.Campaign({n: makers[n]() for n in FAST_SEEDS}, cases=12, seed=1,
                                timeout=120, save_to=tmp_path)
    outcomes = campaign.run()
    bad = [f"{o.seed}#{o.case}: {o.signature}" for o in outcomes if o.status in fuzzing.BAD]
    assert not bad, bad
    assert len(outcomes) == 12 * len(FAST_SEEDS)


# ---- what fuzzing found ------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures" / "fuzz"


@pytest.mark.parametrize(("name", "message"), [
    # PyAV 18 already fails to open it (its metadata); PyAV 19 opens it and finds no codec.
    ("video-codec-unopenable.mp4", "codec could not be opened|the video could not be read"),
    ("video-no-decodable-frame.mp4", "no frame of the video could be decoded"),
])
def test_damaged_videos_found_by_fuzzing_are_refused(name, message):
    with pytest.raises(ValueError, match=message):
        pipeline.remove((FIXTURES / name).read_bytes(), JobOptions())


def test_a_null_annotation_does_not_stop_script_removal():
    import pikepdf

    with pikepdf.open(io.BytesIO(corpus.clean_pdf().data)) as pdf:
        pdf.pages[0].obj["/Annots"] = pikepdf.Array([None, pikepdf.Dictionary(
            Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link, Rect=[0, 0, 10, 10],
            A=pikepdf.Dictionary(S=pikepdf.Name.JavaScript, JS=pikepdf.String("app.alert(1)")))])
        out = io.BytesIO()
        pdf.save(out)
    result = pipeline.remove(out.getvalue(), JobOptions())
    assert result.verify.clean and b"app.alert" not in result.output


@pytest.mark.parametrize("data", [
    # A value glued to the next word or number escapes the detectors (they need a boundary),
    # but it was found elsewhere in the file: it is removed there too.
    b"Refund to UPI rahul.s@okaxis today, or to rahul.s@okaxis4F later.\n",
    b"name,pan,mobile\nA,ABCPE1234F,+91 98765 43210\nB,x,+91 98765 432ABCPE1234F\n",
])
def test_a_value_found_once_is_removed_wherever_it_appears(data):
    result = pipeline.remove(data, JobOptions())
    assert result.verify.clean
    assert b"okaxis" not in result.output and b"ABCPE1234F" not in result.output


def test_a_value_found_in_a_mail_header_is_removed_from_the_body_too():
    data = (b"From: rahul.sharma@example.com\nTo: b@example.com\nSubject: refund\n"
            b"MIME-Version: 1.0\nContent-Type: text/plain\n\nwrite to xrahul.sharma@example.comx please\n")
    result = pipeline.remove(data, JobOptions())
    assert result.verify.clean and b"rahul.sharma@example.com" not in result.output


def test_a_tiff_with_a_different_depth_per_channel_is_read_or_refused():
    import random

    # Round 3's finding, made again from its seed: BitsPerSample became one value per channel.
    data = fuzzing.mutator_for("tiff")(fuzzing._small_image("TIFF"), random.Random("3:tiff:18"))  # noqa: S311
    try:
        pipeline.remove(data, JobOptions())
    except ValueError:
        pass  # a refusal is fine; a TypeError from the size check was the bug

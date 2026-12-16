"""Long scans: a job's time budget grows with the pages and pictures it reads with OCR."""

import email.message

import fakeredis
import pytest

import corpus
import corpus_embedded
import corpus_scans
import fuzzing
from unleak import pipeline
from unleak.core.contracts import JobOptions
from unleak.core.sniff import UnsupportedFile
from unleak.service import stages, worker
from unleak.service.jobs import JobService
from unleak.service.queue import StreamQueue
from unleak.service.scratch import Scratch
from unleak.service.settings import Settings
from unleak.service.store import JobStore


def test_work_is_counted_without_reading_anything():
    assert pipeline.work_units(corpus_scans.scanned_pdf(pages=3).data) == 3
    assert pipeline.work_units(corpus.clean_pdf().data) == 1  # typed: nothing to read with OCR
    assert pipeline.work_units(corpus_embedded.pdf_with_card().data) == 1  # one typed page with a picture
    assert pipeline.work_units(fuzzing._tiff_pages(3, 64)) == 3
    assert pipeline.work_units(corpus_embedded.docx_with_drawings().data) >= 2
    assert pipeline.work_units(corpus.text_sample().data) == 1


def test_an_emails_attachments_count():
    msg = email.message.EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = "a@example.com", "b@example.com", "scans"
    msg.set_content("see attached")
    msg.add_attachment(corpus_scans.scanned_pdf(pages=4).data, maintype="application", subtype="pdf",
                       filename="scan.pdf")
    assert pipeline.work_units(msg.as_bytes()) == 4


def test_a_file_with_too_much_to_read_is_refused(monkeypatch):
    monkeypatch.setenv("UNLEAK_OCR_MAX_PAGES", "2")
    with pytest.raises(UnsupportedFile, match="3 pages or pictures to read with OCR: the limit is 2"):
        pipeline.detect(corpus_scans.scanned_pdf(pages=3).data)


def test_the_budget_grows_past_the_first_pages():
    s = Settings(sandbox_cpu_s=120, sandbox_cpu_per_page_s=12)
    assert stages.cpu_budget(s, 1) == stages.cpu_budget(s, stages.BASE_PAGES) == 120
    assert stages.cpu_budget(s, 60) == 120 + (60 - stages.BASE_PAGES) * 12
    for stage in ("detect", "apply"):
        mem, cpu, wall, _ = worker.limits(stage, s, "pdf", units=60)
        assert cpu == stages.cpu_budget(s, 60) and wall == cpu * 1.5
    assert worker.limits("shield", s, "png", units=60)[1] == s.shield_cpu_s
    assert worker.limits("detect", s, "mp4", units=60)[1] == s.video_cpu_s


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_SCRATCH_ROOT", str(tmp_path / "scratch"))  # what a stage's own process reads
    monkeypatch.setenv("UNLEAK_TRACE_SECRET", "ab" * 32)

    def make(**limits):
        for k, v in limits.items():
            monkeypatch.setenv(f"UNLEAK_{k.upper()}", str(v))
        settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                            token_key="k", rate_salt="s", **limits)
        queue = StreamQueue(fakeredis.FakeRedis(), max_deliveries=3)
        return JobService(settings, JobStore(settings.database_url), Scratch(settings.scratch_root), queue), queue
    return make


def _drain(service, queue, isolate: bool) -> list[str]:
    ran = []
    for _ in range(10):
        found = queue.consume("w", count=5, block_ms=10)
        if not found:
            break
        for d in found:
            ran.append(d.task.stage)
            worker.process(service, queue, d, isolate=isolate, settings=service.settings)
    return ran


def test_the_work_count_is_trusted_only_as_a_bounded_number(service, monkeypatch):
    svc, _ = service()
    job = svc.store.create("pdf", "auto", 1)
    svc.scratch.create(job.id)
    assert worker._work_units(svc, job.id) == 1  # not counted yet
    monkeypatch.setenv("UNLEAK_OCR_MAX_PAGES", "500")
    svc.scratch.write_json(job.id, stages.WORK, {"units": 10**9})
    assert worker._work_units(svc, job.id) == 500
    svc.scratch.write_json(job.id, stages.WORK, {"units": "many"})
    assert worker._work_units(svc, job.id) == 1


def test_a_long_scan_is_counted_then_detected_with_a_bigger_budget(service):
    svc, queue = service()
    job_id = svc.submit(corpus_scans.scanned_pdf(pages=stages.BASE_PAGES + 1).data, JobOptions())
    assert _drain(svc, queue, isolate=False) == ["detect", "detect", "apply"]
    assert svc.store.get(job_id).state == "ready"


def test_a_short_scan_is_not_run_twice(service):
    svc, queue = service()
    job_id = svc.submit(corpus_scans.scanned_pdf(pages=1).data, JobOptions())
    assert _drain(svc, queue, isolate=False) == ["detect", "apply"]
    assert svc.store.get(job_id).state == "ready"


@pytest.mark.parametrize("scaled", [True, False])
def test_a_scan_past_the_ordinary_limit_finishes_in_the_sandbox(service, monkeypatch, scaled):
    """With a budget that grows with the pages (15 + 3 x 30 s) eight scanned pages go through
    the sandbox, on any machine. Without one they are stopped and the job fails at once: there
    the pages get 3 s, which no machine reads eight pages in (fast x86 runners read them in
    under 15 s, so a merely ordinary limit does not prove it), while the count keeps 15 s."""
    svc, queue = service(sandbox_cpu_s=15, sandbox_cpu_per_page_s=30)
    if not scaled:
        monkeypatch.setattr(stages, "cpu_budget",
                            lambda settings, units: settings.sandbox_cpu_s if units <= 1 else 3)
    job_id = svc.submit(corpus_scans.scanned_pdf(pages=8).data, JobOptions())
    _drain(svc, queue, isolate=True)
    job = svc.store.get(job_id)
    if scaled:
        assert job.state == "ready", job.error
        assert corpus.PAN.encode() not in svc.scratch.read(job_id, "output.bin")
    else:
        assert job.state == "failed" and job.error == worker.StageLimit.MESSAGE


def test_quick_sends_long_scans_to_jobs(tmp_path):
    from fastapi.testclient import TestClient

    from unleak.service.api import QUICK_MAX_PAGES, create_app

    settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                        token_key="k", rate_salt="s", requests_per_minute=1000)
    client = TestClient(create_app(settings))
    data = corpus_scans.scanned_pdf(pages=QUICK_MAX_PAGES + 1).data
    r = client.post("/v1/quick", files={"file": ("scan.pdf", data, "application/pdf")})
    assert r.status_code == 422 and "POST /v1/jobs" in r.json()["detail"]

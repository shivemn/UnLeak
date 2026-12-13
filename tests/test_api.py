from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

import corpus
from unleak.core.contracts import JobOptions
from unleak.service.api import create_app
from unleak.service.jobs import JobService
from unleak.service.queue import StreamQueue
from unleak.service.scratch import Scratch
from unleak.service.settings import Settings
from unleak.service.store import JobStore
from unleak.service.worker import process


@pytest.fixture
def settings(tmp_path):
    return Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                    token_key="test-key", rate_salt="salt", requests_per_minute=1000)


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))


def _files(sample, name="statement.pdf"):
    return {"file": (name, sample.data, "application/octet-stream")}


def _scratch_bytes(settings) -> bytes:
    root = Path(settings.scratch_root)
    return b"".join(p.read_bytes() for p in root.rglob("*") if p.is_file()) if root.exists() else b""


def test_quick(client):
    sample = corpus.clean_pdf()
    r = client.post("/v1/quick", files=_files(sample))
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert int(r.headers["x-unleak-edits"]) >= 7 and r.headers["x-unleak-leaks"] == "0"
    assert r.headers["cache-control"] == "no-store"
    for s in sample.secrets:
        assert s.encode() not in r.content


def test_unsupported(client):
    r = client.post("/v1/quick", files={"file": ("x.bin", bytes(range(256)) * 4, "application/octet-stream")})
    assert r.status_code == 415


def test_auto_job_download_once_then_gone(client, settings):
    sample = corpus.docx_with_split_runs()
    r = client.post("/v1/jobs", files=_files(sample, "contract.docx"))
    assert r.status_code == 202
    job = r.json()
    assert job["state"] == "ready", job
    report = client.get(f"/v1/jobs/{job['id']}/report").json()
    assert report["kind"] == "docx"
    bad = client.get(f"/v1/jobs/{job['id']}/download", params={"token": "x.1.y"})
    assert bad.status_code == 403
    out = client.get(job["download"])
    assert out.status_code == 200 and b"PK" == out.content[:2]
    assert client.get(job["download"]).status_code == 404
    assert client.get(f"/v1/jobs/{job['id']}").status_code == 404
    assert not any(Path(settings.scratch_root).iterdir())


def test_review_job_keep_one(client):
    sample = corpus.text_sample()
    job = client.post("/v1/jobs", files=_files(sample, "n.txt"), data={"mode": "review"}).json()
    assert job["state"] == "awaiting_review"
    dets = client.get(f"/v1/jobs/{job['id']}/detections").json()["detections"]
    assert dets and all("•" in d["preview"] or "X" in d["preview"] or "*" in d["preview"]
                        or len(d["preview"]) <= 24 for d in dets)
    email_idx = next(d["index"] for d in dets if d["entity"] == "email")
    job = client.post(f"/v1/jobs/{job['id']}/approve", json={"keep": [email_idx]}).json()
    assert job["state"] == "ready", job
    out = client.get(job["download"]).content
    assert corpus.EMAIL.encode() in out          # kept by the reviewer
    assert corpus.PAN.encode() not in out        # everything else still removed


def test_delete(client, settings):
    job = client.post("/v1/jobs", files=_files(corpus.csv_sample(), "a.csv"),
                      data={"mode": "review"}).json()
    assert client.delete(f"/v1/jobs/{job['id']}").status_code == 204
    assert client.get(f"/v1/jobs/{job['id']}").status_code == 404
    assert not any(Path(settings.scratch_root).iterdir())


def test_verify_endpoint(client):
    r = client.post("/v1/verify", files=_files(corpus.overlay_pdf()))
    body = r.json()
    assert r.status_code == 200 and body["leaks"] >= 1 and not body["clean"]


def test_rate_limit(settings):
    from dataclasses import replace
    c = TestClient(create_app(replace(settings, requests_per_minute=2)))
    codes = [c.post("/v1/verify", files=_files(corpus.clean_pdf())).status_code for _ in range(3)]
    assert codes[-1] == 429


def test_canary_zero_retention(client, settings, tmp_path):
    """A unique value goes in; after delivery it must exist nowhere we control."""
    canary = "CANARY-PAN ZXCVB9876Q"
    data = f"Customer PAN ZXCVB9876Q\nnote {canary}\n".encode()
    job = client.post("/v1/jobs", files={"file": ("secret-name.txt", data, "text/plain")}).json()
    client.get(job["download"])
    db = Path(settings.database_url.removeprefix("sqlite:///")).read_bytes()
    for needle in (b"ZXCVB9876Q", b"secret-name"):
        assert needle not in db
        assert needle not in _scratch_bytes(settings)


def test_streams_mode_with_worker(settings):
    r = fakeredis.FakeRedis()
    queue = StreamQueue(r)
    service = JobService(settings, JobStore(settings.database_url), Scratch(settings.scratch_root), queue)
    client = TestClient(create_app(settings, service))
    job = client.post("/v1/jobs", files=_files(corpus.pptx_sample(), "d.pptx")).json()
    assert job["state"] == "detecting"
    inline = JobService(settings, service.store, service.scratch, None)
    for d in queue.consume("w", count=5, block_ms=10):
        process(inline, queue, d, isolate=False, settings=settings)
    job = client.get(f"/v1/jobs/{job['id']}").json()
    assert job["state"] == "ready" and queue.depth() == 0


def test_metrics_and_health(client):
    assert client.get("/healthz").json() == {"ok": True}
    client.post("/v1/quick", files=_files(corpus.clean_pdf()))
    assert "unleak_quick_pdf_total 1" in client.get("/metrics").text


def test_expired_job_is_destroyed(settings):
    from dataclasses import replace
    s = replace(settings, review_ttl_s=1)
    c = TestClient(create_app(s))
    job = c.post("/v1/jobs", files=_files(corpus.csv_sample(), "a.csv"), data={"mode": "review"}).json()
    import time
    time.sleep(1.2)
    assert c.app.state.service.reap() >= 1
    assert c.get(f"/v1/jobs/{job['id']}").status_code == 404
    assert not any(Path(s.scratch_root).iterdir())


def test_isolated_stage_runs_in_a_child_without_the_job_store(settings, monkeypatch):
    """The sandboxed path: the child only sees the job folder; the parent commits."""
    monkeypatch.setenv("UNLEAK_SCRATCH_ROOT", settings.scratch_root)
    monkeypatch.setenv("UNLEAK_DATABASE_URL", "sqlite:////nonexistent/never-opened.db")  # the child must not need it
    r = fakeredis.FakeRedis()
    queue = StreamQueue(r)
    service = JobService(settings, JobStore(settings.database_url), Scratch(settings.scratch_root), queue)
    job_id = service.submit(corpus.clean_pdf().data, JobOptions())
    for _ in range(3):
        for d in queue.consume("w", count=5, block_ms=10):
            process(service, queue, d, isolate=True, settings=settings)
    job = service.store.get(job_id)
    assert job.state == "ready" and queue.depth() == 0
    assert not service.scratch.has(job_id, "input.bin")  # dropped by the apply stage


def test_review_keeps_are_applied_by_the_worker_not_the_api(client):
    sample = corpus.clean_pdf()
    job = client.post("/v1/jobs", files=_files(sample), data={"mode": "review"}).json()
    dets = client.get(f"/v1/jobs/{job['id']}/detections").json()["detections"]
    keep = [d["index"] for d in dets if d["entity"] == "email"]
    assert keep
    st = client.post(f"/v1/jobs/{job['id']}/approve", json={"keep": keep}).json()
    assert st["state"] == "ready"
    out = client.get(st["download"]).content
    import pymupdf

    text = pymupdf.open(stream=out, filetype="pdf")[0].get_text()
    assert corpus.EMAIL in text and corpus.PAN not in text


def test_isolated_stage_with_encrypted_scratch(settings, monkeypatch, tmp_path):
    """The parent hands the job's key to the child; files on disk stay encrypted."""
    monkeypatch.setenv("UNLEAK_SCRATCH_ROOT", settings.scratch_root)
    store = JobStore(settings.database_url, secret=bytes(range(32)))
    scratch = Scratch(settings.scratch_root, keys=store.key)
    queue = StreamQueue(fakeredis.FakeRedis())
    service = JobService(settings, store, scratch, queue)
    sample = corpus.clean_pdf()
    job_id = service.submit(sample.data, JobOptions())
    for _ in range(3):
        for d in queue.consume("w", count=5, block_ms=10):
            process(service, queue, d, isolate=True, settings=settings)
    assert store.get(job_id).state == "ready"
    raw = (Path(settings.scratch_root) / job_id / "output.bin").read_bytes()
    assert raw.startswith(b"ULK1") and b"%PDF" not in raw
    assert scratch.read(job_id, "output.bin").startswith(b"%PDF")


def test_an_image_job_fits_the_default_sandbox_limits(tmp_path, monkeypatch):
    """Runs the real isolated child with the default memory limit: ONNX Runtime needs far
    more address space than memory, and too low a limit fails every image job."""
    pytest.importorskip("rapidocr_onnxruntime")
    import corpus_images

    settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                        token_key="k", rate_salt="s")
    monkeypatch.setenv("UNLEAK_SCRATCH_ROOT", settings.scratch_root)
    queue = StreamQueue(fakeredis.FakeRedis())
    service = JobService(settings, JobStore(settings.database_url), Scratch(settings.scratch_root), queue)
    job_id = service.submit(corpus_images.jpeg_photo().data, JobOptions())
    for _ in range(3):
        for d in queue.consume("w", count=5, block_ms=10):
            process(service, queue, d, isolate=True, settings=settings)
    job = service.store.get(job_id)
    assert job.state == "ready", job.error or "a stage failed in the child (see its log)"

"""The nsjail sandbox: a stage runs with no network, sees only its own job, cannot
write the system, and is killed for system calls no parser needs.

Needs the nsjail binary (UNLEAK_NSJAIL or on PATH) and a kernel that lets it make
namespaces; skipped otherwise.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import fakeredis
import pytest

import corpus
from unleak.core.contracts import JobOptions, TaskMessage
from unleak.service import jail
from unleak.service.jobs import JobService
from unleak.service.queue import StreamQueue
from unleak.service.scratch import Scratch
from unleak.service.settings import Settings
from unleak.service.store import JobStore
from unleak.service.worker import process


def _usable() -> bool:
    nsjail = jail.binary()
    if not nsjail:
        return False
    probe = subprocess.run([nsjail, "--mode", "o", "--quiet", "--chroot", "/", *jail.PROC, "--", "/bin/true"],  # noqa: S603
                           capture_output=True, timeout=30, check=False)
    return probe.returncode == 0


pytestmark = pytest.mark.skipif(not _usable(), reason="nsjail not available here")


@pytest.fixture
def env(tmp_path, monkeypatch):
    settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                        token_key="k", rate_salt="s", sandbox="nsjail")
    monkeypatch.setenv("UNLEAK_SCRATCH_ROOT", settings.scratch_root)
    monkeypatch.setenv("UNLEAK_SCRATCH_SECRET", "ab" * 32)  # must not reach the jail
    store = JobStore(settings.database_url, secret=bytes(range(32)))
    scratch = Scratch(settings.scratch_root, keys=store.key)
    return settings, store, scratch


def test_a_stage_runs_in_the_jail(env):
    settings, store, scratch = env
    queue = StreamQueue(fakeredis.FakeRedis())
    service = JobService(settings, store, scratch, queue)
    job_id = service.submit(corpus.clean_pdf().data, JobOptions())
    for _ in range(3):
        for d in queue.consume("w", count=5, block_ms=10):
            process(service, queue, d, isolate=True, settings=settings)
    assert store.get(job_id).state == "ready", store.get(job_id).error
    out = scratch.read(job_id, "output.bin")
    assert out.startswith(b"%PDF") and corpus.PAN.encode() not in out


def test_a_job_looking_for_names_runs_in_the_jail(env, monkeypatch):
    """The names model loads inside the jail (it needs more address space than other stages)."""
    pytest.importorskip("gliner")
    from unleak.core.pii import names
    from unleak.formats.image.models import ModelUnavailable, model_dir

    try:
        names.fetch(download=False)
    except ModelUnavailable as exc:
        pytest.skip(str(exc))
    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(model_dir()))  # the jail's HOME is its own empty /tmp
    monkeypatch.setenv("UNLEAK_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    settings, store, scratch = env
    queue = StreamQueue(fakeredis.FakeRedis())
    service = JobService(settings, store, scratch, queue)
    job_id = service.submit(b"Letter from Ramesh Kumar Iyer to Fatima Shaikh about the lease.\n", JobOptions(use_ner=True))
    for _ in range(3):
        for d in queue.consume("w", count=5, block_ms=10):
            process(service, queue, d, isolate=True, settings=settings)
    assert store.get(job_id).state == "ready", store.get(job_id).error
    out = scratch.read(job_id, "output.bin")
    assert b"Ramesh" not in out and b"Fatima" not in out and b"lease" in out


def _probe(env, code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in the jail exactly as a stage would be run (same mounts, limits, filter)."""
    settings, store, scratch = env
    mine, other = store.create("pdf", "auto", 1), store.create("pdf", "auto", 1)
    for j in (mine, other):
        scratch.create(j.id)
        scratch.write(j.id, "input.bin", b"secret")
    task = TaskMessage(job_id=mine.id, stage="detect")
    cmd = jail.command(task, settings, 1024, 30, 30, 1)
    cmd = cmd[:cmd.index("--") + 1] + [sys.executable, "-c", textwrap.dedent(code)]
    return subprocess.run(cmd, capture_output=True, timeout=60, check=False,  # noqa: S603
                          env={"OTHER_JOB": other.id, "MY_JOB": mine.id, "ROOT": settings.scratch_root,
                               "DB": settings.database_url.removeprefix("sqlite:///"),
                               "PATH": "/usr/bin:/bin"})


def test_no_network_only_its_own_job_and_a_read_only_system(env):
    result = _probe(env, """
        import json, os, socket
        report = {}
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=3); report["network"] = True
        except OSError:
            report["network"] = False
        report["jobs_visible"] = sorted(os.listdir(os.environ.get("UNLEAK_SCRATCH_ROOT")))
        try:
            open("/etc/unleak-probe", "w"); report["system_writable"] = True
        except OSError:
            report["system_writable"] = False
        report["secret_in_env"] = "UNLEAK_SCRATCH_SECRET" in os.environ
        print(json.dumps(report))
    """)
    assert result.returncode == 0, result.stderr.decode()[-500:]
    report = json.loads(result.stdout.decode().strip().splitlines()[-1])
    assert report["network"] is False
    assert len(report["jobs_visible"]) == 1  # its own folder; the other job is not there
    assert report["system_writable"] is False
    assert report["secret_in_env"] is False


def test_the_job_database_is_hidden(env):
    settings, _, _ = env
    db = Path(settings.database_url.removeprefix("sqlite:///"))
    assert db.exists()
    result = _probe(env, f"""
        import os
        print("db visible" if os.path.exists({str(db)!r}) else "db hidden")
    """)
    # The test database sits next to the scratch folder under /tmp, which the jail replaces.
    assert b"db hidden" in result.stdout, result.stderr.decode()[-300:]


def test_no_other_process_is_visible_and_onnx_runtime_still_runs(env):
    """/proc is empty but for the CPU description: nothing of the worker or of other jobs."""
    pytest.importorskip("onnxruntime")
    from unleak.formats.image.models import ModelUnavailable, ensure

    try:
        model = ensure("plates")
    except ModelUnavailable as exc:
        pytest.skip(str(exc))
    result = _probe(env, f"""
        import json, os
        import numpy as np
        import onnxruntime as ort
        s = ort.InferenceSession({str(model)!r}, providers=["CPUExecutionProvider"])
        i = s.get_inputs()[0]
        s.run(None, {{i.name: np.zeros((1, 3, 640, 640), np.float32)}})
        print(json.dumps(sorted(os.listdir("/proc"))))
    """)
    assert result.returncode == 0, result.stderr.decode()[-500:]
    assert json.loads(result.stdout.decode().strip().splitlines()[-1]) == ["cpuinfo"]


def test_forbidden_system_calls_kill_the_stage(env):
    result = _probe(env, """
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.ptrace(0, 0, 0, 0)   # PTRACE_TRACEME: never needed by a parser
        print("survived")
    """)
    assert b"survived" not in result.stdout
    assert result.returncode != 0


def test_wall_time_limit(env):
    settings, store, scratch = env
    job = store.create("pdf", "auto", 1)
    scratch.create(job.id)
    cmd = jail.command(TaskMessage(job_id=job.id, stage="detect"), settings, 1024, 30, 2, 1)
    cmd = cmd[:cmd.index("--") + 1] + [sys.executable, "-c", "import time; time.sleep(30)"]
    result = subprocess.run(cmd, capture_output=True, timeout=60, check=False)  # noqa: S603
    assert result.returncode != 0


@pytest.mark.skipif(os.geteuid() != 0, reason="needs root to hand the job folder to another user")
def test_the_stage_never_runs_as_root_outside(tmp_path):
    """The worker runs nsjail as root; the stage must map to the job folder's owner
    outside the jail, not to root (nsjail's default for a bare --user). Laid out as in
    production: a scratch area owned by an ordinary user, under a folder anyone can pass."""
    import shutil
    import tempfile

    base = Path(tempfile.mkdtemp(dir="/var/tmp"))  # noqa: S108 - a throwaway folder for this test
    try:
        os.chmod(base, 0o755)  # noqa: S103 - must be passable by the unprivileged stage user, as /scratch's parent is
        settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(base / "scratch"),
                            sandbox="nsjail")
        store = JobStore(settings.database_url)
        scratch = Scratch(settings.scratch_root)
        job = store.create("pdf", "auto", 1)
        folder = scratch.create(job.id)
        for path in (base / "scratch", folder):
            os.chown(path, 65534, 65534)
        cmd = jail.command(TaskMessage(job_id=job.id, stage="detect"), settings, 1024, 30, 30, 1)
        # What the stage writes shows, outside, who it really is (its /proc is not there to ask).
        cmd = cmd[:cmd.index("--") + 1] + ["/bin/sh", "-c", f"id -u; touch {folder}/made-by-stage"]
        # This machine's Python may sit in a folder only root can enter; the shell needs none of it.
        i = 0
        while "--bindmount_ro" in cmd[i:]:
            i = cmd.index("--bindmount_ro", i)
            if cmd[i + 1].startswith("/proc/"):
                i += 2
            else:
                del cmd[i:i + 2]
        result = subprocess.run(cmd, capture_output=True, timeout=60, check=False)  # noqa: S603
        assert result.returncode == 0, result.stderr.decode()[-400:]
        assert result.stdout.decode().split() == ["65534"]
        made = (folder / "made-by-stage").stat()
        assert (made.st_uid, made.st_gid) == (65534, 65534)
        assert b"root-level access" not in result.stderr
    finally:
        shutil.rmtree(base, ignore_errors=True)

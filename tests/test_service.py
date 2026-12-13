import logging
import time
from datetime import date

import fakeredis
import pytest

from unleak.core.contracts import TaskMessage
from unleak.service.queue import DEAD, StreamQueue
from unleak.service.scratch import Scratch
from unleak.service.security import (
    BadToken,
    RateLimiter,
    ScrubbingFilter,
    check_token,
    ip_key,
    sign_token,
)
from unleak.service.store import IllegalTransition, JobStore, StaleState, State


@pytest.fixture
def store(tmp_path):
    return JobStore(f"sqlite:///{tmp_path}/jobs.db")


def test_state_machine_happy_path(store):
    job = store.create("pdf", "auto", 10)
    for st in (State.DETECTING, State.PLANNED, State.APPLYING, State.READY, State.DELIVERED,
               State.DESTROYED):
        job = store.transition(job.id, st)
    assert job.state == "destroyed" and job.version == 6


def test_illegal_transition(store):
    job = store.create("pdf", "auto", 10)
    with pytest.raises(IllegalTransition):
        store.transition(job.id, State.READY)


def test_optimistic_lock(store, monkeypatch):
    job = store.create("pdf", "auto", 10)
    real_get = store.get
    stale = real_get(job.id)
    store.transition(job.id, State.DETECTING)
    monkeypatch.setattr(store, "get", lambda _id: stale)  # a second process holding an old read
    with pytest.raises(StaleState):
        store.transition(job.id, State.DETECTING)


def test_expiry(store):
    job = store.create("pdf", "auto", 10)
    store.transition(job.id, State.DETECTING, ttl_s=1)
    assert store.expired(now=None) == []
    from datetime import datetime, timedelta, timezone
    later = datetime.now(timezone.utc) + timedelta(seconds=5)
    assert [j.id for j in store.expired(now=later)] == [job.id]


def test_no_file_names_in_schema(store):
    from unleak.service.store import Job
    names = {c.name for c in Job.__table__.columns}
    assert not {"filename", "name", "ip", "path"} & names


def test_scratch_atomic_and_destroy(tmp_path):
    s = Scratch(tmp_path / "scratch")
    s.create("job1")
    s.write("job1", "a.bin", b"x" * 10)
    assert s.read("job1", "a.bin") == b"x" * 10
    assert not list((tmp_path / "scratch" / "job1").glob("*.part"))
    s.destroy("job1")
    assert not s.exists("job1")
    with pytest.raises(ValueError):
        s.create("../escape")


def test_tokens():
    exp = int(time.time()) + 60
    tok = sign_token("k", "job", exp)
    check_token("k", tok, "job")
    for bad in (tok[:-2] + "aa", tok.replace("job", "jab", 1)):
        with pytest.raises(BadToken):
            check_token("k", bad, "job")
    with pytest.raises(BadToken):
        check_token("k", sign_token("k", "job", int(time.time()) - 1), "job")
    with pytest.raises(BadToken):
        check_token("other", tok, "job")


def test_ip_key_rotates_daily_and_hides_address():
    a = ip_key("203.0.113.9", "salt", date(2026, 12, 8))
    assert a != ip_key("203.0.113.9", "salt", date(2026, 12, 9))
    assert "203" not in a


def test_rate_limiter():
    rl = RateLimiter(2)
    assert rl.allow("k", 0) and rl.allow("k", 1) and not rl.allow("k", 2)
    assert rl.allow("k", 61)


def test_log_scrubbing():
    rec = logging.LogRecord("unleak", logging.INFO, __file__, 1,
                            "user sent PAN %s phone %s", ("ABCPE1234F", "+91 98765 43210"), None)
    rec.filename_extra = "x"
    rec.filename = "aadhaar_scan.pdf"
    ScrubbingFilter().filter(rec)
    msg = rec.getMessage()
    assert "ABCPE1234F" not in msg and "98765" not in msg and "<pan>" in msg
    assert rec.filename == "[dropped]"


def test_queue_ack_reclaim_and_dead_letter():
    r = fakeredis.FakeRedis()
    q = StreamQueue(r, max_deliveries=2)
    q.publish(TaskMessage(job_id="j1", stage="detect"))
    got = q.consume("w1", block_ms=10)
    assert len(got) == 1 and got[0].task.job_id == "j1"
    # w1 dies without acking; w2 reclaims it.
    again = q.reclaim("w2", min_idle_ms=0)
    assert len(again) == 1 and again[0].deliveries == 2
    assert q.exhausted(again[0])
    q.dead_letter(again[0], "boom")
    assert r.xlen(DEAD) == 1
    assert q.reclaim("w3", min_idle_ms=0) == []


def test_queue_ack_removes():
    r = fakeredis.FakeRedis()
    q = StreamQueue(r)
    q.publish(TaskMessage(job_id="j2", stage="apply"))
    d = q.consume("w", block_ms=10)[0]
    q.ack(d)
    assert q.depth() == 0 and q.reclaim("w", min_idle_ms=0) == []


# ---- encrypted scratch ------------------------------------------------------------------

@pytest.fixture
def encrypted(tmp_path):
    from unleak.service.scratch import Scratch

    store = JobStore(f"sqlite:///{tmp_path}/jobs.db", secret=bytes(range(32)))
    return store, Scratch(tmp_path / "scratch", keys=store.key)


def test_scratch_files_are_encrypted_per_job(encrypted, tmp_path):
    store, scratch = encrypted
    job = store.create("pdf", "auto", 10)
    scratch.create(job.id)
    secret = b"%PDF-1.7 Aadhaar 2345 6789 0124"
    scratch.write(job.id, "input.bin", secret)
    raw = (tmp_path / "scratch" / job.id / "input.bin").read_bytes()
    assert raw.startswith(b"ULK1") and b"Aadhaar" not in raw and b"2345" not in raw
    assert scratch.read(job.id, "input.bin") == secret
    other = store.create("pdf", "auto", 10)
    assert store.key(job.id) != store.key(other.id)


def test_a_file_cannot_be_moved_to_another_name_or_job(encrypted, tmp_path):
    store, scratch = encrypted
    a, b = store.create("pdf", "auto", 1), store.create("pdf", "auto", 1)
    for j in (a, b):
        scratch.create(j.id)
    scratch.write(a.id, "input.bin", b"one")
    root = tmp_path / "scratch"
    (root / a.id / "output.bin").write_bytes((root / a.id / "input.bin").read_bytes())
    (root / b.id / "input.bin").write_bytes((root / a.id / "input.bin").read_bytes())
    from cryptography.exceptions import InvalidTag

    with pytest.raises(InvalidTag):
        scratch.read(a.id, "output.bin")
    with pytest.raises(InvalidTag):
        scratch.read(b.id, "input.bin")


def test_destroy_forgets_the_key_so_leftovers_are_unreadable(encrypted, tmp_path, monkeypatch):
    from unleak.service.jobs import JobService
    from unleak.service.scratch import KeyGone
    from unleak.service.settings import Settings

    store, scratch = encrypted
    service = JobService(Settings(), store, scratch)
    job = store.create("pdf", "auto", 1)
    scratch.create(job.id)
    scratch.write(job.id, "input.bin", b"secret")
    leftover = (tmp_path / "scratch" / job.id / "input.bin").read_bytes()
    monkeypatch.setattr(scratch, "destroy", lambda job_id: None)  # as if the delete failed (a crash)
    service.destroy(job.id)
    assert store.key(job.id) is None
    with pytest.raises(KeyGone):
        scratch.read(job.id, "input.bin")
    assert (tmp_path / "scratch" / job.id / "input.bin").read_bytes() == leftover  # still there, unreadable


def test_the_key_is_wrapped_and_needs_the_server_secret(encrypted, tmp_path):
    store, _ = encrypted
    job = store.create("pdf", "auto", 1)
    assert store.key(job.id) not in (store.get(job.id).scratch_key or b"")
    stranger = JobStore(f"sqlite:///{tmp_path}/jobs.db", secret=bytes(32))
    from cryptography.exceptions import InvalidTag

    with pytest.raises(InvalidTag):
        stranger.key(job.id)


def test_old_databases_gain_the_key_column(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE jobs (id VARCHAR(36) PRIMARY KEY, state VARCHAR(24), kind VARCHAR(12), "
                "mode VARCHAR(12), size_bytes INTEGER, attempt INTEGER, version INTEGER, error VARCHAR(200), "
                "created_at DATETIME, updated_at DATETIME, expires_at DATETIME)")
    con.commit()
    con.close()
    store = JobStore(f"sqlite:///{db}")
    job = store.create("pdf", "auto", 1)
    assert store.key(job.id) is not None


def test_shared_services_need_a_scratch_secret(tmp_path):
    from unleak.service.app_state import build_service
    from unleak.service.settings import Settings

    settings = Settings(database_url=f"sqlite:///{tmp_path}/j.db", scratch_root=str(tmp_path / "s"),
                        execution="streams", scratch_secret="")
    with pytest.raises(ValueError, match="UNLEAK_SCRATCH_SECRET"):
        build_service(settings)

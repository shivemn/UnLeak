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

"""Job records and the state machine. PostgreSQL in production, SQLite in tests.

Only metadata is stored: never file names, file content, detections or IPs.
Every state change is one guarded UPDATE, so two processes can never move the
same job at once (optimistic locking on ``version``).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from enum import Enum

from sqlalchemy import DateTime, Integer, String, create_engine, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class State(str, Enum):
    RECEIVED = "received"
    DETECTING = "detecting"
    PLANNED = "planned"
    AWAITING_REVIEW = "awaiting_review"
    APPLYING = "applying"
    READY = "ready"
    DELIVERED = "delivered"
    FAILED = "failed"
    EXPIRED = "expired"
    DESTROYED = "destroyed"


TRANSITIONS: dict[State, frozenset[State]] = {
    State.RECEIVED: frozenset({State.DETECTING, State.FAILED, State.EXPIRED}),
    State.DETECTING: frozenset({State.PLANNED, State.FAILED, State.EXPIRED}),
    State.PLANNED: frozenset({State.AWAITING_REVIEW, State.APPLYING, State.FAILED}),
    State.AWAITING_REVIEW: frozenset({State.APPLYING, State.EXPIRED, State.FAILED}),
    State.APPLYING: frozenset({State.READY, State.FAILED, State.EXPIRED}),
    State.READY: frozenset({State.DELIVERED, State.EXPIRED}),
    State.DELIVERED: frozenset({State.DESTROYED}),
    State.FAILED: frozenset({State.DESTROYED}),
    State.EXPIRED: frozenset({State.DESTROYED}),
    State.DESTROYED: frozenset(),
}

TERMINAL = {State.DESTROYED}
LIVE_WORK = {State.DETECTING, State.APPLYING}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    state: Mapped[str] = mapped_column(String(24), index=True)
    kind: Mapped[str] = mapped_column(String(12), default="unknown")
    mode: Mapped[str] = mapped_column(String(12), default="auto")
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    attempt: Mapped[int] = mapped_column(Integer, default=0)
    version: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class IllegalTransition(RuntimeError):
    pass


class StaleState(RuntimeError):
    """Someone else moved the job first."""


class JobStore:
    def __init__(self, url: str):
        kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
        self.engine: Engine = create_engine(url, future=True, pool_pre_ping=True, **kwargs)
        Base.metadata.create_all(self.engine)

    def create(self, kind: str, mode: str, size: int) -> Job:
        job = Job(id=str(uuid.uuid4()), state=State.RECEIVED.value, kind=kind, mode=mode,
                  size_bytes=size)
        with Session(self.engine) as s:
            s.add(job)
            s.commit()
            s.refresh(job)
            s.expunge(job)
        return job

    def get(self, job_id: str) -> Job | None:
        with Session(self.engine) as s:
            job = s.get(Job, job_id)
            if job is not None:
                s.expunge(job)
            return job

    def transition(self, job_id: str, to: State, *, error: str = "", ttl_s: int | None = None,
                   bump_attempt: bool = False) -> Job:
        current = self.get(job_id)
        if current is None:
            raise KeyError(job_id)
        frm = State(current.state)
        if to not in TRANSITIONS[frm]:
            raise IllegalTransition(f"{frm.value} -> {to.value}")
        values = {
            "state": to.value,
            "version": current.version + 1,
            "updated_at": utcnow(),
            "error": error[:200],
            "expires_at": utcnow() + timedelta(seconds=ttl_s) if ttl_s else None,
        }
        if bump_attempt:
            values["attempt"] = current.attempt + 1
        with Session(self.engine) as s:
            result = s.execute(
                update(Job)
                .where(Job.id == job_id, Job.version == current.version)
                .values(**values)
            )
            s.commit()
            if result.rowcount != 1:
                raise StaleState(job_id)
        updated = self.get(job_id)
        assert updated is not None
        return updated

    def set_kind(self, job_id: str, kind: str) -> None:
        with Session(self.engine) as s:
            s.execute(update(Job).where(Job.id == job_id).values(kind=kind))
            s.commit()

    def in_state(self, *states: State) -> list[Job]:
        with Session(self.engine) as s:
            rows = s.scalars(select(Job).where(Job.state.in_([st.value for st in states]))).all()
            for r in rows:
                s.expunge(r)
            return list(rows)

    def expired(self, now: datetime | None = None) -> list[Job]:
        now = now or utcnow()
        live = [st.value for st in State if st not in TERMINAL]
        with Session(self.engine) as s:
            rows = s.scalars(select(Job).where(Job.state.in_(live), Job.expires_at.is_not(None))).all()
            out = []
            for r in rows:
                exp = r.expires_at if r.expires_at.tzinfo else r.expires_at.replace(tzinfo=timezone.utc)
                if exp <= now:
                    s.expunge(r)
                    out.append(r)
            return out

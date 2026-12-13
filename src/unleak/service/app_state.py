"""Wiring: builds the job service from settings."""

from __future__ import annotations

from unleak.service.jobs import JobService
from unleak.service.scratch import FscryptHook, Scratch
from unleak.service.settings import Settings
from unleak.service.store import JobStore


def build_redis(settings: Settings):
    import redis

    return redis.Redis.from_url(settings.redis_url)


def build_keyring(settings: Settings):
    import logging
    import secrets

    from unleak.trace.keys import load_keyring

    if not settings.trace_secret:
        logging.getLogger("unleak").warning(
            "UNLEAK_TRACE_SECRET is not set: using a temporary Trace key; marks made now will not "
            "decode after a restart")
    return load_keyring(settings.trace_secret or secrets.token_hex(32), settings.trace_previous)


def build_scratch(settings: Settings) -> Scratch:
    return Scratch(settings.scratch_root, FscryptHook() if settings.use_fscrypt else None)


def build_service(settings: Settings | None = None, inline: bool | None = None) -> JobService:
    settings = settings or Settings()
    queue = None
    if not (inline if inline is not None else settings.execution == "inline"):
        from unleak.service.queue import StreamQueue

        queue = StreamQueue(build_redis(settings), max_deliveries=settings.max_attempts)
    return JobService(settings, JobStore(settings.database_url), build_scratch(settings), queue,
                      build_keyring(settings))

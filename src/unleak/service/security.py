"""Download tokens, privacy-preserving rate limiting and log scrubbing."""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import threading
import time
from collections import deque
from datetime import date


class BadToken(ValueError):
    pass


def sign_token(key: str, job_id: str, expires_at: int) -> str:
    """Short-lived link to one job's output: job id, expiry and an HMAC over both."""
    body = f"{job_id}.{expires_at}"
    mac = hmac.new(key.encode(), body.encode(), hashlib.sha256).digest()[:16]
    return f"{body}.{base64.urlsafe_b64encode(mac).decode().rstrip('=')}"


def check_token(key: str, token: str, job_id: str, now: float | None = None) -> None:
    try:
        tok_job, exp, _ = token.rsplit(".", 2)
        expires_at = int(exp)
    except ValueError as exc:
        raise BadToken("malformed") from exc
    expected = sign_token(key, tok_job, expires_at)
    if not hmac.compare_digest(expected, token):
        raise BadToken("signature")
    if tok_job != job_id:
        raise BadToken("wrong job")
    if (time.time() if now is None else now) > expires_at:
        raise BadToken("expired")


def ip_key(ip: str, salt: str, day: date | None = None) -> str:
    """Rate-limit key. The salt rotates daily, so keys cannot be linked across days
    and the raw address is never stored or logged."""
    day = day or date.today()
    return hashlib.sha256(f"{salt}|{day.isoformat()}|{ip}".encode()).hexdigest()[:24]


class RateLimiter:
    """Sliding one-minute window per key, in memory (one gateway process)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= now - 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            if len(self._hits) > 100_000:  # bound memory under a flood of distinct keys
                self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > now - 60}
            return True


_FORBIDDEN_EXTRAS = ("filename", "file_name", "path", "ip", "remote_addr", "content")


class ScrubbingFilter(logging.Filter):
    """Masks personal data in log lines and drops fields that could name a file or person."""

    def filter(self, record: logging.LogRecord) -> bool:
        from unleak.core.pii.recognisers import find_all

        for attr in _FORBIDDEN_EXTRAS:
            if hasattr(record, attr):
                setattr(record, attr, "[dropped]")
        msg = record.getMessage()
        matches = find_all(msg, None, min_confidence=0.3)
        for m in sorted(matches, key=lambda m: -m.start):
            msg = msg[: m.start] + f"<{m.entity.value}>" + msg[m.end :]
        record.msg, record.args = msg, None
        return True


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.addFilter(ScrubbingFilter())
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger("unleak")
    root.handlers[:] = [handler]
    root.setLevel(level)
    root.propagate = False

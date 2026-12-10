"""Trace keys: one 32-byte master secret per deployment, from which everything
else is derived (spreading sequence, MAC key, receipt-signing key).

Server: UNLEAK_TRACE_SECRET (hex). After rotation, old secrets go in
UNLEAK_TRACE_PREVIOUS_SECRETS (comma-separated hex) so old marks still decode.
CLI: a secret is created on first use in ~/.config/unleak/trace-secret (0600);
marks made with it can only be read with it.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519


def _derive(secret: bytes, label: str, n: int = 32) -> bytes:
    return hmac.new(secret, b"unleak-trace-kdf-v1:" + label.encode(), hashlib.sha256).digest()[:n]


@dataclass(frozen=True)
class TraceKeys:
    secret: bytes

    @cached_property
    def spread_key(self) -> bytes:
        return _derive(self.secret, "spread")

    @cached_property
    def mac_key(self) -> bytes:
        return _derive(self.secret, "mac")

    @cached_property
    def signing_key(self) -> ed25519.Ed25519PrivateKey:
        return ed25519.Ed25519PrivateKey.from_private_bytes(_derive(self.secret, "sign"))

    @cached_property
    def public_key_raw(self) -> bytes:
        return self.signing_key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    @cached_property
    def key_id(self) -> str:
        """Public fingerprint, printed on receipts and evidence."""
        return hashlib.sha256(self.public_key_raw).hexdigest()[:16]


@dataclass(frozen=True)
class Keyring:
    current: TraceKeys
    previous: tuple[TraceKeys, ...] = ()

    def all(self) -> tuple[TraceKeys, ...]:
        return (self.current, *self.previous)

    def by_public_key(self, raw: bytes) -> TraceKeys | None:
        return next((k for k in self.all() if hmac.compare_digest(k.public_key_raw, raw)), None)


def _from_hex(value: str) -> bytes:
    raw = bytes.fromhex(value.strip())
    if len(raw) < 32:
        raise ValueError("trace secret must be at least 32 bytes (64 hex characters)")
    return raw


def local_secret_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "unleak" / "trace-secret"


def load_keyring(secret_hex: str | None = None, previous_hex: str | None = None) -> Keyring:
    secret_hex = secret_hex or os.environ.get("UNLEAK_TRACE_SECRET")
    previous_hex = previous_hex if previous_hex is not None else os.environ.get("UNLEAK_TRACE_PREVIOUS_SECRETS", "")
    if secret_hex:
        current = TraceKeys(_from_hex(secret_hex))
    else:
        path = local_secret_path()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_hex(32))
        current = TraceKeys(_from_hex(path.read_text()))
    previous = tuple(TraceKeys(_from_hex(h)) for h in previous_hex.split(",") if h.strip())
    return Keyring(current, previous)

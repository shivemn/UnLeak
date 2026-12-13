"""Per-job scratch space. The only place file bytes ever touch a disk.

In production the root is a tmpfs mount with swap off, so bytes never reach
persistent storage. On top of that every file is encrypted (AES-256-GCM) with a
key of its own job's, bound to the job and the file's name; the key lives in the
job record and is forgotten when the job is destroyed, so a file a crash leaves
behind is unreadable even before the reaper removes it. Secrets (the original
values found by Detect) are never written here.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

MAGIC = b"ULK1"


class KeyGone(RuntimeError):
    """The job's key has been forgotten (or never existed): its files cannot be read."""


class Scratch:
    def __init__(self, root: str | Path, keys: Callable[[str], bytes | None] | None = None):
        """``keys(job_id)`` gives the job's 32-byte key; without it files are written
        as they are (local tools and tests)."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.keys = keys

    def _key(self, job_id: str) -> bytes | None:
        if self.keys is None:
            return None
        key = self.keys(job_id)
        if key is None:
            raise KeyGone(job_id)
        return key

    def _seal(self, job_id: str, name: str, data: bytes) -> bytes:
        key = self._key(job_id)
        if key is None:
            return data
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = os.urandom(12)
        return MAGIC + nonce + AESGCM(key).encrypt(nonce, data, f"{job_id}/{name}".encode())

    def _open(self, job_id: str, name: str, blob: bytes) -> bytes:
        key = self._key(job_id)
        if key is None:
            return blob
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if not blob.startswith(MAGIC):
            raise ValueError(f"{name} is not encrypted with this job's key")
        return AESGCM(key).decrypt(blob[4:16], blob[16:], f"{job_id}/{name}".encode())

    def _dir(self, job_id: str) -> Path:
        if not job_id or "/" in job_id or ".." in job_id:
            raise ValueError("bad job id")
        return self.root / job_id

    def create(self, job_id: str) -> Path:
        d = self._dir(job_id)
        d.mkdir(mode=0o700)
        return d

    def exists(self, job_id: str) -> bool:
        return self._dir(job_id).exists()

    def write(self, job_id: str, name: str, data: bytes) -> None:
        path = self._dir(job_id) / name
        tmp = path.with_suffix(path.suffix + ".part")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(self._seal(job_id, name, data))
        os.replace(tmp, path)  # stage outputs are all-or-nothing, so retries are idempotent

    def read(self, job_id: str, name: str) -> bytes:
        return self._open(job_id, name, (self._dir(job_id) / name).read_bytes())

    def remove(self, job_id: str, name: str) -> None:
        (self._dir(job_id) / name).unlink(missing_ok=True)

    def has(self, job_id: str, name: str) -> bool:
        return (self._dir(job_id) / name).exists()

    def write_json(self, job_id: str, name: str, obj) -> None:
        self.write(job_id, name, json.dumps(obj, separators=(",", ":")).encode())

    def read_json(self, job_id: str, name: str):
        return json.loads(self.read(job_id, name))

    def destroy(self, job_id: str) -> None:
        d = self._dir(job_id)
        if not d.exists():
            return
        shutil.rmtree(d, ignore_errors=True)

    def orphans(self, known: set[str], older_than_s: float = 3600) -> list[str]:
        """Directories with no live job record: left by a crash. The reaper removes them."""
        cutoff = time.time() - older_than_s
        return [p.name for p in self.root.iterdir()
                if p.is_dir() and p.name not in known and p.stat().st_mtime < cutoff]

    def usage_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

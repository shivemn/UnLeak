"""Per-job scratch space. The only place file bytes ever touch a disk.

In production the root is a tmpfs mount with swap off, so bytes never reach
persistent storage. Large jobs can use an fscrypt-encrypted directory whose key
is dropped from the kernel keyring on destroy, which makes leftovers unreadable.
Secrets (the original values found by Detect) are never written here.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Protocol


class EncryptionHook(Protocol):
    def setup(self, path: Path) -> None: ...
    def destroy(self, path: Path) -> None: ...


class NoEncryption:
    def setup(self, path: Path) -> None:
        return None

    def destroy(self, path: Path) -> None:
        return None


class FscryptHook:
    """Wraps the fscrypt CLI. Needs a filesystem with encryption enabled."""

    def setup(self, path: Path) -> None:
        subprocess.run(["fscrypt", "encrypt", str(path), "--source=raw_key", "--quiet"],  # noqa: S603,S607
                       check=True, capture_output=True, timeout=10)

    def destroy(self, path: Path) -> None:
        subprocess.run(["fscrypt", "lock", str(path), "--drop-caches=false"],  # noqa: S603,S607
                       check=False, capture_output=True, timeout=10)


class Scratch:
    def __init__(self, root: str | Path, hook: EncryptionHook | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.hook = hook or NoEncryption()

    def _dir(self, job_id: str) -> Path:
        if not job_id or "/" in job_id or ".." in job_id:
            raise ValueError("bad job id")
        return self.root / job_id

    def create(self, job_id: str) -> Path:
        d = self._dir(job_id)
        d.mkdir(mode=0o700)
        self.hook.setup(d)
        return d

    def exists(self, job_id: str) -> bool:
        return self._dir(job_id).exists()

    def write(self, job_id: str, name: str, data: bytes) -> None:
        path = self._dir(job_id) / name
        tmp = path.with_suffix(path.suffix + ".part")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)  # stage outputs are all-or-nothing, so retries are idempotent

    def read(self, job_id: str, name: str) -> bytes:
        return (self._dir(job_id) / name).read_bytes()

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
        self.hook.destroy(d)
        shutil.rmtree(d, ignore_errors=True)

    def orphans(self, known: set[str], older_than_s: float = 3600) -> list[str]:
        """Directories with no live job record: left by a crash. The reaper removes them."""
        cutoff = time.time() - older_than_s
        return [p.name for p in self.root.iterdir()
                if p.is_dir() and p.name not in known and p.stat().st_mtime < cutoff]

    def usage_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())

"""Model files: downloaded once, pinned by SHA-256, loaded lazily per process.

Nothing is fetched while a job runs if the cache is warm; the container image
fetches every model at build time (``unleak models``).
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from unleak.core.guard import ServerProblem


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    sha256: str  # empty: not pinned yet; the first download's hash is recorded and enforced after
    licence: str


MODELS: dict[str, ModelFile] = {
    "yunet": ModelFile(
        "face_detection_yunet_2023mar.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "MIT",
    ),
    "plates": ModelFile(
        "yolo-v9-t-640-license-plates-end2end.onnx",
        "https://github.com/ankandrew/open-image-models/releases/download/assets/"
        "yolo-v9-t-640-license-plates-end2end.onnx",
        "c3c1026ca7d0585dd88084d68182dd897113712fa734ae1557ca70174440c076",
        "MIT (open-image-models); YOLOv9 lineage GPL-3.0",
    ),
}


DOWNLOAD_ATTEMPTS = 4


class ModelUnavailable(ServerProblem):
    """A model file is missing and could not be downloaded."""


def model_dir() -> Path:
    root = os.environ.get("UNLEAK_MODEL_DIR") or Path.home() / ".cache" / "unleak" / "models"
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_lock = threading.RLock()  # get() may call ensure() while holding it


def _expected(spec: ModelFile, path: Path) -> str | None:
    if spec.sha256:
        return spec.sha256
    pin = path.with_name(path.name + ".sha256")
    return pin.read_text().strip() if pin.exists() else None


def ensure(key: str, download: bool = True, spec: ModelFile | None = None) -> Path:
    """Path to a verified model file, downloading it if allowed and missing."""
    spec = spec or MODELS[key]
    path = model_dir() / spec.name
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        expected = _expected(spec, path)
        if path.exists() and expected and _sha256(path) == expected:
            return path
        if not download or os.environ.get("UNLEAK_OFFLINE") == "1":
            raise ModelUnavailable(f"{key} model missing; run `unleak models`")
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")  # several processes may fetch at once
        for attempt in range(DOWNLOAD_ATTEMPTS):
            try:
                with urllib.request.urlopen(spec.url, timeout=60) as resp, tmp.open("wb") as out:  # noqa: S310 - fixed https URLs
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
                break
            except OSError as exc:  # a dropped connection or a DNS hiccup: try again, then give up
                tmp.unlink(missing_ok=True)
                if attempt == DOWNLOAD_ATTEMPTS - 1:
                    raise ModelUnavailable(f"could not download the {key} model: {exc}") from exc
                time.sleep(2 ** attempt)
        got = _sha256(tmp)
        if expected and got != expected:
            tmp.unlink(missing_ok=True)
            raise ModelUnavailable(f"{key} model failed its checksum; refusing to use it")
        os.replace(tmp, path)
        if not expected:  # trust on first use: later loads must match this download
            path.with_name(path.name + ".sha256").write_text(got + "\n")
        return path


def fetch_all() -> dict[str, Path]:
    return {key: ensure(key) for key in MODELS}


_cache: dict[str, object] = {}


def get(key: str, factory):
    """Process-wide singleton: models load once per worker, not per job."""
    with _lock:
        if key not in _cache:
            _cache[key] = factory()
        return _cache[key]

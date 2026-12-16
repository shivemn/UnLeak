"""Indian number plates: Unleak's own small YOLO detector, run with ONNX Runtime.

The open model ``detect.plates`` has always used (open-image-models) was trained on
plates from elsewhere. Measured on synthetic Indian plates (``scripts/plate_eval.py``)
it found about a third: green electric-vehicle plates, two-line two-wheeler plates
and small, distant plates least often. This model is trained only on synthetic Indian
plates (``unleak.training.plates`` and ``notebooks/plate_train_kaggle.ipynb``), and
runs beside the open one: a plate either finds is redacted.

Published as a GitHub release and pinned by SHA-256 like every other model;
``unleak models --plates`` fetches it, and until one is published only the open model
runs. An operator can point ``UNLEAK_PLATE_MODEL`` at a model file of their own (an
ONNX export of a one-class Ultralytics detector).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from unleak.core.contracts import EntityType
from unleak.formats.image import models
from unleak.formats.image.detect import Found, _box

SPEC = models.ModelFile(
    "unleak-plates-v1.onnx",
    "https://github.com/shivemn/UnLeak/releases/download/plates-v1/unleak-plates-v1.onnx",
    "",  # pinned once the trained model is published
    "AGPL-3.0 (Unleak; trained with Ultralytics YOLO on synthetic data)",
)
MIN_SCORE = 0.35  # as the open plate model: a plate missed is a plate left in

_verified: dict[tuple, Path] = {}


def _path(download: bool = False) -> Path | None:
    own = os.environ.get("UNLEAK_PLATE_MODEL")
    if own:
        return Path(own) if Path(own).is_file() else None
    if not SPEC.sha256:
        return None
    key = (SPEC.sha256, str(models.model_dir()))
    if key in _verified and _verified[key].is_file():
        return _verified[key]
    try:
        _verified[key] = models.ensure("plates-own", download=download, spec=SPEC)
    except models.ModelUnavailable:
        return None
    return _verified[key]


def fetch() -> Path:
    """For ``unleak models``: download and verify the published model."""
    if not SPEC.sha256:
        raise models.ModelUnavailable("Unleak's own plate model has not been published yet")
    return models.ensure("plates-own", spec=SPEC)


def available() -> bool:
    return _path() is not None


def plates(img: np.ndarray) -> list[Found]:
    """Plates in an RGB picture, in its own pixels; empty without the model."""
    from unleak.formats.image.signature import _letterbox, _Session, decode

    path = _path()
    if path is None:
        return []
    session = models.get(f"plates-own:{path}", lambda: _Session(path))
    canvas, s, px, py = _letterbox(img, session.side)
    x = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    boxes, scores = decode(session.session.run(None, {session.name: x})[0], MIN_SCORE)
    h, w = img.shape[:2]
    out = []
    for (x0, y0, x1, y1), score in zip(boxes, scores, strict=True):
        out.append(Found(EntityType.PLATE,
                         _box((x0 - px) / s, (y0 - py) / s, (x1 - px) / s, (y1 - py) / s, 1.0, 0.12, w, h),
                         round(float(score), 3), "unleak-plates", "plate"))
    return out

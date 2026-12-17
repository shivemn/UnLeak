"""Indian number plates: Unleak's own small YOLO detector, run with ONNX Runtime.

The open model ``detect.plates`` has always used (open-image-models) was trained on
plates from elsewhere. Measured on synthetic Indian plates (``scripts/plate_eval.py``)
it found about a third: green electric-vehicle plates, two-line two-wheeler plates
and small, distant plates least often. This model is trained only on synthetic Indian
plates (``unleak.training.plates`` and ``notebooks/plate_train_kaggle.ipynb``), and
runs beside the open one: a plate either finds is redacted.

Published as the GitHub release plates-v1 and pinned by SHA-256 like every other model;
``unleak models --plates`` fetches it (the container image has it). Where it has not been
fetched, only the open model runs. An operator can point ``UNLEAK_PLATE_MODEL`` at a model
file of their own (an ONNX export of a one-class Ultralytics detector).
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
    "b9dcf70ccdce9b4d05da956b1cd1d0b184a63e95eae61ea9f19364310b5a7b89",  # YOLO11n, 960 px, 10.9 MB
    "AGPL-3.0 (Unleak; trained with Ultralytics YOLO on synthetic data)",
)
# Trained on synthetic scenes only, the model also fires on things it never saw (faces, a
# rocket, sky and microscope photos), mostly below 0.65 and often over much of the picture;
# plates score above 0.9. So a box counts only from 0.7, only if it is wider than it is tall,
# as every Indian plate is (about 4:1 on one line, 1.7:1 on two), and only if it covers at
# most 35% of the picture (a one-line plate filling the width of a close-up is about a third).
# The open model keeps its own lower threshold. See docs/plates.md.
MIN_SCORE = 0.7
MIN_ASPECT = 1.0
MAX_AREA = 0.35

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
        if (x1 - x0) < MIN_ASPECT * (y1 - y0):
            continue  # taller than wide: not a plate
        if (x1 - x0) * (y1 - y0) / (s * s) > MAX_AREA * w * h:
            continue  # most of the picture: not a plate
        out.append(Found(EntityType.PLATE,
                         _box((x0 - px) / s, (y0 - py) / s, (x1 - px) / s, (y1 - py) / s, 1.0, 0.12, w, h),
                         round(float(score), 3), "unleak-plates", "plate"))
    return out

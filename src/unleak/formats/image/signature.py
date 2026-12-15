"""Handwritten signatures: a small YOLO detector run with ONNX Runtime.

The model is Unleak's own, trained only on synthetic pages (``unleak.training.signatures``
and ``notebooks/signature_train_kaggle.ipynb``), published as a GitHub release and pinned
by SHA-256 like every other model. ``unleak models --signatures`` fetches it (the
container image has it); jobs never download it, and without it they say that signatures
were not checked. An operator can point ``UNLEAK_SIGNATURE_MODEL`` at a model file of
their own (an ONNX export of a one-class Ultralytics detector).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from unleak.core.contracts import EntityType
from unleak.core.planner import MIN_CONFIDENCE
from unleak.formats.image import models
from unleak.formats.image.detect import Found, _box

SPEC = models.ModelFile(
    "unleak-signature-v1.onnx",
    "https://github.com/shivemn/UnLeak/releases/download/signature-v1/unleak-signature-v1.onnx",
    # v1: YOLO11n, 80 epochs on 8,000 synthetic pages. On 800 unseen synthetic pages: 99.6% of
    # signatures found, all of them at least 90% covered, 1% of unsigned pages flagged.
    "6ba4a9af2fe9eded087258ba2b6bec7a08e9872b749cf0206ed7b681b820b9f1",
    "AGPL-3.0 (Unleak; trained with Ultralytics YOLO on synthetic data)",
)
# The planner redacts from its minimum confidence up: a lower score would report signatures
# that are then left in.
MIN_SCORE = MIN_CONFIDENCE
NOT_CHECKED = ("signatures not checked: the signature model is not installed "
               "(run `unleak models --signatures`)")

_verified: dict[tuple, Path] = {}


def _path(download: bool = False) -> Path | None:
    own = os.environ.get("UNLEAK_SIGNATURE_MODEL")
    if own:
        return Path(own) if Path(own).is_file() else None
    if not SPEC.sha256:
        return None
    key = (SPEC.sha256, str(models.model_dir()))
    if key in _verified and _verified[key].is_file():
        return _verified[key]  # hashed once per process, not for every image
    try:
        _verified[key] = models.ensure("signature", download=download, spec=SPEC)
    except models.ModelUnavailable:
        return None
    return _verified[key]


def fetch() -> Path:
    """For ``unleak models``: download and verify the published model."""
    if not SPEC.sha256:
        raise models.ModelUnavailable("no signature model has been published yet")
    return models.ensure("signature", spec=SPEC)


def available() -> bool:
    return _path() is not None


class _Session:
    def __init__(self, path: Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.name = inp.name
        side = inp.shape[-1]
        self.side = side if isinstance(side, int) and side > 0 else 640


def _session() -> _Session | None:
    path = _path()
    if path is None:
        return None
    return models.get(f"signature:{path}", lambda: _Session(path))


def _letterbox(img: np.ndarray, side: int) -> tuple[np.ndarray, float, float, float]:
    import cv2

    h, w = img.shape[:2]
    s = side / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((side, side, 3), 114, np.uint8)
    px, py = (side - nw) / 2, (side - nh) / 2
    canvas[int(py):int(py) + nh, int(px):int(px) + nw] = resized
    return canvas, s, int(px), int(py)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx0 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy0 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx1 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy1 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area[i] + area[order[1:]] - inter
        order = order[1:][inter / np.maximum(union, 1e-9) <= iou]
    return keep


def decode(out: np.ndarray, min_score: float, iou: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Boxes (x0, y0, x1, y1, in the model's input pixels) and scores from either export:
    raw, ``(1, 4 + classes, anchors)``, or with NMS built in, ``(1, n, 6)``."""
    out = np.asarray(out, np.float32)[0]
    if out.shape[-1] == 6 and out.shape[0] != 6:  # x0, y0, x1, y1, score, class
        keep = out[:, 4] >= min_score
        return out[keep, :4], out[keep, 4]
    pred = out.T  # anchors x (cx, cy, w, h, class scores...)
    scores = pred[:, 4:].max(axis=1)
    pred, scores = pred[scores >= min_score], scores[scores >= min_score]
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    keep = _nms(boxes, scores, iou)
    return boxes[keep], scores[keep]


# A signature is dark ink on fairly even, light paper. The model learned signatures only from
# document pages, and in a photo (a face, a cat, a cup) it can take the whole picture for one;
# measured on such photos, their boxes fail one of these, real signatures pass all three.
PAPER_MIN_BRIGHTNESS = 140  # median grey level in the box (signatures: 166 and up)
PAPER_MIN_SHARE = 0.45  # share of the box within 25 levels of that median (signatures: 0.59 and up)
INK_MAX_SHARE = 0.45  # share of the box well darker than the paper (signatures: 0.36 at most)


def ink_on_paper(img: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
    """Whether a box looks like ink on paper rather than part of a photograph."""
    H, W = img.shape[:2]  # noqa: N806
    a, b = max(0, int(x0)), max(0, int(y0))
    c, d = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
    if c - a < 4 or d - b < 4:
        return False
    region = img[b:d, a:c]
    grey = region.astype(np.float32).mean(axis=2) if region.ndim == 3 else region.astype(np.float32)
    median = float(np.median(grey))
    paper = float((np.abs(grey - median) < 25).mean())
    ink = float((grey < median - 40).mean())
    return median >= PAPER_MIN_BRIGHTNESS and paper >= PAPER_MIN_SHARE and ink <= INK_MAX_SHARE


def signatures(img: np.ndarray, min_score: float = MIN_SCORE) -> list[Found] | None:
    """Signatures in an RGB image, in its pixel coordinates; ``None`` when no model is installed."""
    sess = _session()
    if sess is None:
        return None
    lb, s, px, py = _letterbox(img, sess.side)
    x = lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = sess.session.run(None, {sess.name: x})[0]  # ONNX Runtime sessions are safe to share across threads
    boxes, scores = decode(out, min_score)
    H, W = img.shape[:2]  # noqa: N806
    found = []
    for (x0, y0, x1, y1), score in zip(boxes, scores, strict=True):
        # Back to the image's pixels; a box mostly in the letterbox's grey padding is not on the page.
        bx0, by0, bx1, by1 = (x0 - px) / s, (y0 - py) / s, (x1 - px) / s, (y1 - py) / s
        inside = max(0.0, min(bx1, W) - max(bx0, 0)) * max(0.0, min(by1, H) - max(by0, 0))
        if inside < 0.6 * max((bx1 - bx0) * (by1 - by0), 1e-9):
            continue
        if not ink_on_paper(img, bx0, by0, bx1, by1):
            continue
        found.append(Found(EntityType.SIGNATURE, _box(x0 - px, y0 - py, x1 - px, y1 - py, s, 0.08, W, H),
                           round(float(score), 3), "unleak-signature", "signature"))
    return found

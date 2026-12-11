"""Where a change can hide: a per-pixel budget for the perturbation.

The eye is least sensitive to change in busy texture (hair, foliage, fabric)
and most sensitive in smooth areas (skin, sky, walls). The budget follows the
local contrast, so the same overall strength is spent where it is invisible.
"""

from __future__ import annotations

import cv2
import numpy as np

from unleak.core.contracts import Box

LOW, HIGH = 0.4, 1.6  # budget multipliers for flat and busy areas


def budget(rgb8: np.ndarray, eps: float, faces: list[Box] | None = None, faces_only: bool = False) -> np.ndarray:
    """Per-pixel L-infinity budget (H, W) in 0..1 units; ``eps`` is the mean strength.

    With ``faces_only``, areas outside the given face boxes get a quarter of the
    budget, so the photo is visibly untouched there but faces are protected.
    """
    y = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mean = cv2.blur(y, (7, 7))
    var = np.maximum(cv2.blur(y * y, (7, 7)) - mean * mean, 0)
    std = np.sqrt(var)
    texture = std / (std + 0.04)  # 0 flat .. ~1 busy
    m = LOW + (HIGH - LOW) * texture
    m = cv2.GaussianBlur(m, (0, 0), 2.0)
    if faces_only:
        weight = np.full_like(m, 0.25)
        h, w = m.shape
        for b in faces or []:
            x0, y0 = max(int(b.x0), 0), max(int(b.y0), 0)
            x1, y1 = min(int(np.ceil(b.x1)), w), min(int(np.ceil(b.y1)), h)
            weight[y0:y1, x0:x1] = 1.0
        m = m * cv2.GaussianBlur(weight, (0, 0), 4.0)
    return (eps * m).astype(np.float32)

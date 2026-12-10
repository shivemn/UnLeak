"""TrustMark (Adobe, ICCV 2025; MIT): the open, robust base layer.

TrustMark is public: anyone can read or remove it. It carries the 64-bit mark ID
so that ordinary C2PA/TrustMark tools can see that a copy is marked, but a mark
found only in this layer is reported as unauthenticated, since anyone could
copy an ID into another image. The secret keyed layer is what proves a match.

Optional: needs the ``trustmark`` package (PyTorch) and its weights, fetched
from Adobe's model host on first use.
"""

from __future__ import annotations

import numpy as np

VARIANT = "P"  # highest visual quality variant (PSNR about 48 dB per Adobe)
_tm = None


def available() -> bool:
    try:
        import trustmark  # noqa: F401
    except ImportError:
        return False
    return True


def _model():
    global _tm
    if _tm is None:
        from trustmark import TrustMark

        _tm = TrustMark(verbose=False, model_type=VARIANT, encoding_type=TrustMark.Encoding.BCH_4)
    return _tm


def _bits(mark_id: int) -> str:
    return format(mark_id, "064b") + "0001"  # 68 bits under BCH_4: ID + layer version


def embed(rgb8: np.ndarray, mark_id: int) -> np.ndarray:
    from PIL import Image

    out = _model().encode(Image.fromarray(rgb8), _bits(mark_id), MODE="binary")
    return np.asarray(out.convert("RGB"))


def decode(rgb8: np.ndarray) -> int | None:
    from PIL import Image

    secret, present, _schema = _model().decode(Image.fromarray(rgb8), MODE="binary")
    if not present or len(secret) < 64:
        return None
    return int(secret[:64], 2)


def remove(rgb8: np.ndarray) -> np.ndarray:
    """TrustMark's own remover: used by the robustness suite as an attack."""
    from PIL import Image

    return np.asarray(_model().remove_watermark(Image.fromarray(rgb8)).convert("RGB"))

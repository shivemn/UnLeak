"""Small, invisible pixel changes written back in the file's own format.

Used by Trace (marks) and Shield (protective perturbations): both compute a
change on the image as the user sees it and add it to the stored pixels.
"""

from __future__ import annotations

import io

import numpy as np

from unleak.core.contracts import IMAGE_KINDS, FileKind
from unleak.core.sniff import UnsupportedFile, sniff


def display_rgb8(data: bytes, refusal: str = "this file is not an image"):
    """(Raster, 8-bit RGB as displayed) for an image file."""
    from unleak.formats.image.raster import decode, to_display_rgb8

    kind = sniff(data)
    if kind.value not in IMAGE_KINDS:
        raise UnsupportedFile(refusal)
    r = decode(data, kind)
    return r, to_display_rgb8(r)


def add_delta(r, delta_display: np.ndarray) -> np.ndarray:
    """Add a change, given in displayed orientation and 8-bit units, to the stored
    pixels. HxW changes luminance only; HxWx3 changes each colour channel."""
    from unleak.formats.image.raster import unorient

    d = unorient(delta_display, r.orientation)
    wide = np.int32 if r.pixels.dtype == np.uint16 else np.int16  # integer maths: much faster than float
    scale = 257.0 if r.pixels.dtype == np.uint16 else 1.0
    hi = 65535 if r.pixels.dtype == np.uint16 else 255
    px = r.pixels.astype(wide)
    if px.ndim == 2:
        px += np.round((d.mean(axis=2) if d.ndim == 3 else d) * scale).astype(wide)
    else:
        px[..., :3] += np.round((d if d.ndim == 3 else d[..., None]) * scale).astype(wide)
    np.clip(px, 0, hi, out=px)
    return px.astype(r.pixels.dtype)


def write_like(r, pixels: np.ndarray, original: bytes) -> bytes:
    """Same format as the input. JPEGs keep their quantisation tables and chroma
    subsampling; other formats are written losslessly."""
    from PIL import Image

    from unleak.formats.image.raster import encode, orientation_exif

    if r.kind is FileKind.JPEG:
        with Image.open(io.BytesIO(original)) as src:
            from PIL import JpegImagePlugin

            qtables = src.quantization
            try:
                subsampling = JpegImagePlugin.get_sampling(src)
            except Exception:  # noqa: BLE001
                subsampling = 0
        mode = "L" if pixels.ndim == 2 else "RGB"
        out = io.BytesIO()
        kwargs = {"icc_profile": r.icc} if r.icc else {}
        if r.orientation != 1:
            kwargs["exif"] = orientation_exif(r.orientation)
        Image.fromarray(pixels[..., :3] if pixels.ndim == 3 else pixels, mode).save(
            out, "JPEG", qtables=qtables, subsampling=max(subsampling, 0), optimize=True, **kwargs)
        return out.getvalue()
    data, _ = encode(r, pixels)
    return data

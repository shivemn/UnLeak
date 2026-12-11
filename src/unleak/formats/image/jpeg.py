"""Edit a JPEG without re-encoding it.

A JPEG stores each colour component as 8x8 blocks of quantised DCT coefficients.
Re-saving the whole image would decode and re-quantise every block and soften
the parts nobody asked to change. Instead:

1. read the coefficients and quantisation tables (libjpeg-turbo, via jpeglib);
2. paint the redactions onto a decoded copy;
3. for each MCU (16x16 pixels under 4:2:0) that touches a redaction, convert the
   painted pixels back to YCbCr, subsample, forward-DCT and quantise with the
   file's own tables;
4. copy every other block's coefficients unchanged, so untouched blocks decode
   to bit-identical pixels.

Grayscale and YCbCr JPEGs are edited this way. CMYK/YCCK files fall back to a
high-quality re-encode, and the quality report says so. So does every JPEG where
jpeglib is not installed: it has no Linux ARM64 wheel, and its source package
cannot be built (it ships without its C headers).
"""

from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Callable, Iterable

import numpy as np
from PIL import Image
from scipy.fft import dctn

from unleak.formats.image.raster import orientation_exif

# APP0 (JFIF), APP2 (ICC profile) and APP14 (Adobe colour transform) are needed to
# render the image correctly. Everything else (EXIF, XMP, IPTC, comments, maker
# notes, thumbnails) is dropped.
_KEEP_MARKERS = {"JPEG_APP0", "JPEG_APP2", "JPEG_APP14"}


class NotBlockEditable(ValueError):
    pass


def available() -> bool:
    try:
        import jpeglib  # noqa: F401
    except ImportError:
        return False
    return True


def _scratch_dir() -> str | None:
    return os.environ.get("UNLEAK_TMPDIR") or ("/dev/shm" if os.path.isdir("/dev/shm") else None)  # noqa: S108


def _rgb_to_ycc(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=-1)


def edit(
    data: bytes,
    rects: Iterable[tuple[int, int, int, int]],
    paint: Callable[[np.ndarray], None],
    strip_metadata: bool = True,
    orientation: int = 1,
) -> tuple[bytes, int]:
    """Apply ``paint`` (which edits an RGB/L array in place) and re-encode only the
    blocks inside ``rects``. Returns the new file and how many blocks changed."""
    if not available():
        raise NotBlockEditable("jpeglib is not installed")
    import jpeglib

    rects = [r for r in rects if r[2] > r[0] and r[3] > r[1]]
    with tempfile.TemporaryDirectory(dir=_scratch_dir()) as tmp:
        src = os.path.join(tmp, "in.jpg")
        dst = os.path.join(tmp, "out.jpg")
        with open(src, "wb") as f:
            f.write(data)
        jpg = jpeglib.read_dct(src)
        ncomp = jpg.num_components
        if ncomp not in (1, 3) or (jpg.markers and any(
                str(m.type) == "JPEG_APP14" and bytes(m.content[:5]) == b"Adobe"
                and len(m.content) > 11 and m.content[11] == 2 for m in jpg.markers)):
            raise NotBlockEditable("CMYK/YCCK JPEG")

        with Image.open(io.BytesIO(data)) as im:
            im.draft(None, im.size)
            decoded = np.array(im.convert("L" if ncomp == 1 else "RGB"))
        before = decoded.copy()
        paint(decoded)

        changed = _requantise(jpg, decoded, rects, ncomp) if rects else 0
        del before

        if strip_metadata:
            from jpeglib._marker import Marker  # dataclass(type, length, content)

            kept = [m for m in (jpg.markers or []) if str(m.type) in _KEEP_MARKERS]
            if orientation != 1:
                exif = orientation_exif(orientation)
                app1 = Marker(type=type(jpg.markers[0].type)["JPEG_APP1"] if jpg.markers else "JPEG_APP1",
                              length=len(exif), content=exif)
                kept.insert(1 if kept and str(kept[0].type) == "JPEG_APP0" else 0, app1)
            jpg.markers = kept
        jpg.write_dct(dst)
        with open(dst, "rb") as f:
            return f.read(), changed


def _requantise(jpg, pixels: np.ndarray, rects, ncomp: int) -> int:
    """Recompute the blocks of every MCU touched by ``rects`` from ``pixels``."""
    comps = [jpg.Y] if ncomp == 1 else [jpg.Y, jpg.Cb, jpg.Cr]
    samp = np.asarray(jpg.samp_factor).reshape(-1, 2)[:ncomp]  # rows are (vertical, horizontal)
    vmax, hmax = int(samp[:, 0].max()), int(samp[:, 1].max())
    mcu_h, mcu_w = 8 * vmax, 8 * hmax
    h, w = pixels.shape[:2]

    # Pad to whole MCUs by edge replication, as the encoder did.
    rows = -(-h // mcu_h) * mcu_h
    cols = -(-w // mcu_w) * mcu_w
    pad = ((0, rows - h), (0, cols - w)) + (((0, 0),) if pixels.ndim == 3 else ())
    padded = np.pad(pixels, pad, mode="edge")

    mcus: set[tuple[int, int]] = set()
    for x0, y0, x1, y1 in rects:
        for my in range(y0 // mcu_h, (y1 - 1) // mcu_h + 1):
            for mx in range(x0 // mcu_w, (x1 - 1) // mcu_w + 1):
                mcus.add((my, mx))

    if not mcus:
        return 0
    keys = sorted(mcus)
    ys = np.array([k[0] for k in keys])
    xs = np.array([k[1] for k in keys])
    # All touched MCUs at once: (N, mcu_h, mcu_w[, 3]).
    iy = ys[:, None] * mcu_h + np.arange(mcu_h)[None, :]
    ix = xs[:, None] * mcu_w + np.arange(mcu_w)[None, :]
    tiles = padded[iy[:, :, None], ix[:, None, :]]
    planes = [tiles.astype(np.float32)] if ncomp == 1 else list(np.moveaxis(_rgb_to_ycc(tiles), -1, 0))

    changed = 0
    for c, plane in enumerate(planes):
        v, hh = int(samp[c, 0]), int(samp[c, 1])
        fy, fx = vmax // v, hmax // hh
        n = plane.shape[0]
        if fy > 1 or fx > 1:  # chroma subsampling: box average, as libjpeg does
            plane = plane.reshape(n, mcu_h // fy, fy, mcu_w // fx, fx).mean(axis=(2, 4))
        # (N, v*8, h*8) -> (N, v, h, 8, 8)
        blocks = plane.reshape(n, v, 8, hh, 8).transpose(0, 1, 3, 2, 4)
        q = jpg.qt[jpg.quant_tbl_no[c]].astype(np.float32)
        coef = np.round(dctn(np.round(blocks) - 128.0, axes=(-2, -1), norm="ortho") / q)
        coef = np.clip(coef, -1023, 1023)
        target = comps[c]
        gy = ys[:, None, None] * v + np.arange(v)[None, :, None]
        gx = xs[:, None, None] * hh + np.arange(hh)[None, None, :]
        gy, gx = np.broadcast_arrays(gy, gx)
        inside = (gy < target.shape[0]) & (gx < target.shape[1])
        target[gy[inside], gx[inside]] = coef[inside].astype(target.dtype)
        changed += int(inside.sum())
    return changed


def reencode(data: bytes, paint: Callable[[np.ndarray], None], orientation: int = 1) -> bytes:
    """Fallback for JPEGs that cannot be block-edited (CMYK): decode, paint, save at q95."""
    with Image.open(io.BytesIO(data)) as im:
        icc = im.info.get("icc_profile")
        arr = np.array(im.convert("RGB"))
    paint(arr)
    out = io.BytesIO()
    kwargs = {"icc_profile": icc} if icc else {}
    if orientation != 1:
        kwargs["exif"] = orientation_exif(orientation)
    Image.fromarray(arr).save(out, format="JPEG", quality=95, subsampling=0, **kwargs)
    return out.getvalue()


def block_diff(a: bytes, b: bytes) -> tuple[int, int]:
    """(blocks that differ, total blocks) between two JPEGs' coefficients; (-1, -1)
    if they cannot be compared."""
    if not available():
        return -1, -1
    import jpeglib

    with tempfile.TemporaryDirectory(dir=_scratch_dir()) as tmp:
        pa, pb = os.path.join(tmp, "a.jpg"), os.path.join(tmp, "b.jpg")
        for p, d in ((pa, a), (pb, b)):
            with open(p, "wb") as f:
                f.write(d)
        ja, jb = jpeglib.read_dct(pa), jpeglib.read_dct(pb)
        comps = ["Y"] + (["Cb", "Cr"] if ja.num_components == 3 else [])
        diff = total = 0
        for name in comps:
            ca, cb = getattr(ja, name), getattr(jb, name)
            if ca.shape != cb.shape:
                return -1, -1
            neq = np.any(ca != cb, axis=(2, 3))
            diff += int(neq.sum())
            total += neq.size
        return diff, total

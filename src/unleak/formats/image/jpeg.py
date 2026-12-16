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

Grayscale, YCbCr and CMYK JPEGs (print files: plain CMYK, or YCCK as Photoshop
writes them) are edited this way. For CMYK the painting happens on an RGB view; only
the pixels it changed are turned back into ink (with as much black as possible), and
the touched MCUs are rebuilt in the file's own four components, inverted as Adobe
files store them.

jpeglib 1.0.2 as published writes only the first three components' coefficients and
keeps the fourth (black) from the source file, so an edit to black would be lost.
Unleak's image builds jpeglib with a one-line fix (deploy/jpeglib-write-all-components.patch);
``writes_all_components`` checks the installed one once, and with an unfixed jpeglib
a CMYK file is re-encoded instead: still CMYK, with its own quantisation tables,
subsampling and colour profile, untouched areas close to but not bit-identical with
the original. Every JPEG falls back to a re-encode where jpeglib is not installed (it
has no Linux ARM64 wheel, and its source package cannot be built: it ships without
its C headers). The quality report says which happened.
"""

from __future__ import annotations

import functools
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


def _adobe_transform(jpg) -> int | None:
    """The APP14 Adobe marker's colour transform (0: none, 1: YCbCr, 2: YCCK), None without it.
    With more than one, the last counts, as it does for libjpeg (and so for every decoder that
    uses it): the file is edited in the colour space it will be shown in."""
    found = None
    for m in jpg.markers or []:
        c = bytes(m.content)
        if str(m.type) == "JPEG_APP14" and c[:5] == b"Adobe" and len(c) > 11:
            found = c[11]
    return found


def ink_to_rgb(ink: np.ndarray) -> np.ndarray:
    """CMYK ink (0 none, 255 full) to RGB, the plain way: what detectors and painting see."""
    ink = ink.astype(np.float32)
    rgb = (255.0 - ink[..., :3]) * (255.0 - ink[..., 3:4]) / 255.0
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def rgb_to_ink(rgb: np.ndarray) -> np.ndarray:
    """RGB to CMYK ink with as much black as possible (a black fill becomes pure K)."""
    rgb = rgb.astype(np.float32)
    k = 255.0 - rgb.max(axis=-1, keepdims=True)
    scale = np.where(k < 255.0, 255.0 / np.maximum(255.0 - k, 1e-6), 0.0)
    cmy = (255.0 - rgb - k) * scale
    return np.clip(np.round(np.concatenate([cmy, k], axis=-1)), 0, 255).astype(np.uint8)


def _cmyk_planes(transform: int | None):
    """From ink tiles to the file's four component planes."""
    def planes(ink: np.ndarray) -> list[np.ndarray]:
        samples = ink.astype(np.float32)
        if transform is not None:  # Adobe files store CMYK inverted
            samples = 255.0 - samples
        if transform == 2:  # YCCK: libjpeg decodes C = 255 - R (M, Y alike), so R = 255 - C, ...
            return [*np.moveaxis(_rgb_to_ycc(255.0 - samples[..., :3]), -1, 0), samples[..., 3]]
        return [samples[..., i] for i in range(4)]
    return planes


@functools.lru_cache(maxsize=1)
def writes_all_components() -> bool:
    """Whether the installed jpeglib keeps an edit to a fourth (black) component: the
    published 1.0.2 does not. Checked once, on a 16 x 16 CMYK file."""
    if not available():
        return False
    import jpeglib

    try:
        with tempfile.TemporaryDirectory(dir=_scratch_dir()) as tmp:
            src, dst = os.path.join(tmp, "a.jpg"), os.path.join(tmp, "b.jpg")
            Image.new("CMYK", (16, 16), (0, 0, 0, 0)).save(src, "JPEG", quality=90)
            j = jpeglib.read_dct(src)
            j.K[0, 0, 0, 0] = -100
            j.write_dct(dst)
            return int(jpeglib.read_dct(dst).K[0, 0, 0, 0]) == -100
    except Exception:  # noqa: BLE001 - any failure means: do not rely on it
        return False


def cmyk_block_editable() -> bool:
    return writes_all_components()


def _ycc_planes(ncomp: int):
    def planes(pixels: np.ndarray) -> list[np.ndarray]:
        return [pixels.astype(np.float32)] if ncomp == 1 else list(np.moveaxis(_rgb_to_ycc(pixels), -1, 0))
    return planes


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
        transform = _adobe_transform(jpg)
        if ncomp not in (1, 3, 4) or (ncomp == 3 and transform == 2):
            raise NotBlockEditable(f"JPEG with {ncomp} components")
        if ncomp == 4 and not writes_all_components():
            raise NotBlockEditable("this jpeglib loses edits to the fourth (black) component")

        with Image.open(io.BytesIO(data)) as im:
            im.draft(None, im.size)
            if ncomp == 4:
                if im.mode != "CMYK":
                    raise NotBlockEditable("four-component JPEG that is not CMYK")
                ink = np.array(im)
            else:
                decoded = np.array(im.convert("L" if ncomp == 1 else "RGB"))
        if ncomp == 4:
            view = ink_to_rgb(ink)
            before = view.copy()
            paint(view)
            touched = np.any(view != before, axis=-1)
            ink[touched] = rgb_to_ink(view[touched])  # only what the painting changed
            pixels, planes = ink, _cmyk_planes(transform)
        else:
            paint(decoded)
            pixels, planes = decoded, _ycc_planes(ncomp)

        changed = _requantise(jpg, pixels, rects, planes) if rects else 0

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


def _requantise(jpg, pixels: np.ndarray, rects, to_planes) -> int:
    """Recompute the blocks of every MCU touched by ``rects`` from ``pixels``, which
    ``to_planes`` turns into the file's component planes."""
    ncomp = jpg.num_components
    comps = [jpg.Y, jpg.Cb, jpg.Cr, jpg.K][:ncomp] if ncomp > 1 else [jpg.Y]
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
    planes = to_planes(tiles)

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


def is_cmyk(data: bytes) -> bool:
    with Image.open(io.BytesIO(data)) as im:
        return im.mode == "CMYK"


def reencode(data: bytes, paint: Callable[[np.ndarray], None], orientation: int = 1) -> bytes:
    """For JPEGs that cannot be block-edited. A CMYK file stays CMYK, re-encoded with its own
    quantisation tables and subsampling, only the painted pixels turned back into ink. Any
    other (without jpeglib) is decoded, painted and saved at quality 95."""
    from PIL import JpegImagePlugin

    with Image.open(io.BytesIO(data)) as im:
        icc = im.info.get("icc_profile")
        kwargs = {"icc_profile": icc} if icc else {}
        if orientation != 1:
            kwargs["exif"] = orientation_exif(orientation)
        out = io.BytesIO()
        if im.mode == "CMYK":
            ink = np.array(im)
            view = ink_to_rgb(ink)
            before = view.copy()
            paint(view)
            touched = np.any(view != before, axis=-1)
            ink[touched] = rgb_to_ink(view[touched])  # only what the painting changed
            sampling = JpegImagePlugin.get_sampling(im)
            Image.fromarray(ink, "CMYK").save(out, format="JPEG", qtables=im.quantization,
                                              subsampling=sampling if sampling >= 0 else 0, **kwargs)
            return out.getvalue()
        arr = np.array(im.convert("RGB"))
    paint(arr)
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
        comps = ["Y", "Cb", "Cr", "K"][:ja.num_components]
        diff = total = 0
        for name in comps:
            ca, cb = getattr(ja, name), getattr(jb, name)
            if ca.shape != cb.shape:
                return -1, -1
            neq = np.any(ca != cb, axis=(2, 3))
            diff += int(neq.sum())
            total += neq.size
        return diff, total

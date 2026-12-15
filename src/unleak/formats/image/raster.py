"""Decode and encode images without losing resolution, bit depth or colour profile.

Pixels are kept in the orientation they are *stored* in. Detection runs on the
orientation the user *sees* (after EXIF rotation); boxes are mapped back before
editing, so a redaction lands where the user saw the content and the file is
written back in its original orientation.
"""

from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from unleak.core.contracts import Box, FileKind
from unleak.core.guard import MAX_PIXELS, MAX_TOTAL_PIXELS, UnreadableFile, check_picture
from unleak.core.sniff import UnsupportedFile

# A backstop for every other Pillow decode: Pillow refuses above twice this, so above MAX_PIXELS.
# ``check_size`` is the real check, made on the header before anything is decoded.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS // 2
MAX_TIFF_PAGES = 200

ORIENTATION_TAG = 0x0112


@dataclass
class Raster:
    kind: FileKind
    pixels: np.ndarray  # stored orientation: HxW, HxWx3 (RGB) or HxWx4 (RGBA); uint8 or uint16
    orientation: int = 1
    icc: bytes | None = None
    info: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) as stored."""
        return self.pixels.shape[1], self.pixels.shape[0]

    @property
    def has_alpha(self) -> bool:
        return self.pixels.ndim == 3 and self.pixels.shape[2] == 4


def _pil_orientation(im: Image.Image) -> int:
    try:
        value = int(im.getexif().get(ORIENTATION_TAG, 1))
    except Exception:  # noqa: BLE001 - malformed EXIF means "no rotation"
        return 1
    return value if 1 <= value <= 8 else 1


def _from_pil(im: Image.Image) -> np.ndarray:
    if im.mode in ("RGB", "RGBA", "L"):
        return np.asarray(im)
    if im.mode in ("I;16", "I;16B", "I;16L"):
        return np.asarray(im).astype(np.uint16)
    if im.mode in ("LA", "PA", "P") and ("transparency" in im.info or im.mode != "P"):
        return np.asarray(im.convert("RGBA"))
    return np.asarray(im.convert("RGB"))


_PNG_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def check_size(data: bytes, kind: FileKind) -> int:
    """Refuse a picture too large to decode, from its header alone; returns its pixel count
    (every page of a TIFF together). Decoders do not all respect Pillow's limit (OpenCV reads
    a gigapixel PNG), so this runs before any of them."""
    what = f"{kind.value.upper()} image"
    if kind is FileKind.PNG:
        if len(data) < 33 or data[12:16] != b"IHDR":
            raise UnreadableFile("PNG without an image header")
        width, height, depth, color = struct.unpack(">IIBB", data[16:26])
        return check_picture(width, height, _PNG_CHANNELS.get(color, 4), 2 if depth == 16 else 1, what)
    if kind is FileKind.TIFF:
        import tifffile

        try:
            with tifffile.TiffFile(io.BytesIO(data)) as tf:
                if len(tf.pages) > MAX_TIFF_PAGES:
                    raise UnreadableFile(f"TIFF with more than {MAX_TIFF_PAGES} pages")
                total = 0
                for page in tf.pages:
                    bits = page.bitspersample  # a tuple when the channels differ
                    bits = max(bits) if isinstance(bits, (tuple, list)) else bits
                    total += check_picture(int(page.imagewidth), int(page.imagelength),
                                           int(page.samplesperpixel), max(1, int(bits) // 8), what)
                    if total > MAX_TOTAL_PIXELS:
                        raise UnreadableFile(f"TIFF pages together are too large: over "
                                             f"{MAX_TOTAL_PIXELS // 1_000_000} megapixels")
                return total
        except UnsupportedFile:
            raise
        except Exception as exc:  # noqa: BLE001 - a header tifffile cannot read
            raise UnreadableFile(f"could not read the TIFF header ({type(exc).__name__})") from exc
    if kind is FileKind.HEIC:
        import pillow_heif

        pillow_heif.register_heif_opener()
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
            channels = len(im.getbands())
            depth = 2 if im.mode.startswith("I;16") else 1
    except Image.DecompressionBombError as exc:
        raise UnreadableFile(f"{what} is too large (over {MAX_PIXELS // 1_000_000} megapixels)") from exc
    except Exception as exc:  # noqa: BLE001
        raise UnreadableFile(f"could not read the {what} header ({type(exc).__name__})") from exc
    return check_picture(width, height, channels, depth, what)


def decode(data: bytes, kind: FileKind) -> Raster:
    check_size(data, kind)
    try:
        if kind is FileKind.HEIC:
            import pillow_heif

            pillow_heif.register_heif_opener()
            with Image.open(io.BytesIO(data)) as im:
                # libheif already applies the container's rotation on decode.
                return Raster(kind, _from_pil(im), 1, im.info.get("icc_profile"))
        if kind is FileKind.TIFF:
            return _decode_tiff(data)
        if kind is FileKind.PNG:
            return _decode_png(data)
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            info = {}
            if kind is FileKind.WEBP:
                info["lossless"] = data[12:16] == b"VP8L"
            if kind is FileKind.JPEG:
                info["mode"] = im.mode
            return Raster(kind, _from_pil(im), _pil_orientation(im), im.info.get("icc_profile"), info)
    except UnsupportedFile:
        raise
    except Image.DecompressionBombError as exc:
        raise UnsupportedFile("image is too large") from exc
    except Exception as exc:  # noqa: BLE001 - any decoder failure means we cannot vouch for it
        raise UnsupportedFile(f"could not decode {kind.value} image: {type(exc).__name__}") from exc


def _decode_png(data: bytes) -> Raster:
    import cv2

    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise UnsupportedFile("could not decode PNG")
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA if arr.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    with Image.open(io.BytesIO(data)) as im:  # metadata only
        return Raster(FileKind.PNG, arr, _pil_orientation(im), im.info.get("icc_profile"))


def _decode_tiff(data: bytes) -> Raster:
    import tifffile

    with tifffile.TiffFile(io.BytesIO(data)) as tf:
        if len(tf.pages) != 1:
            raise UnsupportedFile("a multi-page TIFF is read page by page (formats.image.tiff_pages)")
        page = tf.pages[0]
        try:
            arr = page.asarray()
        except ValueError as exc:  # a compression this build cannot read
            raise UnsupportedFile(f"TIFF: {exc}") from exc
        bilevel = arr.dtype == np.bool_
        if bilevel:  # fax and scanner 1-bit pages: worked on as 0/255, written back as 1-bit
            arr = arr.astype(np.uint8) * 255
        if arr.dtype not in (np.uint8, np.uint16):
            raise UnsupportedFile(f"TIFF sample type {arr.dtype} is not supported")
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)  # planar layout
        if arr.ndim == 3 and arr.shape[2] not in (3, 4):
            raise UnsupportedFile("TIFF with unusual channel count")
        tags = page.tags
        icc = tags[34675].value if 34675 in tags else None
        o = int(tags[274].value) if 274 in tags else 1
        return Raster(FileKind.TIFF, np.ascontiguousarray(arr), o if 1 <= o <= 8 else 1,
                      bytes(icc) if icc is not None else None,
                      {"photometric": str(page.photometric), "bilevel": bilevel})


# ---- orientation --------------------------------------------------------------

def orient(arr: np.ndarray, o: int) -> np.ndarray:
    """Stored -> displayed, following the EXIF orientation tag."""
    if o == 2:
        return arr[:, ::-1]
    if o == 3:
        return arr[::-1, ::-1]
    if o == 4:
        return arr[::-1, :]
    if o == 5:
        return arr.swapaxes(0, 1)
    if o == 6:
        return np.rot90(arr, -1)
    if o == 7:
        return np.rot90(arr, -1)[::-1, :]
    if o == 8:
        return np.rot90(arr, 1)
    return arr


def unorient(arr: np.ndarray, o: int) -> np.ndarray:
    """Displayed -> stored: the inverse of ``orient``."""
    return orient(arr, {6: 8, 8: 6}.get(o, o))


def display_to_stored(box: Box, o: int, width: int, height: int) -> Box:
    """Map a box from displayed coordinates to stored ones. ``width``/``height`` are stored."""
    W, H = width, height  # noqa: N806

    def point(dx: float, dy: float) -> tuple[float, float]:
        return {
            1: (dx, dy), 2: (W - dx, dy), 3: (W - dx, H - dy), 4: (dx, H - dy),
            5: (dy, dx), 6: (dy, H - dx), 7: (W - dy, H - dx), 8: (W - dy, dx),
        }[o]

    xa, ya = point(box.x0, box.y0)
    xb, yb = point(box.x1, box.y1)
    return Box(x0=max(0.0, min(xa, xb)), y0=max(0.0, min(ya, yb)),
               x1=min(float(W), max(xa, xb)), y1=min(float(H), max(ya, yb)))


def to_display_rgb8(r: Raster) -> np.ndarray:
    """Displayed orientation, 8-bit RGB, transparency composited on white: what detectors see."""
    arr = r.pixels
    if arr.dtype == np.uint16:
        arr = (arr >> 8).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        arr = (arr[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(orient(arr, r.orientation))


# ---- metadata -----------------------------------------------------------------

def orientation_exif(o: int) -> bytes:
    """A minimal EXIF block that only carries orientation (with the "Exif\\0\\0" prefix)."""
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = o
    raw = exif.tobytes()
    return raw if raw.startswith(b"Exif\x00\x00") else b"Exif\x00\x00" + raw


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)


def _png_insert(png: bytes, chunks: list[bytes]) -> bytes:
    ihdr_end = 8 + 8 + 13 + 4  # signature + IHDR chunk
    return png[:ihdr_end] + b"".join(chunks) + png[ihdr_end:]


# ---- encoding -----------------------------------------------------------------

def write_tiff_page(tw, r: Raster, pixels: np.ndarray) -> None:
    """One page, lossless, with only its colour profile and orientation; 1-bit stays 1-bit."""
    extra = [(274, "H", 1, r.orientation, True)] if r.orientation != 1 else []
    if r.info.get("bilevel") and pixels.ndim == 2:
        tw.write(pixels > 127, photometric="minisblack", compression="zlib", extratags=extra,
                 metadata=None, software=False)
        return
    photometric = "minisblack" if pixels.ndim == 2 else "rgb"
    tw.write(pixels, photometric=photometric, compression="zlib", iccprofile=r.icc, extratags=extra,
             extrasamples=("unassalpha",) if pixels.ndim == 3 and pixels.shape[2] == 4 else None,
             metadata=None, software=False)


def encode(r: Raster, pixels: np.ndarray) -> tuple[bytes, FileKind]:
    """Lossless write of edited pixels with only ICC profile and orientation kept.

    HEIC is written as PNG: re-encoding HEIC is lossy and would change pixels
    that were never redacted.
    """
    kind = r.kind
    if kind in (FileKind.PNG, FileKind.HEIC):
        import cv2

        arr = pixels
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA if arr.shape[2] == 4 else cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        if not ok:
            raise RuntimeError("PNG encode failed")
        chunks = []
        if r.icc:
            chunks.append(_png_chunk(b"iCCP", b"icc\x00\x00" + zlib.compress(r.icc)))
        if r.orientation != 1:
            chunks.append(_png_chunk(b"eXIf", orientation_exif(r.orientation)[6:]))
        return _png_insert(buf.tobytes(), chunks), FileKind.PNG
    if kind is FileKind.TIFF:
        import tifffile

        out = io.BytesIO()
        with tifffile.TiffWriter(out) as tw:
            write_tiff_page(tw, r, pixels)
        return out.getvalue(), FileKind.TIFF
    if kind is FileKind.WEBP:
        im = Image.fromarray(pixels)
        out = io.BytesIO()
        kwargs = {"icc_profile": r.icc} if r.icc else {}
        if r.orientation != 1:
            kwargs["exif"] = orientation_exif(r.orientation)
        im.save(out, format="WEBP", lossless=True, exact=True, quality=80, method=4, **kwargs)
        return out.getvalue(), FileKind.WEBP
    raise ValueError(f"no lossless encoder for {kind.value}")

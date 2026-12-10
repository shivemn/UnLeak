"""Mark a file for one recipient, and read marks back from suspect copies."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

import numpy as np

from unleak.core.contracts import IMAGE_KINDS, FileKind
from unleak.core.sniff import UnsupportedFile, sniff
from unleak.trace import payload, receipt, spread, trustmark_layer
from unleak.trace.keys import Keyring

MEDIA = {FileKind.JPEG: "image/jpeg", FileKind.PNG: "image/png", FileKind.WEBP: "image/webp",
         FileKind.TIFF: "image/tiff"}


class TraceError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _display_rgb8(data: bytes):
    from unleak.formats.image.raster import decode, to_display_rgb8

    kind = sniff(data)
    if kind.value not in IMAGE_KINDS:
        raise UnsupportedFile("Trace marks images; this file is not one")
    r = decode(data, kind)
    return r, to_display_rgb8(r)


def _apply_delta(r, delta_display: np.ndarray) -> np.ndarray:
    """Add a luminance change (displayed orientation) to the stored pixels."""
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


def _write(r, pixels: np.ndarray, original: bytes) -> bytes:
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


def _quick_view(data: bytes) -> np.ndarray:
    """Displayed image for decoding. Large JPEGs are decoded at reduced size by
    libjpeg itself (DCT scaling), which is several times faster; the decoder works
    at a 640 px reference size anyway."""
    from PIL import Image, ImageOps

    if sniff(data) is FileKind.JPEG:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            factor = 1
            while min(w, h) // (factor * 2) >= 2 * spread.REF_SHORT_SIDE and factor < 8:
                factor *= 2
            if factor > 1:
                im.draft("RGB", (w // factor, h // factor))
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return _display_rgb8(data)[1]


@dataclass
class Marked:
    data: bytes
    mark_id: int
    receipt: dict
    psnr_db: float
    layers: list[str]


def mark(data: bytes, keyring: Keyring, *, recipient: str | None = None, purpose: str = "",
         label_sha256: str | None = None, use_trustmark: bool | None = None) -> Marked:
    """Embed a fresh mark. Pass ``recipient`` (the receipt then carries the label in
    plain text) or only ``label_sha256`` (the names never reach this process)."""
    if not recipient and not label_sha256:
        raise ValueError("a recipient or a label hash is required")
    keys = keyring.current
    r, view = _display_rgb8(data)
    mark_id = payload.new_mark_id()
    layers = []

    if use_trustmark is None:
        use_trustmark = trustmark_layer.available()
    if use_trustmark:
        # TrustMark's own colour residual, kept as is.
        delta_tm = trustmark_layer.embed(view, mark_id).astype(np.float32) - view.astype(np.float32)
        layers.append("trustmark")
    else:
        delta_tm = np.zeros((1, 1, 1), np.float32)

    code = payload.encode(mark_id, keys.mac_key)
    delta = spread.embed_delta(view, keys.spread_key, code)[..., None] + delta_tm
    layers.append("keyed")
    pixels = _apply_delta(r, delta.astype(np.float32))
    out = _write(r, pixels, data)

    # Read it back before handing it over: a mark that cannot be read is no mark.
    got = spread.decode(_quick_view(out), keys.spread_key, keys.mac_key)
    if not got.found or got.mark_id != mark_id:
        raise TraceError("the mark could not be read back from the output")

    # Strength of the change, sampled on a grid (the full image is not needed).
    step = max(1, int(np.sqrt(delta.shape[0] * delta.shape[1] / 1_000_000)))
    sample = np.broadcast_to(delta, (*delta.shape[:2], 3))[::step, ::step]
    mse = float(np.mean(sample.astype(np.float32) ** 2))
    psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")

    label = receipt.make_label(recipient, purpose) if recipient else None
    digest = receipt.label_digest(label) if label else label_sha256
    out_kind = sniff(out)
    rec = receipt.issue(keys, mark_id=mark_id, file_sha256=sha256(out), source_sha256=sha256(data),
                        label_sha256=digest, media_type=MEDIA.get(out_kind, "application/octet-stream"),
                        layers=layers, label=label)
    return Marked(out, mark_id, rec, round(psnr, 1), layers)


@dataclass
class TraceResult:
    found: bool
    mark_id: str | None = None
    authenticated: bool = False  # found in the secret keyed layer (MAC verified)
    confidence: float = 0.0
    key_id: str | None = None
    layers: dict = field(default_factory=dict)
    file_sha256: str = ""

    def as_dict(self) -> dict:
        return {"found": self.found, "mark_id": self.mark_id, "authenticated": self.authenticated,
                "confidence": round(self.confidence, 3), "key_id": self.key_id, "layers": self.layers,
                "file_sha256": self.file_sha256}


def read(data: bytes, keyring: Keyring, use_trustmark: bool | None = None) -> TraceResult:
    if sniff(data).value not in IMAGE_KINDS:
        raise UnsupportedFile("Trace reads images; this file is not one")
    view = _quick_view(data)
    result = TraceResult(False, file_sha256=sha256(data))
    # As shown first; then turned or mirrored, in case someone rotated the copy.
    views = [("upright", view), ("rotated 90", np.rot90(view, -1)), ("rotated 180", view[::-1, ::-1]),
             ("rotated 270", np.rot90(view, 1)), ("mirrored", view[:, ::-1])]
    for how, candidate in views:
        for keys in keyring.all():
            got = spread.decode(np.ascontiguousarray(candidate), keys.spread_key, keys.mac_key)
            if how == "upright" or got.found:
                result.layers["keyed"] = {"found": got.found, "sync_z": round(got.sync_z, 1),
                                          "bit_agreement": round(got.bit_agreement, 3),
                                          "scale": round(got.scale, 3), "orientation": how}
            if got.found:
                result.found, result.authenticated = True, True
                result.mark_id = f"{got.mark_id:016x}"
                result.confidence, result.key_id = got.confidence, keys.key_id
                break
        if result.found:
            break
    if use_trustmark is None:
        use_trustmark = trustmark_layer.available()
    if use_trustmark:
        tm_id = trustmark_layer.decode(view)
        result.layers["trustmark"] = {"found": tm_id is not None,
                                      "mark_id": f"{tm_id:016x}" if tm_id is not None else None}
        if tm_id is not None and not result.found:
            # Public layer only: real, but anyone could have copied this ID into the image.
            result.found, result.mark_id, result.confidence = True, f"{tm_id:016x}", 0.5
    return result


def match(result: TraceResult, receipts: list[dict]) -> tuple[dict, receipt.ReceiptCheck] | None:
    """The receipt whose mark ID was found in the file, if any (and its check)."""
    if not result.found:
        return None
    for rec in receipts:
        chk = receipt.check(rec)
        if chk.mark_id == result.mark_id:
            return rec, chk
    return None

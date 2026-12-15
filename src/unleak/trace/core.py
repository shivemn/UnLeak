"""Mark a file for one recipient, and read marks back from suspect copies."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

import numpy as np

from unleak.core.contracts import IMAGE_KINDS, FileKind
from unleak.core.guard import reading
from unleak.core.sniff import UnsupportedFile, sniff
from unleak.formats.image.rewrite import add_delta, display_rgb8, write_like
from unleak.trace import document, payload, receipt, spread, trustmark_layer
from unleak.trace.keys import Keyring

MEDIA = {FileKind.JPEG: "image/jpeg", FileKind.PNG: "image/png", FileKind.WEBP: "image/webp",
         FileKind.TIFF: "image/tiff", FileKind.PDF: "application/pdf",
         FileKind.DOCX: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
         FileKind.XLSX: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
         FileKind.PPTX: "application/vnd.openxmlformats-officedocument.presentationml.presentation"}


class TraceError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    return display_rgb8(data, "Trace marks images; this file is not one")[1]


@dataclass
class Marked:
    data: bytes
    mark_id: int
    receipt: dict
    psnr_db: float | None  # None: nothing visible changed (an Office file without pictures)
    layers: list[str]


def traceable(kind: FileKind) -> bool:
    return kind.value in IMAGE_KINDS or kind is FileKind.PDF or kind in document.OFFICE


def _mark_image(data: bytes, keys, mark_id: int, use_trustmark: bool) -> tuple[bytes, float, list[str]]:
    r, view = display_rgb8(data, "Trace marks images; this file is not one")
    layers = []
    if use_trustmark:
        # TrustMark's own colour residual, kept as is.
        delta_tm = trustmark_layer.embed(view, mark_id).astype(np.float32) - view.astype(np.float32)
        layers.append("trustmark")
    else:
        delta_tm = np.zeros((1, 1, 1), np.float32)

    code = payload.encode(mark_id, keys.mac_key)
    delta = spread.embed_delta(view, keys.spread_key, code)[..., None] + delta_tm
    layers.append("keyed")
    pixels = add_delta(r, delta.astype(np.float32))
    out = write_like(r, pixels, data)

    # Read it back before handing it over: a mark that cannot be read is no mark.
    got = spread.decode(_quick_view(out), keys.spread_key, keys.mac_key)
    if not got.found or got.mark_id != mark_id:
        raise TraceError("the mark could not be read back from the output")

    # Strength of the change, sampled on a grid (the full image is not needed).
    step = max(1, int(np.sqrt(delta.shape[0] * delta.shape[1] / 1_000_000)))
    sample = np.broadcast_to(delta, (*delta.shape[:2], 3))[::step, ::step]
    mse = float(np.mean(sample.astype(np.float32) ** 2))
    psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")
    return out, round(psnr, 1), layers


def _mark_pdf(data: bytes, keys, mark_id: int, use_trustmark: bool) -> tuple[bytes, float, list[str]]:
    def picture(raw: bytes) -> bytes | None:
        try:
            return _mark_image(raw, keys, mark_id, use_trustmark)[0]
        except (TraceError, UnsupportedFile, ValueError):
            return None

    try:
        out, scans = document.mark_pdf(data, keys, mark_id, payload.encode(mark_id, keys.mac_key), picture)
    except ValueError as exc:
        raise TraceError(str(exc)) from exc
    page = document.pdf_pages(out, 1)
    got = spread.decode(page[0], keys.spread_key, keys.mac_key) if page else None
    found = document.read_token(document.pdf_token(out) or b"", _OneKey(keys))
    if got is None or not got.found or got.mark_id != mark_id or not found or found[0] != mark_id:
        raise TraceError("the mark could not be read back from the output")
    return out, round(float(document.page_psnr(data, out)), 1), (["scan"] if scans else []) + ["page", "file"]


def _mark_office(data: bytes, keys, mark_id: int, use_trustmark: bool) -> tuple[bytes, float | None, list[str]]:
    def picture(raw: bytes) -> bytes | None:
        try:
            return _mark_image(raw, keys, mark_id, use_trustmark)[0]
        except (TraceError, UnsupportedFile, ValueError):
            return None  # too small or unusual to carry a mark: left as it was

    out, pictures = document.mark_office(data, keys, mark_id, picture)
    found = document.read_token(document.office_token(out) or b"", _OneKey(keys))
    if not found or found[0] != mark_id:
        raise TraceError("the mark could not be read back from the output")
    return out, None, (["pictures"] if pictures else []) + ["file"]


class _OneKey:
    def __init__(self, keys):
        self.keys = keys

    def all(self):
        return (self.keys,)


def mark(data: bytes, keyring: Keyring, *, recipient: str | None = None, purpose: str = "",
         label_sha256: str | None = None, use_trustmark: bool | None = None) -> Marked:
    """Embed a fresh mark in an image, a PDF or an Office file. Pass ``recipient`` (the
    receipt then carries the label in plain text) or only ``label_sha256`` (the names
    never reach this process)."""
    if not recipient and not label_sha256:
        raise ValueError("a recipient or a label hash is required")
    kind = sniff(data)
    if not traceable(kind):
        raise UnsupportedFile("Trace marks images, PDFs and Word, Excel and PowerPoint files")
    keys = keyring.current
    mark_id = payload.new_mark_id()
    if use_trustmark is None:
        use_trustmark = trustmark_layer.available()
    with reading(kind):
        if kind is FileKind.PDF:
            out, psnr, layers = _mark_pdf(data, keys, mark_id, use_trustmark)
        elif kind in document.OFFICE:
            out, psnr, layers = _mark_office(data, keys, mark_id, use_trustmark)
        else:
            out, psnr, layers = _mark_image(data, keys, mark_id, use_trustmark)

    label = receipt.make_label(recipient, purpose) if recipient else None
    digest = receipt.label_digest(label) if label else label_sha256
    out_kind = sniff(out)
    rec = receipt.issue(keys, mark_id=mark_id, file_sha256=sha256(out), source_sha256=sha256(data),
                        label_sha256=digest, media_type=MEDIA.get(out_kind, "application/octet-stream"),
                        layers=layers, label=label)
    return Marked(out, mark_id, rec, psnr, layers)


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
    kind = sniff(data)
    if not traceable(kind):
        raise UnsupportedFile("Trace reads images, PDFs and Word, Excel and PowerPoint files")
    with reading(kind):
        if kind is FileKind.PDF or kind in document.OFFICE:
            return _read_document(data, kind, keyring, use_trustmark)
        return _read_view(_quick_view(data), keyring, TraceResult(False, file_sha256=sha256(data)), use_trustmark)


def _read_document(data: bytes, kind: FileKind, keyring: Keyring, use_trustmark: bool | None) -> TraceResult:
    """The file layer, then the pictures: each page of a PDF as shown, or each picture
    inside an Office file."""
    result = TraceResult(False, file_sha256=sha256(data))
    raw = document.pdf_token(data) if kind is FileKind.PDF else document.office_token(data)
    found = document.read_token(raw or b"", keyring)
    result.layers["file"] = {"found": found is not None}
    if kind is FileKind.PDF:
        views = [("page", v) for v in document.pdf_pages(data)]
    else:
        views = [("picture", _quick_view(raw_pic)) for _, raw_pic in document.office_pictures(data)]
    for where, view in views:
        seen = _read_view(view, keyring, TraceResult(False), use_trustmark)
        if seen.found:
            result.layers[where] = {"found": True, **seen.layers}
            if seen.authenticated or not result.found:
                result.found, result.mark_id, result.authenticated = True, seen.mark_id, seen.authenticated
                result.confidence, result.key_id = seen.confidence, seen.key_id
            break
    else:
        if views:
            result.layers[views[0][0]] = {"found": False}
    if found is not None:
        mark_id, keys = found
        if result.found and result.mark_id != f"{mark_id:016x}":
            result.layers["file"]["conflict"] = True  # two different marks: the picture layer wins
        elif not result.found:
            result.found, result.authenticated, result.mark_id = True, True, f"{mark_id:016x}"
            result.confidence, result.key_id = 1.0, keys.key_id
    return result


def _read_view(view: np.ndarray, keyring: Keyring, result: TraceResult, use_trustmark: bool | None) -> TraceResult:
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

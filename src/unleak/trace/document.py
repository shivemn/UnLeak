"""Trace for PDFs and Office files.

PDF, up to three layers:
  scan  On a scanned page with an 8-bit picture, the image mark in the picture's own
        pixels, so removing the overlay below does not remove the mark.
  page  A faint keyed pattern laid over every page: the spread-spectrum tile used for
        images, as a see-through overlay that darkens the page by a level or two. It
        is read from the PDF itself and from screenshots or photos of a page (the
        image reader finds it). It is drawn above everything, so scans carry it too.
  file  The mark ID and a keyed check value as the PDF's permanent document ID
        (the first trailer /ID), which tools normally keep when they re-save a file.

Word, Excel and PowerPoint, two layers:
  pictures  Every picture inside gets the image mark.
  file      The same token as a "DocumentId" custom document property.

The file layers survive forwarding but are easy to strip on purpose; the page and
picture layers survive screenshots, printing to PDF and re-encoding.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import secrets
import uuid

import numpy as np

from unleak.core.contracts import FileKind
from unleak.trace import spread

OFFICE = {FileKind.DOCX, FileKind.XLSX, FileKind.PPTX}

# Page layer strength, in luminance levels (RMS) on white paper, and the even darkening
# that keeps the see-through overlay within range: about 1% darker and 44 dB.
PAGE_STRENGTH = 1.0
PAGE_OFFSET = 2.5 * PAGE_STRENGTH
READ_PAGES = 3  # pages rendered when reading a suspect PDF
READ_SHORT_SIDE = 2 * spread.REF_SHORT_SIDE

_FILE_DOMAIN = b"unleak-trace-file-v1"
PROPERTY = "DocumentId"


# ---- the file token ------------------------------------------------------------------

def token(mark_id: int, mac_key: bytes) -> bytes:
    """16 bytes: the mark ID and a 64-bit keyed check value."""
    tag = hmac.new(mac_key, _FILE_DOMAIN + mark_id.to_bytes(8, "big"), hashlib.sha256).digest()[:8]
    return mark_id.to_bytes(8, "big") + tag


def read_token(raw: bytes, keyring) -> tuple[int, object] | None:
    """(mark ID, keys) if ``raw`` is a token made with one of the keyring's keys."""
    if len(raw) != 16:
        return None
    mark_id = int.from_bytes(raw[:8], "big")
    for keys in keyring.all():
        if hmac.compare_digest(token(mark_id, keys.mac_key), raw):
            return mark_id, keys
    return None


# ---- PDF ------------------------------------------------------------------------------

def _overlay_tile(spread_key: bytes, code: np.ndarray) -> bytes:
    """The keyed tile as a black PNG whose transparency carries the pattern. Drawn over
    the page it darkens it by PAGE_OFFSET levels on average; the variations are the
    tile (inverted, because covering a page darkens it)."""
    from PIL import Image

    tile = spread.mark_tile(spread_key, code)
    alpha = np.clip((PAGE_OFFSET - PAGE_STRENGTH * tile) / 255.0, 0, 1)
    rgba = np.zeros((*tile.shape, 4), np.uint8)
    rgba[..., 3] = np.round(alpha * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def _mark_scans(doc, mark_picture) -> int:
    """Mark the picture of every scanned page in its own pixels; returns how many."""
    from unleak.formats.pdf import scan

    marked = 0
    for page in doc:
        if not scan.is_scanned(page):
            continue
        images = page.get_images(full=True)
        if not images:
            continue
        xref = max(images, key=lambda im: im[2] * im[3])[0]  # the largest picture: the scan itself
        info = doc.extract_image(xref)
        if info.get("bpc") != 8 or info.get("ext") not in ("jpeg", "png"):
            continue  # 1-bit fax or JBIG2 pages, JPEG 2000: the page layer covers them
        out = mark_picture(info["image"])
        if out is not None:
            page.replace_image(xref, stream=out)
            marked += 1
    return marked


def mark_pdf(data: bytes, keys, mark_id: int, code: np.ndarray, mark_picture=None) -> tuple[bytes, int]:
    """The marked PDF, and how many scanned pages carry the mark in their own pixels."""
    import pikepdf
    import pymupdf

    png = _overlay_tile(keys.spread_key, code)
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("the PDF is password-protected")
        scans = _mark_scans(doc, mark_picture) if mark_picture else 0
        xref = 0
        for page in doc:
            r = page.rect
            side = min(r.width, r.height) * spread.TILE / spread.REF_SHORT_SIDE  # one tile, in points
            y = 0.0
            while y < r.height:
                x = 0.0
                while x < r.width:
                    xref = page.insert_image(pymupdf.Rect(x, y, x + side, y + side), stream=None if xref else png,
                                             xref=xref, overlay=True)
                    x += side
                y += side
        drawn = doc.tobytes(garbage=3, deflate=True)
    with pikepdf.open(io.BytesIO(drawn)) as pdf:
        pdf.trailer.ID = pikepdf.Array([pikepdf.String(token(mark_id, keys.mac_key)),
                                        pikepdf.String(secrets.token_bytes(16))])
        out = io.BytesIO()
        pdf.save(out, static_id=True)  # keep the /ID just set: qpdf would otherwise make its own
        return out.getvalue(), scans


def pdf_pages(data: bytes, pages: int = READ_PAGES, short_side: int = READ_SHORT_SIDE) -> list[np.ndarray]:
    import pymupdf

    out = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in list(doc)[:pages]:
            zoom = short_side / max(1.0, min(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            out.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].copy())
    return out


def pdf_token(data: bytes) -> bytes | None:
    import pikepdf

    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            ident = pdf.trailer.get("/ID")
            return bytes(ident[0]) if ident is not None and len(ident) else None
    except pikepdf.PdfError:
        return None


def page_psnr(before: bytes, after: bytes) -> float:
    a, b = pdf_pages(before, 1, spread.REF_SHORT_SIDE)[0], pdf_pages(after, 1, spread.REF_SHORT_SIDE)[0]
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float("inf")


# ---- Office ----------------------------------------------------------------------------

_CUSTOM = "docProps/custom.xml"
_CUSTOM_NS = "http://schemas.openxmlformats.org/officeDocument/2006/custom-properties"
_VT_NS = "http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"
_CUSTOM_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/custom-properties"
_CUSTOM_TYPE = "application/vnd.openxmlformats-officedocument.custom-properties+xml"
_FMTID = "{D5CDD505-2E9C-101B-9397-08002B2CF9AE}"


def _guid(raw: bytes) -> str:
    return "{" + str(uuid.UUID(bytes=raw)).upper() + "}"


def _add_part(pkg, name: str, data: bytes) -> None:
    import zipfile

    if name not in pkg.parts:
        info = zipfile.ZipInfo(name, date_time=pkg.infos[0].date_time if pkg.infos else (1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        pkg.infos.append(info)
    pkg.parts[name] = data


def _set_property(pkg, value: str) -> None:
    from lxml import etree

    from unleak.formats.office.ooxml import parse_xml, serialise

    if _CUSTOM in pkg.parts:
        root = parse_xml(pkg.parts[_CUSTOM])
    else:
        root = etree.Element(f"{{{_CUSTOM_NS}}}Properties", nsmap={None: _CUSTOM_NS, "vt": _VT_NS})
    for prop in list(root):
        if prop.get("name") == PROPERTY:
            root.remove(prop)
    pids = [int(p.get("pid", "1")) for p in root]
    prop = etree.SubElement(root, f"{{{_CUSTOM_NS}}}property", fmtid=_FMTID, pid=str(max(pids, default=1) + 1),
                            name=PROPERTY)
    etree.SubElement(prop, f"{{{_VT_NS}}}lpwstr").text = value
    _add_part(pkg, _CUSTOM, serialise(root))

    types = parse_xml(pkg.parts["[Content_Types].xml"])
    if not any(el.get("PartName") == "/" + _CUSTOM for el in types):
        ns = types.nsmap.get(None)
        etree.SubElement(types, f"{{{ns}}}Override", PartName="/" + _CUSTOM, ContentType=_CUSTOM_TYPE)
        pkg.parts["[Content_Types].xml"] = serialise(types)
    rels = parse_xml(pkg.parts["_rels/.rels"])
    if not any(r.get("Type") == _CUSTOM_REL for r in rels):
        ns = rels.nsmap.get(None)
        ids = {r.get("Id") for r in rels}
        n = 1
        while f"rId{n}" in ids:
            n += 1
        etree.SubElement(rels, f"{{{ns}}}Relationship", Id=f"rId{n}", Type=_CUSTOM_REL, Target=_CUSTOM)
        pkg.parts["_rels/.rels"] = serialise(rels)


def office_token(data: bytes) -> bytes | None:
    from unleak.formats.office.ooxml import Package, parse_xml

    try:
        pkg = Package.read(data)
        root = parse_xml(pkg.parts[_CUSTOM])
    except (KeyError, ValueError, OSError):
        return None
    for prop in root:
        if prop.get("name") == PROPERTY and len(prop):
            try:
                return uuid.UUID(prop[0].text or "").bytes
            except ValueError:
                return None
    return None


def office_pictures(data: bytes) -> list[tuple[str, bytes]]:
    from unleak.formats.office.media import media_parts
    from unleak.formats.office.ooxml import Package

    pkg = Package.read(data)
    readable, _ = media_parts(pkg)
    return [(name, pkg.parts[name]) for name, _ in readable]


def mark_office(data: bytes, keys, mark_id: int, mark_picture) -> tuple[bytes, int]:
    """The file token as a property, and ``mark_picture(bytes) -> bytes | None`` on every
    picture it can mark (same format back, or the picture is left as it was)."""
    from unleak.core.sniff import sniff
    from unleak.formats.office.media import media_parts
    from unleak.formats.office.ooxml import Package

    pkg = Package.read(data)
    marked = 0
    for name, kind in media_parts(pkg)[0]:
        out = mark_picture(pkg.parts[name])
        if out is not None and sniff(out) is kind:
            pkg.parts[name] = out
            marked += 1
    _set_property(pkg, _guid(token(mark_id, keys.mac_key)))
    return pkg.write(), marked

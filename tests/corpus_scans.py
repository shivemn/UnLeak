"""Synthetic scanned PDFs: pages that are pictures of SPECIMEN documents, with the
invented identifiers from ``corpus``, a little scanner noise, and optionally an
invisible OCR text layer like the ones scanners and OCR tools add."""

from __future__ import annotations

import io

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from corpus import AADHAAR, LINES, PAN, SECRETS, Sample
from corpus_images import _font, id_card

DPI = 200
A4 = (595, 842)


def page_image(lines: list[str] = LINES, pt: float = 11) -> Image.Image:
    w, h = int(8.27 * DPI), int(11.69 * DPI)
    img = Image.new("L", (w, h), 245)
    d = ImageDraw.Draw(img)
    px = int(pt / 72 * DPI)
    y = DPI
    for line in lines:
        d.text((DPI, y), line, fill=20, font=_font(px))
        y += int(px * 1.6)
    noise = np.random.default_rng(0).normal(0, 6, (h, w))
    return Image.fromarray(np.clip(np.asarray(img) + noise, 0, 255).astype(np.uint8))


def _encode(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    if fmt == "jpeg":
        img.save(buf, "JPEG", quality=80)
    elif fmt == "png1":
        img.point(lambda v: 255 if v > 128 else 0).convert("1").save(buf, "PNG")
    elif fmt == "jpx":
        img.save(buf, "JPEG2000")
    else:
        raise ValueError(fmt)
    return buf.getvalue()


def _ocr_layer(page: pymupdf.Page, lines: list[str], pt: float = 11) -> None:
    """Invisible text where each line is drawn, as OCR tools do (render mode 3)."""
    y = 72 + pt  # the picture's 1-inch margin, then the first baseline
    for line in lines:
        page.insert_text((72, y), line, fontsize=pt, render_mode=3)
        y += pt * 1.6


def scanned_pdf(fmt: str = "jpeg", rotation: int = 0, ocr_layer: bool = False, pages: int = 1) -> Sample:
    """``rotation``: the page's /Rotate. As scanners do, the picture is stored turned
    the other way, so the page still displays upright."""
    doc = pymupdf.open()
    data = _encode(page_image().rotate(rotation, expand=True), fmt)  # PIL turns anticlockwise
    w, h = (A4[1], A4[0]) if rotation in (90, 270) else A4
    for _ in range(pages):
        page = doc.new_page(width=w, height=h)
        page.insert_image(page.rect, stream=data)
        if rotation:
            page.set_rotation(rotation)
        if ocr_layer:
            _ocr_layer(page, LINES)
    return Sample(doc.tobytes(), list(SECRETS))


def ccitt_pdf() -> Sample:
    """A bilevel scan stored as CCITT Group 4, as office scanners write them."""
    import pikepdf
    import tifffile

    from PIL import ImageOps

    # Pillow's 1-bit TIFF stores white as 1, which CCITT (BlackIs1 false) reads as black: code
    # the inverse, so the page shows black ink on white paper as a real fax does.
    bw = ImageOps.invert(page_image().point(lambda v: 255 if v > 128 else 0)).convert("1")
    buf = io.BytesIO()
    bw.save(buf, "TIFF", compression="group4", strip_size=1 << 30)  # one strip: one CCITT stream
    with tifffile.TiffFile(io.BytesIO(buf.getvalue())) as tif:
        p = tif.pages[0]
        assert len(p.dataoffsets) == 1
        raw = buf.getvalue()[p.dataoffsets[0]:p.dataoffsets[0] + p.databytecounts[0]]
        w, h = p.imagewidth, p.imagelength
    pdf = pikepdf.new()
    image = pikepdf.Stream(pdf, raw)
    image.Type, image.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    image.Width, image.Height, image.BitsPerComponent = w, h, 1
    image.ColorSpace = pikepdf.Name.DeviceGray
    image.Filter = pikepdf.Name.CCITTFaxDecode
    image.DecodeParms = pikepdf.Dictionary(K=-1, Columns=w, Rows=h, BlackIs1=False)
    content = pikepdf.Stream(pdf, f"q {A4[0]} 0 0 {A4[1]} 0 0 cm /Im0 Do Q".encode())
    pdf.pages.append(pikepdf.Page(pikepdf.Dictionary(
        Type=pikepdf.Name.Page, MediaBox=[0, 0, *A4], Contents=content,
        Resources=pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image)))))
    out = io.BytesIO()
    pdf.save(out)
    return Sample(out.getvalue(), list(SECRETS))


def jbig2_pdf() -> Sample:
    """A bilevel scan stored as JBIG2, as Acrobat and many scanners write them. No JBIG2
    encoder is at hand, so the page is coded with MMR (JBIG2's own CCITT Group 4 mode,
    which every JBIG2 decoder must read) and wrapped in JBIG2 segments by hand."""
    import struct

    import pikepdf
    import tifffile
    from PIL import ImageOps

    # JBIG2 stores ink as 1; Pillow's 1-bit TIFF stores white as 1, so code the inverse.
    ink = ImageOps.invert(page_image().point(lambda v: 255 if v > 128 else 0)).convert("1")
    buf = io.BytesIO()
    ink.save(buf, "TIFF", compression="group4", strip_size=1 << 30)
    with tifffile.TiffFile(io.BytesIO(buf.getvalue())) as tif:
        p = tif.pages[0]
        mmr = buf.getvalue()[p.dataoffsets[0]:p.dataoffsets[0] + p.databytecounts[0]]
        w, h = p.imagewidth, p.imagelength

    def segment(number: int, kind: int, data: bytes) -> bytes:
        # number, flags (type), no referred-to segments, page 1, data length
        return struct.pack(">IBBBI", number, kind, 0, 1, len(data)) + data

    page_info = struct.pack(">IIIIBH", w, h, 200, 200, 0, 0)
    region = struct.pack(">IIIIB", w, h, 0, 0, 0) + b"\x01" + mmr  # immediate lossless generic region, MMR
    pdf = pikepdf.new()
    image = pikepdf.Stream(pdf, segment(0, 48, page_info) + segment(1, 38, region))
    image.Type, image.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
    image.Width, image.Height, image.BitsPerComponent = w, h, 1
    image.ColorSpace = pikepdf.Name.DeviceGray
    image.Filter = pikepdf.Name.JBIG2Decode
    content = pikepdf.Stream(pdf, f"q {A4[0]} 0 0 {A4[1]} 0 0 cm /Im0 Do Q".encode())
    pdf.pages.append(pikepdf.Page(pikepdf.Dictionary(
        Type=pikepdf.Name.Page, MediaBox=[0, 0, *A4], Contents=content,
        Resources=pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image)))))
    out = io.BytesIO()
    pdf.save(out)
    return Sample(out.getvalue(), list(SECRETS))


def scanned_id_pdf() -> Sample:
    """A photocopied Aadhaar-style card on an A4 page: face, number and QR code."""
    doc = pymupdf.open()
    page = doc.new_page(width=A4[0], height=A4[1])
    page.insert_image(pymupdf.Rect(60, 80, 535, 378), stream=id_card().data)
    page.insert_image(pymupdf.Rect(60, 400, 535, 780), stream=_encode(page_image(LINES[:4]), "jpeg"))
    return Sample(doc.tobytes(), [AADHAAR, PAN])


def mixed_pdf() -> Sample:
    """A typed first page and a scanned second page."""
    doc = pymupdf.open()
    page = doc.new_page(width=A4[0], height=A4[1])
    page.insert_text((72, 90), f"Typed page. PAN {PAN}", fontsize=11)
    page.insert_image(pymupdf.Rect(480, 40, 540, 80), stream=_encode(page_image(["logo"]), "jpeg"))
    scan = doc.new_page(width=A4[0], height=A4[1])
    scan.insert_image(scan.rect, stream=_encode(page_image(), "jpeg"))
    return Sample(doc.tobytes(), list(SECRETS))


def badly_redacted_scan() -> Sample:
    """Someone blacked out the PAN in the picture but left the OCR layer, which still
    holds it: copy and paste recovers what the image no longer shows."""
    img = page_image()
    ImageDraw.Draw(img).rectangle((DPI, DPI + 2 * int(11 / 72 * DPI * 1.6) - 10, DPI + 900,
                                   DPI + 3 * int(11 / 72 * DPI * 1.6) - 5), fill=0)
    doc = pymupdf.open()
    page = doc.new_page(width=A4[0], height=A4[1])
    page.insert_image(page.rect, stream=_encode(img, "jpeg"))
    _ocr_layer(page, LINES)
    return Sample(doc.tobytes(), [PAN])

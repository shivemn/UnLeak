"""Documents with pictures pasted in: the SPECIMEN Aadhaar card from ``corpus_images``
(with GPS in its EXIF, as a phone photo would have) inside Word, PowerPoint and
Excel files, and on a typed PDF page."""

from __future__ import annotations

import io

import pymupdf
from PIL import Image

from corpus import AADHAAR, PAN, Sample
from corpus_images import _exif, id_card


def card_jpeg() -> bytes:
    """The ID card as a phone photo: JPEG with GPS and camera details."""
    img = Image.open(io.BytesIO(id_card().data))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92, exif=_exif(gps=True))
    return buf.getvalue()


def docx_with_card() -> Sample:
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    doc.add_paragraph(f"SPECIMEN KYC letter. PAN {PAN}.")
    doc.add_picture(io.BytesIO(card_jpeg()), width=Inches(5))
    doc.add_paragraph("Please find my Aadhaar card attached above.")
    buf = io.BytesIO()
    doc.save(buf)
    return Sample(buf.getvalue(), [AADHAAR, PAN])


def pptx_with_card() -> Sample:
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "SPECIMEN onboarding"
    slide.shapes.add_picture(io.BytesIO(card_jpeg()), Inches(1), Inches(1.6), width=Inches(7))
    buf = io.BytesIO()
    prs.save(buf)
    return Sample(buf.getvalue(), [AADHAAR])


def xlsx_with_card() -> Sample:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XlImage

    wb = Workbook()
    ws = wb.active
    ws["A1"] = "SPECIMEN register"
    ws.add_image(XlImage(io.BytesIO(card_jpeg())), "B3")
    buf = io.BytesIO()
    wb.save(buf)
    return Sample(buf.getvalue(), [AADHAAR])


def pdf_with_card() -> Sample:
    """A typed letter with the card pasted in: the page is mostly text, not a scan."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    for line in ("SPECIMEN KYC letter", f"PAN {PAN}", "My Aadhaar card is pasted below.",
                 "Purpose: rental agreement", *["Lorem ipsum dolor sit amet."] * 6):
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    page.insert_image(pymupdf.Rect(72, 300, 392, 501), stream=card_jpeg())
    return Sample(doc.tobytes(), [AADHAAR, PAN])


# ---- drawings: EMF, WMF, SVG and GIF ------------------------------------------------------

def emf(text: str, plus_text: str) -> bytes:
    """A minimal EMF: one EXTTEXTOUTW record with ``text`` and an EMF+ DrawString with ``plus_text``."""
    import struct

    def record(rtype: int, body: bytes) -> bytes:
        body += b"\x00" * (-len(body) % 4)
        return struct.pack("<II", rtype, 8 + len(body)) + body

    s = text.encode("utf-16-le")
    s += b"\x00" * (-len(s) % 4)
    emrtext = struct.pack("<iiIII4iI", 10, 10, len(text), 76, 0, 0, 0, 100, 20, 76 + len(s)) + s
    exttext = record(84, struct.pack("<4iIff", 0, 0, 100, 20, 1, 1.0, 1.0) + emrtext + b"\x00" * 4 * len(text))
    p = plus_text.encode("utf-16-le")
    p += b"\x00" * (-len(p) % 4)
    draw = struct.pack("<HHII", 0x401C, 0, 12 + 28 + len(p), 28 + len(p)) + \
        struct.pack("<III4f", 0, 0, len(plus_text), 0, 0, 100, 20) + p
    comment = record(70, struct.pack("<I", 4 + len(draw)) + b"EMF+" + draw)
    eof = record(14, struct.pack("<III", 0, 16, 20))
    body = exttext + comment + eof
    header = struct.pack("<II4i4i4sIIIHHIIIiiii", 1, 88, 0, 0, 100, 20, 0, 0, 1000, 200, b" EMF", 0x10000,
                         88 + len(body), 4, 1, 0, 0, 0, 0, 1024, 768, 320, 240)
    return header + body


def emf_with_bitmap(png: bytes, bpp: int = 24, compression: int = 0) -> bytes:
    """An EMF whose only content is an EMR_STRETCHDIBITS record holding ``png``'s pixels as an
    uncompressed bottom-up DIB of ``bpp`` bits (8: with a 256-entry grey palette)."""
    import struct

    import numpy as np

    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    h, w = rgb.shape[:2]
    stride = (w * bpp + 31) // 32 * 4
    rows = np.zeros((h, stride), np.uint8)
    if bpp == 8:
        rows[:, :w] = rgb.mean(axis=2).astype(np.uint8)
        palette = b"".join(bytes((i, i, i, 0)) for i in range(256))
    else:
        n = bpp // 8
        px = np.zeros((h, w, n), np.uint8)
        px[:, :, :3] = rgb[:, :, ::-1]  # BGR
        rows[:, :w * n] = px.reshape(h, w * n)
        palette = b""
    bits = rows[::-1].tobytes()  # bottom-up
    bmi = struct.pack("<IiiHHIIiiII", 40, w, h, 1, bpp, compression, len(bits), 2835, 2835,
                      256 if bpp == 8 else 0, 0) + palette
    fixed = 80
    record_size = fixed + len(bmi) + len(bits)
    record = struct.pack("<II4i6i4I2I2i", 81, record_size, 0, 0, w, h, 0, 0, 0, 0, w, h,
                         fixed, len(bmi), fixed + len(bmi), len(bits), 0, 0x00CC0020, w, h) + bmi + bits
    eof = struct.pack("<IIIII", 14, 20, 0, 16, 20)
    body = record + eof
    header = struct.pack("<II4i4i4sIIIHHIIIiiii", 1, 88, 0, 0, w, h, 0, 0, w * 10, h * 10, b" EMF", 0x10000,
                         88 + len(body), 2, 1, 0, 0, 0, 0, 1024, 768, 320, 240)
    return header + body


def wmf(text: str) -> bytes:
    """A minimal WMF with one EXTTEXTOUT record."""
    import struct

    s = text.encode("cp1252")
    s += b"\x00" * (len(s) % 2)
    ext = struct.pack("<IHhhhH", (6 + 8 + len(s)) // 2, 0x0A32, 10, 10, len(text), 0) + s
    eof = struct.pack("<IH", 3, 0)
    body = ext + eof
    header = struct.pack("<HHHIHIH", 1, 9, 0x0300, (18 + len(body)) // 2, 0, len(ext) // 2, 0)
    return header + body


def text_png(text: str, size=(900, 160)) -> bytes:
    from PIL import ImageDraw

    from corpus_images import _font

    img = Image.new("RGB", size, "white")
    ImageDraw.Draw(img).text((20, 50), text, fill="black", font=_font(48))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def svg(text: str, picture: bytes) -> bytes:
    import base64

    uri = "data:image/png;base64," + base64.b64encode(picture).decode()
    return (f'<?xml version="1.0" encoding="UTF-8"?><svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink" width="900" height="400"><title>Diagram</title>'
            f'<text x="10" y="40">Holder: <tspan>{text}</tspan></text>'
            f'<image x="0" y="200" width="900" height="160" xlink:href="{uri}"/></svg>').encode()


def gif(text: str) -> bytes:
    img = Image.open(io.BytesIO(text_png(text))).convert("P", palette=Image.Palette.ADAPTIVE, colors=16)
    buf = io.BytesIO()
    img.save(buf, "GIF")
    return buf.getvalue()


def docx_with_drawings() -> Sample:
    """A Word file whose media holds an EMF chart, a WMF drawing, an SVG and a GIF, each with
    identifiers in it (added as parts; the body references only a photo)."""
    import zipfile

    from corpus import PHONE

    base = docx_with_card().data
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(base)) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info.filename))
        dst.writestr("word/media/chart.emf", emf(f"PAN {PAN}", f"Call {PHONE}"))
        dst.writestr("word/media/old.wmf", wmf(f"Mobile {PHONE}"))
        dst.writestr("word/media/diagram.svg", svg(f"PAN {PAN}", text_png(f"Aadhaar {AADHAAR}")))
        dst.writestr("word/media/scan.gif", gif(f"Aadhaar {AADHAAR}"))
    return Sample(out.getvalue(), [AADHAAR, PAN, PHONE])

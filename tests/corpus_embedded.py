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

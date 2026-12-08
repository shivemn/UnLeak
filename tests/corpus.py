"""Synthetic test documents. Every identifier is generated; none belongs to a real person.

Each builder returns bytes plus the sensitive values it planted, so tests can
prove those values are gone after redaction.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from email.message import EmailMessage

import pymupdf

from unleak.core.pii.validators import gstin_check_char, verhoeff_check_digit


def aadhaar(seed: str = "23456789012") -> str:
    digits = seed + verhoeff_check_digit(seed)
    return f"{digits[:4]} {digits[4:8]} {digits[8:]}"


def gstin(seed: str = "27AAPFU0939F1Z") -> str:
    return seed + gstin_check_char(seed)


AADHAAR = aadhaar()
PAN = "ABCPE1234F"
PHONE = "+91 98765 43210"
EMAIL = "rahul.sharma@example.com"
UPI = "rahul.s@okaxis"
IFSC = "HDFC0001234"
GSTIN = gstin()
VEHICLE = "MH 12 AB 1234"

SECRETS = [AADHAAR, PAN, PHONE, EMAIL, UPI, IFSC, GSTIN, VEHICLE]

PARAGRAPH = (
    f"Applicant Aadhaar {AADHAAR}, PAN {PAN}, mobile {PHONE}, email {EMAIL}. "
    f"Refund to UPI {UPI} or IFSC {IFSC}. GSTIN {GSTIN}. Vehicle {VEHICLE}."
)
LINES = [
    "SPECIMEN - SYNTHETIC TEST DOCUMENT",
    f"Aadhaar: {AADHAAR}",
    f"PAN: {PAN}",
    f"Mobile: {PHONE}",
    f"Email: {EMAIL}",
    f"UPI: {UPI}",
    f"IFSC: {IFSC}",
    f"GSTIN: {GSTIN}",
    f"Vehicle: {VEHICLE}",
    "Purpose: rental agreement",
]


@dataclass
class Sample:
    data: bytes
    secrets: list[str] = field(default_factory=list)


def _new_pdf_page(doc: pymupdf.Document, lines: list[str] = LINES) -> pymupdf.Page:
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    return page


def clean_pdf() -> Sample:
    doc = pymupdf.open()
    _new_pdf_page(doc)
    doc.set_metadata({"author": "Test Author", "title": "Specimen"})
    return Sample(doc.tobytes(), list(SECRETS))


def overlay_pdf() -> Sample:
    """The classic failure: black boxes drawn over text that is still there."""
    doc = pymupdf.open()
    page = _new_pdf_page(doc)
    for needle in (AADHAAR, PAN):
        for rect in page.search_for(needle):
            page.draw_rect(rect, color=None, fill=(0, 0, 0))
    return Sample(doc.tobytes(), [AADHAAR, PAN])


def square_annot_pdf() -> Sample:
    doc = pymupdf.open()
    page = _new_pdf_page(doc)
    rect = page.search_for(PHONE)[0]
    annot = page.add_rect_annot(rect)
    annot.set_colors(stroke=(0, 0, 0), fill=(0, 0, 0))
    annot.update()
    return Sample(doc.tobytes(), [PHONE])


def unapplied_redaction_pdf() -> Sample:
    doc = pymupdf.open()
    page = _new_pdf_page(doc)
    page.add_redact_annot(page.search_for(EMAIL)[0], fill=(0, 0, 0))
    return Sample(doc.tobytes(), [EMAIL])


def hidden_text_pdf() -> Sample:
    """Invisible OCR-style layer and white text holding an identifier."""
    doc = pymupdf.open()
    page = _new_pdf_page(doc, ["Scanned page"])
    page.insert_text((72, 200), f"OCR layer Aadhaar {AADHAAR}", fontsize=11, render_mode=3)
    page.insert_text((72, 240), f"PAN {PAN}", fontsize=11, color=(1, 1, 1))
    return Sample(doc.tobytes(), [AADHAAR, PAN])


def revision_pdf() -> Sample:
    """Incremental save: the first revision still holds the removed text."""
    import os
    import tempfile

    doc = pymupdf.open()
    _new_pdf_page(doc)
    fd, path = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    try:
        doc.save(path)
        inc = pymupdf.open(path)
        page = inc[0]
        for rect in page.search_for(AADHAAR):
            page.add_redact_annot(rect, fill=(0, 0, 0))
        page.apply_redactions()
        inc.save(path, incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)
        inc.close()
        with open(path, "rb") as fh:
            data = fh.read()
    finally:
        os.remove(path)
    return Sample(data, [AADHAAR])


def extras_pdf() -> Sample:
    """Comment, form field, attachment, JavaScript and metadata."""
    doc = pymupdf.open()
    page = _new_pdf_page(doc, ["Form"])
    annot = page.add_text_annot((300, 72), f"Call him on {PHONE}")
    annot.update()
    widget = pymupdf.Widget()
    widget.field_name = "pan"
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    widget.rect = pymupdf.Rect(72, 120, 300, 140)
    widget.field_value = PAN
    page.add_widget(widget)
    doc.embfile_add("notes.txt", f"Aadhaar {AADHAAR}".encode())
    doc.set_metadata({"author": "Rahul Sharma", "title": "Application"})
    data = doc.tobytes()
    import pikepdf

    with pikepdf.open(io.BytesIO(data)) as pdf:
        pdf.Root.OpenAction = pikepdf.Dictionary(S=pikepdf.Name.JavaScript, JS=pikepdf.String("app.alert(1)"))
        out = io.BytesIO()
        pdf.save(out)
    return Sample(out.getvalue(), [PHONE, PAN, AADHAAR])


def image_under_box_pdf() -> Sample:
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), 0)
    for x in range(64):
        for y in range(64):
            pix.set_pixel(x, y, ((x * 4) % 256, (y * 4) % 256, 128))
    rect = pymupdf.Rect(72, 72, 272, 272)
    page.insert_image(rect, pixmap=pix)
    page.draw_rect(pymupdf.Rect(100, 100, 200, 200), color=None, fill=(0, 0, 0))
    return Sample(doc.tobytes(), [])


# ---------------------------------------------------------------- Office files

_CT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">{}</Types>"""


def docx_with_split_runs() -> Sample:
    """Word file with an Aadhaar split across runs, a tracked deletion, a comment and metadata."""
    from docx import Document

    d = Document()
    p = d.add_paragraph("Aadhaar ")
    digits = AADHAAR
    p.add_run(digits[:4]).bold = True
    p.add_run(digits[4:9])
    p.add_run(digits[9:]).italic = True
    d.add_paragraph(f"PAN {PAN} and mobile {PHONE}.")
    section = d.sections[0]
    section.header.paragraphs[0].text = f"Contact {EMAIL}"
    table = d.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "UPI"
    table.cell(0, 1).text = UPI
    d.core_properties.author = "Rahul Sharma"
    buf = io.BytesIO()
    d.save(buf)
    data = buf.getvalue()

    # Add a tracked deletion (still holding text) and a comment by editing the XML.
    zin = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            content = zin.read(item.filename)
            if item.filename == "word/document.xml":
                xml = content.decode()
                deletion = (
                    '<w:p><w:del w:id="1" w:author="x" w:date="2026-01-01T00:00:00Z">'
                    f'<w:r><w:delText>Old PAN {PAN}</w:delText></w:r></w:del></w:p>'
                )
                xml = xml.replace("<w:sectPr", deletion + "<w:sectPr", 1)
                content = xml.encode()
            zout.writestr(item, content)
    return Sample(out.getvalue(), [AADHAAR, PAN, PHONE, EMAIL, UPI])


def xlsx_sample() -> Sample:
    from openpyxl import Workbook
    from openpyxl.comments import Comment

    wb = Workbook()
    ws = wb.active
    ws.title = "Customers"
    ws.append(["Name", "Aadhaar", "PAN", "Mobile"])
    ws.append(["Specimen", int(AADHAAR.replace(" ", "")), PAN, PHONE])
    ws["E2"] = f"Email {EMAIL}"
    ws["B2"].comment = Comment(f"UPI {UPI}", "tester")
    hidden = wb.create_sheet("Hidden")
    hidden["A1"] = f"IFSC {IFSC}"
    hidden.sheet_state = "hidden"
    wb.properties.creator = "Rahul Sharma"
    buf = io.BytesIO()
    wb.save(buf)
    return Sample(buf.getvalue(), [AADHAAR, PAN, PHONE, EMAIL, UPI, IFSC])


def pptx_sample() -> Sample:
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Customer"
    box = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(6), Inches(1))
    tf = box.text_frame
    tf.text = f"Aadhaar {AADHAAR[:7]}"
    run = tf.paragraphs[0].add_run()
    run.text = AADHAAR[7:]
    slide.notes_slide.notes_text_frame.text = f"PAN {PAN}, mobile {PHONE}"
    prs.core_properties.author = "Rahul Sharma"
    buf = io.BytesIO()
    prs.save(buf)
    return Sample(buf.getvalue(), [AADHAAR, PAN, PHONE])


def text_sample() -> Sample:
    return Sample((PARAGRAPH + "\r\nSecond line, nothing here.\r\n").encode(), list(SECRETS))


def csv_sample() -> Sample:
    rows = ["name,aadhaar,pan,mobile", f"Specimen,{AADHAAR},{PAN},{PHONE}"]
    return Sample(("\n".join(rows) + "\n").encode(), [AADHAAR, PAN, PHONE])


def eml_sample() -> Sample:
    msg = EmailMessage()
    msg["From"] = f"Rahul Sharma <{EMAIL}>"
    msg["To"] = "kyc@example.org"
    msg["Subject"] = f"KYC for PAN {PAN}"
    msg.set_content(f"Hello, my Aadhaar is {AADHAAR} and mobile {PHONE}.")
    msg.add_attachment(f"UPI {UPI}".encode(), maintype="text", subtype="plain",
                       filename="upi.txt")
    msg.add_attachment(clean_pdf().data, maintype="application", subtype="pdf",
                       filename="aadhaar.pdf")
    msg.add_attachment(b"\x00\x01binary", maintype="application", subtype="octet-stream",
                       filename="blob.bin")
    return Sample(msg.as_bytes(), [EMAIL, PAN, AADHAAR, PHONE, UPI])

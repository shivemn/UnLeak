import io
import zipfile
from email import policy
from email.parser import BytesParser

import corpus
import pytest

from unleak import pipeline


def _all_xml(data: bytes) -> str:
    z = zipfile.ZipFile(io.BytesIO(data))
    return "\n".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist() if n.endswith(".xml"))


@pytest.mark.parametrize("name", ["docx_with_split_runs", "xlsx_sample", "pptx_sample"])
def test_office_values_gone_from_every_part(name):
    sample = getattr(corpus, name)()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    xml = _all_xml(result.output)
    for secret in sample.secrets:
        assert secret not in xml and secret.replace(" ", "") not in xml, secret
    assert "docProps/thumbnail" not in zipfile.ZipFile(io.BytesIO(result.output)).namelist()


def test_docx_split_runs_and_tracked_changes():
    import docx

    result = pipeline.remove(corpus.docx_with_split_runs().data)
    xml = _all_xml(result.output)
    assert "<w:del " not in xml and "w:delText" not in xml
    d = docx.Document(io.BytesIO(result.output))
    assert d.core_properties.author in ("", None)
    assert "[redacted]" in "\n".join(p.text for p in d.paragraphs)


def test_xlsx_numeric_cell_and_hidden_sheet():
    import openpyxl

    result = pipeline.remove(corpus.xlsx_sample().data)
    wb = openpyxl.load_workbook(io.BytesIO(result.output))
    values = [c.value for ws in wb.worksheets for row in ws.iter_rows() for c in row]
    assert int(corpus.AADHAAR.replace(" ", "")) not in values
    assert "[redacted]" in values
    assert wb.properties.creator in ("", None)


def test_pptx_notes_redacted():
    from pptx import Presentation

    result = pipeline.remove(corpus.pptx_sample().data)
    prs = Presentation(io.BytesIO(result.output))
    notes = " ".join(s.notes_slide.notes_text_frame.text for s in prs.slides if s.has_notes_slide)
    assert corpus.PAN not in notes and "[redacted]" in notes


@pytest.mark.parametrize("name", ["text_sample", "csv_sample"])
def test_text_preserves_line_endings(name):
    sample = getattr(corpus, name)()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    assert result.output.count(b"\r\n") == sample.data.count(b"\r\n")
    for secret in sample.secrets:
        assert secret.encode() not in result.output


def test_utf8_bom_preserved():
    data = "﻿PAN ABCPE1234F\n".encode()
    out = pipeline.remove(data).output
    assert out.startswith(b"\xef\xbb\xbf") and b"ABCPE1234F" not in out


def test_email_headers_bodies_and_attachments():
    sample = corpus.eml_sample()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    msg = BytesParser(policy=policy.default).parsebytes(result.output)
    assert msg["Received"] is None and msg["X-Originating-IP"] is None
    flat = result.output.decode("utf-8", "ignore")
    for secret in sample.secrets:
        assert secret not in flat
    names = [p.get_filename() for p in msg.walk() if p.get_content_disposition() == "attachment"]
    assert "removed-by-unleak" in names  # the binary attachment Unleak cannot check
    pdf = next(p for p in msg.walk() if p.get_content_type() == "application/pdf")
    assert pipeline.audit_with(pdf.get_payload(decode=True), sample.secrets).clean


def test_mime_boundary_is_not_mistaken_for_a_card_number():
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["From"] = "a@example.org"
    msg["Subject"] = "hello"
    msg.set_content("nothing personal here")
    msg.add_attachment(b"plain", maintype="text", subtype="plain", filename="a.txt")
    msg.set_boundary("4111111111111111")  # passes the card checksum
    result = pipeline.remove(msg.as_bytes())
    assert result.verify.clean

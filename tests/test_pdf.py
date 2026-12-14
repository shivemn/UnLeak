import fitz
import pytest

import corpus
from unleak import pipeline
from unleak.core.contracts import FindingType, Severity
from unleak.formats.pdf.adapter import fix_pdf


def _types(report):
    return {f.type for f in report.findings if f.severity not in (Severity.INFO, Severity.LOW)}


@pytest.mark.parametrize("builder,expected", [
    (corpus.overlay_pdf, FindingType.TEXT_UNDER_OVERLAY),
    (corpus.square_annot_pdf, FindingType.TEXT_UNDER_OVERLAY),
    (corpus.unapplied_redaction_pdf, FindingType.ANNOTATION),
    (corpus.hidden_text_pdf, FindingType.HIDDEN_TEXT),
    (corpus.revision_pdf, FindingType.PREVIOUS_REVISION),
    (corpus.image_under_box_pdf, FindingType.IMAGE_UNDER_OVERLAY),
])
def test_audit_catches_planted_leak(builder, expected):
    report = pipeline.audit(builder().data)
    assert expected in _types(report), [(f.type, f.severity) for f in report.findings]
    assert not report.clean


def test_audit_catches_document_extras():
    types = _types(pipeline.audit(corpus.extras_pdf().data))
    assert {FindingType.COMMENT, FindingType.FORM_FIELD, FindingType.ATTACHMENT,
            FindingType.JAVASCRIPT, FindingType.METADATA} <= types


def test_visible_data_is_informational_but_properties_are_reported():
    report = pipeline.audit(corpus.clean_pdf().data)
    assert _types(report) == {FindingType.METADATA}  # sample sets author and title


def test_redacted_output_audits_clean():
    assert pipeline.audit(pipeline.remove(corpus.clean_pdf().data).output).clean


@pytest.mark.parametrize("name", ["overlay_pdf", "square_annot_pdf", "unapplied_redaction_pdf",
                                  "hidden_text_pdf", "revision_pdf", "extras_pdf",
                                  "image_under_box_pdf"])
def test_fix_leaves_no_leaks(name):
    fixed = fix_pdf(getattr(corpus, name)().data)
    report = pipeline.audit(fixed)
    assert report.clean, [(f.type, f.detail) for f in report.findings if f.severity.value not in ("info", "low")]


def test_remove_takes_every_value_out_of_the_bytes():
    sample = corpus.clean_pdf()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    doc = fitz.open(stream=result.output, filetype="pdf")
    text = "".join(p.get_text() for p in doc)
    raw = result.output
    for secret in sample.secrets:
        assert secret not in text
        assert secret.encode() not in raw
    assert not any(v for v in doc.metadata.values() if v and v not in ("PDF 1.7", "PDF 1.4"))


def test_partial_aadhaar_keeps_last_four():
    from unleak.core.planner import build_plan

    sample = corpus.clean_pdf()
    outcome = pipeline.detect(sample.data)
    plan = build_plan(outcome.kind, outcome.detections, partial_aadhaar=True)
    out, _, _ = pipeline.apply_and_verify(sample.data, outcome.kind, plan, outcome.secrets)
    text = "".join(p.get_text() for p in fitz.open(stream=out, filetype="pdf"))
    assert "XXXX XXXX " + corpus.AADHAAR[-4:] in text
    assert corpus.AADHAAR not in text


def test_text_after_a_redaction_stays_where_it_was():
    """PyMuPDF 2.0-2.2 close the gap left by removed text one character short, so the
    rest of the line slides under the box; the words after it must not move."""
    import pymupdf

    from unleak import pipeline

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "The lease was signed by ABCPE1234F in March.", fontsize=11)
    data = doc.tobytes()

    def where(pdf: bytes, word: str) -> float:
        with pymupdf.open(stream=pdf, filetype="pdf") as d:
            return next(w[0] for w in d[0].get_text("words") if w[4] == word)

    result = pipeline.remove(data)
    assert b"ABCPE1234F" not in result.output
    assert abs(where(result.output, "in") - where(data, "in")) < 0.5
    assert abs(where(result.output, "March.") - where(data, "March.")) < 0.5


def test_hide_length_covers_the_whole_line():
    import pymupdf

    from unleak import pipeline
    from unleak.core.contracts import JobOptions

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "The deposit was paid by ABCPE1234F in March.", fontsize=11)
    page.insert_text((72, 130), "Keys are returned on the last day.", fontsize=11)
    data = doc.tobytes()

    plain = pipeline.remove(data)
    hidden = pipeline.remove(data, JobOptions(hide_length=True))
    def widest(r):
        return max(d.location.box.width for d in r.detections)

    assert widest(hidden) > 3 * widest(plain)  # the line, not the value
    with pymupdf.open(stream=hidden.output, filetype="pdf") as out:
        text = out[0].get_text()
    assert "ABCPE1234F" not in text and "deposit" not in text  # the whole line went
    assert "Keys are returned on the last day." in text  # the next line did not
    assert hidden.verify.clean

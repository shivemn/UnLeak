"""PDFs that already hide things: redaction repairs them instead of refusing the file,
and leaves alone what only looks hidden."""

import io

import numpy as np
import pymupdf
import pytest
from PIL import Image

import corpus
from unleak import pipeline
from unleak.core.contracts import EditAction, FindingType


def _doc() -> pymupdf.Document:
    return pymupdf.open(stream=corpus.clean_pdf().data, filetype="pdf")


def _photo() -> bytes:
    out = io.BytesIO()
    Image.fromarray((np.random.default_rng(0).random((200, 300, 3)) * 255).astype("uint8")).save(out, "PNG")
    return out.getvalue()


def _text(data: bytes) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "".join(p.get_text() for p in doc)


def _pixels(page: pymupdf.Page) -> np.ndarray:
    return np.frombuffer(page.get_pixmap().samples, np.uint8)


@pytest.mark.parametrize("builder", [corpus.hidden_text_pdf, corpus.image_under_box_pdf])
def test_a_pdf_with_hidden_content_is_repaired_not_refused(builder):
    sample = builder()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    assert any(e.action in (EditAction.REMOVE_TEXT, EditAction.CLEAR_UNDER) for e in result.plan.edits)
    for s in sample.secrets:
        assert s not in _text(result.output)


def test_text_under_a_black_box_is_deleted_and_the_box_stays():
    doc = _doc()
    page = doc[0]
    page.insert_text((72, 760), "Internal ref 4471 do not share")
    page.draw_rect(pymupdf.Rect(60, 745, 330, 765), color=(0, 0, 0), fill=(0, 0, 0))
    result = pipeline.remove(doc.tobytes())
    assert result.verify.clean and "Internal ref" not in _text(result.output)
    with pymupdf.open(stream=result.output, filetype="pdf") as out:
        assert any(d.get("fill") == (0.0, 0.0, 0.0) for d in out[0].get_drawings())


def test_off_page_invisible_and_white_text_is_deleted_without_a_trace():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Visible line stays", fontsize=12)
    page.insert_text((72, -400), "Off the page: ref 4471", fontsize=12)
    page.insert_text((72, 200), "Invisible: ref 4472", fontsize=12, render_mode=3)
    page.insert_text((72, 300), "White: ref 4473", fontsize=12, color=(1, 1, 1))
    data = doc.tobytes()
    result = pipeline.remove(data)
    assert result.verify.clean
    text = _text(result.output)
    assert "Visible line stays" in text and "ref 447" not in text
    with pymupdf.open(stream=result.output, filetype="pdf") as out:
        assert np.array_equal(_pixels(doc[0]), _pixels(out[0]))  # nothing visible changed


def test_a_photo_on_a_panel_and_its_white_caption_are_not_hidden():
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 400, 300), color=None, fill=(0.2, 0.3, 0.6))  # painted first
    page.insert_image(pymupdf.Rect(80, 80, 370, 270), stream=_photo())
    page.insert_text((90, 260), "Team offsite, Goa", fontsize=14, color=(1, 1, 1))
    data = doc.tobytes()
    assert pipeline.audit(data).clean
    result = pipeline.remove(data)
    with pymupdf.open(stream=result.output, filetype="pdf") as out:
        assert np.array_equal(_pixels(doc[0]), _pixels(out[0]))
        assert "Team offsite" in out[0].get_text()


def test_a_box_painted_over_a_photo_still_counts():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(80, 80, 370, 270), stream=_photo())
    page.draw_rect(pymupdf.Rect(100, 100, 200, 150), color=None, fill=(0, 0, 0))  # painted after
    report = pipeline.audit(doc.tobytes())
    assert FindingType.IMAGE_UNDER_OVERLAY in {f.type for f in report.findings}
    result = pipeline.remove(doc.tobytes())
    assert result.verify.clean


def test_a_harmless_comment_and_form_value_are_kept_without_their_author():
    doc = _doc()
    note = doc[0].add_text_annot((300, 700), "Looks good, approved")
    note.set_info(title="Priya Menon")
    note.update()
    field = pymupdf.Widget()
    field.field_type, field.field_name, field.field_value = pymupdf.PDF_WIDGET_TYPE_TEXT, "city", "Mumbai"
    field.rect = pymupdf.Rect(300, 720, 400, 740)
    doc[0].add_widget(field)
    result = pipeline.remove(doc.tobytes())
    assert result.verify.clean
    with pymupdf.open(stream=result.output, filetype="pdf") as out:
        (kept,) = list(out[0].annots())
        assert kept.info["content"] == "Looks good, approved" and not kept.info["title"]
        assert [w.field_value for w in out[0].widgets()] == ["Mumbai"]
    assert b"Priya" not in result.output


def test_checking_someone_elses_pdf_still_points_out_comments_and_form_values():
    doc = _doc()
    doc[0].add_text_annot((300, 700), "Looks good, approved")
    report = pipeline.audit(doc.tobytes())
    assert any(f.type is FindingType.COMMENT and f.severity.value == "medium" for f in report.findings)

"""Phase 9: pictures inside documents (Office files, and typed PDF pages)."""

import io
import zipfile

import numpy as np
import pymupdf
import pytest

pytest.importorskip("cv2")
pytest.importorskip("rapidocr_onnxruntime")
pytest.importorskip("skimage")

from PIL import Image  # noqa: E402

import corpus_embedded as ce  # noqa: E402
from corpus import AADHAAR, PAN  # noqa: E402
from unleak import pipeline  # noqa: E402
from unleak.core.contracts import EntityType, FindingType, Severity  # noqa: E402
from unleak.formats.pdf.scan import compact  # noqa: E402

CARD = {EntityType.AADHAAR, EntityType.FACE, EntityType.QR_CODE}


def _media(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return {n: zf.read(n) for n in zf.namelist() if "/media/" in n}


def _ocr(img_bytes: bytes) -> str:
    from unleak.formats.image import detect as D  # noqa: N812

    img = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
    return compact(" ".join(r.text for r in D.ocr_rows(img)))


@pytest.mark.parametrize("build", [ce.docx_with_card, ce.pptx_with_card, ce.xlsx_with_card])
def test_pictures_in_office_files_are_redacted(build):
    sample = build()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    assert CARD <= {e.entity for e in result.plan.edits}
    before, after = _media(sample.data), _media(result.output)
    assert set(before) == set(after)  # same parts, same names: the document still points at them
    for name, img in after.items():
        assert compact(AADHAAR) not in _ocr(img)
        exif = Image.open(io.BytesIO(img)).getexif()
        assert 0x8825 not in exif and 0x010F not in exif  # GPS and camera make removed
        assert Image.open(io.BytesIO(img)).size == Image.open(io.BytesIO(before[name])).size
    assert not pipeline.audit(result.output).leak_count


def test_word_text_and_picture_together():
    from docx import Document

    result = pipeline.remove(ce.docx_with_card().data)
    text = "\n".join(p.text for p in Document(io.BytesIO(result.output)).paragraphs)
    assert PAN not in text and "Please find my Aadhaar card attached above." in text
    assert any("picture(s) scanned" in n for n in pipeline.detect(ce.docx_with_card().data).notes)


def test_audit_flags_gps_in_a_pasted_photo():
    report = pipeline.audit(ce.docx_with_card().data)
    gps = [f for f in report.findings if f.type is FindingType.METADATA and f.location.part.startswith("word/media/")]
    assert gps and any(f.severity is Severity.HIGH for f in gps)
    assert not report.clean


def test_unreadable_pictures_are_reported():
    data = ce.docx_with_card().data
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(buf, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr("word/media/drawing.emf", b"\x01\x00\x00\x00" + b"\x00" * 80)
    report = pipeline.audit(buf.getvalue())
    unread = [f for f in report.findings if f.type is FindingType.NOT_CHECKED]
    assert unread and "cannot read" in unread[0].detail and unread[0].severity is Severity.LOW


def test_picture_on_a_typed_pdf_page():
    sample = ce.pdf_with_card()
    outcome = pipeline.detect(sample.data)
    assert any("pictures on 1 typed page(s)" in n for n in outcome.notes)
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    assert CARD | {EntityType.PAN} <= {e.entity for e in result.plan.edits}
    with pymupdf.open(stream=result.output, filetype="pdf") as doc:
        page = doc[0]
        assert PAN not in page.get_text() and "rental agreement" in page.get_text()
        for xref, *_ in page.get_images():
            assert compact(AADHAAR) not in _ocr(doc.extract_image(xref)["image"])


def test_small_logos_are_not_read(monkeypatch):
    """A typed page with only a small logo is not OCR'd (that is what makes typed PDFs fast)."""
    import corpus_scans
    from unleak.formats.pdf import scan

    with pymupdf.open(stream=corpus_scans.mixed_pdf().data, filetype="pdf") as doc:
        assert scan.pictures(doc[0]) == []


# ---- drawings: EMF, WMF, SVG and GIF ------------------------------------------------------

def test_drawings_and_gifs_inside_a_word_file_are_redacted():
    from unleak.formats.office import drawings
    from unleak.formats.office.ooxml import Package

    sample = ce.docx_with_drawings()
    pkg = Package.read(sample.data)
    assert [r.read(pkg.parts["word/media/chart.emf"]) for r in drawings.emf_runs(pkg.parts["word/media/chart.emf"])] \
        == [f"PAN {ce.PAN}", "Call +91 98765 43210"]
    result = pipeline.remove(sample.data)
    assert result.verify.clean, [f.detail for f in result.verify.findings]
    parts = {d.location.part.split("#")[0].split("@")[0] for d in result.detections}
    assert {"word/media/chart.emf", "word/media/old.wmf", "word/media/diagram.svg", "word/media/scan.gif"} <= parts
    out = Package.read(result.output)
    emf = out.parts["word/media/chart.emf"]
    texts = [r.read(emf) for r in drawings.emf_runs(emf)]
    assert ce.PAN not in " ".join(texts) and "98765" not in " ".join(texts) and texts[0].startswith("PAN X")
    assert len(emf) == len(pkg.parts["word/media/chart.emf"])  # redacted in place: same size, still valid
    wmf = out.parts["word/media/old.wmf"]
    assert "98765" not in drawings.wmf_runs(wmf)[0].read(wmf)
    svg = out.parts["word/media/diagram.svg"]
    assert ce.PAN.encode() not in svg and b"<svg" in svg
    assert out.parts["word/media/scan.gif"][:6] == b"GIF89a" or out.parts["word/media/scan.gif"][:6] == b"GIF87a"
    import docx

    docx.Document(io.BytesIO(result.output))  # still opens


def _docx_with(name: str, data: bytes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(ce.docx_with_card().data)) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info.filename))
        dst.writestr(name, data)
    return out.getvalue()


def _animation(frames: list, durations: list[int]) -> bytes:
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return buf.getvalue()


def _frames(data: bytes) -> tuple[list, list[int]]:
    with Image.open(io.BytesIO(data)) as im:
        frames, durations = [], []
        for i in range(im.n_frames):
            im.seek(i)
            frames.append(np.asarray(im.convert("RGB")))
            durations.append(im.info["duration"])
        return frames, durations


def test_every_frame_of_an_animated_gif_is_read_and_redacted():
    from unleak.formats.office.ooxml import Package

    card = Image.open(io.BytesIO(ce.text_png(f"PAN {ce.PAN}"))).convert("RGB")
    phone = Image.open(io.BytesIO(ce.text_png("Call +91 98765 43210"))).convert("RGB")
    blank = Image.new("RGB", card.size, "white")
    # The card shows twice (read once), the phone number only in the last frame.
    gif = _animation([blank, card, blank, card, phone], [400, 300, 200, 300, 500])
    result = pipeline.remove(_docx_with("word/media/anim.gif", gif))
    assert result.verify.clean, [f.detail for f in result.verify.findings]
    parts = {d.location.part for d in result.detections}
    assert {"word/media/anim.gif~1", "word/media/anim.gif~3", "word/media/anim.gif~4"} <= parts
    out = Package.read(result.output).parts["word/media/anim.gif"]
    before, durations = _frames(gif)
    after, kept = _frames(out)
    assert len(after) == 5 and kept == durations  # same frames, same timing
    for i in (1, 3, 4):  # redacted: the text's dark pixels are covered by a solid box
        assert not np.array_equal(before[i], after[i])
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[2], after[2])
    assert pipeline.audit(result.output).clean


def test_a_very_long_animation_is_reported_not_read():
    from unleak.formats.office import drawings

    frames = [Image.new("RGB", (8, 8), (i % 256, i // 256, 0)) for i in range(drawings.MAX_GIF_FRAMES + 1)]
    report = pipeline.audit(_docx_with("word/media/anim.gif", _animation(frames, [50] * len(frames))))
    assert any(f.type is FindingType.NOT_CHECKED and "cannot read" in f.detail for f in report.findings)


@pytest.mark.parametrize("bpp", [24, 8, 32])
def test_a_picture_inside_an_emf_drawing_is_read_and_redacted_in_place(bpp):
    from unleak.formats.office import drawings
    from unleak.formats.office.ooxml import Package

    emf = ce.emf_with_bitmap(ce.text_png(f"PAN {ce.PAN}"), bpp)
    result = pipeline.remove(_docx_with("word/media/chart.emf", emf))
    assert result.verify.clean, [f.detail for f in result.verify.findings]
    assert any(d.location.part == "word/media/chart.emf@0" and d.entity is EntityType.PAN for d in result.detections)
    out = Package.read(result.output).parts["word/media/chart.emf"]
    assert len(out) == len(emf)  # in place: same size, same depth
    (dib,), other = drawings.emf_bitmaps(out)
    assert other == 0 and not np.array_equal(dib.rgb(out), dib.rgb(emf))
    # Only pixel bytes changed: every byte before the bitmap's rows is the same.
    assert out[:dib.bits_at] == emf[:dib.bits_at]
    assert not any(f.type is FindingType.NOT_CHECKED for f in pipeline.audit(result.output).findings)


def test_a_compressed_picture_inside_an_emf_drawing_is_reported():
    emf = ce.emf_with_bitmap(ce.text_png("hello"), 24, compression=4)  # says BI_JPEG
    report = pipeline.audit(_docx_with("word/media/chart.emf", emf))
    assert any(f.type is FindingType.NOT_CHECKED and "inside this drawing" in f.detail for f in report.findings)

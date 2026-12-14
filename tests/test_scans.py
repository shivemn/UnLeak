"""Phase 6: scanned PDFs (pages that are pictures of paper)."""

import io

import numpy as np
import pymupdf
import pytest

pytest.importorskip("cv2")
pytest.importorskip("rapidocr_onnxruntime")
pytest.importorskip("skimage")

import corpus_scans as cs  # noqa: E402
from corpus import AADHAAR, LINES, PAN, SECRETS  # noqa: E402
from unleak import pipeline  # noqa: E402
from unleak.core.contracts import EntityType, FindingType, JobOptions, Severity  # noqa: E402
from unleak.formats.pdf import scan  # noqa: E402
from unleak.formats.pdf.adapter import fix_pdf  # noqa: E402


def _ocr(data: bytes) -> str:
    """Everything OCR reads on every page, compacted."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return " ".join(scan.read(p, visual=False).text for p in doc)


def _readable(secret: str, text: str) -> bool:
    return scan.compact(secret) in text


def _image_text(data: bytes) -> str:
    """OCR of the raw images stored in the file, not the rendered page: proves the
    pixels themselves changed, not just a box drawn over them."""
    from PIL import Image

    from unleak.formats.image import detect as D  # noqa: N812

    out = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            for xref, *_ in page.get_images():
                raw = doc.extract_image(xref)["image"]
                img = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
                out.append(scan.compact(" ".join(r.text for r in D.ocr_rows(img))))
    return " ".join(out)


def _entities(result) -> set[EntityType]:
    return {e.entity for e in result.plan.edits if e.entity}


ALL_TEXT = {EntityType.AADHAAR, EntityType.PAN, EntityType.PHONE, EntityType.EMAIL, EntityType.UPI,
            EntityType.IFSC, EntityType.GSTIN, EntityType.VEHICLE}


# ---- detection ------------------------------------------------------------------

def test_scanned_page_is_recognised():
    with pymupdf.open(stream=cs.scanned_pdf().data, filetype="pdf") as doc:
        assert scan.is_scanned(doc[0])
    with pymupdf.open(stream=cs.mixed_pdf().data, filetype="pdf") as doc:
        assert not scan.is_scanned(doc[0])  # typed page with a small logo
        assert scan.is_scanned(doc[1])


def test_every_identifier_found_on_a_scan():
    outcome = pipeline.detect(cs.scanned_pdf().data)
    assert {d.entity for d in outcome.detections} == ALL_TEXT
    assert all(d.location.part == "scan:1" for d in outcome.detections)
    assert any("scanned page(s) read with OCR" in n for n in outcome.notes)


# ---- redaction ----------------------------------------------------------------------

@pytest.mark.parametrize("name,sample", [
    ("jpeg", lambda: cs.scanned_pdf("jpeg")),
    ("bilevel", lambda: cs.scanned_pdf("png1")),
    ("jpeg2000", lambda: cs.scanned_pdf("jpx")),
    ("ccitt-g4", cs.ccitt_pdf),
    ("jbig2", cs.jbig2_pdf),
])
def test_scan_redacted_in_the_pixels(name, sample):
    s = sample()
    result = pipeline.remove(s.data)
    assert result.verify.clean, name
    assert _entities(result) == ALL_TEXT
    rendered, stored = _ocr(result.output), _image_text(result.output)
    for secret in SECRETS:
        assert not _readable(secret, rendered), (name, secret)
        assert not _readable(secret, stored), (name, secret)
    assert scan.compact("Purpose: rental agreement") in rendered  # the rest of the page is untouched


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_scans(rotation):
    result = pipeline.remove(cs.scanned_pdf(rotation=rotation).data)
    assert result.verify.clean and _entities(result) == ALL_TEXT
    text = _ocr(result.output)
    assert not any(_readable(s, text) for s in SECRETS)
    assert scan.compact("Purpose: rental agreement") in text


def test_searchable_scan_text_layer_and_pixels_both_go():
    """A scan with an invisible OCR layer (what most scanners produce) used to fail
    Verify outright; now the layer is checked against the picture."""
    result = pipeline.remove(cs.scanned_pdf(ocr_layer=True).data)
    assert result.verify.clean
    with pymupdf.open(stream=result.output, filetype="pdf") as doc:
        layer = doc[0].get_text()
    for secret in SECRETS:
        assert secret not in layer
    assert "rental agreement" in layer  # the layer still makes the page searchable
    assert not any(_readable(s, _ocr(result.output)) for s in SECRETS)


def test_partial_aadhaar_on_a_scan():
    result = pipeline.remove(cs.scanned_pdf().data, JobOptions(partial_aadhaar=True))
    text = _ocr(result.output)
    digits = AADHAAR.replace(" ", "")
    assert digits[-4:] in text and digits[:8] not in text


def test_scanned_id_copy_face_and_qr():
    result = pipeline.remove(cs.scanned_id_pdf().data)
    assert result.verify.clean
    assert {EntityType.FACE, EntityType.QR_CODE, EntityType.AADHAAR, EntityType.PAN} <= _entities(result)
    from unleak.formats.image import detect as D  # noqa: N812

    with pymupdf.open(stream=result.output, filetype="pdf") as doc:
        img = scan.render(doc[0]).img
    assert not D.faces(img) and not D.qr_codes(img)


def test_mixed_document():
    result = pipeline.remove(cs.mixed_pdf().data)
    assert result.verify.clean
    parts = {e.location.part for e in result.plan.edits}
    assert {"page:1", "scan:2"} <= parts
    with pymupdf.open(stream=result.output, filetype="pdf") as doc:
        assert PAN not in doc[0].get_text()
    assert not any(_readable(s, _ocr(result.output)) for s in SECRETS)


def test_kept_items_stay(monkeypatch):
    """Review mode: a reviewer keeps the phone number on a scan."""
    from unleak.service.jobs import _loc_key

    data = cs.scanned_pdf().data
    outcome = pipeline.detect(data)
    keep = [d for d in outcome.detections if d.entity is EntityType.PHONE]
    drop = {_loc_key(d.location) for d in keep}
    plan = outcome.plan.model_copy(update={"edits": tuple(e for e in outcome.plan.edits
                                                         if _loc_key(e.location) not in drop)})
    secrets = [s for d, s in zip(outcome.detections, outcome.secrets, strict=True) if d not in keep]
    out, _, report = pipeline.apply_and_verify(data, outcome.kind, plan, secrets, pipeline.kept_tokens(keep))
    assert report.clean
    text = _ocr(out)
    assert _readable("+91 98765 43210", text) and not _readable(PAN, text)


# ---- checking other people's scans ---------------------------------------------------

def test_audit_reports_what_a_scan_shows_without_calling_it_a_leak():
    report = pipeline.audit(cs.scanned_pdf(ocr_layer=True).data)
    assert report.clean  # visible data is information, not a failed redaction
    visible = {f.detail for f in report.findings if f.location.part == "scan:1"}
    assert "visible pan on a scanned page" in visible
    assert not [f for f in report.findings if f.type is FindingType.HIDDEN_TEXT]


def test_audit_catches_an_ocr_layer_left_behind():
    report = pipeline.audit(cs.badly_redacted_scan().data)
    hidden = [f for f in report.findings if f.type is FindingType.HIDDEN_TEXT]
    assert hidden and all(f.severity is Severity.HIGH for f in hidden)
    assert "no longer shows" in hidden[0].detail


def test_fix_removes_the_stale_layer_and_keeps_the_picture():
    bad = cs.badly_redacted_scan().data
    fixed = fix_pdf(bad)
    assert not [f for f in pipeline.audit(fixed).findings if f.type is FindingType.HIDDEN_TEXT]
    with pymupdf.open(stream=fixed, filetype="pdf") as doc:
        assert PAN not in doc[0].get_text()
        assert "rental agreement" in doc[0].get_text()  # the rest of the layer stays
        after = scan.render(doc[0]).img.astype(int)
    with pymupdf.open(stream=bad, filetype="pdf") as doc:
        before = scan.render(doc[0]).img.astype(int)
    assert np.abs(after - before).mean() < 1.0  # the picture was not painted over


def test_known_value_still_readable_is_critical():
    from unleak.formats.pdf.audit import audit_pdf

    report = audit_pdf(cs.scanned_pdf().data, secrets=[PAN])
    crit = [f for f in report.findings if f.severity is Severity.CRITICAL]
    assert crit and "scanned page" in crit[0].detail


def test_without_ocr_a_scan_fails_closed(monkeypatch):
    monkeypatch.setattr(scan, "available", lambda: False)
    outcome = pipeline.detect(cs.scanned_pdf().data)
    assert any("not read" in n for n in outcome.notes)
    with pytest.raises(pipeline.LeakRemains):
        pipeline.remove(cs.scanned_pdf().data)
    assert not pipeline.audit(cs.scanned_pdf().data).clean


def test_typed_pdfs_are_not_ocrd(monkeypatch):
    import corpus

    def boom(*_a, **_k):
        raise AssertionError("OCR ran on a typed PDF")

    monkeypatch.setattr(scan, "read", boom)
    assert pipeline.remove(corpus.clean_pdf().data).verify.clean


def test_lines_fixture_is_what_the_scan_shows():
    assert LINES[1].endswith(AADHAAR)  # guards the corpus the other tests rely on

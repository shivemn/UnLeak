"""PDF adapter: detect, apply a plan, verify, and fix someone else's redactions."""

from __future__ import annotations

from collections import defaultdict

import pymupdf

from unleak.core.contracts import (
    Detection,
    EditAction,
    FileKind,
    FindingType,
    JobOptions,
    Location,
    Plan,
    Severity,
    VerifyReport,
)
from unleak.core.pii.engine import detect_text
from unleak.formats.base import DetectResult, register
from unleak.formats.pdf.audit import _overlays, audit_pdf
from unleak.formats.pdf.sanitise import save_clean, strip_document, strip_scripts
from unleak.formats.pdf.textlayer import page_of, page_text, part_name

_BLACK = (0, 0, 0)
_WHITE = (1, 1, 1)


def _open(data: bytes) -> pymupdf.Document:
    doc = pymupdf.open(stream=data, filetype="pdf")
    if doc.needs_pass:
        doc.close()
        raise ValueError("password-protected PDFs are not supported")
    return doc


class PdfAdapter:
    kind = FileKind.PDF

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        detections: list[Detection] = []
        secrets: list[str] = []
        with _open(data) as doc:
            for page in doc:
                pt = page_text(page)
                for det in detect_text(pt.text, part_name(pt.number), options.entities,
                                       use_ner=options.use_ner):
                    secrets.append(pt.text[det.location.start : det.location.end])
                    for box in pt.boxes_for(det.location.start, det.location.end):
                        detections.append(det.model_copy(update={
                            "location": det.location.model_copy(update={"box": box})}))
                for annot in page.annots() or []:
                    content = (annot.info or {}).get("content", "") or ""
                    part = f"annot:{pt.number}:{annot.xref}"
                    for det in detect_text(content, part, options.entities):
                        secrets.append(content[det.location.start : det.location.end])
                        detections.append(det)
                for widget in page.widgets() or []:
                    value = widget.field_value if isinstance(widget.field_value, str) else ""
                    part = f"widget:{pt.number}:{widget.xref}"
                    for det in detect_text(value, part, options.entities):
                        secrets.append(value[det.location.start : det.location.end])
                        detections.append(det)
        return DetectResult(detections, secrets)

    def apply(self, data: bytes, plan: Plan) -> bytes:
        boxes: dict[int, list] = defaultdict(list)
        drop_annots: dict[int, set[int]] = defaultdict(set)
        drop_widgets: dict[int, set[int]] = defaultdict(set)
        for edit in plan.edits:
            part = edit.location.part
            if part.startswith("annot:"):
                _, page_no, xref = part.split(":")
                drop_annots[int(page_no)].add(int(xref))
                continue
            if part.startswith("widget:"):
                _, page_no, xref = part.split(":")
                drop_widgets[int(page_no)].add(int(xref))
                continue
            page_no = page_of(part)
            if page_no is None or edit.location.box is None:
                continue
            boxes[page_no].append(edit)

        with _open(data) as doc:
            for page in doc:
                n = page.number + 1
                for annot in list(page.annots() or []):
                    if annot.xref in drop_annots.get(n, ()):
                        page.delete_annot(annot)
                for widget in list(page.widgets() or []):
                    if widget.xref in drop_widgets.get(n, ()):
                        page.delete_widget(widget)
                for edit in boxes.get(n, []):
                    b = edit.location.box
                    rect = pymupdf.Rect(b.x0, b.y0, b.x1, b.y1)
                    if edit.action is EditAction.MASK_PARTIAL and edit.replacement:
                        page.add_redact_annot(rect, text=edit.replacement, fill=_WHITE,
                                              text_color=_BLACK, cross_out=False)
                    else:
                        page.add_redact_annot(rect, fill=_BLACK, cross_out=False)
                page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                    text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                )
            if plan.strip_metadata:
                strip_document(doc)
            out = save_clean(doc)
        return strip_scripts(out) if plan.strip_metadata else out

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        return audit_pdf(data, secrets=secrets, pii_severity=Severity.MEDIUM)


def fix_pdf(data: bytes) -> bytes:
    """Repair a PDF redacted elsewhere: turn every cosmetic cover into a real deletion."""
    report = audit_pdf(data)
    covered: dict[int, list] = defaultdict(list)
    for f in report.findings:
        page_no = page_of(f.location.part)
        if page_no is None or f.location.box is None:
            continue
        if f.type in (FindingType.TEXT_UNDER_OVERLAY, FindingType.IMAGE_UNDER_OVERLAY):
            covered[page_no].append((f.location.box, _BLACK))
        elif f.type is FindingType.HIDDEN_TEXT:
            covered[page_no].append((f.location.box, _WHITE))

    with _open(data) as doc:
        for page in doc:
            n = page.number + 1
            for annot in list(page.annots() or []):
                if annot.type[0] == pymupdf.PDF_ANNOT_REDACT:
                    continue  # applied below
                if ((annot.info or {}).get("content") or "").strip():
                    page.delete_annot(annot)
            for widget in list(page.widgets() or []):
                if isinstance(widget.field_value, str) and widget.field_value.strip():
                    page.delete_widget(widget)
            for box, fill in covered.get(n, []):
                page.add_redact_annot(pymupdf.Rect(box.x0, box.y0, box.x1, box.y1),
                                      fill=fill, cross_out=False)
            # Square annotations used as covers: redact their area too.
            for obox, seq in _overlays(page):
                if seq == 10**9:
                    page.add_redact_annot(pymupdf.Rect(obox.x0, obox.y0, obox.x1, obox.y1),
                                          fill=_BLACK, cross_out=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
        strip_document(doc)
        out = save_clean(doc)
    return strip_scripts(out)


def location_hint(loc: Location) -> str:
    page = page_of(loc.part)
    return f"page {page}" if page else loc.part


register(PdfAdapter())

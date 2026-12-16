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
from unleak.formats.pdf import scan
from unleak.formats.pdf.audit import _overlays, audit_pdf, check_pages
from unleak.formats.pdf.sanitise import save_clean, strip_document, strip_scripts
from unleak.formats.pdf.textlayer import page_of, page_text, part_name

_BLACK = (0, 0, 0)
_WHITE = (1, 1, 1)


def _open(data: bytes) -> pymupdf.Document:
    doc = pymupdf.open(stream=data, filetype="pdf")
    if doc.needs_pass:
        doc.close()
        raise ValueError("password-protected PDFs are not supported")
    return check_pages(doc)


# Content nobody can see, deleted without drawing anything: hidden text alone, or the text
# and picture pixels under an opaque box (which stays, so the page looks the same).
_REPAIRS = {EditAction.REMOVE_TEXT: pymupdf.PDF_REDACT_IMAGE_NONE,
            EditAction.CLEAR_UNDER: pymupdf.PDF_REDACT_IMAGE_PIXELS}


def _repair(page: pymupdf.Page, edits: list, images: int) -> None:
    if not edits:
        return
    for edit in edits:
        b = edit.location.box
        page.add_redact_annot(pymupdf.Rect(b.x0, b.y0, b.x1, b.y1), fill=False, cross_out=False)
    page.apply_redactions(images=images, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                          text=pymupdf.PDF_REDACT_TEXT_REMOVE)


def _strip_annotation_authors(page: pymupdf.Page) -> None:
    """A comment kept because it holds no personal data still names its author (often a
    reviewer's full name) and when it was written: those go with the rest of the metadata."""
    doc = page.parent
    for annot in page.annots() or []:
        for key in ("T", "M", "CreationDate"):  # author, modified, created
            if doc.xref_get_key(annot.xref, key)[0] != "null":
                doc.xref_set_key(annot.xref, key, "null")


class PdfAdapter:
    kind = FileKind.PDF

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        detections: list[Detection] = []
        secrets: list[str] = []
        scanned = unread = pictured = 0
        with _open(data) as doc:
            for page in doc:
                pt = page_text(page)
                text_hits = []
                for det in detect_text(pt.text, part_name(pt.number), options.entities,
                                       use_ner=options.use_ner):
                    secrets.append(pt.text[det.location.start : det.location.end])
                    for box in pt.boxes_for(det.location.start, det.location.end, options.hide_length):
                        hit = det.model_copy(update={"location": det.location.model_copy(update={"box": box})})
                        detections.append(hit)
                        text_hits.append(hit)
                if scan.is_scanned(page):
                    scanned += 1
                    if not scan.available():
                        unread += 1  # Verify fails the job: an unread scan cannot be called clean
                    else:
                        detections += self._scan(page, options, text_hits, secrets)
                elif (areas := scan.pictures(page)) and scan.available():
                    pictured += 1
                    detections += self._scan(page, options, text_hits, secrets, within=areas)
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
        notes = []
        if pictured:
            notes.append(f"pictures on {pictured} typed page(s) read with OCR")
        if scanned:
            notes.append(f"{scanned} scanned page(s) read with OCR" if not unread else
                         f"{unread} scanned page(s) not read: OCR needs unleak[image]")
        if (scanned > unread or pictured) and (note := scan.signature_note()):
            notes.append(note)
        return DetectResult(detections, secrets, notes=notes)

    @staticmethod
    def _scan(page, options: JobOptions, text_hits: list[Detection], secrets: list[str],
              within=None) -> list[Detection]:
        """Identifiers, faces and QR codes in the page's pixels. A value the text layer
        already placed exactly is not added twice."""
        out = []
        read = scan.read(page, options.entities, options.partial_aadhaar, within=within)
        for h in read.hits:
            if any(t.entity is h.entity and t.location.box is not None
                   and (t.location.box.overlap_ratio(h.box) > 0.5 or h.box.overlap_ratio(t.location.box) > 0.5)
                   for t in text_hits):
                continue
            out.append(Detection(entity=h.entity, location=Location(part=scan.part_name(page.number + 1), box=h.box),
                                 confidence=min(h.confidence, 0.99), detector=h.detector, preview=h.preview))
            secrets.append(h.secret or "")
        return out

    def work_units(self, data: bytes) -> int:
        """Pages read with OCR: scanned pages, and typed pages with pictures on them."""
        with _open(data) as doc:
            return sum(1 for page in doc if scan.is_scanned(page) or scan.pictures(page))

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
                    if edit.action in _REPAIRS:
                        continue  # below, after the visible redactions
                    b = edit.location.box
                    rect = pymupdf.Rect(b.x0, b.y0, b.x1, b.y1)
                    on_scan = edit.location.part.startswith(f"{scan.PART}:")
                    # On a scan, a partial mask's box already stops before the kept
                    # digits: fill it, rather than writing text over the picture.
                    if edit.action is EditAction.MASK_PARTIAL and edit.replacement and not on_scan:
                        page.add_redact_annot(rect, text=edit.replacement, fill=_WHITE,
                                              text_color=_BLACK, cross_out=False)
                    else:
                        page.add_redact_annot(rect, fill=_BLACK, cross_out=False)
                page.apply_redactions(
                    images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                    graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                    text=pymupdf.PDF_REDACT_TEXT_REMOVE,
                )
                for action, images in _REPAIRS.items():
                    _repair(page, [e for e in boxes.get(n, []) if e.action is action], images)
                if plan.strip_metadata:
                    _strip_annotation_authors(page)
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
    text_only: dict[int, list] = defaultdict(list)  # hidden text over a scan: delete the text, keep the picture
    with _open(data) as doc:
        scanned = {p.number + 1 for p in doc if scan.is_scanned(p)}
    for f in report.findings:
        page_no = page_of(f.location.part)
        if page_no is None or f.location.box is None:
            continue
        if f.type in (FindingType.TEXT_UNDER_OVERLAY, FindingType.IMAGE_UNDER_OVERLAY):
            covered[page_no].append((f.location.box, _BLACK))
        elif f.type is FindingType.HIDDEN_TEXT:
            (text_only if page_no in scanned else covered)[page_no].append((f.location.box, _WHITE))

    with _open(data) as doc:
        for page in doc:
            n = page.number + 1
            if text_only.get(n):
                for box, _ in text_only[n]:
                    page.add_redact_annot(pymupdf.Rect(box.x0, box.y0, box.x1, box.y1), fill=False,
                                          cross_out=False)
                page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                                      graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                                      text=pymupdf.PDF_REDACT_TEXT_REMOVE)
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

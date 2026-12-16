"""Verify for PDFs: attack a redacted file and report what is still recoverable.

Every finding is masked: the report says *that* text is recoverable, where and
how long it is, never what it says. Checks:

* text drawn under a later filled box (the "black box over text" failure)
* unapplied redaction annotations
* invisible, transparent, white or off-page text (OCR layers included)
* earlier revisions kept by incremental saves, compared with the final text
* document metadata and XMP
* comments, form-field values, attachments, JavaScript, hidden layers
* images that still hold their pixels under a box
* how much a box's width reveals about the length of what it hides
* identifiers still visible in the text (optional)
* known redacted values, searched with a second, independent parser
* scanned pages: identifiers, faces and QR codes still visible in the pixels
  (read with OCR), known values found there, and OCR text layers holding words
  the page no longer shows
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pikepdf
import pymupdf
import pypdfium2 as pdfium

from unleak.core.contracts import (
    Box,
    FileKind,
    Finding,
    FindingType,
    Location,
    Severity,
    VerifyReport,
    mask,
)
from unleak.core.pii.engine import detect_text
from unleak.formats.pdf import scan
from unleak.formats.pdf.textlayer import page_text, part_name

_OVERLAY_MIN_AREA = 4.0
_COVER_RATIO = 0.6


def _box(r: Iterable[float]) -> Box:
    x0, y0, x1, y1 = tuple(r)
    return Box(x0=x0, y0=y0, x1=x1, y1=y1)


def _overlays(page: pymupdf.Page) -> list[tuple[Box, int]]:
    """Opaque filled shapes, with the order in which they were drawn."""
    out = []
    for d in page.get_drawings():
        fill = d.get("fill")
        if fill is None or (d.get("fill_opacity") or 1.0) < 0.9:
            continue
        r = d["rect"]
        if r.width * r.height < _OVERLAY_MIN_AREA:
            continue
        out.append((_box(r), int(d.get("seqno", 0))))
    for annot in page.annots() or []:
        if annot.type[0] == pymupdf.PDF_ANNOT_SQUARE and annot.colors.get("fill"):
            out.append((_box(annot.rect), 10**9))  # annotations paint above content
    # The same cover can appear twice (an annotation and its drawn appearance).
    unique: dict[tuple, tuple[Box, int]] = {}
    for box, seq in out:
        key = tuple(round(v) for v in (box.x0, box.y0, box.x1, box.y1))
        if key not in unique or seq > unique[key][1]:
            unique[key] = (box, seq)
    return list(unique.values())


def _pictures_in_order(page: pymupdf.Page) -> list[tuple[Box, int]]:
    """Pictures on the page and their place in the drawing order: the same numbering as
    the ``seqno`` of drawings and text, so what was painted over what can be told."""
    try:
        log = page.get_bboxlog()
    except Exception:  # noqa: BLE001 - no order known: callers assume the worst
        return []
    return [(_box(b), i) for i, (kind, b) in enumerate(log) if "image" in kind]


def _painted_at(box: Box, order: list[tuple[Box, int]]) -> int | None:
    """Where in the drawing order the picture at ``box`` was painted (None: not found)."""
    best, at = 0.0, None
    for b, i in order:
        score = min(box.overlap_ratio(b), b.overlap_ratio(box))
        if score > best:
            best, at = score, i
    return at if best >= 0.9 else None


def _is_white(color: tuple[float, ...] | None) -> bool:
    return bool(color) and all(c >= 0.95 for c in color)


def _ocr_layer_matches(text: str, seen: str) -> bool | None:
    """Whether invisible text repeats what OCR sees on the scan (``seen``, compacted);
    None if it has no words long enough to judge. Words are matched inside the page's
    text, because OCR often runs neighbouring words together."""
    words = scan.norm_words(text)
    if not words:
        return None
    return sum(w in seen for w in words) >= 0.8 * len(words)


def _audit_text(page: pymupdf.Page, overlays: list[tuple[Box, int]],
                seen: str | None = None) -> list[Finding]:
    """``seen``: words OCR reads on this page if it is a scan. An invisible OCR layer
    that repeats them is expected; one holding words the scan no longer shows is a leak."""
    findings: list[Finding] = []
    part = part_name(page.number + 1)
    page_box = _box(page.rect)
    pictures = _pictures_in_order(page)
    for span in page.get_texttrace():
        chars = span.get("chars", ())
        if not chars:
            continue
        text = "".join(chr(c[0]) for c in chars)
        if not text.strip():
            continue
        sbox = _box(span["bbox"])
        hidden_reason = None
        if span.get("type") == 3:
            hidden_reason = "invisible text (render mode 3, typical of OCR layers)"
            if seen is not None:
                matches = _ocr_layer_matches(text, seen)
                if matches is None:
                    continue
                hidden_reason = None if matches else \
                    "OCR text layer holds words the scanned page no longer shows"
        elif (span.get("opacity") or 1.0) <= 0.01:
            hidden_reason = "fully transparent text"
        elif not sbox.intersects(page_box):
            hidden_reason = "text placed outside the visible page"
        elif _is_white(span.get("color")) and not any(
            sbox.overlap_ratio(o) > 0.5 for o, _ in overlays
        ) and not any(
            sbox.overlap_ratio(b) > 0.5 and i < span.get("seqno", 0) for b, i in pictures
        ):  # white on a box or a picture painted before it is a caption, not hidden text
            hidden_reason = "white text on a white page"
        if hidden_reason:
            findings.append(Finding(
                type=FindingType.HIDDEN_TEXT, severity=Severity.HIGH,
                location=Location(part=part, box=sbox), detail=hidden_reason,
                preview=mask(text), recovered_length=len(text.strip()),
            ))
            continue
        # Characters covered by a box drawn after them.
        for obox, oseq in overlays:
            if oseq <= span.get("seqno", 0):
                continue
            hidden = [c for c in chars if _box(c[3]).overlap_ratio(obox) >= _COVER_RATIO]
            covered_text = "".join(chr(c[0]) for c in hidden).strip()
            if covered_text:
                # Where the hidden characters are (inside the box): a repair removes just these,
                # not a label painted on top of the box.
                where = _box((min(c[3][0] for c in hidden), min(c[3][1] for c in hidden),
                              max(c[3][2] for c in hidden), max(c[3][3] for c in hidden)))
                findings.append(Finding(
                    type=FindingType.TEXT_UNDER_OVERLAY, severity=Severity.CRITICAL,
                    location=Location(part=part, box=where),
                    detail="text is still in the file under a drawn box; copy and paste recovers it",
                    preview=mask(covered_text), recovered_length=len(covered_text),
                ))
    return findings


def _kept_severity(text: str, judge: bool) -> Severity:
    """A comment or a form value is worth knowing about (MEDIUM). Judged (``judge``: Verify
    of a redacted output), one holding no personal data was kept on purpose, like the
    page's own text (INFO); ``pipeline.audit`` raises it again for someone else's file."""
    if not judge:
        return Severity.MEDIUM
    return Severity.MEDIUM if detect_text(text, "annotation") else Severity.INFO


def _audit_annotations(page: pymupdf.Page, judge: bool = False) -> list[Finding]:
    findings = []
    part = part_name(page.number + 1)
    for annot in page.annots() or []:
        kind = annot.type[0]
        if kind == pymupdf.PDF_ANNOT_REDACT:
            findings.append(Finding(
                type=FindingType.ANNOTATION, severity=Severity.CRITICAL,
                location=Location(part=part, box=_box(annot.rect)),
                detail="redaction was marked but never applied; the content is untouched",
            ))
            continue
        content = (annot.info or {}).get("content", "") or ""
        if content.strip():
            findings.append(Finding(
                type=FindingType.COMMENT, severity=_kept_severity(content, judge),
                location=Location(part=part, box=_box(annot.rect)),
                detail=f"{annot.type[1]} annotation carries text",
                preview=mask(content), recovered_length=len(content.strip()),
            ))
    for widget in page.widgets() or []:
        value = widget.field_value
        if isinstance(value, str) and value.strip() and value not in ("Off", "No"):
            findings.append(Finding(
                type=FindingType.FORM_FIELD, severity=_kept_severity(value, judge),
                location=Location(part=part, box=_box(widget.rect)),
                detail=f"form field '{widget.field_name or '?'}' holds a value",
                preview=mask(value), recovered_length=len(value.strip()),
            ))
    return findings


def _image_pixels_intact(doc: pymupdf.Document, page: pymupdf.Page, obox: Box, oseq: int = 10**9,
                         order: list[tuple[Box, int]] | None = None) -> bool:
    """True when an image painted before the box at ``obox`` (drawn ``oseq``-th) still has
    varied pixels in that area. A box painted first is a panel the picture sits on."""
    for info in page.get_image_info(xrefs=True):
        ibox = _box(info["bbox"])
        if not ibox.intersects(obox) or obox.overlap_ratio(ibox) < 0.3:
            continue
        at = _painted_at(ibox, order) if order is not None else None
        if at is not None and at > oseq:
            continue  # the picture is on top of the box: visible, not covered
        xref = info.get("xref") or 0
        if not xref:
            return True  # inline image: cannot inspect, assume intact
        try:
            pix = pymupdf.Pixmap(doc, xref)
        except Exception:
            return True
        # Map the overlay into the image's pixel grid.
        sx = pix.width / max(ibox.width, 1e-6)
        sy = pix.height / max(ibox.height, 1e-6)
        x0 = (max(obox.x0, ibox.x0) - ibox.x0) * sx  # scale first: rounding points first is
        x1 = (min(obox.x1, ibox.x1) - ibox.x0) * sx  # off by several pixels on a 200 dpi scan
        y0 = (max(obox.y0, ibox.y0) - ibox.y0) * sy
        y1 = (min(obox.y1, ibox.y1) - ibox.y0) * sy
        # Stay off the edges: a redaction blanks pixels whose centres fall inside the
        # box, so a ring of untouched pixels along its border is expected.
        ix, iy = max(2.0, (x1 - x0) * 0.1), max(2.0, (y1 - y0) * 0.1)
        if x1 - x0 > 2 * ix and y1 - y0 > 2 * iy:
            x0, x1, y0, y1 = x0 + ix, x1 - ix, y0 + iy, y1 - iy
        values = set()
        n = pix.n
        samples = pix.samples
        step_x = max(1, int((x1 - x0) / 24))
        step_y = max(1, int((y1 - y0) / 24))
        for y in range(int(y0), max(int(y0) + 1, int(y1)), step_y):
            for x in range(int(x0), max(int(x0) + 1, int(x1)), step_x):
                if 0 <= x < pix.width and 0 <= y < pix.height:
                    off = (y * pix.width + x) * n
                    values.add(bytes(samples[off : off + n]))
            if len(values) > 2:
                return True
    return False


def _audit_images(doc: pymupdf.Document, page: pymupdf.Page, overlays) -> list[Finding]:
    part = part_name(page.number + 1)
    order = _pictures_in_order(page)
    return [
        Finding(type=FindingType.IMAGE_UNDER_OVERLAY, severity=Severity.HIGH,
                location=Location(part=part, box=obox),
                detail="an image under this box still holds its original pixels")
        for obox, oseq in overlays
        if _image_pixels_intact(doc, page, obox, oseq, order)
    ]


def _length_leaks(page: pymupdf.Page, overlays) -> list[Finding]:
    """A box's width reveals roughly how many characters it hides."""
    part = part_name(page.number + 1)
    findings = []
    words = page.get_text("words")
    for obox, _ in overlays:
        same_line = [w for w in words if abs(((w[1] + w[3]) / 2) - ((obox.y0 + obox.y1) / 2)) < 3]
        chars = sum(len(w[4]) for w in same_line)
        width = sum(w[2] - w[0] for w in same_line)
        if chars and width and obox.height < 40:
            estimate = round(obox.width / (width / chars))
            if estimate >= 1:
                findings.append(Finding(
                    type=FindingType.LENGTH_LEAK, severity=Severity.LOW,
                    location=Location(part=part, box=obox),
                    detail=f"box width suggests about {estimate} hidden characters",
                    recovered_length=estimate,
                ))
    return findings


MAX_REVISIONS = 50  # earlier revisions read; each is a whole PDF to open


def check_pages(doc: pymupdf.Document) -> pymupdf.Document:
    """Refuse a PDF with more pages than one job may read (a few bytes can declare 100,000)."""
    from unleak.core.guard import UnreadableFile, max_pdf_pages

    if doc.page_count > max_pdf_pages():
        n = doc.page_count
        doc.close()
        raise UnreadableFile(f"PDF with {n} pages: the limit is {max_pdf_pages()}")
    return doc


def _audit_revisions(data: bytes, final_words: set[str]) -> list[Finding]:
    ends = [m.end() for m in re.finditer(rb"%%EOF[\r\n]*", data)]
    if len(ends) <= 1:
        return []
    findings = []
    if len(ends) - 1 > MAX_REVISIONS:
        findings.append(Finding(
            type=FindingType.PREVIOUS_REVISION, severity=Severity.HIGH, location=Location(part="file"),
            detail=f"{len(ends) - 1} earlier revisions kept by incremental saves: only the last "
                   f"{MAX_REVISIONS} were checked, the others may hold removed text",
        ))
    lost: set[str] = set()
    for end in ends[-1 - MAX_REVISIONS:-1]:
        try:
            with check_pages(pymupdf.open(stream=data[:end], filetype="pdf")) as old:
                for p in old:
                    lost |= {w[4] for w in p.get_text("words")} - final_words
        except Exception:  # noqa: S112 - a damaged old revision cannot leak more than it shows
            continue
    if lost:
        sample = " ".join(sorted(lost)[:5])
        findings.append(Finding(
            type=FindingType.PREVIOUS_REVISION, severity=Severity.HIGH,
            location=Location(part="file"),
            detail=f"{len(ends) - 1} earlier revision(s) kept by incremental saves contain "
                   f"{len(lost)} word(s) missing from the final version",
            preview=mask(sample), recovered_length=len(lost),
        ))
    else:
        findings.append(Finding(
            type=FindingType.PREVIOUS_REVISION, severity=Severity.LOW,
            location=Location(part="file"),
            detail="incremental-save history present but no text differs",
        ))
    return findings


def _audit_document(doc: pymupdf.Document, pdf: pikepdf.Pdf) -> list[Finding]:
    findings = []
    meta = doc.metadata or {}
    personal = {k: v for k, v in meta.items()
                if v and k in ("author", "title", "subject", "keywords", "creator")}
    if personal:
        sev = Severity.MEDIUM if meta.get("author") else Severity.LOW
        findings.append(Finding(
            type=FindingType.METADATA, severity=sev, location=Location(part="metadata"),
            detail="document properties set: " + ", ".join(sorted(personal)),
        ))
    if (doc.get_xml_metadata() or "").strip():
        findings.append(Finding(type=FindingType.METADATA, severity=Severity.LOW,
                                location=Location(part="xmp"), detail="XMP metadata packet present"))
    if doc.embfile_count():
        findings.append(Finding(
            type=FindingType.ATTACHMENT, severity=Severity.HIGH, location=Location(part="attachments"),
            detail=f"{doc.embfile_count()} embedded file(s) travel with this PDF",
        ))
    root = pdf.Root
    has_js = "/JavaScript" in root.get("/Names", {}) or "/JS" in str(root.get("/OpenAction", ""))
    if not has_js:
        for page in pdf.pages:
            if "/AA" in page.obj:
                has_js = True
                break
    if has_js:
        findings.append(Finding(type=FindingType.JAVASCRIPT, severity=Severity.MEDIUM,
                                location=Location(part="javascript"),
                                detail="document contains JavaScript or automatic actions"))
    try:
        hidden = [o for o in (doc.get_ocgs() or {}).values() if not o.get("on", True)]
    except Exception:
        hidden = []
    if hidden:
        findings.append(Finding(
            type=FindingType.HIDDEN_LAYER, severity=Severity.MEDIUM, location=Location(part="layers"),
            detail=f"{len(hidden)} layer(s) switched off; their content is still in the file",
        ))
    return findings


def _normalise(s: str) -> str:
    return re.sub(r"[\s\-]", "", s).lower()


def _second_parser_hits(data: bytes, secrets: list[str]) -> list[str]:
    """Look for known redacted values with pdfium and raw content streams."""
    from unleak.core.pii import wordmatch

    if not any(wordmatch.wordlike(s) or len(_normalise(s)) >= 4 for s in secrets):
        return []
    corpus: list[str] = []
    pdf = pdfium.PdfDocument(data)
    try:
        for i in range(len(pdf)):
            textpage = pdf[i].get_textpage()
            corpus.append(textpage.get_text_range())
    finally:
        pdf.close()
    with pikepdf.open(_bio(data)) as pk:
        for obj in pk.objects:
            if isinstance(obj, pikepdf.Stream):
                try:
                    corpus.append(obj.read_bytes().decode("latin-1", "ignore"))
                except Exception:  # noqa: S112 - undecodable stream: nothing readable to match
                    continue
            elif isinstance(obj, pikepdf.String):
                corpus.append(str(obj))
    text = " ".join(corpus)
    haystack = _normalise(text)
    return list(dict.fromkeys(s for s in secrets if wordmatch.still_there(s, text, haystack, _normalise)))


def _bio(data: bytes):
    from io import BytesIO

    return BytesIO(data)


def _audit_scan(page: pymupdf.Page, secrets: list[str], pii_severity: Severity,
                within: list[Box] | None = None) -> tuple[list[Finding], str | None]:
    """Read a scanned page's pixels: what is still visible on it, and the words seen."""
    part = scan.part_name(page.number + 1)
    if not scan.available():
        return [Finding(type=FindingType.REMAINING_PII, severity=Severity.HIGH, location=Location(part=part),
                        detail="scanned page not checked: OCR needs unleak[image]")], None
    read = scan.read(page, within=within)
    findings = [Finding(type=FindingType.REMAINING_PII, severity=pii_severity,
                        location=Location(part=part, box=h.box),
                        detail=f"visible {h.entity.value} on a scanned page", preview=h.preview)
                for h in read.hits]
    for value in secrets:
        c = scan.compact(value)
        if len(c) >= 6 and c in read.text:
            findings.append(Finding(
                type=FindingType.REMAINING_PII, severity=Severity.CRITICAL, location=Location(part=part),
                detail="a redacted value can still be read on the scanned page (OCR)",
                preview=mask(value), recovered_length=len(value)))
    return findings, read.text


def audit_pdf(data: bytes, secrets: list[str] | None = None, pii_severity: Severity = Severity.INFO) -> VerifyReport:
    findings: list[Finding] = []
    with check_pages(pymupdf.open(stream=data, filetype="pdf")) as doc, pikepdf.open(_bio(data)) as pk:
        final_words: set[str] = set()
        for page in doc:
            overlays = _overlays(page)
            seen = None
            if scan.is_scanned(page):
                scan_findings, seen = _audit_scan(page, secrets or [], pii_severity)
                findings += scan_findings
            elif areas := scan.pictures(page):
                findings += _audit_scan(page, secrets or [], pii_severity, within=areas)[0]
            findings += _audit_text(page, overlays, seen)
            findings += _audit_annotations(page, judge=pii_severity is not Severity.INFO)
            findings += _audit_images(doc, page, overlays)
            findings += _length_leaks(page, overlays)
            final_words |= {w[4] for w in page.get_text("words")}
            if pii_severity is not Severity.INFO or secrets is not None:
                pt = page_text(page)
                for det in detect_text(pt.text, part_name(page.number + 1)):
                    for box in pt.boxes_for(det.location.start, det.location.end):
                        findings.append(Finding(
                            type=FindingType.REMAINING_PII, severity=pii_severity,
                            location=Location(part=det.location.part, box=box),
                            detail=f"visible {det.entity.value}", preview=det.preview,
                        ))
        findings += _audit_revisions(data, final_words)
        findings += _audit_document(doc, pk)
    for value in _second_parser_hits(data, secrets or []):
        findings.append(Finding(
            type=FindingType.REMAINING_PII, severity=Severity.CRITICAL, location=Location(part="file"),
            detail="a redacted value is still present (found by an independent parser)",
            preview=mask(value), recovered_length=len(value),
        ))
    return VerifyReport(kind=FileKind.PDF, findings=tuple(findings), parser="pymupdf+pdfium+qpdf")

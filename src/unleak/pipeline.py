"""Run one file through Parse, Detect, Plan, (Review), Apply and Verify.

This module holds the stage logic. The CLI calls it directly; the service runs
the same functions stage by stage inside sandboxed workers.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

from unleak.core.contracts import (
    IMAGE_KINDS,
    Box,
    Detection,
    Edit,
    EditAction,
    FileKind,
    FindingType,
    ImageMode,
    JobOptions,
    Plan,
    QualityReport,
    Severity,
    VerifyReport,
)
from unleak.core.guard import reading
from unleak.core.planner import build_plan, extend_plan
from unleak.core.sniff import sniff
from unleak.formats.base import get_adapter


class LeakRemains(RuntimeError):
    """Verify still found a leak after the single allowed retry."""

    def __init__(self, report: VerifyReport):
        super().__init__(f"{report.leak_count} leak(s) remain after redaction")
        self.report = report


@dataclass
class DetectOutcome:
    kind: FileKind
    detections: list[Detection]
    plan: Plan
    secrets: list[str] = field(default_factory=list, repr=False)
    kept: frozenset[str] = frozenset()  # left visible on purpose by the adapter
    notes: list[str] = field(default_factory=list)


@dataclass
class RemoveResult:
    kind: FileKind
    output: bytes
    plan: Plan
    detections: list[Detection]
    verify: VerifyReport
    quality: QualityReport
    timings_ms: dict[str, float]
    receipt: dict | None = None  # present when the output was marked with Trace
    shield: dict | None = None  # Shield's report, when the output was protected

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.output).hexdigest()


def work_units(data: bytes) -> int:
    """Pages and pictures the file needs read with OCR, at least 1: what a job's time
    budget scales with. Cheap: the file's structure is read, nothing is recognised."""
    kind = sniff(data)
    adapter = get_adapter(kind)
    count = getattr(adapter, "work_units", None)
    if count is None:
        return 1
    with reading(kind):
        return max(1, int(count(data)))


def check_work(data: bytes) -> int:
    """``work_units``, refusing a file that needs more OCR than one job may do."""
    from unleak.core.guard import UnreadableFile, label, max_ocr_pages

    units = work_units(data)
    if units > max_ocr_pages():
        raise UnreadableFile(f"this {label(sniff(data))} has {units} pages or pictures to read with OCR: "
                             f"the limit is {max_ocr_pages()}")
    return units


def detect(data: bytes, options: JobOptions | None = None) -> DetectOutcome:
    options = options or JobOptions()
    kind = sniff(data)
    adapter = get_adapter(kind)
    check_work(data)
    with reading(kind):
        if options.use_ner:
            from unleak.core.pii.engine import one_document

            # A name the model noticed only in a later part is looked for again in the parts read
            # before it: a second pass, needed only then, with the model's answers cached.
            with one_document() as seen:
                found = adapter.detect(data, options)
                if seen.again:
                    found = adapter.detect(data, options)
        else:
            found = adapter.detect(data, options)
    partial = options.partial_aadhaar or options.image_mode is ImageMode.ID_COPY
    plan = build_plan(kind, found.detections, entities=options.entities,
                      partial_aadhaar=partial, blur_faces=options.blur_faces)
    if found.extra_edits:
        plan = extend_plan(plan, found.extra_edits)
    notes = list(found.notes)
    if options.use_ner:
        from unleak.core.pii.engine import ner

        if ner() is None:
            notes.append("names and addresses not checked: the NER model is not available (unleak[ner])")
    return DetectOutcome(kind, found.detections, plan, found.secrets, frozenset(found.kept), notes)


def kept_tokens(detections: list[Detection]) -> frozenset[str]:
    """Tokens Verify uses to recognise items a reviewer chose to keep: the masked
    preview, and for visual formats the box."""
    tokens = set()
    for d in detections:
        if d.preview:
            tokens.add(d.preview)
        if d.location.box is not None:
            b = d.location.box
            tokens.add(f"box:{b.x0:.0f},{b.y0:.0f},{b.x1:.0f},{b.y1:.0f}")
    return frozenset(tokens)


def _kept_boxes(kept: frozenset[str]) -> list[Box]:
    boxes = []
    for t in kept:
        if t.startswith("box:"):
            x0, y0, x1, y1 = (float(v) for v in t[4:].split(","))
            boxes.append(Box(x0=x0, y0=y0, x1=x1, y1=y1))
    return boxes


def _is_kept(f, kept: frozenset[str], boxes: list[Box]) -> bool:
    if f.type is not FindingType.REMAINING_PII:
        return False
    if f.location.box is not None and boxes:
        return any(f.location.box.overlap_ratio(b) > 0.3 or b.overlap_ratio(f.location.box) > 0.3
                   for b in boxes)
    return bool(f.preview) and f.preview in kept and f.location.box is None


def _respect_kept(report: VerifyReport, kept: frozenset[str]) -> VerifyReport:
    """A reviewer may deliberately keep a value. Its finding stays in the report,
    downgraded to INFO, so it neither fails the job nor triggers the retry."""
    if not kept:
        return report
    boxes = _kept_boxes(kept)
    findings = tuple(
        f.model_copy(update={"severity": Severity.INFO, "detail": f"{f.detail} (kept)"})
        if f.severity is not Severity.CRITICAL and _is_kept(f, kept, boxes) else f
        for f in report.findings
    )
    return report.model_copy(update={"findings": findings})


_REPAIRS = {
    FindingType.HIDDEN_TEXT: EditAction.REMOVE_TEXT,
    FindingType.TEXT_UNDER_OVERLAY: EditAction.REMOVE_TEXT,
    FindingType.IMAGE_UNDER_OVERLAY: EditAction.CLEAR_UNDER,
}


def apply_and_verify(
    data: bytes, kind: FileKind, plan: Plan, secrets: list[str],
    kept: frozenset[str] = frozenset(),
) -> tuple[bytes, Plan, VerifyReport]:
    with reading(kind):
        return _apply_and_verify(data, kind, plan, secrets, kept)


def _apply_and_verify(data: bytes, kind: FileKind, plan: Plan, secrets: list[str],
                      kept: frozenset[str]) -> tuple[bytes, Plan, VerifyReport]:
    adapter = get_adapter(kind)
    output = adapter.apply(data, plan)
    report = _respect_kept(adapter.verify(output, secrets), kept)
    if report.clean:
        return output, plan, report

    # One retry: turn what Verify found into edits and apply again. Leftover personal data is
    # redacted; content nobody can see (hidden text, text or a picture under an opaque box)
    # is deleted without changing anything visible.
    extra = [
        Edit(action=EditAction.REDACT, location=f.location, replacement="[redacted]",
             reason="added after verify")
        for f in report.findings
        if f.type is FindingType.REMAINING_PII
    ] + [
        Edit(action=_REPAIRS[f.type], location=f.location, reason=f"repaired after verify: {f.detail}")
        for f in report.findings
        if f.type in _REPAIRS and f.location.box is not None and f.severity not in (Severity.INFO, Severity.LOW)
    ]
    if extra:
        plan = extend_plan(plan, extra)
        output = adapter.apply(data, plan)
        report = _respect_kept(adapter.verify(output, secrets), kept)
    if not report.clean:
        raise LeakRemains(report)
    return output, plan, report


def remove(data: bytes, options: JobOptions | None = None, plan: Plan | None = None) -> RemoveResult:
    """Full in-process run. Pass ``plan`` to apply a reviewed plan instead of the detected one."""
    t0 = time.perf_counter()
    outcome = detect(data, options)
    t1 = time.perf_counter()
    chosen = plan or outcome.plan
    output, final_plan, report = apply_and_verify(data, outcome.kind, chosen, outcome.secrets,
                                                  outcome.kept)
    t2 = time.perf_counter()
    adapter = get_adapter(outcome.kind)
    if hasattr(adapter, "quality"):
        with reading(outcome.kind):
            quality = adapter.quality(data, output, final_plan)
    else:
        quality = QualityReport(notes=("structure-preserving edit; untouched content copied",))
    timings = {"detect": (t1 - t0) * 1000, "apply_verify": (t2 - t1) * 1000}
    rec = shield_report = None
    options = options or JobOptions()
    if options.shield and sniff(output).value in IMAGE_KINDS:
        output, shield_report, note = shield_output(output, options)
        quality = quality.model_copy(update={"notes": (*quality.notes, note)})
        timings["shield"] = (time.perf_counter() - t2) * 1000
    if options.trace_to:
        t3 = time.perf_counter()
        output, rec, note = trace_output(output, options)
        quality = quality.model_copy(update={"notes": (*quality.notes, note)})
        timings["trace"] = (time.perf_counter() - t3) * 1000
    return RemoveResult(
        kind=outcome.kind,
        output=output,
        plan=final_plan,
        detections=outcome.detections,
        verify=report,
        quality=quality,
        timings_ms=timings,
        receipt=rec,
        shield=shield_report,
    )


def trace_output(output: bytes, options: JobOptions, keyring=None) -> tuple[bytes, dict, str]:
    """Mark a redacted image, PDF or Office file for its recipient (after Verify: the mark
    adds no data)."""
    from unleak.trace import core
    from unleak.trace.keys import load_keyring

    marked = core.mark(output, keyring or load_keyring(), recipient=options.trace_to,
                       purpose=options.trace_purpose or "")
    change = ("nothing visible changed" if marked.psnr_db is None
              else f"every pixel changed slightly, {marked.psnr_db} dB PSNR")
    note = (f"Trace mark {marked.mark_id:016x} added ({', '.join(marked.layers)} layer"
            f"{'s' if len(marked.layers) > 1 else ''}); {change}")
    return marked.data, marked.receipt, note


def shield_output(output: bytes, options: JobOptions, steps: int = 30, work_size: int = 512,
                  threads: int | None = None) -> tuple[bytes, dict, str]:
    """Protect a redacted image against AI editing (after Verify: it adds no data)."""
    from unleak.shield import core

    shielded = core.shield(output, strength=options.shield_strength, faces_only=options.shield_faces_only,
                           steps=steps, work_size=work_size, threads=threads)
    p = shielded.report["protection"]
    note = (f"Shield ({options.shield_strength}) added: {shielded.level} protection "
            f"({p['as_saved']:.2f} as saved, {p['jpeg_75']:.2f} after JPEG 75), {shielded.psnr_db} dB PSNR")
    return shielded.data, shielded.report, note


def audit(data: bytes) -> VerifyReport:
    """Verify a file the user redacted elsewhere (no secrets known in advance).

    Hidden leaks keep their severity. Personal data in plain view is reported as
    INFO: the author may have meant to leave it, and it is not a failed redaction.
    Comments and form values are the other way round: in Unleak's own output one was
    kept only after it was read and found harmless, but in someone else's file each is
    worth a look (it may name a reviewer, or hold what the page no longer shows).
    """
    kind = sniff(data)
    with reading(kind):
        report = get_adapter(kind).verify(data, [])
    findings = tuple(
        f.model_copy(update={"severity": Severity.INFO})
        if f.type is FindingType.REMAINING_PII and f.severity is Severity.MEDIUM else
        f.model_copy(update={"severity": Severity.MEDIUM})
        if f.type in (FindingType.COMMENT, FindingType.FORM_FIELD) and f.severity is Severity.INFO else f
        for f in report.findings
    )
    return report.model_copy(update={"findings": findings})


def audit_with(data: bytes, secrets: list[str]) -> VerifyReport:
    """Verify an output against values known to have been redacted from it."""
    kind = sniff(data)
    with reading(kind):
        return get_adapter(kind).verify(data, secrets)

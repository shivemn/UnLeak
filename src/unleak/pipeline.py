"""Run one file through Parse, Detect, Plan, (Review), Apply and Verify.

This module holds the stage logic. The CLI calls it directly; the service runs
the same functions stage by stage inside sandboxed workers.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

from unleak.core.contracts import (
    Detection,
    Edit,
    EditAction,
    FileKind,
    FindingType,
    JobOptions,
    Plan,
    QualityReport,
    Severity,
    VerifyReport,
)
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


@dataclass
class RemoveResult:
    kind: FileKind
    output: bytes
    plan: Plan
    detections: list[Detection]
    verify: VerifyReport
    quality: QualityReport
    timings_ms: dict[str, float]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.output).hexdigest()


def detect(data: bytes, options: JobOptions | None = None) -> DetectOutcome:
    options = options or JobOptions()
    kind = sniff(data)
    adapter = get_adapter(kind)
    found = adapter.detect(data, options)
    plan = build_plan(kind, found.detections, entities=options.entities)
    return DetectOutcome(kind, found.detections, plan, found.secrets)


def _respect_kept(report: VerifyReport, kept: frozenset[str]) -> VerifyReport:
    """A reviewer may deliberately keep a value. Its finding stays in the report,
    downgraded to INFO, so it neither fails the job nor triggers the retry."""
    if not kept:
        return report
    findings = tuple(
        f.model_copy(update={"severity": Severity.INFO, "detail": f"{f.detail} (kept by reviewer)"})
        if f.type is FindingType.REMAINING_PII and f.preview in kept else f
        for f in report.findings
    )
    return report.model_copy(update={"findings": findings})


def apply_and_verify(
    data: bytes, kind: FileKind, plan: Plan, secrets: list[str],
    kept: frozenset[str] = frozenset(),
) -> tuple[bytes, Plan, VerifyReport]:
    adapter = get_adapter(kind)
    output = adapter.apply(data, plan)
    report = _respect_kept(adapter.verify(output, secrets), kept)
    if report.clean:
        return output, plan, report

    # One retry: turn remaining-PII findings into edits and apply again.
    extra = [
        Edit(action=EditAction.REDACT, location=f.location, replacement="[redacted]",
             reason="added after verify")
        for f in report.findings
        if f.type is FindingType.REMAINING_PII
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
    output, final_plan, report = apply_and_verify(data, outcome.kind, chosen, outcome.secrets)
    t2 = time.perf_counter()
    return RemoveResult(
        kind=outcome.kind,
        output=output,
        plan=final_plan,
        detections=outcome.detections,
        verify=report,
        quality=QualityReport(notes=("structure-preserving edit; untouched content copied",)),
        timings_ms={"detect": (t1 - t0) * 1000, "apply_verify": (t2 - t1) * 1000},
    )


def audit(data: bytes) -> VerifyReport:
    """Verify a file the user redacted elsewhere (no secrets known in advance).

    Hidden leaks keep their severity. Personal data in plain view is reported as
    INFO: the author may have meant to leave it, and it is not a failed redaction.
    """
    kind = sniff(data)
    report = get_adapter(kind).verify(data, [])
    findings = tuple(
        f.model_copy(update={"severity": Severity.INFO})
        if f.type is FindingType.REMAINING_PII and f.severity is Severity.MEDIUM else f
        for f in report.findings
    )
    return report.model_copy(update={"findings": findings})


def audit_with(data: bytes, secrets: list[str]) -> VerifyReport:
    """Verify an output against values known to have been redacted from it."""
    kind = sniff(data)
    return get_adapter(kind).verify(data, secrets)

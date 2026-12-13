"""Plain text and CSV. Encoding, byte-order mark and line endings are preserved."""

from __future__ import annotations

import codecs
import re

from unleak.core.contracts import (
    FileKind,
    Finding,
    FindingType,
    JobOptions,
    Location,
    Plan,
    Severity,
    VerifyReport,
    mask,
)
from unleak.core.pii import wordmatch
from unleak.core.pii.engine import detect_text
from unleak.formats.base import DetectResult, register

_BOMS = ((codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"))


def decode(data: bytes) -> tuple[str, str, bytes]:
    """(text, encoding, bom)."""
    for bom, enc in _BOMS:
        if data.startswith(bom):
            return data[len(bom):].decode(enc), enc, bom
    try:
        return data.decode("utf-8"), "utf-8", b""
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace"), "cp1252", b""


def redact_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    out, pos = [], 0
    for s, e, repl in sorted(spans):
        if s < pos:
            continue
        out.append(text[pos:s])
        out.append(repl)
        pos = e
    out.append(text[pos:])
    return "".join(out)


def _norm(s: str) -> str:
    return re.sub(r"[\s\-]", "", s).lower()


def text_findings(text: str, part: str, secrets: list[str]) -> list[Finding]:
    findings = [
        Finding(type=FindingType.REMAINING_PII, severity=Severity.MEDIUM, location=det.location,
                detail=f"visible {det.entity.value}", preview=det.preview)
        for det in detect_text(text, part)
    ]
    hay = _norm(text)
    for value in secrets:
        if wordmatch.still_there(value, text, hay, _norm):
            findings.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.CRITICAL,
                                    location=Location(part=part),
                                    detail="a redacted value is still present",
                                    preview=mask(value), recovered_length=len(value)))
    return findings


class TextAdapter:
    def __init__(self, kind: FileKind):
        self.kind = kind

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        text, _, _ = decode(data)
        dets = detect_text(text, "text", options.entities, use_ner=options.use_ner)
        return DetectResult(dets, [text[d.location.start : d.location.end] for d in dets])

    def apply(self, data: bytes, plan: Plan) -> bytes:
        text, enc, bom = decode(data)
        spans = [(e.location.start, e.location.end, e.replacement or "[redacted]")
                 for e in plan.edits if e.location.part == "text" and e.location.start is not None]
        return bom + redact_spans(text, spans).encode(enc)

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        text, _, _ = decode(data)
        return VerifyReport(kind=self.kind, findings=tuple(text_findings(text, "text", secrets)),
                            parser="python-text")


register(TextAdapter(FileKind.TEXT))
register(TextAdapter(FileKind.CSV))

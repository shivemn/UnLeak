"""Emails (.eml): headers, every body part, and attachments, recursively.

Attachments in a supported format go through their own adapter; any other
attachment is removed, because Unleak cannot vouch for what is inside it.
"""

from __future__ import annotations

from email import policy
from email.message import EmailMessage
from email.parser import BytesParser

from unleak.core.contracts import (
    EntityType,
    FileKind,
    Finding,
    FindingType,
    JobOptions,
    Location,
    Plan,
    Severity,
    VerifyReport,
)
from unleak.core.pii.engine import detect_text
from unleak.core.sniff import UnsupportedFile, sniff
from unleak.formats.base import DetectResult, register
from unleak.formats.text import everywhere, redact_spans, text_findings

_TEXT_HEADERS = ("From", "To", "Cc", "Bcc", "Reply-To", "Subject", "Sender")
# Headers that reveal the sender's network path and software.
_DROP_HEADERS = ("Received", "X-Originating-IP", "X-Sender-IP", "Return-Path", "X-Mailer",
                 "User-Agent", "DKIM-Signature", "ARC-Seal", "ARC-Message-Signature",
                 "ARC-Authentication-Results", "Authentication-Results")
_SAFE_ADDRESS = "redacted@redacted.invalid"
# Machine-generated structure. A MIME boundary is a long random digit run that can
# pass a card checksum by chance, so these headers are not scanned for personal data.
_STRUCTURE_HEADERS = {"content-type", "content-transfer-encoding", "mime-version", "message-id",
                      "in-reply-to", "references", "date"}


MAX_DEPTH = 30  # parts inside parts: real mail rarely goes past five
MAX_PARTS = 1000


def _parse(data: bytes) -> EmailMessage:
    msg = BytesParser(policy=policy.default).parsebytes(data)
    _check_nesting(msg)
    return msg  # type: ignore[return-value]


def _check_nesting(msg) -> None:
    """Refuse mail nested too deeply or split into too many parts, before anything walks it
    (the standard library walks parts recursively)."""
    from unleak.core.guard import UnreadableFile

    stack, count = [(msg, 0)], 0
    while stack:
        part, depth = stack.pop()
        count += 1
        if depth > MAX_DEPTH:
            raise UnreadableFile(f"email nested more than {MAX_DEPTH} levels deep")
        if count > MAX_PARTS:
            raise UnreadableFile(f"email with more than {MAX_PARTS} parts")
        if part.is_multipart():
            payload = part.get_payload()
            stack += [(p, depth + 1) for p in (payload if isinstance(payload, list) else [payload])]


def _leaves(msg: EmailMessage) -> list[tuple[int, EmailMessage]]:
    return [(i, part) for i, part in enumerate(msg.walk()) if not part.is_multipart()]


def _is_attachment(part: EmailMessage) -> bool:
    return part.get_content_disposition() == "attachment" or (
        part.get_content_maintype() not in ("text",) and part.get_filename() is not None
    )


def _replacement(entity: EntityType, header: bool) -> str:
    return _SAFE_ADDRESS if header and entity is EntityType.EMAIL else "[redacted]"


class EmailAdapter:
    kind = FileKind.EML

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        from unleak import pipeline

        msg = _parse(data)
        detections, secrets = [], []
        texts: list[tuple[str, str]] = []  # (part, text) of every header and body read
        for name in _TEXT_HEADERS:
            for j, value in enumerate(msg.get_all(name, [])):
                text = str(value)
                texts.append((f"header:{name}:{j}", text))
                for det in detect_text(text, f"header:{name}:{j}", options.entities):
                    secrets.append(text[det.location.start : det.location.end])
                    detections.append(det)
        for i, part in _leaves(msg):
            if _is_attachment(part):
                payload = part.get_payload(decode=True) or b""
                try:
                    nested = pipeline.detect(payload, options)
                except (UnsupportedFile, LookupError):
                    continue
                secrets += nested.secrets
                detections += [d.model_copy(update={"location": d.location.model_copy(
                    update={"part": f"attachment:{i}/{d.location.part}"})}) for d in nested.detections]
            elif part.get_content_maintype() == "text":
                body = part.get_content()
                texts.append((f"body:{i}", body))
                for det in detect_text(body, f"body:{i}", options.entities, use_ner=options.use_ner):
                    secrets.append(body[det.location.start : det.location.end])
                    detections.append(det)
        # A value found in one header or body is removed wherever else it appears, as Verify
        # looks for it in all of them.
        values = {s: d for s, d in zip(secrets, detections, strict=True)
                  if not d.location.part.startswith("attachment:")}
        for part_name, text in texts:
            for det in everywhere(text, part_name, detections, values):
                secrets.append(text[det.location.start : det.location.end])
                detections.append(det)
        return DetectResult(detections, secrets)

    def work_units(self, data: bytes) -> int:
        from unleak import pipeline

        units = 0
        for _, part in _leaves(_parse(data)):
            if _is_attachment(part):
                try:
                    units += pipeline.work_units(part.get_payload(decode=True) or b"")
                except (UnsupportedFile, LookupError):
                    pass  # not read, so no time spent on it (Apply removes it)
        return units

    def apply(self, data: bytes, plan: Plan) -> bytes:
        from unleak import pipeline

        msg = _parse(data)
        by_part: dict[str, list] = {}
        for e in plan.edits:
            by_part.setdefault(e.location.part, []).append(e)

        for name in _TEXT_HEADERS:
            values = msg.get_all(name, [])
            if not values:
                continue
            new_values = []
            for j, value in enumerate(values):
                text = str(value)
                spans = [(e.location.start, e.location.end, _replacement(e.entity, True))
                         for e in by_part.get(f"header:{name}:{j}", [])]
                new_values.append(redact_spans(text, spans))
            del msg[name]
            for v in new_values:
                msg[name] = v
        if plan.strip_metadata:
            for name in _DROP_HEADERS:
                del msg[name]

        for i, part in _leaves(msg):
            if _is_attachment(part):
                payload = part.get_payload(decode=True) or b""
                try:
                    sniff(payload)
                    cleaned = pipeline.remove(payload).output
                except (UnsupportedFile, LookupError):
                    part.set_content(b"", maintype="application", subtype="octet-stream",
                                     disposition="attachment", filename="removed-by-unleak")
                    continue
                maintype, subtype = part.get_content_type().split("/", 1)
                part.set_content(cleaned, maintype=maintype, subtype=subtype,
                                 disposition="attachment", filename=part.get_filename())
            elif part.get_content_maintype() == "text":
                spans = [(e.location.start, e.location.end, _replacement(e.entity, False))
                         for e in by_part.get(f"body:{i}", [])]
                if spans:
                    body = redact_spans(part.get_content(), spans)
                    part.set_content(body, subtype=part.get_content_subtype(),
                                     charset=part.get_content_charset() or "utf-8")
        return msg.as_bytes(policy=policy.default)

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        from unleak import pipeline

        msg = _parse(data)
        findings: list[Finding] = []
        headers = "\n".join(f"{k}: {v}" for k, v in msg.items() if k.lower() not in _STRUCTURE_HEADERS)
        safe = headers.replace(_SAFE_ADDRESS, " " * len(_SAFE_ADDRESS))
        findings += text_findings(safe, "headers", secrets)
        for name in _DROP_HEADERS:
            if msg.get(name):
                findings.append(Finding(type=FindingType.METADATA, severity=Severity.LOW,
                                        location=Location(part=f"header:{name}"),
                                        detail=f"{name} header reveals the sending path"))
        for i, part in _leaves(msg):
            payload = part.get_payload(decode=True) or b""
            if _is_attachment(part):
                if not payload:
                    continue
                try:
                    report = pipeline.audit_with(payload, secrets)
                except (UnsupportedFile, LookupError):
                    findings.append(Finding(type=FindingType.ATTACHMENT, severity=Severity.HIGH,
                                            location=Location(part=f"attachment:{i}"),
                                            detail="attachment in a format Unleak cannot check"))
                    continue
                findings += [f.model_copy(update={"location": f.location.model_copy(
                    update={"part": f"attachment:{i}/{f.location.part}"})}) for f in report.findings]
            elif part.get_content_maintype() == "text":
                findings += text_findings(part.get_content(), f"body:{i}", secrets)
        return VerifyReport(kind=self.kind, findings=tuple(findings), parser="python-email")


register(EmailAdapter())

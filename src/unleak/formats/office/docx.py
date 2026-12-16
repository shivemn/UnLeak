"""Word documents: body, headers, footers, footnotes, endnotes and comments."""

from __future__ import annotations

from unleak.core.contracts import (
    FileKind,
    Finding,
    FindingType,
    JobOptions,
    Location,
    Plan,
    Severity,
    VerifyReport,
)
from unleak.formats.base import DetectResult, register
from unleak.formats.office import media
from unleak.formats.office import ooxml as ox

_T = f"{{{ox.W}}}t"
_P = f"{{{ox.W}}}p"
_TEXT_PARTS = r"word/(document|header\d*|footer\d*|footnotes|endnotes|comments)\.xml"
_REVISION_TAGS = (f"{{{ox.W}}}del", f"{{{ox.W}}}moveFrom")
_AUTHOR_ATTRS = (f"{{{ox.W}}}author", f"{{{ox.W}}}initials")


class DocxAdapter:
    kind = FileKind.DOCX

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        pkg = ox.Package.read(data)
        detections, secrets = [], []
        for name, root in ox.iter_xml(pkg, pkg.matching(_TEXT_PARTS)):
            ox.detect_units(name, root, _P, _T, options, detections, secrets)
        extra, notes = [], []
        media.detect(pkg, options, detections, secrets, extra, notes)
        return DetectResult(detections, secrets, extra_edits=extra, notes=notes)

    def apply(self, data: bytes, plan: Plan) -> bytes:
        pkg = ox.Package.read(data)
        edits = ox.edits_by_part(plan)
        for name in pkg.matching(_TEXT_PARTS) + pkg.matching(r"word/people\.xml"):
            root = ox.parse_xml(pkg.parts[name])
            ox.apply_units(root, _P, _T, edits.get(name, {}))
            if plan.strip_metadata:
                # Tracked deletions still carry the deleted text: accept them.
                for tag in _REVISION_TAGS:
                    for el in list(root.iter(tag)):
                        el.getparent().remove(el)
                ox.anonymise_authors(root, _AUTHOR_ATTRS)
            pkg.parts[name] = ox.serialise(root)
        if plan.strip_metadata:
            ox.scrub_properties(pkg)
        media.apply(pkg, plan)
        return pkg.write()

    def work_units(self, data: bytes) -> int:
        return media.work_units(data)

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        pkg = ox.Package.read(data)
        findings: list[Finding] = []
        for name, root in ox.iter_xml(pkg, pkg.matching(_TEXT_PARTS)):
            findings += ox.remaining_pii(name, root, _P, _T)
            deleted = [el for tag in _REVISION_TAGS for el in root.iter(tag)]
            if deleted:
                findings.append(Finding(
                    type=FindingType.TRACKED_CHANGE, severity=Severity.HIGH,
                    location=Location(part=name),
                    detail=f"{len(deleted)} tracked deletion(s) still hold the deleted text"))
            if any(el.get(a) not in (None, "", "Author") for el in root.iter() for a in _AUTHOR_ATTRS):
                findings.append(Finding(type=FindingType.METADATA, severity=Severity.LOW,
                                        location=Location(part=name),
                                        detail="revision or comment author names present"))
        findings += ox.property_findings(pkg)
        findings += media.findings(pkg, secrets)
        findings += ox.secret_findings(pkg, secrets)
        return ox.make_report(self.kind, findings)


register(DocxAdapter())

"""PowerPoint decks: slides, speaker notes and comments."""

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

_AP, _AT = f"{{{ox.A}}}p", f"{{{ox.A}}}t"
_CM, _CMTEXT = f"{{{ox.P}}}cm", f"{{{ox.P}}}text"
_DRAWING_PARTS = r"ppt/(slides/slide|notesSlides/notesSlide)\d+\.xml"
_COMMENT_PARTS = r"ppt/comments/comment\d+\.xml"


def _units(name: str):
    if name.startswith("ppt/comments/"):
        return (_CM, _CMTEXT)
    return (_AP, _AT)


def _parts(pkg: ox.Package) -> list[str]:
    return pkg.matching(_DRAWING_PARTS) + pkg.matching(_COMMENT_PARTS)


class PptxAdapter:
    kind = FileKind.PPTX

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        pkg = ox.Package.read(data)
        detections, secrets = [], []
        for name, root in ox.iter_xml(pkg, _parts(pkg)):
            unit, text = _units(name)
            ox.detect_units(name, root, unit, text, options, detections, secrets)
        extra, notes = [], []
        media.detect(pkg, options, detections, secrets, extra, notes)
        return DetectResult(detections, secrets, extra_edits=extra, notes=notes)

    def apply(self, data: bytes, plan: Plan) -> bytes:
        pkg = ox.Package.read(data)
        edits = ox.edits_by_part(plan)
        for name in _parts(pkg):
            root = ox.parse_xml(pkg.parts[name])
            unit, text = _units(name)
            ox.apply_units(root, unit, text, edits.get(name, {}))
            pkg.parts[name] = ox.serialise(root)
        if plan.strip_metadata:
            if "ppt/commentAuthors.xml" in pkg.parts:
                root = ox.parse_xml(pkg.parts["ppt/commentAuthors.xml"])
                ox.anonymise_authors(root, ("name", "initials"))
                pkg.parts["ppt/commentAuthors.xml"] = ox.serialise(root)
            ox.scrub_properties(pkg)
        media.apply(pkg, plan)
        return pkg.write()

    def work_units(self, data: bytes) -> int:
        return media.work_units(data)

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        pkg = ox.Package.read(data)
        findings: list[Finding] = []
        for name, root in ox.iter_xml(pkg, _parts(pkg)):
            unit, text = _units(name)
            findings += ox.remaining_pii(name, root, unit, text)
        if "ppt/commentAuthors.xml" in pkg.parts:
            root = ox.parse_xml(pkg.parts["ppt/commentAuthors.xml"])
            if any(el.get("name") not in (None, "", "Author") for el in root.iter()):
                findings.append(Finding(type=FindingType.METADATA, severity=Severity.LOW,
                                        location=Location(part="ppt/commentAuthors.xml"),
                                        detail="comment author names present"))
        findings += ox.property_findings(pkg)
        findings += media.findings(pkg, secrets)
        findings += ox.secret_findings(pkg, secrets)
        return ox.make_report(self.kind, findings)


register(PptxAdapter())

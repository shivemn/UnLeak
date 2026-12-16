"""Excel workbooks: shared strings, inline strings, numeric cells, comments, hidden sheets.

Hidden sheets are ordinary parts here, so they are scanned like any other.
"""

from __future__ import annotations

from lxml import etree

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
from unleak.core.pii.engine import detect_text
from unleak.formats.base import DetectResult, register
from unleak.formats.office import media
from unleak.formats.office import ooxml as ox

TC = "http://schemas.microsoft.com/office/spreadsheetml/2018/threadedcomments"
_SI, _T, _IS, _TEXT = (f"{{{ox.S}}}si", f"{{{ox.S}}}t", f"{{{ox.S}}}is", f"{{{ox.S}}}text")
_C, _V, _F = f"{{{ox.S}}}c", f"{{{ox.S}}}v", f"{{{ox.S}}}f"
_SHEETS = r"xl/worksheets/sheet\d+\.xml"
_COMMENTS = r"xl/comments(/comment)?\d*\.xml"
_THREADED = r"xl/threadedComments/threadedComment\d*\.xml"


def _value_cells(root) -> list[tuple[str, etree._Element, str]]:
    """Cells whose value sits directly in <v> (numbers and formula strings)."""
    out = []
    for c in root.iter(_C):
        if c.get("t") in ("s", "inlineStr", "b", "e"):
            continue
        v = c.find(_V)
        if v is not None and v.text:
            out.append((c.get("r", "?"), c, v.text))
    return out


def _units(name: str, root):
    """(unit tag, text tag) pairs that hold text in this part."""
    if name == "xl/sharedStrings.xml":
        return [(_SI, _T)]
    if name.startswith("xl/worksheets/"):
        return [(_IS, _T)]
    if name.startswith("xl/comments"):
        return [(f"{{{ox.S}}}comment", _T)]
    if name.startswith("xl/threadedComments/"):
        return [(f"{{{TC}}}threadedComment", f"{{{TC}}}text")]
    return []


def _text_parts(pkg: ox.Package) -> list[str]:
    names = ["xl/sharedStrings.xml"] if "xl/sharedStrings.xml" in pkg.parts else []
    return names + pkg.matching(_SHEETS) + pkg.matching(_COMMENTS) + pkg.matching(_THREADED)


class XlsxAdapter:
    kind = FileKind.XLSX

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        pkg = ox.Package.read(data)
        detections, secrets = [], []
        for name, root in ox.iter_xml(pkg, _text_parts(pkg)):
            for unit_tag, text_tag in _units(name, root):
                ox.detect_units(name, root, unit_tag, text_tag, options, detections, secrets)
            if name.startswith("xl/worksheets/"):
                for ref, _cell, value in _value_cells(root):
                    for det in detect_text(value, f"{name}#c{ref}", options.entities):
                        secrets.append(value[det.location.start : det.location.end])
                        detections.append(det)
        extra, notes = [], []
        media.detect(pkg, options, detections, secrets, extra, notes)
        return DetectResult(detections, secrets, extra_edits=extra, notes=notes)

    def apply(self, data: bytes, plan: Plan) -> bytes:
        pkg = ox.Package.read(data)
        edits = ox.edits_by_part(plan)
        for name in _text_parts(pkg):
            root = ox.parse_xml(pkg.parts[name])
            part_edits = edits.get(name, {})
            for unit_tag, text_tag in _units(name, root):
                ox.apply_units(root, unit_tag, text_tag, part_edits)
            if name.startswith("xl/worksheets/"):
                cells = {ref: (c, v) for ref, c, v in _value_cells(root)}
                for key, items in part_edits.items():
                    if not key.startswith("c") or key[1:] not in cells:
                        continue
                    cell, value = cells[key[1:]]
                    new = value
                    for e in sorted(items, key=lambda e: -(e.location.start or 0)):
                        new = new[: e.location.start] + ox.replacement_for(e) + new[e.location.end :]
                    for child in list(cell):
                        if child.tag in (_V, _F):
                            cell.remove(child)
                    cell.set("t", "inlineStr")
                    is_el = etree.SubElement(cell, _IS)
                    etree.SubElement(is_el, _T).text = new
            if plan.strip_metadata and name.startswith("xl/comments"):
                for author in root.iter(f"{{{ox.S}}}author"):
                    author.text = "Author"
            pkg.parts[name] = ox.serialise(root)
        if plan.strip_metadata:
            for name in pkg.matching(r"xl/persons/person\d*\.xml"):
                root = ox.parse_xml(pkg.parts[name])
                ox.anonymise_authors(root, ("displayName", "userId"))
                pkg.parts[name] = ox.serialise(root)
            ox.scrub_properties(pkg)
        media.apply(pkg, plan)
        return pkg.write()

    def work_units(self, data: bytes) -> int:
        return media.work_units(data)

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        pkg = ox.Package.read(data)
        findings: list[Finding] = []
        for name, root in ox.iter_xml(pkg, _text_parts(pkg)):
            for unit_tag, text_tag in _units(name, root):
                findings += ox.remaining_pii(name, root, unit_tag, text_tag)
            if name.startswith("xl/worksheets/"):
                for ref, _c, value in _value_cells(root):
                    for det in detect_text(value, f"{name}#c{ref}"):
                        findings.append(Finding(type=FindingType.REMAINING_PII,
                                                severity=Severity.MEDIUM, location=det.location,
                                                detail=f"visible {det.entity.value} in a cell",
                                                preview=det.preview))
            if name.startswith("xl/comments"):
                if any((a.text or "") not in ("", "Author") for a in root.iter(f"{{{ox.S}}}author")):
                    findings.append(Finding(type=FindingType.METADATA, severity=Severity.LOW,
                                            location=Location(part=name),
                                            detail="comment author names present"))
        findings += ox.property_findings(pkg)
        findings += media.findings(pkg, secrets)
        findings += ox.secret_findings(pkg, secrets)
        return ox.make_report(self.kind, findings)


register(XlsxAdapter())

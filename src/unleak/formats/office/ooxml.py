"""Shared machinery for Word, Excel and PowerPoint files.

Office files are zip packages of XML parts. Unleak edits only the XML text that
needs changing and copies every other part byte for byte, so layout, styles and
images are untouched. Text is processed per paragraph, which handles the common
case of one identifier split across several formatting runs.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from lxml import etree

from unleak.core.contracts import (
    Detection,
    Edit,
    EditAction,
    EntityType,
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
from unleak.core.pii.engine import detect_text

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
CP = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
DC = "http://purl.org/dc/elements/1.1/"
EP = "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"

# Hardened parser: no entities, no network, no huge trees (XXE and billion laughs).
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False,
                          remove_blank_text=False)

MAX_PARTS = 5000
MAX_UNCOMPRESSED = 512 * 1024 * 1024
_TOO_BIG = f"Office file that expands beyond {MAX_UNCOMPRESSED >> 20} MB (a zip bomb?)"


def parse_xml(data: bytes) -> etree._Element:
    return etree.fromstring(data, _PARSER)


def serialise(root: etree._Element) -> bytes:
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


@dataclass
class Package:
    infos: list[zipfile.ZipInfo]
    parts: dict[str, bytes]

    @classmethod
    def read(cls, data: bytes) -> Package:
        from unleak.core.guard import UnreadableFile

        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_PARTS:
                raise UnreadableFile(f"Office file with more than {MAX_PARTS} parts")
            if sum(i.file_size for i in infos) > MAX_UNCOMPRESSED:
                raise UnreadableFile(_TOO_BIG)
            if len({i.filename for i in infos}) != len(infos):
                raise UnreadableFile("Office file with two parts of the same name")
            # The sizes above are what the zip says. Count what actually comes out, in
            # chunks, so a zip that understates its sizes cannot inflate past the limit.
            parts, total = {}, 0
            for info in infos:
                chunks = []
                with zf.open(info) as f:
                    while chunk := f.read(1 << 20):
                        total += len(chunk)
                        if total > MAX_UNCOMPRESSED:
                            raise UnreadableFile(_TOO_BIG)
                        chunks.append(chunk)
                parts[info.filename] = b"".join(chunks)
        return cls(infos, parts)

    def write(self) -> bytes:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for info in self.infos:
                if info.filename in self.parts:
                    zf.writestr(info, self.parts[info.filename])
        return out.getvalue()

    def matching(self, pattern: str) -> list[str]:
        rx = re.compile(pattern)
        return sorted(n for n in self.parts if rx.fullmatch(n))

    def drop(self, name: str) -> None:
        self.parts.pop(name, None)


# ---------------------------------------------------------------- paragraph text


def text_units(root: etree._Element, unit_tag: str, text_tag: str) -> list[list[etree._Element]]:
    """Text nodes grouped by their nearest enclosing unit (paragraph), in document order."""
    # Keyed by the elements themselves, which stay alive in the dict. id() of
    # lxml proxies is not stable: a freed proxy's id can be reused for another.
    units: dict[etree._Element, list[etree._Element]] = {}
    for node in root.iter(text_tag):
        parent = node.getparent()
        while parent is not None and parent.tag != unit_tag:
            parent = parent.getparent()
        key = parent if parent is not None else node
        units.setdefault(key, []).append(node)
    return list(units.values())


def unit_text(nodes: list[etree._Element]) -> str:
    return "".join(n.text or "" for n in nodes)


def replace_in_unit(nodes: list[etree._Element], spans: list[tuple[int, int, str]]) -> None:
    """Replace character ranges that may cross node boundaries.

    The replacement text goes into the node where each range starts; the rest of
    the range is removed from later nodes. Formatting of untouched text is kept.
    """
    spans = sorted(spans)
    offset = 0
    for node in nodes:
        text = node.text or ""
        n_start, n_end = offset, offset + len(text)
        new = []
        pos = n_start
        for s, e, repl in spans:
            if e <= n_start or s >= n_end:
                continue
            cut_from = max(s, n_start)
            cut_to = min(e, n_end)
            new.append(text[pos - n_start : cut_from - n_start])
            if s >= n_start:  # range starts in this node
                new.append(repl)
            pos = cut_to
        new.append(text[pos - n_start :])
        updated = "".join(new)
        if updated != text:
            node.text = updated
            if updated != updated.strip():
                node.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        offset = n_end


# ---------------------------------------------------------------- shared steps


def detect_units(part: str, root, unit_tag: str, text_tag: str, options: JobOptions,
                 detections: list[Detection], secrets: list[str]) -> None:
    for i, nodes in enumerate(text_units(root, unit_tag, text_tag)):
        text = unit_text(nodes)
        if not text.strip():
            continue
        for det in detect_text(text, f"{part}#u{i}", options.entities, use_ner=options.use_ner):
            secrets.append(text[det.location.start : det.location.end])
            detections.append(det)


def edits_by_part(plan: Plan) -> dict[str, dict[str, list[Edit]]]:
    """{part: {unit key: [edits]}} from locations shaped 'part#key'."""
    out: dict[str, dict[str, list[Edit]]] = {}
    for edit in plan.edits:
        part, _, key = edit.location.part.partition("#")
        out.setdefault(part, {}).setdefault(key, []).append(edit)
    return out


def replacement_for(edit: Edit) -> str:
    if edit.action is EditAction.MASK_PARTIAL and edit.replacement:
        return edit.replacement
    return edit.replacement or "[redacted]"


def apply_units(root, unit_tag: str, text_tag: str, edits: dict[str, list[Edit]]) -> None:
    units = text_units(root, unit_tag, text_tag)
    for key, items in edits.items():
        if not key.startswith("u"):
            continue
        idx = int(key[1:])
        if idx >= len(units):
            continue
        spans = [(e.location.start, e.location.end, replacement_for(e)) for e in items
                 if e.location.start is not None and e.location.end is not None]
        replace_in_unit(units[idx], spans)


def scrub_properties(pkg: Package) -> None:
    """Clear personal document properties and drop the preview thumbnail."""
    if "docProps/core.xml" in pkg.parts:
        root = parse_xml(pkg.parts["docProps/core.xml"])
        for tag in (f"{{{DC}}}creator", f"{{{CP}}}lastModifiedBy", f"{{{CP}}}keywords",
                    f"{{{DC}}}description", f"{{{DC}}}subject", f"{{{DC}}}title",
                    f"{{{CP}}}lastPrinted"):
            for el in root.iter(tag):
                el.text = ""
        pkg.parts["docProps/core.xml"] = serialise(root)
    if "docProps/app.xml" in pkg.parts:
        root = parse_xml(pkg.parts["docProps/app.xml"])
        for tag in (f"{{{EP}}}Company", f"{{{EP}}}Manager", f"{{{EP}}}HyperlinkBase"):
            for el in root.iter(tag):
                el.text = ""
        pkg.parts["docProps/app.xml"] = serialise(root)
    for name in list(pkg.parts):
        if name.startswith("docProps/thumbnail"):
            pkg.drop(name)
            _drop_relationship(pkg, "_rels/.rels", name)
            _drop_content_override(pkg, "/" + name)


def _drop_relationship(pkg: Package, rels_part: str, target: str) -> None:
    if rels_part not in pkg.parts:
        return
    root = parse_xml(pkg.parts[rels_part])
    for rel in list(root):
        if rel.get("Target", "").lstrip("/") == target:
            root.remove(rel)
    pkg.parts[rels_part] = serialise(root)


def _drop_content_override(pkg: Package, part_name: str) -> None:
    name = "[Content_Types].xml"
    if name not in pkg.parts:
        return
    root = parse_xml(pkg.parts[name])
    for el in list(root):
        if el.get("PartName") == part_name:
            root.remove(el)
    pkg.parts[name] = serialise(root)


def anonymise_authors(root, attr_names: Iterable[str]) -> bool:
    changed = False
    for el in root.iter():
        for attr in attr_names:
            if attr in el.attrib and el.attrib[attr] not in ("", "Author"):
                el.attrib[attr] = "Author"
                changed = True
    return changed


# ---------------------------------------------------------------- verification


def _normalise(s: str) -> str:
    return re.sub(r"[\s\-]", "", s).lower()


def raw_text_of(pkg: Package) -> str:
    """Every text node and attribute of every XML part: an independent extraction path."""
    chunks = []
    for name, data in pkg.parts.items():
        if not (name.endswith(".xml") or name.endswith(".rels")):
            continue
        try:
            root = parse_xml(data)
        except etree.XMLSyntaxError:
            chunks.append(data.decode("utf-8", "ignore"))
            continue
        chunks.append(" ".join(root.itertext()))
        chunks.append(" ".join(" ".join(el.attrib.values()) for el in root.iter()))
    return " ".join(chunks)


def secret_findings(pkg: Package, secrets: list[str]) -> list[Finding]:
    from unleak.core.pii import wordmatch

    text = raw_text_of(pkg)
    hay = _normalise(text)
    found = []
    for value in secrets:
        if wordmatch.still_there(value, text, hay, _normalise):
            found.append(Finding(
                type=FindingType.REMAINING_PII, severity=Severity.CRITICAL,
                location=Location(part="file"),
                detail="a redacted value is still present in the package XML",
                preview=mask(value), recovered_length=len(value)))
    return found


def property_findings(pkg: Package) -> list[Finding]:
    findings = []
    if "docProps/core.xml" in pkg.parts:
        root = parse_xml(pkg.parts["docProps/core.xml"])
        names = [el.tag.split("}")[1] for el in root.iter()
                 if el.tag in (f"{{{DC}}}creator", f"{{{CP}}}lastModifiedBy") and (el.text or "").strip()]
        if names:
            findings.append(Finding(type=FindingType.METADATA, severity=Severity.MEDIUM,
                                    location=Location(part="docProps/core.xml"),
                                    detail="author fields set: " + ", ".join(names)))
    if any(n.startswith("docProps/thumbnail") for n in pkg.parts):
        findings.append(Finding(type=FindingType.METADATA, severity=Severity.MEDIUM,
                                location=Location(part="docProps"),
                                detail="a preview thumbnail of the first page is embedded"))
    return findings


def remaining_pii(part: str, root, unit_tag: str, text_tag: str) -> list[Finding]:
    out = []
    for i, nodes in enumerate(text_units(root, unit_tag, text_tag)):
        text = unit_text(nodes)
        for det in detect_text(text, f"{part}#u{i}"):
            out.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.MEDIUM,
                               location=det.location, detail=f"visible {det.entity.value}",
                               preview=det.preview))
    return out


def iter_xml(pkg: Package, names: Iterable[str]) -> Iterator[tuple[str, etree._Element]]:
    for name in names:
        yield name, parse_xml(pkg.parts[name])


def make_report(kind: FileKind, findings: list[Finding]) -> VerifyReport:
    return VerifyReport(kind=kind, findings=tuple(findings), parser="lxml-itertext")


EntityFilter = Callable[[EntityType], bool]

"""Images inside Word, Excel and PowerPoint files.

Each picture is its own part in the package (``word/media/image1.png``). It goes
through the image adapter exactly like a photo sent on its own: faces, plates, QR
codes and identifiers in the pixels are found, filled and checked again, and EXIF
(GPS, camera) is removed. The redacted image replaces the part in place, keeping
its name and format, so every reference to it in the document still works.

EMF and WMF drawings, SVG and single-frame GIF pictures are read by ``drawings``
(their text records, text elements and pixels). Anything else is reported, not
silently passed.
"""

from __future__ import annotations

import re

from unleak.core.contracts import (
    IMAGE_KINDS,
    Detection,
    Edit,
    FileKind,
    Finding,
    FindingType,
    JobOptions,
    Location,
    Severity,
)
from unleak.core.contracts import Plan as _Plan
from unleak.core.sniff import UnsupportedFile, sniff
from unleak.formats.office import drawings

_MEDIA = re.compile(r"(word|xl|ppt)/media/[^/]+")
_READABLE = IMAGE_KINDS - {"heic"}  # HEIC comes back as PNG, which would break the part's name


def _image_adapter():
    try:
        from unleak.formats.image.adapter import PART, ImageAdapter
    except ImportError:
        return None, None
    return ImageAdapter, PART


def media_parts(pkg) -> tuple[list[tuple[str, FileKind]], list[str]]:
    """(readable images with their kind, parts in formats Unleak cannot read)."""
    readable, other = [], []
    for name in sorted(pkg.parts):
        if not _MEDIA.fullmatch(name):
            continue
        try:
            kind = sniff(pkg.parts[name])
        except UnsupportedFile:
            kind = None
        if kind is not None and kind.value in _READABLE:
            readable.append((name, kind))
        else:
            other.append(name)
    return readable, other


def drawing_parts(pkg, other: list[str]) -> tuple[list[str], list[str]]:
    """(EMF, WMF, SVG and GIF pictures ``drawings`` reads, the rest)."""
    adapter_cls, _ = _image_adapter()
    read, rest = [], []
    for name in other:
        kind = drawings.kind_of(pkg.parts[name])
        ok = drawings.readable(name, pkg.parts[name]) and (kind != drawings.GIF or adapter_cls is not None)
        (read if ok else rest).append(name)
    return read, rest


def work_units(data: bytes) -> int:
    """Pictures read with OCR, drawings included: what a job's time budget scales with."""
    from unleak.formats.office import ooxml as ox

    pkg = ox.Package.read(data)
    readable, other = media_parts(pkg)
    drawn, _ = drawing_parts(pkg, other)
    return len(readable) + sum(drawings.work(pkg.parts[name]) for name in drawn)


def detect(pkg, options: JobOptions, detections: list[Detection], secrets: list[str],
           extra: list[Edit], notes: list[str]) -> None:
    adapter_cls, part = _image_adapter()
    readable, other = media_parts(pkg)
    drawn, other = drawing_parts(pkg, other)
    for name in drawn:
        found, values = drawings.detect(name, pkg.parts[name], options, adapter_cls)
        detections += found
        secrets += values
    if drawn:
        notes.append(f"{len(drawn)} drawing(s) or GIF picture(s) read")
    if other:
        notes.append(f"{len(other)} picture(s) in formats Unleak cannot read")
    if adapter_cls is None:
        if readable:
            notes.append(f"{len(readable)} picture(s) not scanned: it needs unleak[image]")
        return
    for name, kind in readable:
        found = adapter_cls(kind).detect(pkg.parts[name], options)
        for d in found.detections:
            detections.append(d.model_copy(update={"location": d.location.model_copy(update={"part": name})}))
        secrets += found.secrets
        extra += [e.model_copy(update={"location": e.location.model_copy(update={"part": name})})
                  for e in found.extra_edits]
    if readable:
        notes.append(f"{len(readable)} picture(s) scanned")
        from unleak.formats.image import signature

        if not signature.available():
            notes.append(signature.NOT_CHECKED)


def apply(pkg, plan: _Plan) -> None:
    """Redact every readable picture the plan touches; with ``strip_metadata``, rewrite
    the others too, so their EXIF (GPS, camera) goes."""
    adapter_cls, part = _image_adapter()
    readable, other = media_parts(pkg)
    for name in drawing_parts(pkg, other)[0]:
        pkg.parts[name] = drawings.apply(name, pkg.parts[name], list(plan.edits), plan.strip_metadata,
                                         adapter_cls, part)
    if adapter_cls is None:
        return
    for name, kind in readable:
        edits = tuple(e.model_copy(update={"location": e.location.model_copy(update={"part": part})})
                      for e in plan.edits if e.location.part == name)
        if not edits and not plan.strip_metadata:
            continue
        sub = _Plan(kind=kind, edits=edits, strip_metadata=plan.strip_metadata)
        out = adapter_cls(kind).apply(pkg.parts[name], sub)
        if sniff(out) is kind:  # same format, so the part name and content type stay right
            pkg.parts[name] = out


def findings(pkg, secrets: list[str]) -> list[Finding]:
    adapter_cls, part = _image_adapter()
    readable, other = media_parts(pkg)
    out: list[Finding] = []
    if adapter_cls is None and readable:
        out.append(Finding(type=FindingType.NOT_CHECKED, severity=Severity.HIGH, location=Location(part="media"),
                           detail=f"{len(readable)} picture(s) not checked: it needs unleak[image]"))
    elif adapter_cls is not None:
        for name, kind in readable:
            report = adapter_cls(kind).verify(pkg.parts[name], secrets)
            out += [f.model_copy(update={"location": f.location.model_copy(update={"part": name})})
                    for f in report.findings]
    drawn, other = drawing_parts(pkg, other)
    for name in drawn:
        out += drawings.findings(name, pkg.parts[name], secrets, adapter_cls)
    if other:
        out.append(Finding(type=FindingType.NOT_CHECKED, severity=Severity.LOW, location=Location(part="media"),
                           detail=f"{len(other)} picture(s) in formats Unleak cannot read: "
                                  "not checked"))
    return out

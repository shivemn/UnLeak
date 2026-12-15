"""Decide what a file really is from its bytes, never from its name.

Also rejects polyglots: files that are valid as two formats at once, a trick
used to smuggle content past one parser into another.
"""

from __future__ import annotations

import zipfile
from io import BytesIO

from unleak.core.contracts import FileKind


class UnsupportedFile(ValueError):
    """The file's format is not supported or not safe to process."""


_OOXML_MARKERS = {
    "word/document.xml": FileKind.DOCX,
    "xl/workbook.xml": FileKind.XLSX,
    "ppt/presentation.xml": FileKind.PPTX,
}

_HEIF_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1"}

_MP4_BRANDS = {b"isom", b"iso2", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1", b"M4V ", b"M4VP",
               b"dash", b"MSNV", b"f4v ", b"mmp4"}

_EMAIL_HEADERS = (b"from:", b"to:", b"subject:", b"received:", b"message-id:", b"mime-version:")


def _signatures(head: bytes) -> set[FileKind]:
    found: set[FileKind] = set()
    if head.startswith(b"%PDF-") or b"%PDF-" in head[:1024]:
        found.add(FileKind.PDF)
    if head.startswith(b"\xff\xd8\xff"):
        found.add(FileKind.JPEG)
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        found.add(FileKind.PNG)
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        found.add(FileKind.WEBP)
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        found.add(FileKind.TIFF)
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in _HEIF_BRANDS:
            found.add(FileKind.HEIC)
        elif brand == b"qt  ":
            found.add(FileKind.MOV)
        elif brand in (b"M4A ", b"M4B "):
            found.add(FileKind.M4A)
        elif brand in _MP4_BRANDS or brand.startswith(b"3g"):
            found.add(FileKind.MP4)
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        found.add(FileKind.WAV)
    if head.startswith(b"fLaC"):
        found.add(FileKind.FLAC)
    if head.startswith(b"OggS"):
        found.add(FileKind.OGG)
    if head.startswith(b"ID3") or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE6 == 0xE2):
        found.add(FileKind.MP3)  # an ID3 tag, or an MPEG audio layer 3 frame header
    if head.startswith(b"\x1a\x45\xdf\xa3"):  # EBML: Matroska, or WebM (a Matroska profile)
        found.add(FileKind.WEBM if b"webm" in head[:64] else FileKind.MKV)
    if head.startswith(b"PK\x03\x04"):
        found.add(FileKind.UNKNOWN)  # a zip; resolved below
    return found


def _ooxml_kind(data: bytes) -> FileKind | None:
    try:
        with zipfile.ZipFile(BytesIO(data)) as zf:
            names = set(zf.namelist())
    except Exception:  # noqa: BLE001 - any zip the zipfile module cannot list is not a usable Office file
        return None
    for marker, kind in _OOXML_MARKERS.items():
        if marker in names:
            return kind
    return None


def _looks_like_text(data: bytes) -> bool:
    sample = data[:8192]
    if b"\x00" in sample:
        return False
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def sniff(data: bytes) -> FileKind:
    """Return the file kind or raise ``UnsupportedFile``."""
    if not data:
        raise UnsupportedFile("empty file")
    head = data[:2048]
    sigs = _signatures(head)

    # A PDF header that is not at offset 0 alongside another signature is a
    # classic polyglot. PDF readers tolerate leading junk; we do not.
    if FileKind.PDF in sigs and not head.startswith(b"%PDF-"):
        raise UnsupportedFile("polyglot or malformed PDF: header not at start of file")
    if len(sigs - {FileKind.UNKNOWN}) > 1:
        raise UnsupportedFile("polyglot file: matches more than one format")

    if FileKind.UNKNOWN in sigs:
        kind = _ooxml_kind(data)
        if kind is None:
            raise UnsupportedFile("zip archive that is not a Word, Excel or PowerPoint file")
        if b"%PDF-" in data[:4096]:
            raise UnsupportedFile("polyglot file: zip with an embedded PDF header")
        return kind

    if sigs:
        return next(iter(sigs))

    if _looks_like_text(data):
        lowered = data[:4096].lower()
        header_hits = sum(1 for h in _EMAIL_HEADERS if lowered.startswith(h) or b"\n" + h in lowered)
        if header_hits >= 2:
            return FileKind.EML
        if _looks_like_csv(data):
            return FileKind.CSV
        return FileKind.TEXT

    raise UnsupportedFile("unrecognised binary format")


def _looks_like_csv(data: bytes) -> bool:
    lines = [ln for ln in data[:8192].splitlines() if ln.strip()][:20]
    if len(lines) < 2:
        return False
    counts = {ln.count(b",") for ln in lines}
    # Every sampled row has the same, non-zero number of commas.
    return len(counts) == 1 and next(iter(counts)) >= 1

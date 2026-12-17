"""`unleak scan`: find personal data in many files at once, for commit hooks and CI.

It reads each file the way `unleak verify` does and reports two things: personal data
anyone can see (an Aadhaar or PAN number, a phone number, an email...), and hidden leaks
(text under a black box, an old revision, metadata, a comment). Values are always masked.
Reports come as text, JSON, or SARIF for GitHub code scanning.
"""

from __future__ import annotations

import fnmatch
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from unleak.core.contracts import FileKind, FindingType, Severity
from unleak.core.sniff import UnsupportedFile, sniff

IGNORE_FILE = ".unleakignore"
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".tox", ".mypy_cache"}
MEDIA = {FileKind.MP4, FileKind.MOV, FileKind.WEBM, FileKind.MKV, FileKind.WAV, FileKind.MP3, FileKind.FLAC,
         FileKind.OGG, FileKind.M4A}
TEXTUAL = {FileKind.TEXT, FileKind.CSV, FileKind.EML}
HIDDEN_NAMES = {
    "text_under_overlay": "text under a black box", "image_under_overlay": "a picture under a black box",
    "hidden_text": "hidden text", "previous_revision": "an earlier revision", "metadata": "metadata",
    "annotation": "an annotation", "form_field": "a form field", "attachment": "an attached file",
    "javascript": "JavaScript", "hidden_layer": "a hidden layer", "length_leak": "a redaction's length",
    "remaining_pii": "personal data", "tracked_change": "a tracked change", "comment": "a comment",
}


@dataclass
class Hit:
    kind: str  # "visible" or "hidden"
    what: str  # "pan", "aadhaar"... or a hidden finding's type
    where: str  # "page 1", "line 3", "word/document.xml"
    preview: str
    detail: str
    line: int | None = None


@dataclass
class FileResult:
    path: str
    kind: str = ""
    hits: list[Hit] = field(default_factory=list)
    skipped: str = ""  # why it was not read: a kind Unleak does not take, or left out on purpose
    error: str = ""  # a file Unleak should read but could not: the check fails rather than pass it


@dataclass
class Options:
    hidden_only: bool = False
    types: frozenset[str] = frozenset()  # visible kinds that count; empty: all
    media: bool = False
    ignore: tuple[str, ...] = ()
    include: tuple[str, ...] = ()  # only names matching one of these globs; empty: every file


# Files people share, as opposed to source code, where any ten-digit number can look like a
# phone number: the default for the pre-commit hook and the GitHub Action.
DOCUMENTS = ("*.pdf", "*.docx", "*.xlsx", "*.pptx", "*.doc", "*.xls", "*.ppt", "*.odt", "*.ods", "*.odp", "*.rtf",
             "*.txt", "*.csv", "*.tsv", "*.eml", "*.msg", "*.jpg", "*.jpeg", "*.png", "*.webp", "*.tif", "*.tiff",
             "*.heic", "*.gif", "*.bmp")


def ignore_patterns(root: Path, extra: Iterable[str] = ()) -> tuple[str, ...]:
    """Patterns from .unleakignore (gitignore-like: globs, # comments) and --ignore."""
    patterns = list(extra)
    f = root / IGNORE_FILE
    if f.is_file():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                patterns.append(line)
    return tuple(patterns)


def ignored(rel: str, patterns: Iterable[str]) -> bool:
    rel = rel.replace(os.sep, "/")
    name = rel.rsplit("/", 1)[-1]
    for p in patterns:
        p = p.rstrip("/")
        if p.startswith("/"):
            if fnmatch.fnmatch(rel, p[1:]) or rel.startswith(p[1:] + "/"):
                return True
        elif fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(name, p) or rel.startswith(p + "/") or f"/{p}/" in f"/{rel}":
            return True
    return False


def files(paths: Iterable[Path], root: Path, patterns: tuple[str, ...],
          include: tuple[str, ...] = ()) -> Iterator[Path]:
    seen: set[Path] = set()
    for p in paths:
        if p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
                for name in sorted(filenames):
                    yield from _keep(Path(dirpath) / name, root, patterns, include, seen)
        elif p.is_file():
            yield from _keep(p, root, patterns, include, seen)


def _keep(p: Path, root: Path, patterns, include, seen) -> Iterator[Path]:
    real = p.resolve()
    if real in seen:
        return
    seen.add(real)
    if include and not any(fnmatch.fnmatch(p.name.lower(), g.lower()) for g in include):
        return
    if not ignored(_rel(p, root), patterns):
        yield p


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _line(data: bytes, offset: int | None) -> int | None:
    if offset is None:
        return None
    return data[: max(0, offset)].decode("utf-8", errors="replace").count("\n") + 1


def check(path: Path, root: Path, options: Options, max_bytes: int = 100 << 20) -> FileResult:
    from unleak import pipeline

    result = FileResult(_rel(path, root))
    try:
        if path.stat().st_size > max_bytes:
            result.skipped = f"over {max_bytes >> 20} MB"
            return result
        data = path.read_bytes()
        kind = sniff(data)
    except UnsupportedFile:
        result.skipped = "not a kind of file Unleak reads"
        return result
    except OSError as exc:
        result.error = f"could not be read ({exc.strerror or exc})"
        return result
    result.kind = kind.value
    if kind in MEDIA and not options.media:
        result.skipped = "video or audio (pass --media)"
        return result
    try:
        report = pipeline.audit(data)
    except (ValueError, LookupError) as exc:
        result.error = str(exc)[:200]
        if "ModuleNotFoundError" in result.error or "ImportError" in result.error:
            result.error += " (this install of Unleak lacks a part it needs: pip install 'unleak[image]')"
        return result
    for f in report.findings:
        if f.type is FindingType.NOT_CHECKED:
            continue
        line = _line(data, f.location.start) if kind in TEXTUAL else None
        where = f"line {line}" if line else (f.location.part or "").replace(":", " ").replace("_", " ")
        if f.type is FindingType.REMAINING_PII and f.severity in (Severity.INFO, Severity.LOW):
            if options.hidden_only:
                continue
            what = f.detail.removeprefix("visible ").strip()
            if options.types and what not in options.types:
                continue
            result.hits.append(Hit("visible", what, where, f.preview, f.detail, line))
        elif f.severity not in (Severity.INFO, Severity.LOW):
            result.hits.append(Hit("hidden", f.type.value, where, f.preview, f.detail, line))
    unique = {(h.kind, h.what, h.where, h.preview, h.detail): h for h in result.hits}  # one line per thing found
    result.hits = list(unique.values())
    return result


def scan(paths: Iterable[Path], options: Options, root: Path | None = None) -> list[FileResult]:
    root = root or Path.cwd()
    patterns = ignore_patterns(root, options.ignore)
    return [check(p, root, options) for p in files(paths, root, patterns, options.include)]


# ---- reports -------------------------------------------------------------------------------

def text(results: list[FileResult]) -> str:
    lines = []
    for r in results:
        if not r.hits:
            continue
        lines.append(r.path)
        for h in r.hits:
            if h.kind == "visible":
                lines.append(f"  {h.where}: {h.what} {h.preview}".rstrip())
            else:
                lines.append(f"  {h.where}: hidden: {HIDDEN_NAMES.get(h.what, h.what)}"
                             f"{' ' + h.preview if h.preview else ''}{' (' + h.detail + ')' if h.detail else ''}")
    found = [r for r in results if r.hits]
    errors = [r for r in results if r.error]
    checked = sum(1 for r in results if not r.skipped and not r.error)
    if errors:
        lines.append("")
        lines.append(f"Could not check {len(errors)} file{'s' if len(errors) != 1 else ''}:")
        lines += [f"  {r.path}: {r.error}" for r in errors]
    if found:
        lines.append("")
        lines.append(f"Personal data in {len(found)} of {checked} file{'s' if checked != 1 else ''} checked. "
                     "Redact them (unleak redact FILE), or list a file in .unleakignore if it is meant to be there.")
    else:
        lines.append(f"No personal data found in {checked} file{'s' if checked != 1 else ''} checked.")
    return "\n".join(lines)


def exit_code(results: list[FileResult]) -> int:
    """1: personal data found. 2: nothing found, but a file Unleak should read could not be.
    0: clean."""
    if any(r.hits for r in results):
        return 1
    return 2 if any(r.error for r in results) else 0


def as_json(results: list[FileResult]) -> str:
    return json.dumps({"files": [{"path": r.path, "kind": r.kind, "skipped": r.skipped, "error": r.error,
                                  "found": [h.__dict__ for h in r.hits]} for r in results]}, indent=2)


def sarif(results: list[FileResult], version: str = "0.1.0") -> str:
    """SARIF 2.1.0, for GitHub code scanning. Visible personal data is a warning; a hidden leak,
    which the person sharing the file usually does not know about, is an error."""
    rules: dict[str, dict] = {}
    out = []
    for r in results:
        for h in r.hits:
            rule = f"{h.kind}/{h.what}"
            if rule not in rules:
                title = (f"Visible personal data: {h.what}" if h.kind == "visible"
                         else f"Hidden leak: {HIDDEN_NAMES.get(h.what, h.what)}")
                rules[rule] = {"id": rule, "name": rule.replace("/", "-"), "shortDescription": {"text": title},
                               "helpUri": "https://github.com/shivemn/UnLeak#readme",
                               "defaultConfiguration": {"level": "warning" if h.kind == "visible" else "error"}}
            message = (f"{h.what} ({h.preview}) on {h.where}" if h.kind == "visible"
                       else f"Hidden {HIDDEN_NAMES.get(h.what, h.what)} on {h.where}: {h.detail}")
            out.append({"ruleId": rule, "level": rules[rule]["defaultConfiguration"]["level"],
                        "message": {"text": message + ". Redact it with `unleak redact`, or list the file in "
                                                      ".unleakignore if it is meant to be there."},
                        "locations": [{"physicalLocation": {"artifactLocation": {"uri": r.path},
                                                            "region": {"startLine": h.line or 1}}}],
                        "partialFingerprints": {"unleak/v1": f"{r.path}:{rule}:{h.where}:{h.preview}"}})
    return json.dumps({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0",
        "runs": [{"tool": {"driver": {"name": "Unleak", "version": version,
                                      "informationUri": "https://github.com/shivemn/UnLeak",
                                      "rules": list(rules.values())}},
                  "results": out}],
    }, indent=2)

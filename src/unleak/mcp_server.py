"""Unleak as an MCP server, so AI assistants (Claude Desktop, Claude Code, Cursor and others)
can redact and check files on this computer, and clean text before it goes anywhere.

    unleak mcp --allow ~/Documents --allow ~/Downloads
    unleak mcp --allow ~/Documents --server https://unleak.example.org   # use your Unleak server

What reaches the assistant is what Unleak found, masked (a type, where, and a preview such
as "••••••0124"), never the values themselves: the point is to keep personal data out of
places it should not go, and the assistant's context is one of them. Files are read and
written only inside the folders given with --allow; a redacted copy is written beside the
original and never replaces it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import anyio

from unleak.backends import Local, Remote
from unleak.core.contracts import FileKind, JobOptions
from unleak.core.sniff import sniff

try:  # the MCP SDK 2.x names, then 1.x's
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # pragma: no cover - depends on the installed SDK
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

INSTRUCTIONS = (
    "Unleak finds and removes personal data (Aadhaar, PAN, phone numbers, emails, bank details, faces, "
    "signatures, number plates, and what is hidden in files) and checks that it is really gone. Before a "
    "user's document, photo or recording is shared, uploaded or pasted somewhere, offer to redact it with "
    "redact_file (or redact_text for text). Use check_file to see what a file would give away. Results "
    "show only masked previews; never ask the user for the values."
)
SUFFIX = {FileKind.PDF: ".pdf", FileKind.DOCX: ".docx", FileKind.XLSX: ".xlsx", FileKind.PPTX: ".pptx",
          FileKind.TEXT: ".txt", FileKind.CSV: ".csv", FileKind.EML: ".eml", FileKind.JPEG: ".jpg",
          FileKind.PNG: ".png", FileKind.WEBP: ".webp", FileKind.TIFF: ".tif", FileKind.MP4: ".mp4",
          FileKind.MOV: ".mov", FileKind.WEBM: ".webm", FileKind.MKV: ".mkv", FileKind.WAV: ".wav",
          FileKind.MP3: ".mp3", FileKind.FLAC: ".flac", FileKind.OGG: ".ogg", FileKind.M4A: ".m4a"}
MEDIA = {FileKind.MP4, FileKind.MOV, FileKind.WEBM, FileKind.MKV, FileKind.WAV, FileKind.MP3, FileKind.FLAC,
         FileKind.OGG, FileKind.M4A}
MAX_TEXT = 1_000_000  # characters


class Refused(ToolError, ValueError):
    """Something the tool will not do, said plainly to the assistant (the SDK passes a
    ToolError's message on; any other error reaches it only as "Error executing tool")."""


class Folders:
    """The folders the assistant may read from and write to."""

    def __init__(self, allowed: list[Path], max_bytes: int):
        self.roots = [p.expanduser().resolve() for p in allowed]
        self.max_bytes = max_bytes

    def resolve(self, path: str) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.roots[0] / p
        real = p.resolve()  # symlinks followed: where it really is decides
        if not any(real == r or real.is_relative_to(r) for r in self.roots):
            raise Refused(f"{path} is outside the folders Unleak may use: {', '.join(map(str, self.roots))}. "
                          "The user can allow more with --allow.")
        return real

    def read(self, path: str) -> tuple[Path, bytes]:
        real = self.resolve(path)
        if not real.is_file():
            raise Refused(f"not a file: {path}")
        if real.stat().st_size > self.max_bytes:
            raise Refused(f"{path} is over {self.max_bytes >> 20} MB")
        return real, real.read_bytes()


# ---- the server ------------------------------------------------------------------------------

def build(allowed: list[Path], server: str | None = None, max_mb: int = 100, http=None) -> MCPServer:
    folders = Folders(allowed or [Path.cwd()], max_mb << 20)
    worker = Remote(server, http) if server else Local()
    mcp = MCPServer("unleak", instructions=INSTRUCTIONS)

    def options(keep_last_four_aadhaar: bool, names: bool) -> JobOptions:
        return JobOptions(partial_aadhaar=keep_last_four_aadhaar, use_ner=names)

    def outcome(done: dict[str, Any]) -> dict[str, Any]:
        found = done.get("found")
        result = {"removed": len(found) if found is not None else done.get("removed", 0),
                  "still_found": done.get("remaining", 0)}
        if found is not None:
            result["found"] = found
        return result

    @mcp.tool(annotations=ToolAnnotations(title="Redact a file", readOnlyHint=False, destructiveHint=False,
                                          idempotentHint=True, openWorldHint=False))
    async def redact_file(path: str, output_path: str | None = None, keep_last_four_aadhaar: bool = False,
                          names: bool = False) -> dict[str, Any]:
        """Remove personal data from a document, photo, video or recording, check the result, and save a
        redacted copy beside it (FILE.redacted.EXT; the original is not changed). Takes PDF, Word, Excel,
        PowerPoint, text, CSV, email, photos and screenshots, video and audio. Returns where the copy is
        and what was removed, masked."""
        src, data = folders.read(path)
        done = await anyio.to_thread.run_sync(lambda: _guard(worker.redact, data, options(keep_last_four_aadhaar,
                                                                                            names)))
        kind = done["kind"]
        suffix = SUFFIX.get(kind, src.suffix) if sniff(data) is not kind else src.suffix
        target = folders.resolve(output_path) if output_path else src.with_name(f"{src.stem}.redacted{suffix}")
        if target == src:
            raise Refused("the redacted copy must not replace the original; choose another output_path")
        if target.exists() and not output_path:
            raise Refused(f"{target.name} already exists; pass output_path to choose another name")
        target.write_bytes(done["output"])
        return {"output_path": str(target), "kind": kind.value, **outcome(done)}

    @mcp.tool(annotations=ToolAnnotations(title="Check a file", readOnlyHint=True, openWorldHint=False))
    async def check_file(path: str) -> dict[str, Any]:
        """Check what personal data a file gives away, visible or hidden (text under black boxes, old
        revisions, metadata, comments, attachments, hidden layers), without changing it. Use it on a file
        someone says is already redacted. Values are masked in the answer."""
        _, data = folders.read(path)
        report = await anyio.to_thread.run_sync(lambda: _guard(worker.check, data))
        visible = sum(1 for f in report["findings"] if f["type"] == "remaining_pii")
        return {"clean": report["leaks"] == 0 and visible == 0, "hidden_leaks": report["leaks"],
                "visible_personal_data": visible, **report}

    @mcp.tool(annotations=ToolAnnotations(title="Redact text", readOnlyHint=True, openWorldHint=False))
    async def redact_text(text: str, keep_last_four_aadhaar: bool = False, names: bool = False) -> dict[str, Any]:
        """Remove personal data from text (a message, an email, notes, a log) and return the clean text,
        for when it is about to be pasted, posted or sent somewhere."""
        if len(text) > MAX_TEXT:
            raise Refused(f"the text is over {MAX_TEXT:,} characters; save it to a file and use redact_file")
        if not text.strip():
            return {"text": text, "removed": 0, "still_found": 0}
        data = text.encode("utf-8")
        done = await anyio.to_thread.run_sync(lambda: _guard(worker.redact, data, options(keep_last_four_aadhaar,
                                                                                            names)))
        return {"text": done["output"].decode("utf-8", errors="replace"), **outcome(done)}

    @mcp.tool(annotations=ToolAnnotations(title="Find files with personal data", readOnlyHint=True,
                                          openWorldHint=False))
    async def find_personal_data(folder: str, recursive: bool = False, include_media: bool = False,
                                 limit: int = 50) -> dict[str, Any]:
        """List the files in a folder that hold personal data, visible or hidden, with how much of each.
        Videos and recordings take long to read and are skipped unless include_media is true."""
        root = folders.resolve(folder)
        if not root.is_dir():
            raise Refused(f"not a folder: {folder}")
        limit = max(1, min(limit, 500))
        walk = root.rglob("*") if recursive else root.iterdir()
        files, skipped, checked = [], [], 0
        for p in sorted(walk):
            if checked >= limit:
                skipped.append({"path": str(p), "why": f"past the limit of {limit} files"})
                break
            if not p.is_file() or p.name.startswith(".") or ".redacted." in p.name:
                continue
            try:
                real, data = folders.read(str(p))
                kind = sniff(data)
            except (Refused, ValueError, OSError) as exc:
                skipped.append({"path": str(p), "why": str(exc)})
                continue
            if kind in MEDIA and not include_media:
                skipped.append({"path": str(real), "why": "video or audio (pass include_media)"})
                continue
            checked += 1
            try:
                report = await anyio.to_thread.run_sync(lambda d=data: _guard(worker.check, d))
            except Refused as exc:
                skipped.append({"path": str(real), "why": str(exc)})
                continue
            visible = sum(1 for f in report["findings"] if f["type"] == "remaining_pii")
            if report["leaks"] or visible:
                files.append({"path": str(real), "kind": kind.value, "visible_personal_data": visible,
                              "hidden_leaks": report["leaks"],
                              "types": sorted({f["detail"].removeprefix("visible ") for f in report["findings"]})})
        return {"checked": checked, "with_personal_data": files, "skipped": skipped}

    mcp.folders = folders
    return mcp


def _guard(fn, *args):
    """Unleak's refusals (a kind it does not take, a damaged or oversized file) as plain answers."""
    try:
        return fn(*args)
    except Refused:
        raise
    except (ValueError, LookupError) as exc:
        raise Refused(str(exc)[:300]) from exc


def main(allowed: list[Path], server: str | None = None, max_mb: int | None = None) -> None:
    max_mb = max_mb or int(os.environ.get("UNLEAK_MAX_UPLOAD_MB", "100"))
    build(allowed, server, max_mb).run()


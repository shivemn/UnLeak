"""One contract for hostile and broken files: refuse them clearly, never crash.

Every library that parses an upload (MuPDF, pikepdf, lxml, zipfile, Pillow,
OpenCV, tifffile, FFmpeg, the email parser) fails in its own way: its own
exception types, sometimes a MemoryError or a RecursionError. Inside ``reading``
any of these becomes ``UnreadableFile``, an ``UnsupportedFile`` with a short
message that names the format and the kind of failure and nothing from the file
itself. The service then fails the job at once instead of retrying it, and the
CLI prints the message instead of a traceback. The original exception stays
attached as ``__cause__`` for logs and for the fuzzer.

Unleak's own exceptions pass through unchanged: ``ServerProblem`` (a model that is
not installed), ``LeakRemains``, ``TraceError`` and the like are signals, not parser
failures, and so is a ``ValueError`` Unleak raised on purpose, whose message is
already meant for the user.

Size limits that apply before anything is decoded live here too.
"""

from __future__ import annotations

import logging
import os
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from unleak.core.sniff import UnsupportedFile

log = logging.getLogger("unleak.guard")
_PACKAGE = str(Path(__file__).resolve().parents[1])


class UnreadableFile(UnsupportedFile):
    """The file says it is a supported format, but it is damaged, hostile or too big to read."""


class ServerProblem(RuntimeError):
    """Something on the server is missing or broken: not the file's fault, so never reported as one."""


# ---- limits checked before decoding ------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# 120 megapixels, 360 MB once decoded as 8-bit RGB: a 108-megapixel phone photo fits. Decoding,
# detection and redaction each hold full-size copies; measured in a stage's 4 GB, 140 megapixels
# went through and 200 did not. A 16-bit picture counts double.
MAX_PIXELS = 120_000_000
MAX_DECODED_BYTES = 360 * 1024 * 1024
# All pages of a multi-page TIFF together.
MAX_TOTAL_PIXELS = 1_000_000_000


def max_pdf_pages() -> int:
    return _env_int("UNLEAK_PDF_MAX_PAGES", 2000)


def max_ocr_pages() -> int:
    """Pages and pictures one file may need read with OCR (``pipeline.work_units``): about
    4 s of CPU each, so the default is about half an hour of one core."""
    return _env_int("UNLEAK_OCR_MAX_PAGES", 500)


def check_picture(width: int, height: int, channels: int = 3, bytes_per_sample: int = 1,
                  what: str = "image") -> int:
    """Refuse a picture whose decoded size would be too large; returns its pixel count.
    Detection works on an RGB copy, so fewer than three channels count as three."""
    if width <= 0 or height <= 0:
        raise UnreadableFile(f"{what} with no pixels ({width} x {height})")
    pixels = width * height
    decoded = pixels * max(3, channels) * max(1, bytes_per_sample)
    if pixels > MAX_PIXELS or decoded > MAX_DECODED_BYTES:
        raise UnreadableFile(f"{what} is too large: {width} x {height} pixels "
                             f"(the limit is {MAX_PIXELS // 1_000_000} megapixels, "
                             f"{MAX_DECODED_BYTES >> 20} MB decoded)")
    return pixels


# ---- the contract ------------------------------------------------------------------------------

def _raised_by_unleak(exc: BaseException) -> bool:
    frames = traceback.extract_tb(exc.__traceback__)
    return bool(frames) and frames[-1].filename.startswith(_PACKAGE)


def _where(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    ours = [f for f in frames if f.filename.startswith(_PACKAGE)]
    f = (ours or frames or [None])[-1]
    return f"{Path(f.filename).name}:{f.lineno}" if f else "?"


_LABELS = {"pdf": "PDF", "docx": "Word file", "xlsx": "Excel file", "pptx": "PowerPoint file",
           "eml": "email", "text": "text file", "csv": "CSV file"}


def label(kind) -> str:
    value = getattr(kind, "value", kind) or "file"
    return _LABELS.get(value, f"{str(value).upper()} file")


@contextmanager
def reading(kind) -> Iterator[None]:
    """Run parsing code under the contract: any failure the file caused becomes UnreadableFile."""
    try:
        yield
    except UnsupportedFile:
        raise
    except ServerProblem:
        raise
    except MemoryError as exc:
        raise UnreadableFile(f"this {label(kind)} needs more memory than this server allows") from exc
    except RecursionError as exc:
        raise UnreadableFile(f"this {label(kind)} is nested too deeply to read") from exc
    except ValueError as exc:
        if _raised_by_unleak(exc):
            raise  # a refusal Unleak meant, with a message written for the user
        raise _unreadable(kind, exc) from exc
    except Exception as exc:
        if type(exc).__module__.startswith("unleak."):
            raise  # Unleak's own exceptions (LeakRemains, TraceError, ...) are signals, not parser failures
        raise _unreadable(kind, exc) from exc


def _unreadable(kind, exc: BaseException) -> UnreadableFile:
    # Only the exception's type and where it surfaced: its message can quote the file.
    log.warning("could not read %s: %s at %s", getattr(kind, "value", kind), type(exc).__name__, _where(exc))
    name = label(kind)
    return UnreadableFile(f"could not read this {name}: it is damaged, or not built the way "
                          f"{name.removesuffix(' file')} files are ({type(exc).__name__})")

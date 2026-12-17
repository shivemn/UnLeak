#!/usr/bin/env python3
"""Paperless-ngx pre-consume script: redact each document before Paperless reads or stores it.

Paperless hands the script a working copy of the incoming file (DOCUMENT_WORKING_PATH); the
script sends it to your Unleak server and puts the redacted copy in its place, so neither the
stored file, nor the OCR text, nor the search index ever hold what was removed.

Settings (environment): UNLEAK_SERVER (required), UNLEAK_TOKEN, UNLEAK_KEEP_LAST_FOUR_AADHAAR,
UNLEAK_REQUIRED (true: refuse the document if Unleak cannot be reached; default false: take it
unredacted and say so in the log).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unleak_common as unleak  # noqa: E402

# What a file must stay as for Paperless to read it the same way.
SAME = {".pdf": "application/pdf", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp", ".txt": "text/plain",
        ".csv": "text/csv", ".eml": "message/rfc822",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation"}


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def main() -> int:
    working = os.environ.get("DOCUMENT_WORKING_PATH") or os.environ.get("DOCUMENT_SOURCE_PATH")
    if not working:
        print("unleak: no DOCUMENT_WORKING_PATH; is this running as Paperless's pre-consume script?")
        return 1
    path = Path(working)
    try:
        data, kind, removed = unleak.redact(path.read_bytes(), path.name, _flag("UNLEAK_KEEP_LAST_FOUR_AADHAAR"))
    except unleak.Refused as exc:
        if exc.status == 415:
            print(f"unleak: {path.name}: not a kind of file Unleak reads; left as it is")
            return 0
        return _failed(path, exc.detail)
    except OSError as exc:  # the server could not be reached
        return _failed(path, f"could not reach the Unleak server ({exc})")
    want = SAME.get(path.suffix.lower())
    if want and kind and not kind.startswith(want.split(";")[0]) and not (want.startswith("text/") and
                                                                          kind.startswith("text/")):
        return _failed(path, f"Unleak returned {kind}, which Paperless would not read as {path.suffix}")
    path.write_bytes(data)
    print(f"unleak: {path.name}: {removed if removed is not None else 'personal data'} item(s) removed")
    return 0


def _failed(path: Path, why: str) -> int:
    if _flag("UNLEAK_REQUIRED"):
        print(f"unleak: {path.name}: not redacted: {why}; refusing it (UNLEAK_REQUIRED is set)")
        return 1
    print(f"unleak: {path.name}: not redacted: {why}; Paperless takes it as it is")
    return 0


if __name__ == "__main__":
    sys.exit(main())

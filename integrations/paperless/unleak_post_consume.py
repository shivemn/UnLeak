#!/usr/bin/env python3
"""Paperless-ngx post-consume script: tag documents that hold personal data.

After Paperless has stored a document, the script checks it with your Unleak server and, if
it finds personal data, visible or hidden, adds a tag ("personal data" by default) and a note
listing what was found, masked. Use it alone to find documents to deal with, or after the
pre-consume script to see what is left.

Settings (environment): UNLEAK_SERVER (required), UNLEAK_TOKEN, PAPERLESS_API (default
http://localhost:8000), PAPERLESS_API_TOKEN (a Paperless API token, required), UNLEAK_TAG.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unleak_common as unleak  # noqa: E402


def paperless(method: str, path: str, payload: dict | None = None):
    base = os.environ.get("PAPERLESS_API", "http://localhost:8000").rstrip("/")
    token = os.environ.get("PAPERLESS_API_TOKEN", "")
    if not token:
        raise SystemExit("unleak: set PAPERLESS_API_TOKEN to a Paperless API token")
    body = json.dumps(payload).encode() if payload is not None else None
    headers = {"Authorization": f"Token {token}", "Accept": "application/json; version=5",
               **({"Content-Type": "application/json"} if body else {})}
    status, _, out = unleak._call(method, base + path, body, headers)
    if status >= 400:
        raise RuntimeError(f"Paperless answered {status} to {method} {path}")
    return json.loads(out) if out else {}


def tag_id(name: str) -> int:
    found = paperless("GET", "/api/tags/?" + urllib.parse.urlencode({"name__iexact": name}))
    if found.get("results"):
        return found["results"][0]["id"]
    return paperless("POST", "/api/tags/", {"name": name, "matching_algorithm": 0, "color": "#b3261e"})["id"]


def summary(report: dict) -> list[str]:
    lines = []
    for f in report.get("findings", []):
        if f["type"] == "not_checked":
            continue
        where = str((f.get("location") or {}).get("part") or "").replace(":", " ")
        if f["type"] == "remaining_pii" and f["severity"] in ("info", "low"):
            lines.append(f"{f['detail'].removeprefix('visible ')} {f.get('preview', '')} ({where})")
        elif f["severity"] not in ("info", "low"):
            lines.append(f"hidden: {f['detail']} ({where})")
    return lines


def main() -> int:
    doc = os.environ.get("DOCUMENT_ID")
    path = os.environ.get("DOCUMENT_ARCHIVE_PATH") or os.environ.get("DOCUMENT_SOURCE_PATH")
    if not doc or not path or not Path(path).is_file():
        print("unleak: no DOCUMENT_ID or file; is this running as Paperless's post-consume script?")
        return 1
    try:
        report = unleak.check(Path(path).read_bytes(), Path(path).name)
    except unleak.Refused as exc:
        print(f"unleak: document {doc}: not checked: {exc.detail}")
        return 0
    except OSError as exc:
        print(f"unleak: document {doc}: not checked: could not reach the Unleak server ({exc})")
        return 0
    lines = summary(report)
    if not lines:
        print(f"unleak: document {doc}: no personal data found")
        return 0
    tag = tag_id(os.environ.get("UNLEAK_TAG", "personal data"))
    paperless("POST", "/api/documents/bulk_edit/",
              {"documents": [int(doc)], "method": "add_tag", "parameters": {"tag": tag}})
    paperless("POST", f"/api/documents/{doc}/notes/",
              {"note": "Unleak found personal data (values masked):\n" + "\n".join(f"- {x}" for x in lines[:40])})
    print(f"unleak: document {doc}: {len(lines)} finding(s); tagged")
    return 0


if __name__ == "__main__":
    sys.exit(main())

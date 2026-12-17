"""The GitHub Action's work (action.yml at the repository root runs `python -m unleak.github_action`).

On a pull request it reads the files the pull request adds or changes (from GitHub's API, so no
git history is needed); otherwise the paths given, or the whole repository. Findings appear as
annotations on the pull request's files, in the job summary, and in a SARIF report for code
scanning. Values are always masked.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

from unleak import scan as scanning


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _flag(name: str) -> bool:
    return _env(name).lower() in ("1", "true", "yes", "on")


def changed_files() -> list[str] | None:
    """The files a pull request adds or changes, or None when this run is not for a pull request."""
    if _env("GITHUB_EVENT_NAME") not in ("pull_request", "pull_request_target"):
        return None
    event = json.loads(Path(_env("GITHUB_EVENT_PATH")).read_text())
    number = event["pull_request"]["number"]
    api, repo, token = _env("GITHUB_API_URL", "https://api.github.com"), _env("GITHUB_REPOSITORY"), _env("GITHUB_TOKEN")
    if not api.startswith(("https://", "http://")):
        raise ValueError(f"GITHUB_API_URL is not a web address: {api}")
    names: list[str] = []
    for page in range(1, 31):  # GitHub lists at most 3,000 files of a pull request
        req = urllib.request.Request(  # noqa: S310 - checked to be http(s) above
            f"{api}/repos/{repo}/pulls/{number}/files?per_page=100&page={page}",
            headers={"Accept": "application/vnd.github+json",
                     **({"Authorization": f"Bearer {token}"} if token else {})})
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - GitHub's API
            batch = json.loads(r.read())
        names += [f["filename"] for f in batch if f.get("status") != "removed"]
        if len(batch) < 100:
            break
    return names


def _escape(value: str, prop: bool = False) -> str:
    """GitHub workflow commands' escaping."""
    value = value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return value.replace(":", "%3A").replace(",", "%2C") if prop else value


def annotations(results: list[scanning.FileResult]) -> list[str]:
    out = []
    for r in results:
        for h in r.hits:
            level = "warning" if h.kind == "visible" else "error"
            title = (f"Personal data: {h.what}" if h.kind == "visible"
                     else f"Hidden leak: {scanning.HIDDEN_NAMES.get(h.what, h.what)}")
            text = (f"{h.what} {h.preview} on {h.where}" if h.kind == "visible"
                    else f"{h.detail} ({h.where})")
            out.append(f"::{level} file={_escape(r.path, True)},line={h.line or 1},title={_escape(title, True)}::"
                       f"{_escape(text + '. Redact it with unleak redact, or list the file in .unleakignore.')}")
    return out


def summary(results: list[scanning.FileResult]) -> str:
    found = [r for r in results if r.hits]
    checked = sum(1 for r in results if not r.skipped)
    if not found:
        return f"### Unleak\n\nNo personal data found in {checked} file{'s' if checked != 1 else ''} checked.\n"
    rows = ["| File | Where | What |", "|---|---|---|"]
    for r in found:
        for h in r.hits:
            what = (f"{h.what} `{h.preview}`" if h.kind == "visible"
                    else f"hidden: {scanning.HIDDEN_NAMES.get(h.what, h.what)}")
            rows.append(f"| `{r.path}` | {h.where} | {what} |")
    return (f"### Unleak\n\nPersonal data in {len(found)} of {checked} file{'s' if checked != 1 else ''} "
            "checked. Values are masked.\n\n" + "\n".join(rows) + "\n\nRedact a file with `unleak redact FILE`, "
            "or list it in `.unleakignore` if it is meant to be there.\n")


def main() -> int:
    root = Path.cwd()
    given = _env("UNLEAK_PATHS").split()
    changed = None if given else changed_files()
    if changed is not None and not changed:
        print("This pull request adds or changes no files.")
        paths: list[Path] = []
    else:
        paths = [Path(p) for p in (given or changed or ["."])]
        paths = [p for p in paths if p.exists()]
    include = tuple(g.strip() for g in _env("UNLEAK_INCLUDE", "documents").split(",") if g.strip())
    if "documents" in include:
        include = tuple(g for g in include if g != "documents") + scanning.DOCUMENTS
    options = scanning.Options(
        hidden_only=_flag("UNLEAK_HIDDEN_ONLY"), media=_flag("UNLEAK_MEDIA"), include=include,
        types=frozenset(t.strip().lower() for t in _env("UNLEAK_TYPES").split(",") if t.strip()),
        ignore=tuple(g.strip() for g in _env("UNLEAK_IGNORE").split(",") if g.strip()))
    results = scanning.scan(paths, options, root) if paths else []
    print(scanning.text(results))
    for line in annotations(results):
        print(line)
    sarif_path = _env("UNLEAK_SARIF")
    if sarif_path:
        Path(sarif_path).write_text(scanning.sarif(results) + "\n", encoding="utf-8")
    found = sum(1 for r in results if r.hits)
    for r in results:
        if r.error:
            print(f"::error file={_escape(r.path, True)},title=Unleak could not read this file::{_escape(r.error)}")
    if _env("GITHUB_STEP_SUMMARY"):
        with open(_env("GITHUB_STEP_SUMMARY"), "a", encoding="utf-8") as f:
            f.write(summary(results))
    if _env("GITHUB_OUTPUT"):
        with open(_env("GITHUB_OUTPUT"), "a", encoding="utf-8") as f:
            f.write(f"found={found}\nchecked={sum(1 for r in results if not r.skipped and not r.error)}\n")
    code = scanning.exit_code(results)
    return code if code and _env("UNLEAK_FAIL", "true").lower() != "false" else 0


if __name__ == "__main__":
    sys.exit(main())

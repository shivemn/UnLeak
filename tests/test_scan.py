"""`unleak scan`, the pre-commit hooks and the GitHub Action: finding personal data across many
files before it is committed, with values always masked."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI, Header
from test_outlook_addin import _serve

import corpus
from unleak import github_action
from unleak import scan as scanning

ROOT = Path(__file__).resolve().parent.parent
SECRETS = (corpus.PAN, corpus.AADHAAR, corpus.AADHAAR.replace(" ", ""), corpus.EMAIL)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "lease.pdf").write_bytes(corpus.clean_pdf().data)
    (tmp_path / "docs" / "covered.pdf").write_bytes(corpus.overlay_pdf().data)
    (tmp_path / "contacts.csv").write_text(f"name,email\nA,{corpus.EMAIL}\n")
    (tmp_path / "notes.txt").write_text("Nothing personal here.\n")
    (tmp_path / "app.py").write_text("ORDER_ID = 9876543210\n")  # code: a number that looks like a phone
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "secret.txt").write_text(f"PAN {corpus.PAN}\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "unleak.cli", "scan", *args],  # noqa: S603
                          capture_output=True, text=True, timeout=300)


def _never_shows_a_value(text: str) -> None:
    for value in SECRETS:
        assert value not in text


def test_scan_finds_visible_and_hidden_personal_data_and_fails(repo):
    r = _cli()
    assert r.returncode == 1
    out = r.stdout
    assert "docs/lease.pdf\n  page 1: aadhaar ••••••••••0124" in out
    assert "contacts.csv\n  line 2: email" in out  # text files: the line
    assert "docs/covered.pdf" in out and "hidden: text under a black box" in out
    assert "notes.txt" not in out.split("\n\n")[0] and ".git" not in out
    _never_shows_a_value(out)


def test_documents_only_leaves_source_code_alone(repo):
    out = _cli("--include", "documents").stdout
    assert "app.py" not in out and "docs/lease.pdf" in out
    assert "app.py" in _cli().stdout  # without it, a ten-digit number in code looks like a phone


def test_ignore_file_types_and_hidden_only(repo):
    (repo / ".unleakignore").write_text("# meant to be there\ndocs/lease.pdf\n*.csv\n")
    out = _cli("--include", "documents").stdout
    assert "lease.pdf" not in out and "contacts.csv" not in out and "covered.pdf" in out
    (repo / ".unleakignore").unlink()
    out = _cli("--include", "documents", "--types", "email").stdout
    assert "email" in out and "aadhaar" not in out
    out = _cli("--hidden-only", "docs").stdout
    assert "aadhaar" not in out and "hidden: text under a black box" in out and "hidden: metadata" in out


def test_a_clean_tree_passes(repo):
    r = _cli("notes.txt")
    assert r.returncode == 0 and "No personal data found in 1 file checked." in r.stdout


def test_files_unleak_does_not_read_are_skipped_not_failed(repo):
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02 opaque")
    data = json.loads(_cli("--format", "json", "blob.bin", "notes.txt").stdout)
    skipped = {f["path"]: f["skipped"] for f in data["files"]}
    assert skipped["blob.bin"] == "not a kind of file Unleak reads" and skipped["notes.txt"] == ""


def test_sarif_for_code_scanning(repo):
    r = _cli("--include", "documents", "--format", "sarif", "-o", "out.sarif")
    assert r.returncode == 1 and "Personal data in" in r.stdout  # the text report still prints
    sarif = json.loads((repo / "out.sarif").read_text())
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    rules = {rule["id"]: rule for rule in run["tool"]["driver"]["rules"]}
    assert rules["visible/aadhaar"]["defaultConfiguration"]["level"] == "warning"
    assert rules["hidden/text_under_overlay"]["defaultConfiguration"]["level"] == "error"
    email = next(x for x in run["results"] if x["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
                 == "contacts.csv")
    assert email["locations"][0]["physicalLocation"]["region"]["startLine"] == 2
    assert all(x["ruleId"] in rules for x in run["results"])
    _never_shows_a_value(json.dumps(sarif))


def test_ignore_patterns_match_like_gitignore():
    assert scanning.ignored("docs/a/lease.pdf", ["docs/"])
    assert scanning.ignored("x/fixtures/a.pdf", ["fixtures"])
    assert scanning.ignored("a/b/c.csv", ["*.csv"])
    assert scanning.ignored("lease.pdf", ["/lease.pdf"]) and not scanning.ignored("docs/lease.pdf", ["/lease.pdf"])
    assert not scanning.ignored("docs/lease.pdf", ["lease.txt"])


# ---- the pre-commit hooks --------------------------------------------------------------------

def test_the_hooks_check_documents_and_leave_code_alone():
    hooks = {h["id"]: h for h in yaml.safe_load((ROOT / ".pre-commit-hooks.yaml").read_text())}
    assert hooks["unleak"]["entry"] == "unleak scan" and hooks["unleak-hidden"]["entry"] == "unleak scan --hidden-only"
    files = re.compile(hooks["unleak"]["files"])
    for name in ("a.pdf", "B.PDF", "sheet.xlsx", "old.doc", "scan.jpeg", "c.csv", "mail.eml", "id.HEIC"):
        assert files.search(name), name
    for name in ("app.py", "main.go", "pdf.js", "README.md", "data.json"):
        assert not files.search(name), name


# ---- the GitHub Action -----------------------------------------------------------------------

def fake_github(files: list[dict]):
    app = FastAPI()

    @app.get("/repos/{owner}/{repo}/pulls/{number}/files")
    def pr_files(owner: str, repo: str, number: int, page: int = 1, per_page: int = 30,
                 authorization: str | None = Header(None)):
        assert (owner, repo, number, authorization) == ("me", "app", 7, "Bearer gh-token")
        return files[(page - 1) * per_page: page * per_page]

    return app


def _action_env(monkeypatch, repo: Path, **env):
    out, summary = repo / "gh_output", repo / "gh_summary"
    base = {"GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(summary), "GITHUB_EVENT_NAME": "push",
            "UNLEAK_SARIF": "unleak.sarif", "UNLEAK_INCLUDE": "documents"}
    for k, v in {**base, **env}.items():
        monkeypatch.setenv(k, v)
    return out, summary


def test_on_a_pull_request_only_its_files_are_checked(repo, monkeypatch, capsys):
    padding = [{"filename": f"gone/{i}.pdf", "status": "removed"} for i in range(100)]  # a second page
    server, api = _serve(fake_github(padding + [{"filename": "docs/lease.pdf", "status": "added"},
                                                {"filename": "notes.txt", "status": "modified"}]))
    try:
        (repo / "event.json").write_text(json.dumps({"pull_request": {"number": 7}}))
        out, summary = _action_env(monkeypatch, repo, GITHUB_EVENT_NAME="pull_request", GITHUB_API_URL=api,
                                   GITHUB_REPOSITORY="me/app", GITHUB_TOKEN="gh-token",
                                   GITHUB_EVENT_PATH=str(repo / "event.json"))
        code = github_action.main()
    finally:
        server.should_exit = True
    printed = capsys.readouterr().out
    assert code == 1
    assert "docs/lease.pdf" in printed and "covered.pdf" not in printed and "contacts.csv" not in printed
    assert "::warning file=docs/lease.pdf,line=1,title=Personal data%3A aadhaar::" in printed
    assert "::error file=docs/lease.pdf,line=1,title=Hidden leak%3A metadata::" in printed
    assert out.read_text() == "found=1\nchecked=2\n"
    assert "| `docs/lease.pdf` | page 1 | aadhaar `••••••••••0124` |" in summary.read_text()
    assert json.loads((repo / "unleak.sarif").read_text())["runs"][0]["results"]
    _never_shows_a_value(printed + summary.read_text())


def test_elsewhere_the_whole_repository_is_checked_and_failing_is_optional(repo, monkeypatch, capsys):
    out, _ = _action_env(monkeypatch, repo, UNLEAK_FAIL="false")
    assert github_action.main() == 0  # found, but told not to fail
    assert out.read_text() == "found=3\nchecked=4\n"
    printed = capsys.readouterr().out
    assert "app.py" not in printed  # documents only, by default


def test_given_paths_win_and_a_clean_run_passes(repo, monkeypatch, capsys):
    out, summary = _action_env(monkeypatch, repo, UNLEAK_PATHS="notes.txt")
    assert github_action.main() == 0
    assert out.read_text() == "found=0\nchecked=1\n"
    assert "No personal data found in 1 file checked." in summary.read_text()


def test_the_action_definition_passes_every_input_on():
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    assert action["runs"]["using"] == "composite"
    step = next(s for s in action["runs"]["steps"] if s.get("id") == "scan")
    assert step["run"] == "python -m unleak.github_action"
    passed = set(re.findall(r"inputs\.([\w-]+)", json.dumps(step["env"])))
    assert passed == set(action["inputs"]) - {"python-version"}
    assert action["outputs"]["found"]["value"] == "${{ steps.scan.outputs.found }}"


def test_a_file_unleak_should_read_but_cannot_fails_the_check(repo):
    (repo / "broken.pdf").write_bytes(b"%PDF-1.7\n" + b"\x00garbage" * 50)
    r = _cli("broken.pdf", "notes.txt")
    assert r.returncode == 2  # not a pass: nothing can be said about it
    assert "Could not check 1 file:\n  broken.pdf:" in r.stdout


def test_a_missing_part_of_unleak_says_how_to_add_it(repo, monkeypatch):
    from unleak import pipeline

    def missing(data):
        raise ValueError("could not read pdf: ModuleNotFoundError at scan.py:17")

    monkeypatch.setattr(pipeline, "audit", missing)
    results = scanning.scan([repo / "docs" / "lease.pdf"], scanning.Options(), repo)
    assert scanning.exit_code(results) == 2
    assert "pip install 'unleak[image]'" in results[0].error
    assert "Could not check 1 file" in scanning.text(results)

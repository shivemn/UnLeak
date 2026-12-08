from typer.testing import CliRunner

import corpus
from unleak.cli import app

runner = CliRunner()


def test_redact_and_verify(tmp_path):
    src = tmp_path / "s.pdf"
    src.write_bytes(corpus.clean_pdf().data)
    r = runner.invoke(app, ["redact", str(src), "--json"])
    assert r.exit_code == 0, r.output
    out = tmp_path / "s.redacted.pdf"
    assert out.exists()
    v = runner.invoke(app, ["verify", str(out)])
    assert v.exit_code == 0, v.output


def test_verify_fix(tmp_path):
    src = tmp_path / "o.pdf"
    src.write_bytes(corpus.overlay_pdf().data)
    r = runner.invoke(app, ["verify", str(src)])
    assert r.exit_code == 1 and "leak" in r.output
    r = runner.invoke(app, ["verify", str(src), "--fix"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "o.fixed.pdf").exists()


def test_redact_review_keeps_declined(tmp_path):
    src = tmp_path / "n.txt"
    src.write_bytes(b"PAN ABCPE1234F and mail rahul.sharma@example.com\n")
    r = runner.invoke(app, ["redact", str(src), "--review"], input="y\nn\n")
    assert r.exit_code == 0, r.output
    out = (tmp_path / "n.redacted.txt").read_bytes()
    assert b"ABCPE1234F" not in out and b"rahul.sharma@example.com" in out

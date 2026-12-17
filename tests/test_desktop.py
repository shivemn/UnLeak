"""Right-click "Redact with Unleak" in file managers. Linux is installed and run here as GNOME
Files and Nemo run their actions; the Windows registry entries and the macOS Quick Action are
checked as what they are written as."""

import os
import plistlib
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak import desktop
from unleak.service.api import create_app


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return tmp_path


def _env(home: Path) -> dict:
    # No dialog programs on PATH here: the result is printed instead.
    return {"PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin", "HOME": str(home),
            "XDG_DATA_HOME": str(home / "data"), "XDG_CONFIG_HOME": str(home / "config"),
            "PYTHONPATH": os.pathsep.join(sys.path)}


def _text(path: Path) -> str:
    with pymupdf.open(path) as doc:
        return " ".join(p.get_text() for p in doc)


@pytest.mark.skipif(sys.platform != "linux", reason="the Linux file managers")
def test_installed_actions_redact_the_chosen_files_beside_them(home):
    added = desktop.install(home=home)
    script = home / "data" / "nautilus" / "scripts" / "Redact with Unleak"
    assert str(script) in added and os.access(script, os.X_OK)
    folder = home / "My Documents"
    folder.mkdir()
    a, b = folder / "Lease – flat 4.pdf", folder / "id card.pdf"
    original = corpus.clean_pdf().data
    a.write_bytes(original)
    b.write_bytes(original)
    (folder / "id card.redacted.pdf").write_bytes(b"an older copy")
    # GNOME Files passes the selection as newline-separated paths.
    r = subprocess.run([str(script)], env={**_env(home), "NAUTILUS_SCRIPT_SELECTED_FILE_PATHS": f"{a}\n{b}\n"},  # noqa: S603
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "Lease – flat 4.pdf:" in r.stdout and "items removed. Saved as Lease – flat 4.redacted.pdf" in r.stdout
    assert corpus.PAN not in _text(folder / "Lease – flat 4.redacted.pdf")
    assert corpus.PAN not in _text(folder / "id card.redacted (2).pdf")  # the first name was taken
    assert (folder / "id card.redacted.pdf").read_bytes() == b"an older copy"
    assert a.read_bytes() == original  # the original is left as it was


@pytest.mark.skipif(sys.platform != "linux", reason="the Linux file managers")
def test_check_tells_what_a_file_gives_away_masked(home):
    desktop.install(home=home)
    nemo = (home / "data" / "nemo" / "actions" / "unleak-check.nemo_action").read_text()
    assert "Selection=notnone" in nemo and nemo.count("Exec=") == 1
    pdf = home / "lease.pdf"
    pdf.write_bytes(corpus.clean_pdf().data)
    exec_line = next(line for line in nemo.splitlines() if line.startswith("Exec="))
    argv = exec_line.removeprefix("Exec=").replace(" %F", "").split() + [str(pdf)]
    r = subprocess.run(argv, env=_env(home), capture_output=True, text=True, timeout=300)  # noqa: S603
    assert r.stdout.startswith("lease.pdf gives away: ") and "pan ••••••••••" in r.stdout
    assert "hidden: document properties set" in r.stdout and corpus.PAN not in r.stdout
    kde = home / "data" / "kio" / "servicemenus" / "unleak.desktop"
    assert os.access(kde, os.X_OK) and "Actions=redact;check;" in kde.read_text()


@pytest.mark.skipif(sys.platform != "linux", reason="the Linux file managers")
def test_with_a_server_the_work_goes_there(home, settings):  # noqa: F811 - the imported fixture
    server, url = _serve(create_app(settings))
    try:
        desktop.install(url, home=home)
        assert desktop.server() == url
        pdf = home / "a.pdf"
        pdf.write_bytes(corpus.clean_pdf().data)
        [line] = desktop.redact([pdf])
        assert "removed. Saved as a.redacted.pdf" in line
        assert corpus.PAN not in _text(home / "a.redacted.pdf")
    finally:
        server.should_exit = True


@pytest.mark.skipif(sys.platform != "linux", reason="the Linux file managers")
def test_uninstall_takes_everything_out(home):
    added = desktop.install(home=home)
    gone = desktop.uninstall(home=home)
    assert sorted(gone) == sorted(added) and not any(Path(p).exists() for p in added)


def test_unknown_files_and_nothing_chosen_are_said_plainly(home, capsys):
    odd = home / "data.bin"
    odd.write_bytes(b"\x00\x01\x02 opaque")
    assert desktop.redact([odd], worker=desktop.Local()) == ["data.bin: Unleak does not read this kind of file."]
    assert desktop.run("redact", [str(home / "missing.pdf")]) == 1
    assert "Choose one or more files." in capsys.readouterr().out


def test_the_windows_entries_add_both_actions_for_any_file(monkeypatch, tmp_path):
    monkeypatch.setattr(desktop.platform, "system", lambda: "Windows")
    exe = tmp_path / "python.exe"
    (tmp_path / "pythonw.exe").write_text("")
    monkeypatch.setattr(desktop.sys, "executable", str(exe))
    entries = {(k, n): v for k, n, v in desktop.windows_entries()}
    assert entries[(r"Software\Classes\*\shell\Unleak.redact", "")] == "Redact with Unleak"
    assert entries[(r"Software\Classes\*\shell\Unleak.redact", "MultiSelectModel")] == "Player"
    cmd = entries[(r"Software\Classes\*\shell\Unleak.check\command", "")]
    assert "pythonw.exe" in cmd and cmd.endswith('-m unleak.desktop check "%1"')  # no console window


def test_the_macos_quick_action_runs_on_finders_files():
    bundle = desktop.mac_workflow("redact")
    info = plistlib.loads(bundle["Contents/Info.plist"])
    [service] = info["NSServices"]
    assert service["NSMenuItem"]["default"] == "Redact with Unleak" and service["NSSendFileTypes"] == ["public.item"]
    doc = plistlib.loads(bundle["Contents/document.wflow"])
    script = doc["actions"][0]["action"]["ActionParameters"]
    assert script["COMMAND_STRING"].endswith('-m unleak.desktop redact "$@"') and script["inputMethod"] == 1
    assert doc["workflowMetaData"]["workflowTypeIdentifier"] == "com.apple.Automator.servicesMenu"

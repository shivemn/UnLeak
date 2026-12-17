"""Right-click "Redact with Unleak" and "Check with Unleak" in the computer's file manager.

    unleak desktop install [--server https://unleak.example.org]
    unleak desktop uninstall

Windows: Explorer's menu for any file (on Windows 11, under "Show more options"), for this
user only, no administrator needed. macOS: Finder's Quick Actions (right-click → Quick
Actions). Linux: GNOME Files (Scripts), KDE Dolphin and Cinnamon Nemo.

Redacting writes NAME.redacted.EXT beside each file and never changes the original; checking
shows what a file gives away, masked. The work is done on this computer, or by your Unleak
server when one is given.
"""

from __future__ import annotations

import json
import os
import platform
import plistlib
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from unleak.backends import Local, Refused, Remote
from unleak.core.contracts import FileKind, JobOptions
from unleak.core.sniff import UnsupportedFile, sniff

SUFFIX = {FileKind.PDF: ".pdf", FileKind.JPEG: ".jpg", FileKind.PNG: ".png", FileKind.WEBP: ".webp",
          FileKind.TIFF: ".tif", FileKind.MP4: ".mp4", FileKind.MOV: ".mov", FileKind.WEBM: ".webm",
          FileKind.MKV: ".mkv"}
ACTIONS = {"redact": "Redact with Unleak", "check": "Check with Unleak"}


def config_path() -> Path:
    if platform.system() == "Windows":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif platform.system() == "Darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "unleak" / "desktop.json"


def server() -> str | None:
    p = config_path()
    if p.is_file():
        return json.loads(p.read_text()).get("server") or None
    return None


# ---- the actions -----------------------------------------------------------------------------

def target(src: Path, kind: FileKind | None) -> Path:
    """NAME.redacted.EXT beside the original, never over a file that is there. The extension
    follows the content when Unleak changed the kind (a HEIC photo comes back as PNG)."""
    want = SUFFIX.get(kind) if kind is not None else None
    same = {".jpg": ".jpeg", ".tif": ".tiff"}.get(want or "", want)
    suffix = want if want and src.suffix.lower() not in (want, same) else src.suffix
    out = src.with_name(f"{src.stem}.redacted{suffix}")
    n = 2
    while out.exists():
        out = src.with_name(f"{src.stem}.redacted ({n}){suffix}")
        n += 1
    return out


def redact(paths: list[Path], worker=None) -> list[str]:
    worker = worker or (Remote(server()) if server() else Local())
    lines = []
    for p in paths:
        try:
            data = p.read_bytes()
            sniff(data)
            done = worker.redact(data, JobOptions())
        except UnsupportedFile:
            lines.append(f"{p.name}: Unleak does not read this kind of file.")
            continue
        except (Refused, ValueError, LookupError, OSError) as exc:
            lines.append(f"{p.name}: not redacted ({str(exc)[:160]}).")
            continue
        out = target(p, done["kind"])
        out.write_bytes(done["output"])
        removed = len(done["found"]) if "found" in done else done.get("removed")
        what = "nothing to remove was found" if removed == 0 else (
            f"{removed} item{'s' if removed != 1 else ''} removed" if removed is not None else "redacted")
        lines.append(f"{p.name}: {what}. Saved as {out.name}.")
    return lines


def check(paths: list[Path], worker=None) -> list[str]:
    worker = worker or (Remote(server()) if server() else Local())
    lines = []
    for p in paths:
        try:
            report = worker.check(p.read_bytes())
        except UnsupportedFile:
            lines.append(f"{p.name}: Unleak does not read this kind of file.")
            continue
        except (Refused, ValueError, LookupError, OSError) as exc:
            lines.append(f"{p.name}: not checked ({str(exc)[:160]}).")
            continue
        seen = [f"{f['detail'].removeprefix('visible ')} {f['preview']}".strip() for f in report["findings"]
                if f["type"] == "remaining_pii" and f["severity"] in ("info", "low")]
        hidden = [f"hidden: {f['detail']}" for f in report["findings"] if f["severity"] not in ("info", "low")]
        found = seen + hidden
        lines.append(f"{p.name}: no personal data found." if not found
                     else f"{p.name} gives away: " + "; ".join(found[:10]) + (" …" if len(found) > 10 else ""))
    return lines


def tell(title: str, lines: list[str]) -> None:
    """Show the result the way this computer shows things: a dialog or a notification."""
    text = "\n".join(lines)
    print(text)
    system = platform.system()
    try:
        if system == "Windows":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, text, title, 0x40)  # an information box
        elif system == "Darwin":
            script = f"display dialog {json.dumps(text)} with title {json.dumps(title)} buttons {{\"OK\"}}"
            subprocess.run(["osascript", "-e", script], check=False, capture_output=True)  # noqa: S603, S607
        elif shutil.which("zenity"):
            subprocess.run(["zenity", "--info", "--title", title, "--text", text], check=False)  # noqa: S603, S607
        elif shutil.which("kdialog"):
            subprocess.run(["kdialog", "--title", title, "--msgbox", text], check=False)  # noqa: S603, S607
        elif shutil.which("notify-send"):
            subprocess.run(["notify-send", title, text], check=False)  # noqa: S603, S607
    except OSError:
        pass  # printed above; nothing more to do


def run(action: str, paths: list[str]) -> int:
    files = [Path(p) for p in paths if Path(p).is_file()]
    if not files:
        tell("Unleak", ["Choose one or more files."])
        return 1
    lines = redact(files) if action == "redact" else check(files)
    tell(ACTIONS[action], lines)
    return 0


# ---- installing the menu entries ---------------------------------------------------------------

def command(action: str) -> list[str]:
    """How the file manager starts an action: this Python, without a console window on Windows."""
    exe = Path(sys.executable)
    if platform.system() == "Windows" and (exe.parent / "pythonw.exe").is_file():
        exe = exe.parent / "pythonw.exe"
    return [str(exe), "-m", "unleak.desktop", action]


def windows_entries() -> list[tuple[str, str, str]]:
    """(key under HKEY_CURRENT_USER, value name, value) for Explorer's menu."""
    out = []
    for action, label in ACTIONS.items():
        key = rf"Software\Classes\*\shell\Unleak.{action}"
        cmd = subprocess.list2cmdline(command(action)) + ' "%1"'
        out += [(key, "", label), (key, "MultiSelectModel", "Player"), (key + r"\command", "", cmd)]
    return out


def mac_workflow(action: str) -> dict[str, bytes]:
    """A Finder Quick Action (an Automator service) that runs the action on the chosen files."""
    script = shlex.join(command(action)) + ' "$@"'
    info = {"NSServices": [{"NSMenuItem": {"default": ACTIONS[action]}, "NSMessage": "runWorkflowAsService",
                            "NSRequiredContext": {"NSApplicationIdentifier": "com.apple.finder"},
                            "NSSendFileTypes": ["public.item"]}]}
    document = {
        "AMApplicationBuild": "523", "AMApplicationVersion": "2.10", "AMDocumentVersion": "2",
        "actions": [{"action": {
            "AMAccepts": {"Container": "List", "Optional": True, "Types": ["com.apple.cocoa.string"]},
            "AMActionVersion": "2.0.3", "AMApplication": ["Automator"], "AMBundleIdentifier":
                "com.apple.RunShellScript", "AMProvides": {"Container": "List", "Types": ["com.apple.cocoa.string"]},
            "ActionBundlePath": "/System/Library/Automator/Run Shell Script.action",
            "ActionName": "Run Shell Script",
            "ActionParameters": {"COMMAND_STRING": script, "CheckedForUserDefaultShell": True, "inputMethod": 1,
                                 "shell": "/bin/zsh", "source": ""},
            "BundleIdentifier": "com.apple.RunShellScript", "CFBundleVersion": "2.0.3",
            "CanShowSelectedItemsWhenRun": False, "CanShowWhenRun": True, "Class Name": "RunShellScriptAction",
            "InputUUID": "6E1F7A1E-0000-4000-8000-000000000001", "OutputUUID": "6E1F7A1E-0000-4000-8000-000000000002",
            "UUID": "6E1F7A1E-0000-4000-8000-000000000003", "isViewVisible": True}, "isViewVisible": True}],
        "connectors": {},
        "workflowMetaData": {"serviceInputTypeIdentifier": "com.apple.Automator.fileSystemObject",
                             "serviceApplicationBundleID": "com.apple.finder", "serviceProcessesInput": 0,
                             "workflowTypeIdentifier": "com.apple.Automator.servicesMenu"},
    }
    return {"Contents/Info.plist": plistlib.dumps(info), "Contents/document.wflow": plistlib.dumps(document)}


def linux_files(home: Path) -> dict[Path, tuple[str, bool]]:
    """(content, executable) for each file manager's way of adding actions."""
    data = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")
    out: dict[Path, tuple[str, bool]] = {}
    for action, label in ACTIONS.items():
        cmd = shlex.join(command(action))
        # GNOME Files: Scripts menu; the selection comes as newline-separated paths.
        out[data / "nautilus" / "scripts" / label] = (
            "#!/bin/sh\n# Added by `unleak desktop install`.\n"
            'IFS="\n"\nset -f\n# shellcheck disable=SC2086\n'
            f"exec {cmd} $NAUTILUS_SCRIPT_SELECTED_FILE_PATHS\n", True)
        out[data / "nemo" / "actions" / f"unleak-{action}.nemo_action"] = (
            "[Nemo Action]\n" f"Name={label}\nComment={label}\nExec={cmd} %F\nIcon-Name=security-high\n"
            "Selection=notnone\nExtensions=nodirs;\n", False)
    out[data / "kio" / "servicemenus" / "unleak.desktop"] = (
        "[Desktop Entry]\nType=Service\nMimeType=application/octet-stream;all/allfiles;\n"
        "Actions=redact;check;\nX-KDE-Priority=TopLevel\n\n"
        f"[Desktop Action redact]\nName={ACTIONS['redact']}\nIcon=security-high\n"
        f"Exec={shlex.join(command('redact'))} %F\n\n"
        f"[Desktop Action check]\nName={ACTIONS['check']}\nIcon=security-high\n"
        f"Exec={shlex.join(command('check'))} %F\n", True)
    return out


def install(server_url: str | None = None, home: Path | None = None) -> list[str]:
    home = home or Path.home()
    cfg = config_path()
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps({"server": server_url or ""}))
    system = platform.system()
    done = []
    if system == "Windows":
        import winreg

        for key, name, value in windows_entries():
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as k:
                winreg.SetValueEx(k, name, 0, winreg.REG_SZ, value)
        done.append("Explorer: right-click a file (on Windows 11, Show more options)")
    elif system == "Darwin":
        for action, label in ACTIONS.items():
            bundle = home / "Library" / "Services" / f"{label}.workflow"
            for rel, content in mac_workflow(action).items():
                (bundle / rel).parent.mkdir(parents=True, exist_ok=True)
                (bundle / rel).write_bytes(content)
            done.append(f"Finder: right-click → Quick Actions → {label}")
    else:
        for path, (content, executable) in linux_files(home).items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            if executable:
                path.chmod(0o755)
            done.append(str(path))
    return done


def uninstall(home: Path | None = None) -> list[str]:
    home = home or Path.home()
    system = platform.system()
    gone = []
    if system == "Windows":
        import winreg

        for key, name, _ in reversed(windows_entries()):
            if name == "":
                try:
                    winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
                    gone.append(key)
                except OSError:
                    pass
    elif system == "Darwin":
        for label in ACTIONS.values():
            bundle = home / "Library" / "Services" / f"{label}.workflow"
            if bundle.exists():
                shutil.rmtree(bundle)
                gone.append(str(bundle))
    else:
        for path in linux_files(home):
            if path.exists():
                path.unlink()
                gone.append(str(path))
    return gone


if __name__ == "__main__":  # what the menu entries run: python -m unleak.desktop redact FILE...
    if len(sys.argv) < 2 or sys.argv[1] not in ACTIONS:
        sys.exit("usage: python -m unleak.desktop redact|check FILE...")
    sys.exit(run(sys.argv[1], sys.argv[2:]))

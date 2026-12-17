"""Unleak for Nextcloud: an ExApp (run through Nextcloud's AppAPI) that adds two entries to the
Files app's menu for any file:

- "Redact with Unleak": a redacted copy is saved beside the file, as NAME.redacted.EXT, and
  the person is told how much was removed. The original is not changed.
- "Check with Unleak": the person is told what the file gives away, masked.

Files go to your Unleak server (UNLEAK_SERVER, set when the app is deployed) only while they
are redacted. The app keeps nothing.
"""

from __future__ import annotations

import os
import posixpath
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, responses
from nc_py_api import NextcloudApp
from nc_py_api.ex_app import AppAPIAuthMiddleware, LogLvl, nc_app, run_app, set_handlers
from nc_py_api.files import ActionFileInfoEx
from unleak_client import Unleak, UnleakError, Unsupported

REDACT, CHECK = "unleak_redact", "unleak_check"


def unleak() -> Unleak:
    return Unleak(os.environ.get("UNLEAK_SERVER", "http://unleak:8000"), token=os.environ.get("UNLEAK_TOKEN") or None,
                  timeout=float(os.environ.get("UNLEAK_TIMEOUT", "1800")))


def free_name(nc: NextcloudApp, folder: str, name: str) -> str:
    """NAME.redacted.EXT in the same folder, or NAME.redacted (2).EXT if that is taken."""
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    for n in range(1, 100):
        candidate = f"{stem}.redacted{'' if n == 1 else f' ({n})'}{'.' + ext if ext else ''}"
        path = posixpath.join(folder, candidate)
        if nc.files.by_path(path) is None:
            return path
    raise ValueError("too many redacted copies of this file already")


def redact_one(nc: NextcloudApp, user_path: str, name: str) -> str:
    """Redact one file and save the copy beside it; returns what the person is told."""
    try:
        data = nc.files.download(user_path)
        with unleak() as client:
            done = client.redact(data, filename=name)
        ext = done.filename.rpartition(".")[2]
        out_name = name if name.lower().endswith("." + ext) else f"{name.rpartition('.')[0] or name}.{ext}"
        target = free_name(nc, posixpath.dirname(user_path), out_name)
        nc.files.upload(target, done.data)
    except Unsupported:
        message = f"{name}: Unleak does not read this kind of file. Nothing was changed."
    except (UnleakError, OSError, ValueError) as exc:
        nc.log(LogLvl.ERROR, f"unleak: redacting failed: {type(exc).__name__}")
        message = f"{name}: not redacted ({exc}). Nothing was changed."
    else:
        removed = ("personal data" if done.removed is None
                   else f"{done.removed} item{'s' if done.removed != 1 else ''}")
        message = f"{name}: {removed} removed. The copy is {posixpath.basename(target)}; the original is unchanged."
        nc.notifications.create("Redacted copy saved", message)
        return message
    nc.notifications.create("Not redacted", message)
    return message


def check_one(nc: NextcloudApp, user_path: str, name: str) -> str:
    """Check one file and tell the person what it gives away, masked."""
    try:
        with unleak() as client:
            report = client.check(nc.files.download(user_path), filename=name)
    except Unsupported:
        message = f"{name}: Unleak does not read this kind of file."
    except (UnleakError, OSError) as exc:
        message = f"{name}: not checked ({exc})."
    else:
        if report.clean:
            message = f"{name}: no personal data found."
        else:
            seen = [f"{f.detail.removeprefix('visible ')} {f.preview}".strip() for f in report.visible]
            seen += [f"hidden: {f.detail}" for f in report.findings
                     if not f.visible and f.severity not in ("info", "low")]
            message = f"{name} gives away: " + "; ".join(seen[:12]) + (" …" if len(seen) > 12 else "")
    nc.notifications.create("Unleak check", message)
    return message


def enabled_handler(enabled: bool, nc: NextcloudApp) -> str:
    menu = nc.ui.files_dropdown_menu
    if enabled:
        menu.register_ex(REDACT, "Redact with Unleak", "/redact", mime="file", icon="img/app-dark.svg")
        menu.register_ex(CHECK, "Check with Unleak", "/check", mime="file", icon="img/app-dark.svg")
    else:
        menu.unregister(REDACT)
        menu.unregister(CHECK)
    return ""


def create_app(auth: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        set_handlers(app, enabled_handler)
        yield

    app = FastAPI(lifespan=lifespan)
    if auth:
        app.add_middleware(AppAPIAuthMiddleware)  # every call must come from this Nextcloud's AppAPI

    def _paths(files: ActionFileInfoEx) -> list[tuple[str, str]]:
        return [(posixpath.join(f.directory, f.name), f.name) for f in files.files if f.fileType.lower() == "file"]

    @app.post("/redact")
    async def redact(files: ActionFileInfoEx, nc: Annotated[NextcloudApp, Depends(nc_app)], tasks: BackgroundTasks):
        for path, name in _paths(files):
            tasks.add_task(redact_one, nc, path, name)
        return responses.Response()

    @app.post("/check")
    async def check(files: ActionFileInfoEx, nc: Annotated[NextcloudApp, Depends(nc_app)], tasks: BackgroundTasks):
        for path, name in _paths(files):
            tasks.add_task(check_one, nc, path, name)
        return responses.Response()

    return app


APP = create_app()

if __name__ == "__main__":
    run_app("main:APP", log_level="info")

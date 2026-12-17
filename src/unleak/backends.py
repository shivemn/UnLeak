"""Where Unleak's work is done for the desktop menu and the MCP server: in this process
(Local), or on an Unleak server (Remote). Both answer in the same shape, with values masked."""

from __future__ import annotations

from typing import Any

from unleak.core.contracts import JobOptions
from unleak.core.sniff import sniff


class Refused(ValueError):
    """Something the server would not do, said plainly."""


def _where(location) -> str:
    """Where in the file, as "page 2" or "metadata" (a Location, or its JSON form)."""
    part = (location.get("part") if isinstance(location, dict) else getattr(location, "part", None)) or ""
    return part.replace(":", " ").replace("_", " ")


def _found(detections) -> list[dict[str, str]]:
    return [{"type": d.entity.value, "where": _where(d.location), "preview": d.preview} for d in detections]


def _findings(report) -> list[dict[str, str]]:
    return [{"type": f.type.value, "severity": f.severity.value, "detail": f.detail, "where": _where(f.location),
             "preview": f.preview} for f in report.findings if f.type.value != "not_checked"]


def _report(body: dict) -> dict[str, Any]:
    """The server's /v1/verify answer in the same shape as a local check."""
    findings = [{"type": f["type"], "severity": f["severity"], "detail": f["detail"],
                 "where": _where(f.get("location") or {}), "preview": f.get("preview", "")}
                for f in body.get("findings", []) if f["type"] != "not_checked"]
    return {"kind": body.get("kind"), "leaks": body.get("leaks", 0), "findings": findings}


class Local:
    """Runs Unleak in this process."""

    def redact(self, data: bytes, options: JobOptions) -> dict[str, Any]:
        from unleak import pipeline

        r = pipeline.remove(data, options)
        return {"output": r.output, "kind": r.kind, "found": _found(r.detections),
                "remaining": r.verify.leak_count}

    def check(self, data: bytes) -> dict[str, Any]:
        from unleak import pipeline

        rep = pipeline.audit(data)
        return {"kind": rep.kind.value, "leaks": rep.leak_count, "findings": _findings(rep)}


class Remote:
    """Sends the work to an Unleak server (its /v1/quick, /v1/jobs and /v1/verify)."""

    def __init__(self, server: str, http=None):
        import httpx

        self.server = server.rstrip("/")
        self.http = http or httpx.Client(timeout=600.0)

    def _detail(self, r) -> str:
        try:
            d = r.json().get("detail")
        except ValueError:
            d = None
        return d if isinstance(d, str) else f"the Unleak server answered {r.status_code}"

    def redact(self, data: bytes, options: JobOptions) -> dict[str, Any]:
        form = {"partial_aadhaar": str(options.partial_aadhaar).lower()}
        if not options.use_ner:  # /v1/quick has no names option: those go through a job
            r = self.http.post(f"{self.server}/v1/quick", files={"file": ("file", data)}, data=form)
            if r.status_code == 200:
                return {"output": r.content, "kind": sniff(r.content),
                        "removed": int(r.headers.get("x-unleak-edits", 0)),
                        "remaining": int(r.headers.get("x-unleak-leaks", 0))}
            if not (r.status_code == 422 and "POST /v1/jobs" in self._detail(r)):
                raise Refused(self._detail(r))
        return self._job(data, {**form, "names": str(options.use_ner).lower()})

    def _job(self, data: bytes, form: dict[str, str]) -> dict[str, Any]:
        """Video, audio, long scans and names: a job, polled until it is ready."""
        import time

        r = self.http.post(f"{self.server}/v1/jobs", files={"file": ("file", data)}, data=form)
        if r.status_code != 202:
            raise Refused(self._detail(r))
        job, deadline, wait = r.json(), time.monotonic() + 1800, 1.0
        while job["state"] not in ("ready", "failed", "expired", "destroyed"):
            if time.monotonic() > deadline:
                raise Refused("the Unleak server took too long")
            time.sleep(wait)
            wait = min(wait * 1.5, 5.0)
            job = self.http.get(f"{self.server}/v1/jobs/{job['id']}").json()
        if job["state"] != "ready":
            raise Refused(job.get("error") or f"the job {job['state']}")
        got = self.http.get(self.server + job["download"])
        if got.status_code != 200:
            raise Refused(self._detail(got))
        return {"output": got.content, "kind": sniff(got.content),
                "removed": (job.get("summary") or {}).get("edits", 0), "remaining": 0}

    def check(self, data: bytes) -> dict[str, Any]:
        r = self.http.post(f"{self.server}/v1/verify", files={"file": ("file", data)})
        if r.status_code != 200:
            raise Refused(self._detail(r))
        return _report(r.json())

"""Integrations that bring files to Unleak from where they are shared (WhatsApp, Slack,
Teams, DigiLocker). Each hands a file to the job service like an upload would, waits for
the result, and deletes the job as soon as the result is sent on."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from unleak.core.contracts import JobOptions
from unleak.service.jobs import JobError, JobService
from unleak.service.store import State

_DONE = {State.FAILED.value, State.EXPIRED.value, State.DESTROYED.value}


@dataclass
class Cleaned:
    output: bytes | None = None
    edits: int = 0
    error: str = ""
    job_id: str = ""  # set when the job was kept (keep=True): deliver or destroy it later

    @property
    def ok(self) -> bool:
        return self.output is not None


def clean(service: JobService, data: bytes, options: JobOptions | None = None, timeout: float = 900.0,
          poll: float = 1.0, keep: bool = False) -> Cleaned:
    """Run one file through a job (in the worker's sandbox where there is one) and return the
    redacted file; the job and its files are gone when this returns. With keep=True a finished
    job stays (encrypted, and destroyed by the reaper when its time is up) for a delivery that
    waits on someone, such as Teams' consent to save a file: then call service.delivered or
    service.destroy with Cleaned.job_id. Blocking: call it from a worker thread, not the event
    loop."""
    try:
        job_id = service.submit(data, options or JobOptions())
    except JobError as exc:
        return Cleaned(error=str(exc))
    deadline = time.monotonic() + timeout
    while True:
        job = service.store.get(job_id)
        if job is None or job.state in _DONE:
            error = (job.error if job else "") or "the file could not be cleaned"
            service.destroy(job_id)
            return Cleaned(error=error)
        if job.state == State.READY.value:
            output = service.scratch.read(job_id, "output.bin")
            edits = int(service.scratch.read_json(job_id, "summary.json").get("edits", 0))
            if keep:
                return Cleaned(output=output, edits=edits, job_id=job_id)
            service.delivered(job_id)  # read once, then destroyed, as a download would be
            return Cleaned(output=output, edits=edits)
        if time.monotonic() > deadline:
            service.destroy(job_id)
            return Cleaned(error="the file took too long to clean")
        time.sleep(poll)


def who(value: str) -> str:
    """A sender's address for the logs: never the number or name itself."""
    return hashlib.sha256(value.encode()).hexdigest()[:12]


def summary(edits: int) -> str:
    if not edits:
        return "Unleak found no personal data to remove, and checked the file."
    return f"Unleak removed {edits} item{'s' if edits != 1 else ''} of personal data and checked the result."

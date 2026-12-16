"""The work of each job stage, kept apart from the bookkeeping.

Each function reads and writes files in one job's scratch folder and nothing
else: no database, no queue, no network. That is what lets a worker run it in a
sandbox (nsjail) where the job folder is the only thing writable and there is no
network at all. It returns a small result, which the trusted parent turns into
state changes and the next stage:

  {"next": "review" | "apply" | "shield"}   more work to do
  {"next": "detect"}                        detect again, with a bigger budget (work.json)
  {"ready": True}                           output.bin is written
  {"fail": "reason"}                        no point retrying

A file Unleak cannot read fails at once (``core.guard``); any other exception
means "retry" (the worker retries, then dead-letters).
"""

from __future__ import annotations

import logging
import time

from unleak import pipeline
from unleak.core.contracts import IMAGE_KINDS, JobMode, JobOptions, Plan
from unleak.core.sniff import sniff
from unleak.service.scratch import Scratch

log = logging.getLogger("unleak.stages")
RESULT = "result.json"
WORK = "work.json"  # pages and pictures to read with OCR, counted once by the detect stage
BASE_PAGES = 5  # read within a stage's ordinary CPU limit


def cpu_budget(settings, units: int) -> int:
    """CPU seconds for a detect or apply stage of a file with ``units`` pages or pictures to
    read with OCR: the ordinary limit, and more for each one past the first few."""
    return settings.sandbox_cpu_s + max(0, units - BASE_PAGES) * settings.sandbox_cpu_per_page_s


def _loc_key(loc) -> tuple:
    return (loc.part, loc.start, loc.end, loc.box)


def _traceable(data: bytes) -> bool:
    from unleak.trace.core import traceable

    try:
        return traceable(sniff(data))
    except Exception:  # noqa: BLE001
        return False


def _is_image(data: bytes) -> bool:
    try:
        return sniff(data).value in IMAGE_KINDS
    except Exception:  # noqa: BLE001
        return False


class Work:
    """One job's folder, as a stage sees it."""

    def __init__(self, scratch: Scratch, job_id: str, settings, keyring=None):
        self.scratch, self.job_id, self.settings, self.keyring = scratch, job_id, settings, keyring

    def read(self, name: str) -> bytes:
        return self.scratch.read(self.job_id, name)

    def write(self, name: str, data: bytes) -> None:
        self.scratch.write(self.job_id, name, data)

    def has(self, name: str) -> bool:
        return self.scratch.has(self.job_id, name)

    def read_json(self, name: str):
        return self.scratch.read_json(self.job_id, name)

    def write_json(self, name: str, obj) -> None:
        self.scratch.write_json(self.job_id, name, obj)

    def drop(self, name: str) -> None:
        self.scratch.remove(self.job_id, name)

    @property
    def options(self) -> JobOptions:
        return JobOptions.model_validate_json(self.read("options.json"))


def detect(w: Work) -> dict:
    t0 = time.perf_counter()
    options = w.options
    if not w.has(WORK):
        # Counting is cheap; reading is not. A file with many pages to read is run again,
        # with a CPU limit for that many (the worker reads work.json before starting a stage).
        try:
            units = pipeline.check_work(w.read("input.bin"))
        except ValueError as exc:
            return {"fail": str(exc)[:200]}
        w.write_json(WORK, {"units": units})
        if cpu_budget(w.settings, units) > w.settings.sandbox_cpu_s:
            log.info("job %s has %d pages or pictures to read: detect again with %d s", w.job_id, units,
                     cpu_budget(w.settings, units))
            return {"next": "detect"}
    try:
        outcome = pipeline.detect(w.read("input.bin"), options)
    except ValueError as exc:  # unreadable, password-protected or too long: retrying will not help
        return {"fail": str(exc)[:200]}
    w.write("plan.json", outcome.plan.model_dump_json().encode())
    w.write_json("detections.json", [
        {"index": i, "entity": d.entity.value, "part": d.location.part,
         "preview": d.preview, "confidence": round(d.confidence, 3)}
        for i, d in enumerate(outcome.detections)
    ])
    log.info("job %s detected n=%d in %.0f ms", w.job_id, len(outcome.detections),
             (time.perf_counter() - t0) * 1000)
    return {"next": "review" if options.mode is JobMode.REVIEW else "apply"}


def apply(w: Work) -> dict:
    t0 = time.perf_counter()
    data = w.read("input.bin")
    options = w.options
    plan = Plan.model_validate_json(w.read("plan.json"))
    try:
        outcome = pipeline.detect(data, options)  # re-derive secrets in memory
    except ValueError as exc:
        return {"fail": str(exc)[:200]}
    keep = set(w.read_json("keep.json")) if w.has("keep.json") else set()
    kept_dets = [d for i, d in enumerate(outcome.detections) if i in keep]
    if kept_dets:  # a reviewer chose to leave these as they are
        drop = {_loc_key(d.location) for d in kept_dets}
        plan = plan.model_copy(update={"edits": tuple(e for e in plan.edits if _loc_key(e.location) not in drop)})
    kept = pipeline.kept_tokens(kept_dets) | outcome.kept
    planned = {_loc_key(e.location) for e in plan.edits}
    secrets = [s for d, s in zip(outcome.detections, outcome.secrets, strict=True)
               if _loc_key(d.location) in planned]
    try:
        output, final_plan, report = pipeline.apply_and_verify(data, outcome.kind, plan, secrets, kept)
    except pipeline.LeakRemains as exc:
        w.write("report.json", exc.report.model_dump_json().encode())
        return {"fail": "verification found leaks after redaction"}
    except ValueError as exc:  # the file could not be rewritten (damaged, too large): retrying will not help
        return {"fail": str(exc)[:200]}
    w.write("report.json", report.model_dump_json().encode())
    w.write_json("summary.json", {"edits": len(final_plan.edits), "plan_digest": final_plan.digest(),
                                  "apply_ms": round((time.perf_counter() - t0) * 1000, 1)})
    w.drop("input.bin")  # no longer needed: gone now rather than at expiry
    if options.shield and _is_image(output):
        # Slow and memory-hungry: its own stage, with its own limits in the worker.
        w.write("applied.bin", output)
        return {"next": "shield"}
    _finish(w, output, options)
    return {"ready": True}


def shield(w: Work) -> dict:
    from unleak.formats.image.models import ModelUnavailable
    from unleak.shield.core import ShieldError

    options, s = w.options, w.settings
    try:
        output, report, _ = pipeline.shield_output(w.read("applied.bin"), options, steps=s.shield_steps,
                                                   work_size=s.shield_work_size, threads=s.shield_threads)
    except ModelUnavailable:
        return {"fail": "Shield is not installed on this server"}
    except ShieldError as exc:
        return {"fail": str(exc)}
    w.write_json("shield.json", report)
    summary = w.read_json("summary.json")
    summary["shield"] = {k: report[k] for k in ("level", "protection", "psnr_db")}
    w.write_json("summary.json", summary)
    _finish(w, output, options)
    w.drop("applied.bin")
    return {"ready": True}


def _finish(w: Work, output: bytes, options: JobOptions) -> None:
    if options.trace_to and _traceable(output):
        from unleak.trace.keys import load_keyring

        output, rec, _ = pipeline.trace_output(output, options, w.keyring or load_keyring())
        w.write_json("receipt.json", rec)
    w.write("output.bin", output)


STAGES = {"detect": detect, "apply": apply, "shield": shield}


def run(stage: str, w: Work) -> dict:
    result = STAGES[stage](w)
    w.write_json(RESULT, result)  # for a parent that ran this in another process
    return result

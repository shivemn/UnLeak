"""Job orchestration: the state machine driving the pipeline stages.

Two stages run in workers:
  detect: input.bin  -> plan.json + detections.json (masked previews only)
  apply:  input.bin + plan.json -> output.bin + report.json

Secrets (the original values) are never stored. The apply stage re-derives them
in memory by running detection again, which is cheap next to apply and verify.
Every stage writes its outputs atomically, so a retried stage is idempotent.
"""

from __future__ import annotations

import logging
import time

from unleak import pipeline
from unleak.core.contracts import IMAGE_KINDS, JobMode, JobOptions, Plan, TaskMessage
from unleak.core.sniff import UnsupportedFile, sniff
from unleak.service.scratch import Scratch
from unleak.service.settings import Settings
from unleak.service.store import JobStore, StaleState, State

log = logging.getLogger("unleak.jobs")


class JobError(RuntimeError):
    pass


def _loc_key(loc) -> tuple:
    return (loc.part, loc.start, loc.end, loc.box)


def kind_is_image(data: bytes) -> bool:
    from unleak.core.contracts import IMAGE_KINDS

    try:
        return sniff(data).value in IMAGE_KINDS
    except Exception:  # noqa: BLE001
        return False


def kind_is_media(data: bytes) -> bool:
    """Audio or video: slow enough to need a job and the worker's media limits."""
    from unleak.core.contracts import AUDIO_KINDS, VIDEO_KINDS

    try:
        return sniff(data).value in VIDEO_KINDS | AUDIO_KINDS
    except Exception:  # noqa: BLE001
        return False


class JobService:
    def __init__(self, settings: Settings, store: JobStore, scratch: Scratch, queue=None, keyring=None):
        self.settings = settings
        self.store = store
        self.scratch = scratch
        self.queue = queue  # None means stages run inline in the calling process
        self.keyring = keyring  # Trace keys; None loads them from the environment
        # Worker children run follow-on stages in-process, except Shield: it goes back to
        # the queue so the worker can start it with its own, larger limits.
        self.handoff = None

    # ---- intake -------------------------------------------------------------

    def submit(self, data: bytes, options: JobOptions) -> str:
        try:
            kind = sniff(data)
        except UnsupportedFile as exc:
            raise JobError(str(exc)) from exc
        if options.shield_only and kind.value not in IMAGE_KINDS:
            raise JobError("Shield protects images only")
        job = self.store.create(kind.value, options.mode.value, len(data))
        self.scratch.create(job.id)
        self.scratch.write(job.id, "options.json", options.model_dump_json().encode())
        if options.shield_only:
            # Nothing to detect or remove: straight to the shield stage.
            self.scratch.write(job.id, "applied.bin", data)
            self.scratch.write_json(job.id, "summary.json", {"edits": 0})
            for state in (State.DETECTING, State.PLANNED, State.APPLYING):
                self.store.transition(job.id, state, ttl_s=self.settings.review_ttl_s)
            self._dispatch(job.id, "shield")
            log.info("job %s accepted kind=%s bytes=%d shield only", job.id, kind.value, len(data))
            return job.id
        self.scratch.write(job.id, "input.bin", data)
        self.store.transition(job.id, State.DETECTING, ttl_s=self.settings.review_ttl_s)
        self._dispatch(job.id, "detect")
        log.info("job %s accepted kind=%s bytes=%d", job.id, kind.value, len(data))
        return job.id

    def _dispatch(self, job_id: str, stage: str) -> None:
        task = TaskMessage(job_id=job_id, stage=stage)  # type: ignore[arg-type]
        if self.queue is None and stage == "shield" and self.handoff is not None:
            self.handoff.publish(task)
        elif self.queue is None:
            self.handle(task)
        else:
            self.queue.publish(task)

    # ---- stages ---------------------------------------------------------------

    def handle(self, task: TaskMessage) -> None:
        """Run one stage. Raises on failure so the worker can retry or dead-letter."""
        job = self.store.get(task.job_id)
        if job is None or not self.scratch.exists(task.job_id):
            return  # destroyed or expired meanwhile: nothing to do
        if task.stage == "detect" and job.state == State.DETECTING.value:
            self._detect(task.job_id)
        elif task.stage == "apply" and job.state == State.APPLYING.value:
            self._apply(task.job_id)
        elif task.stage == "shield" and job.state == State.APPLYING.value:
            self._shield(task.job_id)

    def _options(self, job_id: str) -> JobOptions:
        return JobOptions.model_validate_json(self.scratch.read(job_id, "options.json"))

    def _detect(self, job_id: str) -> None:
        t0 = time.perf_counter()
        options = self._options(job_id)
        try:
            outcome = pipeline.detect(self.scratch.read(job_id, "input.bin"), options)
        except ValueError as exc:  # unreadable, password-protected or too long: retrying will not help
            self.fail(job_id, str(exc)[:200])
            return
        self.scratch.write(job_id, "plan.json", outcome.plan.model_dump_json().encode())
        self.scratch.write_json(job_id, "detections.json", [
            {"index": i, "entity": d.entity.value, "part": d.location.part,
             "preview": d.preview, "confidence": round(d.confidence, 3)}
            for i, d in enumerate(outcome.detections)
        ])
        self.store.transition(job_id, State.PLANNED)
        log.info("job %s detected n=%d in %.0f ms", job_id, len(outcome.detections),
                 (time.perf_counter() - t0) * 1000)
        if options.mode is JobMode.REVIEW:
            self.store.transition(job_id, State.AWAITING_REVIEW, ttl_s=self.settings.review_ttl_s)
        else:
            self._start_apply(job_id)

    def approve(self, job_id: str, keep: list[int] | None = None) -> None:
        """Reviewer accepts the plan, optionally keeping some detections unredacted."""
        job = self.store.get(job_id)
        if job is None or job.state != State.AWAITING_REVIEW.value:
            raise JobError("job is not awaiting review")
        keep_set = set(keep or [])
        if keep_set:
            dets = self.scratch.read_json(job_id, "detections.json")
            outcome = pipeline.detect(self.scratch.read(job_id, "input.bin"), self._options(job_id))
            drop = {_loc_key(outcome.detections[i].location) for i in keep_set
                    if 0 <= i < len(outcome.detections)}
            plan = Plan.model_validate_json(self.scratch.read(job_id, "plan.json"))
            plan = plan.model_copy(update={"edits": tuple(
                e for e in plan.edits if _loc_key(e.location) not in drop)})
            self.scratch.write(job_id, "plan.json", plan.model_dump_json().encode())
            self.scratch.write_json(job_id, "kept.json", sorted(pipeline.kept_tokens(
                [outcome.detections[i] for i in keep_set if 0 <= i < min(len(dets), len(outcome.detections))])))
        self._start_apply(job_id)

    def _start_apply(self, job_id: str) -> None:
        self.store.transition(job_id, State.APPLYING, ttl_s=self.settings.review_ttl_s)
        self._dispatch(job_id, "apply")

    def _apply(self, job_id: str) -> None:
        t0 = time.perf_counter()
        data = self.scratch.read(job_id, "input.bin")
        options = self._options(job_id)
        plan = Plan.model_validate_json(self.scratch.read(job_id, "plan.json"))
        kept = frozenset(self.scratch.read_json(job_id, "kept.json")
                         if self.scratch.has(job_id, "kept.json") else [])
        outcome = pipeline.detect(data, options)  # re-derive secrets in memory
        kept = kept | outcome.kept
        planned = {_loc_key(e.location) for e in plan.edits}
        secrets = [s for d, s in zip(outcome.detections, outcome.secrets, strict=True)
                   if _loc_key(d.location) in planned]
        try:
            output, final_plan, report = pipeline.apply_and_verify(
                data, outcome.kind, plan, secrets, kept)
        except pipeline.LeakRemains as exc:
            self.scratch.write(job_id, "report.json", exc.report.model_dump_json().encode())
            self.fail(job_id, "verification found leaks after redaction")
            return
        self.scratch.write(job_id, "report.json", report.model_dump_json().encode())
        self.scratch.write_json(job_id, "summary.json", {
            "edits": len(final_plan.edits), "plan_digest": final_plan.digest(),
            "apply_ms": round((time.perf_counter() - t0) * 1000, 1)})
        # The input is no longer needed: drop it now rather than at expiry.
        (self.scratch._dir(job_id) / "input.bin").unlink(missing_ok=True)
        if options.shield and kind_is_image(output):
            # Slow and memory-hungry: its own stage, with its own limits in the worker.
            self.scratch.write(job_id, "applied.bin", output)
            self._dispatch(job_id, "shield")
            return
        self._finish(job_id, output, options)

    def _shield(self, job_id: str) -> None:
        from unleak.formats.image.models import ModelUnavailable
        from unleak.shield.core import ShieldError

        options = self._options(job_id)
        s = self.settings
        try:
            output, shield_report, _ = pipeline.shield_output(
                self.scratch.read(job_id, "applied.bin"), options, steps=s.shield_steps,
                work_size=s.shield_work_size, threads=s.shield_threads)
        except ModelUnavailable:
            self.fail(job_id, "Shield is not installed on this server")  # retrying will not help
            return
        except ShieldError as exc:
            self.fail(job_id, str(exc))
            return
        self.scratch.write_json(job_id, "shield.json", shield_report)
        summary = self.scratch.read_json(job_id, "summary.json")
        summary["shield"] = {k: shield_report[k] for k in ("level", "protection", "psnr_db")}
        self.scratch.write_json(job_id, "summary.json", summary)
        self._finish(job_id, output, options)
        (self.scratch._dir(job_id) / "applied.bin").unlink(missing_ok=True)

    def _finish(self, job_id: str, output: bytes, options: JobOptions) -> None:
        if options.trace_to and kind_is_image(output):
            from unleak.trace.keys import load_keyring

            output, rec, _ = pipeline.trace_output(output, options, self.keyring or load_keyring())
            self.scratch.write_json(job_id, "receipt.json", rec)
        self.scratch.write(job_id, "output.bin", output)
        self.store.transition(job_id, State.READY, ttl_s=self.settings.ready_ttl_s)
        log.info("job %s ready", job_id)

    # ---- endings --------------------------------------------------------------

    def fail(self, job_id: str, error: str) -> None:
        try:
            self.store.transition(job_id, State.FAILED, error=error, ttl_s=self.settings.ready_ttl_s)
        except (StaleState, KeyError):
            pass

    def delivered(self, job_id: str) -> None:
        self.store.transition(job_id, State.DELIVERED)
        self.destroy(job_id)

    def destroy(self, job_id: str) -> None:
        self.scratch.destroy(job_id)
        job = self.store.get(job_id)
        if job is None or job.state == State.DESTROYED.value:
            return
        state = State(job.state)
        try:
            if State.DESTROYED not in _next(state):
                via = State.EXPIRED if State.EXPIRED in _next(state) else State.FAILED
                self.store.transition(job_id, via)
            self.store.transition(job_id, State.DESTROYED)
        except StaleState:
            pass

    def reap(self) -> int:
        """Expire overdue jobs and remove orphaned scratch directories."""
        n = 0
        for job in self.store.expired():
            self.destroy(job.id)
            n += 1
        live = {j.id for j in self.store.in_state(*[s for s in State if s is not State.DESTROYED])}
        for orphan in self.scratch.orphans(live):
            self.scratch.destroy(orphan)
            n += 1
        return n


def _next(state: State):
    from unleak.service.store import TRANSITIONS

    return TRANSITIONS[state]

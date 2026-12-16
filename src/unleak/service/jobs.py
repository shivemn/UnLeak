"""Job orchestration: the state machine driving the pipeline stages.

Stages (in ``stages``) run in workers, sandboxed, and only touch the job folder:
  detect: input.bin  -> plan.json + detections.json (masked previews only)
  apply:  input.bin + plan.json -> output.bin + report.json
  shield: applied.bin -> output.bin
This module is the trusted side: it commits each stage's result to the job store
and queues the next stage.

Secrets (the original values) are never stored. The apply stage re-derives them
in memory by running detection again, which is cheap next to apply and verify.
Every stage writes its outputs atomically, so a retried stage is idempotent.
"""

from __future__ import annotations

import logging

from unleak.core.contracts import IMAGE_KINDS, JobOptions, TaskMessage
from unleak.core.sniff import UnsupportedFile, sniff
from unleak.service import stages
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
        if self.queue is None:
            self.handle(task)
        else:
            self.queue.publish(task)

    # ---- stages ---------------------------------------------------------------

    def ready_for(self, task: TaskMessage) -> bool:
        """The job still exists and is in the state this stage expects."""
        job = self.store.get(task.job_id)
        if job is None or not self.scratch.exists(task.job_id):
            return False  # destroyed or expired meanwhile: nothing to do
        want = {"detect": State.DETECTING, "apply": State.APPLYING, "shield": State.APPLYING}.get(task.stage)
        return want is not None and job.state == want.value

    def handle(self, task: TaskMessage) -> None:
        """Run one stage here and commit its result. Raises on failure so the worker
        can retry or dead-letter. (Sandboxed workers run the stage elsewhere and call
        ``commit`` themselves.)"""
        if not self.ready_for(task):
            return
        result = stages.run(task.stage, stages.Work(self.scratch, task.job_id, self.settings, self.keyring))
        self.commit(task, result)

    def commit(self, task: TaskMessage, result: dict) -> None:
        """Turn a stage's result into state changes and the next stage. Trusted code:
        it touches the job store and the queue, which stages never see."""
        job_id = task.job_id
        if "fail" in result:
            self.fail(job_id, str(result["fail"])[:200])
        elif result.get("next") == "review":
            self.store.transition(job_id, State.PLANNED)
            self.store.transition(job_id, State.AWAITING_REVIEW, ttl_s=self.settings.review_ttl_s)
        elif result.get("next") == "apply":
            self.store.transition(job_id, State.PLANNED)
            self._start_apply(job_id)
        elif result.get("next") == "shield":
            self._dispatch(job_id, "shield")
        elif result.get("next") == "detect" and task.stage == "detect":
            self._dispatch(job_id, "detect")  # counted its pages; now read them, with a budget for them
        elif result.get("ready"):
            self.store.transition(job_id, State.READY, ttl_s=self.settings.ready_ttl_s)
            log.info("job %s ready", job_id)
        else:
            raise RuntimeError(f"stage {task.stage} returned no result")

    def approve(self, job_id: str, keep: list[int] | None = None) -> None:
        """Reviewer accepts the plan, optionally keeping some detections unredacted.
        Only the choice is recorded here; the apply stage (in the worker's sandbox)
        does the work, so the API never parses an uploaded file."""
        job = self.store.get(job_id)
        if job is None or job.state != State.AWAITING_REVIEW.value:
            raise JobError("job is not awaiting review")
        if keep:
            self.scratch.write_json(job_id, "keep.json", sorted({int(i) for i in keep if int(i) >= 0}))
        self._start_apply(job_id)

    def _start_apply(self, job_id: str) -> None:
        self.store.transition(job_id, State.APPLYING, ttl_s=self.settings.review_ttl_s)
        self._dispatch(job_id, "apply")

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
        self.store.forget_key(job_id)  # first: from here on, any leftover file is unreadable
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

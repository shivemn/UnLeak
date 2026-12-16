"""Worker process: consumes stage tasks from Redis Streams and runs them.

Each task runs in a child process with memory and CPU limits, so a malicious
file that hangs or explodes a parser takes down one child, not the worker.
In production the child is additionally wrapped in nsjail (no network, read-only
root, only the job's scratch directory mounted).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import socket
import sys
import time

from unleak.core.contracts import TaskMessage
from unleak.service import stages
from unleak.service.queue import Delivery, StreamQueue

log = logging.getLogger("unleak.worker")

# A child killed for running out of CPU time (RLIMIT_CPU sends SIGXCPU, then SIGKILL).
# nsjail reports a signal as 128 + its number.
_LIMIT_SIGNALS = {signal.SIGXCPU, signal.SIGKILL}
_LIMIT_CODES = {-s for s in _LIMIT_SIGNALS} | {128 + s for s in _LIMIT_SIGNALS}


# glibc gives each thread its own malloc arena and reserves 64 MB of address space for
# each. The memory limit is on address space (RLIMIT_AS), so with the detectors' threads
# these reservations alone took 2.4 GB of a 4 GB limit; two arenas take about 1.1 GB.
# Read when a process starts, so it is set in the environment a stage starts with.
CHILD_ENV = {"MALLOC_ARENA_MAX": "2"}


class StageLimit(RuntimeError):
    """A stage ran out of its time or CPU limit. The same file would do the same again,
    so the job fails at once instead of being retried."""

    MESSAGE = "the file needs more time or memory than this server allows for one job"


def _limit(memory_mb: int, cpu_s: int, threads: int = 1) -> None:
    try:
        import resource
    except ImportError:  # not available on this platform
        resource = None
    if resource is not None:
        # Each on its own: one that cannot be set must not leave the other unset.
        for name, value in (("RLIMIT_AS", memory_mb << 20), ("RLIMIT_CPU", cpu_s)):
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError) as exc:
                print(f"unleak: could not set {name} to {value}: {exc}", file=sys.stderr)
    n = str(threads)
    os.environ.update(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)


def run_stage(task_json: str, key: bytes | None) -> None:
    """One stage's work, and nothing else: no job store, no queue (see ``stages``).
    ``key`` is the job's scratch key, handed over by the parent; None for unencrypted
    scratch (local use and tests)."""
    from unleak.service import stages
    from unleak.service.app_state import build_keyring
    from unleak.service.scratch import Scratch
    from unleak.service.settings import Settings

    settings = Settings()
    task = TaskMessage.model_validate_json(task_json)
    keys = (lambda job_id: key if job_id == task.job_id else None) if key is not None else None
    scratch = Scratch(settings.scratch_root, keys=keys)
    stages.run(task.stage, stages.Work(scratch, task.job_id, settings, build_keyring(settings)))


def _child(task_json: str, key: bytes | None, memory_mb: int, cpu_s: int, threads: int = 1) -> None:
    _limit(memory_mb, cpu_s, threads)
    run_stage(task_json, key)


def run_isolated(task: TaskMessage, key: bytes | None, memory_mb: int, cpu_s: int, wall_s: float,
                 threads: int = 1) -> None:
    ctx = mp.get_context("spawn")
    # The key travels through the process pipe, never on a command line or in the environment.
    proc = ctx.Process(target=_child, args=(task.model_dump_json(), key, memory_mb, cpu_s, threads))
    os.environ.update(CHILD_ENV)  # a spawned child starts with this process's environment
    proc.start()
    proc.join(wall_s)
    if proc.is_alive():
        proc.kill()
        proc.join()
        raise StageLimit(f"stage {task.stage} exceeded {wall_s:.0f} s")
    if proc.exitcode in _LIMIT_CODES:
        raise StageLimit(f"stage {task.stage} was stopped by its limits ({proc.exitcode})")
    if proc.exitcode != 0:
        raise RuntimeError(f"stage {task.stage} exited with {proc.exitcode}")


def serve(isolate: bool = True) -> None:
    from unleak.service.app_state import build_redis, build_service

    service = build_service(inline=True)
    settings = service.settings
    queue = StreamQueue(build_redis(settings), max_deliveries=settings.max_attempts)
    service.queue = queue  # the next stage always goes back to the queue, into its own child
    consumer = f"{socket.gethostname()}-{os.getpid()}"
    stopping = False

    def _stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.info("worker %s consuming %s", consumer, queue.stream)
    last_reap = 0.0
    while not stopping:
        deliveries = queue.reclaim(consumer) + queue.consume(consumer)
        for d in deliveries:
            process(service, queue, d, isolate, settings)
        if time.monotonic() - last_reap > 30:
            service.reap()
            last_reap = time.monotonic()


def limits(stage: str, settings, kind: str | None = None, names: bool = False,
           units: int = 1) -> tuple[int, int, float, int]:
    """(memory MB, CPU seconds, wall seconds, threads) for one stage of a job of ``kind``;
    ``names``: the job looks for names, so the names model is loaded; ``units``: pages and
    pictures it reads with OCR (``stages.WORK``)."""
    from unleak.core.contracts import AUDIO_KINDS, VIDEO_KINDS

    if kind in VIDEO_KINDS | AUDIO_KINDS and stage != "shield":
        lim = (settings.video_memory_mb, settings.video_cpu_s, settings.video_cpu_s * 1.5, settings.video_threads)
    elif stage == "shield":
        # CPU time counts every thread, so the CPU limit binds first when threads > 1.
        return (settings.shield_memory_mb, settings.shield_cpu_s, settings.shield_cpu_s * 1.5,
                settings.shield_threads)
    else:
        cpu = stages.cpu_budget(settings, units) if stage in ("detect", "apply") else settings.sandbox_cpu_s
        lim = (settings.sandbox_memory_mb, cpu, cpu * 1.5, 1)
    if names:
        lim = (max(lim[0], settings.names_memory_mb), *lim[1:])
    return lim


def _looks_for_names(service, job_id: str) -> bool:
    try:
        from unleak.core.contracts import JobOptions

        return JobOptions.model_validate_json(service.scratch.read(job_id, "options.json")).use_ner
    except Exception:  # noqa: BLE001 - no options yet, or unreadable: the ordinary limits
        return False


def _work_units(service, job_id: str) -> int:
    """What the detect stage counted. Written inside the sandbox, so only trusted as a number
    within the per-file limit."""
    from unleak.core.guard import max_ocr_pages

    try:
        units = int(service.scratch.read_json(job_id, stages.WORK)["units"])
    except Exception:  # noqa: BLE001 - not counted yet, or unreadable: the ordinary limits
        return 1
    return max(1, min(units, max_ocr_pages()))


def process(service, queue: StreamQueue, d: Delivery, isolate: bool, settings) -> None:
    try:
        if isolate:
            if service.ready_for(d.task):
                job = service.store.get(d.task.job_id)
                service.scratch.remove(d.task.job_id, stages.RESULT)
                key = service.store.key(d.task.job_id) if service.scratch.keys else None
                lim = limits(d.task.stage, settings, job.kind if job else None,
                             names=_looks_for_names(service, d.task.job_id),
                             units=_work_units(service, d.task.job_id))
                if settings.sandbox == "nsjail":
                    from unleak.service import jail

                    jail.run(d.task, key, settings, *lim)
                else:
                    run_isolated(d.task, key, *lim)
                service.commit(d.task, service.scratch.read_json(d.task.job_id, stages.RESULT))
        else:
            service.handle(d.task)
        queue.ack(d)
    except StageLimit as exc:
        log.warning("job %s stage %s hit its limits: %s", d.task.job_id, d.task.stage, exc)
        queue.dead_letter(d, "StageLimit")
        service.fail(d.task.job_id, StageLimit.MESSAGE)
    except Exception as exc:  # noqa: BLE001 - any stage failure is retried, then dead-lettered
        log.warning("job %s stage %s failed: %s", d.task.job_id, d.task.stage, type(exc).__name__)
        if queue.exhausted(d):
            queue.dead_letter(d, type(exc).__name__)
            service.fail(d.task.job_id, f"{d.task.stage} failed")
        # otherwise leave it pending: XAUTOCLAIM hands it to a worker again

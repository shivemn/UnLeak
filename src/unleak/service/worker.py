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
import time

from unleak.core.contracts import TaskMessage
from unleak.service import stages
from unleak.service.queue import Delivery, StreamQueue

log = logging.getLogger("unleak.worker")


def _limit(memory_mb: int, cpu_s: int, threads: int = 1) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    except (ImportError, ValueError, OSError):  # not available on this platform
        pass
    n = str(threads)
    os.environ.update(OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)


def _child(task_json: str, memory_mb: int, cpu_s: int, threads: int = 1) -> None:
    """Runs one stage's work only: no job store, no queue (see ``stages``)."""
    _limit(memory_mb, cpu_s, threads)
    from unleak.service import stages
    from unleak.service.app_state import build_keyring, build_scratch
    from unleak.service.settings import Settings

    settings = Settings()
    task = TaskMessage.model_validate_json(task_json)
    stages.run(task.stage, stages.Work(build_scratch(settings), task.job_id, settings, build_keyring(settings)))


def run_isolated(task: TaskMessage, memory_mb: int, cpu_s: int, wall_s: float, threads: int = 1) -> None:
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_child, args=(task.model_dump_json(), memory_mb, cpu_s, threads))
    proc.start()
    proc.join(wall_s)
    if proc.is_alive():
        proc.kill()
        proc.join()
        raise TimeoutError(f"stage {task.stage} exceeded {wall_s:.0f} s")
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


def limits(stage: str, settings, kind: str | None = None) -> tuple[int, int, float, int]:
    """(memory MB, CPU seconds, wall seconds, threads) for one stage of a job of ``kind``."""
    from unleak.core.contracts import AUDIO_KINDS, VIDEO_KINDS

    if kind in VIDEO_KINDS | AUDIO_KINDS and stage != "shield":
        return (settings.video_memory_mb, settings.video_cpu_s, settings.video_cpu_s * 1.5,
                settings.video_threads)
    if stage == "shield":
        # CPU time counts every thread, so the CPU limit binds first when threads > 1.
        return (settings.shield_memory_mb, settings.shield_cpu_s, settings.shield_cpu_s * 1.5,
                settings.shield_threads)
    return settings.sandbox_memory_mb, settings.sandbox_cpu_s, settings.sandbox_cpu_s * 1.5, 1


def process(service, queue: StreamQueue, d: Delivery, isolate: bool, settings) -> None:
    try:
        if isolate:
            if service.ready_for(d.task):
                job = service.store.get(d.task.job_id)
                service.scratch.remove(d.task.job_id, stages.RESULT)
                run_isolated(d.task, *limits(d.task.stage, settings, job.kind if job else None))
                service.commit(d.task, service.scratch.read_json(d.task.job_id, stages.RESULT))
        else:
            service.handle(d.task)
        queue.ack(d)
    except Exception as exc:  # noqa: BLE001 - any stage failure is retried, then dead-lettered
        log.warning("job %s stage %s failed: %s", d.task.job_id, d.task.stage, type(exc).__name__)
        if queue.exhausted(d):
            queue.dead_letter(d, type(exc).__name__)
            service.fail(d.task.job_id, f"{d.task.stage} failed")
        # otherwise leave it pending: XAUTOCLAIM hands it to a worker again

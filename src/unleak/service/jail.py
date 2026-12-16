"""Run one job stage inside nsjail.

The stage (see ``stages``) gets:

* no network (its own, empty network namespace),
* a read-only view of the system, with the scratch area, the database folder and
  /data hidden behind empty mounts, and only its own job folder writable,
* a private /tmp, and only the environment variables listed below,
* an unprivileged user, memory, CPU, wall-time, file-size and open-file limits,
* a seccomp filter that kills it on system calls no stage needs (ptrace, mount,
  bpf, kernel keyrings, loading modules, rebooting, and the like).

The parent hands the task and the job's scratch key over stdin, so neither shows
on a command line or in the environment. ``python -m unleak.service.jail`` is the
entry point inside.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from unleak.core.contracts import TaskMessage
from unleak.service.worker import CHILD_ENV

# Passed into the jail as they are; nothing else from the worker's environment is.
_ENV = ("UNLEAK_SCRATCH_ROOT", "UNLEAK_MODEL_DIR", "UNLEAK_OFFLINE", "UNLEAK_TRACE_SECRET",
        "UNLEAK_TRACE_PREVIOUS_SECRETS", "UNLEAK_SHIELD_STEPS", "UNLEAK_SHIELD_WORK_SIZE", "UNLEAK_SHIELD_THREADS",
        "UNLEAK_SHIELD_DEVICE", "UNLEAK_SPEECH_MODEL", "UNLEAK_SPEECH_THREADS", "UNLEAK_VIDEO_MAX_SECONDS",
        "UNLEAK_AUDIO_MAX_SECONDS", "UNLEAK_SIGNATURE_MODEL", "UNLEAK_PLATE_MODEL", "UNLEAK_PDF_MAX_PAGES",
        "UNLEAK_OCR_MAX_PAGES", "UNLEAK_SANDBOX_CPU_S", "UNLEAK_SANDBOX_CPU_PER_PAGE_S", "HF_HOME", "HF_HUB_OFFLINE",
        "PATH", "LANG", "PYTHONPATH")
# No /proc of its own: Docker masks parts of the container's /proc, so the kernel refuses to
# mount a new one; and the container's, seen through the chroot, would show the worker's and
# other jobs' processes. An empty /proc instead, with only the CPU description ONNX Runtime reads.
PROC = ("--disable_proc", "--tmpfsmount", "/proc", "--bindmount_ro", "/proc/cpuinfo:/proc/cpuinfo")
# Inside the jail these are fresh, private tmpfs mounts, not the shared system ones.
JAIL_TMP = "/tmp"  # noqa: S108
JAIL_SHM = "/dev/shm"  # noqa: S108

# System calls no stage needs; the stage is killed if it makes one. Kafel's names,
# checked against its x86-64 and ARM64 tables (iopl and ioperm exist only on x86).
_KILL = ["ptrace", "process_vm_readv", "process_vm_writev", "mount", "umount", "pivot_root", "chroot",
         "swapon", "swapoff", "reboot", "kexec_load", "kexec_file_load", "init_module", "finit_module",
         "delete_module", "bpf", "perf_event_open", "keyctl", "add_key", "request_key", "acct",
         "settimeofday", "clock_settime", "adjtimex", "setns", "unshare", "open_by_handle_at",
         "name_to_handle_at", "userfaultfd", "quotactl", "lookup_dcookie", "fanotify_init", "syslog",
         "vhangup"]
if platform.machine() in ("x86_64", "AMD64"):
    _KILL += ["iopl", "ioperm"]
SECCOMP = f"POLICY unleak {{ KILL {{ {', '.join(_KILL)} }} }} USE unleak DEFAULT ALLOW"


def binary() -> str | None:
    return os.environ.get("UNLEAK_NSJAIL") or shutil.which("nsjail")


def command(task: TaskMessage, settings, memory_mb: int, cpu_s: int, wall_s: float, threads: int) -> list[str]:
    nsjail = binary()
    if nsjail is None:
        raise RuntimeError("UNLEAK_SANDBOX=nsjail, but nsjail is not installed")
    root = Path(settings.scratch_root).resolve()
    job_dir = root / task.job_id
    owner = job_dir.stat()
    cmd = [
        nsjail, "--mode", "o", "--quiet",
        "--chroot", "/",                      # the whole system, read-only
        *PROC,
        # Whoever owns the job folder (the image's unleak user), so the stage can use its files.
        # inside:outside:count, spelled out: "--user N" alone maps N to whoever runs nsjail,
        # which in the worker is root.
        "--user", f"{owner.st_uid}:{owner.st_uid}:1", "--group", f"{owner.st_gid}:{owner.st_gid}:1",
        "--hostname", "unleak-stage",
        "--cwd", JAIL_TMP,
        "--time_limit", str(int(wall_s)),
        "--rlimit_as", str(memory_mb), "--rlimit_cpu", str(cpu_s),
        "--rlimit_fsize", "2048", "--rlimit_nofile", "512", "--rlimit_nproc", "soft",
        "--tmpfsmount", JAIL_TMP,
        "--tmpfsmount", JAIL_SHM,
        "--tmpfsmount", str(root),           # hide every other job...
        "--bindmount", f"{job_dir}:{job_dir}",  # ...and show this one, writable
        "--seccomp_string", SECCOMP,
        "--rlimit_stack", "64",
    ]
    hidden = [JAIL_TMP, JAIL_SHM, str(root)]
    for path in ("/data", "/run", "/var/run"):  # the job database, sockets
        if os.path.isdir(path) and not os.path.islink(path):
            cmd += ["--tmpfsmount", path]
            hidden.append(path)
    # Python itself must stay visible, even if it was installed under a hidden path.
    for prefix in sorted({os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)}):
        if any(prefix == h or prefix.startswith(h.rstrip("/") + "/") for h in hidden):
            cmd += ["--bindmount_ro", f"{prefix}:{prefix}"]
    env = {k: os.environ[k] for k in _ENV if k in os.environ}
    env.update(UNLEAK_SCRATCH_ROOT=str(root), UNLEAK_TMPDIR=JAIL_TMP, HOME=JAIL_TMP, OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), **CHILD_ENV)
    for k, v in sorted(env.items()):
        cmd += ["--env", f"{k}={v}"]
    return [*cmd, "--", sys.executable, "-m", "unleak.service.jail"]


def run(task: TaskMessage, key: bytes | None, settings, memory_mb: int, cpu_s: int, wall_s: float,
        threads: int = 1) -> None:
    payload = json.dumps({"task": task.model_dump(mode="json"), "key": key.hex() if key else None}).encode()
    from unleak.service.worker import _LIMIT_CODES, StageLimit

    try:
        proc = subprocess.run(command(task, settings, memory_mb, cpu_s, wall_s, threads),  # noqa: S603 - fixed argv
                              input=payload, capture_output=True, timeout=wall_s + 30, check=False)
    except subprocess.TimeoutExpired as exc:
        raise StageLimit(f"stage {task.stage} exceeded {wall_s:.0f} s in the sandbox") from exc
    if proc.returncode in _LIMIT_CODES:
        raise StageLimit(f"stage {task.stage} was stopped by its limits ({proc.returncode})")
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        raise RuntimeError(f"stage {task.stage} exited with {proc.returncode} in the sandbox: {tail[0][:200]}")


def main() -> int:
    """Inside the jail: read the task and key from stdin, run the stage."""
    from unleak.service.worker import run_stage

    msg = json.loads(sys.stdin.buffer.read())
    task = TaskMessage.model_validate(msg["task"])
    run_stage(task.model_dump_json(), bytes.fromhex(msg["key"]) if msg["key"] else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Time and memory per file type: detect, redact and verify, as a job does.

    python scripts/bench.py [--repeats 3] [--markdown]

Each case runs in its own process, so its peak memory (models included) is what a
worker needs for that kind of file. Pin it to two cores to approximate a 2-OCPU
Oracle A1:  taskset -c 0,1 python scripts/bench.py --markdown
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import platform
import statistics
import sys
import time
from pathlib import Path

TESTS = str(Path(__file__).resolve().parents[1] / "tests")

# (label, module, builder, options as kwargs)
CASES = [
    ("PDF, typed", "corpus", "clean_pdf", {}),
    ("Word", "corpus", "docx_with_split_runs", {}),
    ("Excel", "corpus", "xlsx_sample", {}),
    ("PowerPoint", "corpus", "pptx_sample", {}),
    ("Email", "corpus", "eml_sample", {}),
    ("Text", "corpus", "text_sample", {}),
    ("JPEG photo, 1600x1100", "corpus_images", "jpeg_photo", {}),
    ("Screenshot", "corpus_images", "screenshot", {}),
    ("ID card, ID copy mode", "corpus_images", "id_card", {"image_mode": "id_copy", "stamp": "SPECIMEN KYC"}),
    ("PDF, scanned page", "corpus_scans", "scanned_pdf", {}),
    ("Word with a pasted ID", "corpus_embedded", "docx_with_card", {}),
    ("Video, 3 s 960x660", "corpus_videos", "clip", {}),
    ("Audio, 19 s speech", "fixture", "speech_kyc", {}),
    ("Video, 20 s with speech", "corpus_videos", "speech_clip", {}),
]


def _sample(module: str, builder: str) -> bytes:
    if module == "fixture":
        return (Path(TESTS) / "fixtures" / f"{builder}.flac").read_bytes()
    mod = __import__(module)
    data = getattr(mod, builder)()
    return data if isinstance(data, bytes) else data.data


def _run(module: str, builder: str, opts: dict, repeats: int, out) -> None:
    import resource

    sys.path.insert(0, TESTS)
    try:
        from unleak import pipeline
        from unleak.core.contracts import JobOptions

        data = _sample(module, builder)
        options = JobOptions(**opts)
        t0 = time.perf_counter()
        result = pipeline.remove(data, options)  # first run: loads models
        first = (time.perf_counter() - t0) * 1000
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            result = pipeline.remove(data, options)
            times.append((time.perf_counter() - t0) * 1000)
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        out.send({"bytes": len(data), "first_ms": first, "p50_ms": statistics.median(times),
                  "edits": len(result.plan.edits), "peak_mb": peak_mb, "clean": result.verify.clean})
    except Exception as exc:  # noqa: BLE001 - a missing extra or model skips the case
        out.send({"skipped": f"{type(exc).__name__}: {str(exc)[:80]}"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    ctx = mp.get_context("spawn")
    rows = []
    for label, module, builder, opts in CASES:
        recv, send = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_run, args=(module, builder, opts, args.repeats, send))
        proc.start()
        proc.join()
        rows.append((label, recv.recv() if recv.poll() else {"skipped": f"exit code {proc.exitcode}"}))
        print(f"  {label}: done", file=sys.stderr)

    import os

    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    head = f"{platform.machine()}, {cores} core(s), Python {platform.python_version()}"
    if args.markdown:
        print(f"### Unleak benchmark ({head})\n")
        print("| File | Size | First run (loads models) | Typical | Peak memory | Edits | Clean |")
        print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for label, r in rows:
            if "skipped" in r:
                print(f"| {label} | | | | | | skipped: {r['skipped']} |")
            else:
                print(f"| {label} | {r['bytes'] / 1024:,.0f} KB | {r['first_ms'] / 1000:.1f} s | "
                      f"{r['p50_ms'] / 1000:.2f} s | {r['peak_mb']:,.0f} MB | {r['edits']} | "
                      f"{'yes' if r['clean'] else 'NO'} |")
    else:
        print(head)
        print(f"{'file':<26}{'KB':>8}{'first s':>9}{'p50 s':>8}{'peak MB':>9}{'edits':>7}")
        for label, r in rows:
            if "skipped" in r:
                print(f"{label:<26}  skipped: {r['skipped']}")
            else:
                print(f"{label:<26}{r['bytes'] / 1024:>8.0f}{r['first_ms'] / 1000:>9.1f}{r['p50_ms'] / 1000:>8.2f}"
                      f"{r['peak_mb']:>9.0f}{r['edits']:>7}")
    return 0 if all("skipped" in r or r["clean"] for _, r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())

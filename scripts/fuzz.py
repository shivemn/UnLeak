"""Fuzz Unleak with broken and hostile files.

    python scripts/fuzz.py [--cases 200] [--only pdf,docx] [--seed 0] [--workers 4]
                           [--timeout 60] [--out fuzz-findings]
    python scripts/fuzz.py --replay fuzz-findings/*.bin

Every seed format gets ``--cases`` mutated files, run through detect, apply and
verify with a memory limit and a time limit (see tests/fuzzing.py). Files that
crash, hang, run out of memory or hit a bug in Unleak's own code are saved to
``--out``; the summary groups failures by where they happened. Exit status 1 if
anything bad was found.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import fuzzing  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=200, help="mutated files per seed format")
    ap.add_argument("--only", default="", help="comma-separated seed names (default: all)")
    ap.add_argument("--seed", type=int, default=0, help="random seed: the same seed gives the same files")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds per file")
    ap.add_argument("--memory-mb", type=int, default=None,
                    help="address-space limit per worker (default: the service's limit for the format)")
    ap.add_argument("--out", type=Path, default=Path("fuzz-findings"))
    ap.add_argument("--replay", type=Path, nargs="+", metavar="FILE",
                    help="run saved files again (for example, the findings of an earlier round) and stop")
    args = ap.parse_args()
    if args.replay:
        return replay(args.replay, args.timeout, args.memory_mb)

    makers = fuzzing.seed_makers()
    names = [n for n in args.only.split(",") if n] or list(makers)
    unknown = set(names) - set(makers)
    if unknown:
        ap.error(f"unknown seed(s): {', '.join(sorted(unknown))}; choose from {', '.join(makers)}")
    seeds = {}
    for n in names:
        try:
            seeds[n] = makers[n]()
        except Exception as exc:  # noqa: BLE001 - an optional format that is not installed
            print(f"skipping {n}: {type(exc).__name__}: {exc}")

    # One campaign per worker, each with its own share of the seed formats.
    shares = [dict(list(seeds.items())[i::args.workers]) for i in range(args.workers)]
    campaigns = [fuzzing.Campaign(s, args.cases, args.seed, args.timeout, args.memory_mb, args.out)
                 for s in shares if s]
    t0 = time.time()
    done = Counter()

    def report(o: fuzzing.Outcome) -> None:
        done[o.status] += 1
        if o.status in fuzzing.BAD:
            print(f"  {o.status:8s} {o.seed}#{o.case} {o.detail} at {o.where} ({o.seconds:.1f} s)", flush=True)
        total = sum(done.values())
        if total % 50 == 0:
            print(f"[{time.time() - t0:5.0f} s] {total} files: {dict(done)}", flush=True)

    with ThreadPoolExecutor(len(campaigns)) as pool:
        results = [o for os_ in pool.map(lambda c: c.run(report), campaigns) for o in os_]

    print(f"\n{len(results)} files in {time.time() - t0:.0f} s")
    by_seed = defaultdict(Counter)
    for o in results:
        by_seed[o.seed][o.status] += 1
    for name in names:
        if name in by_seed:
            print(f"  {name:14s} " + "  ".join(f"{k} {v}" for k, v in sorted(by_seed[name].items())))
    bad = Counter(o.signature for o in results if o.status in fuzzing.BAD)
    if bad:
        print("\nproblems (saved to", args.out, "):")
        for sig, n in bad.most_common():
            print(f"  {n:4d}  {sig}")
    slow = sorted(results, key=lambda o: -o.seconds)[:5]
    print("\nslowest:", ", ".join(f"{o.seed}#{o.case} {o.seconds:.1f} s ({o.status})" for o in slow))
    return 1 if bad else 0


def replay(files: list[Path], timeout: float, memory_mb: int | None) -> int:
    """Each file through the same worker and limits as a round; a saved finding's name says
    which seed it came from (``status-seed-sha.bin``), which picks the memory limit."""
    bad = 0
    runners: dict[int, fuzzing.Runner] = {}
    try:
        for path in files:
            seed = path.stem.split("-", 1)[-1].rsplit("-", 1)[0]
            memory = memory_mb or fuzzing.memory_for(seed)
            if memory not in runners:
                runners[memory] = fuzzing.Runner(memory)
            runner = runners[memory]
            t0 = time.time()
            status, detail, where = runner.run(path.read_bytes(), timeout)
            bad += status in fuzzing.BAD
            print(f"{status:8s} {path.name}: {detail[:120]} {('at ' + where) if where else ''} "
                  f"({time.time() - t0:.1f} s)")
    finally:
        for r in runners.values():
            r.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

"""How well Unleak catches identifiers in real recordings.

    python scripts/speech_eval.py RECORDINGS/ [--names] [--out results.json]

RECORDINGS/ holds audio files (WAV, MP3, M4A, Ogg, FLAC) and a truth.json listing,
for each file, the values read out in it:

    {"asha_1.m4a": ["2345 6789 0124", "98765 43210", "482913"],
     "ravi_kitchen.wav": ["ABCPE1234F", "rahul.s@okaxis"]}

For every value it reports whether it was found, and whether it can still be heard
after redaction (the output is transcribed again). Use only invented values (the
reading script in docs/speech-eval.md has some) and recordings made with consent.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import tempfile
from pathlib import Path


def _compact(text: str) -> str:
    from unleak.formats.pdf.scan import compact

    return compact(text)


def _heard(data: bytes) -> str:
    from unleak.formats.audio import io as aio
    from unleak.formats.audio import speech
    from unleak.formats.audio.normalise import normalise

    with tempfile.NamedTemporaryFile() as f:
        f.write(data)
        f.flush()
        return _compact(normalise(speech.transcribe(aio.decode_16k(f.name))).text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--names", action="store_true", help="also look for names (needs unleak[ner])")
    ap.add_argument("--out", type=Path, help="write the full results as JSON")
    args = ap.parse_args()

    from unleak import pipeline
    from unleak.core.contracts import JobOptions

    truth = json.loads((args.folder / "truth.json").read_text())
    rows, found_n, gone_n, total = [], 0, 0, 0
    for name, values in sorted(truth.items()):
        data = (args.folder / name).read_bytes()
        try:
            result = pipeline.remove(data, JobOptions(use_ner=args.names))
            secrets = pipeline.detect(data, JobOptions(use_ner=args.names)).secrets
        except pipeline.LeakRemains as exc:
            print(f"{name}: verification still heard something after redaction ({exc.report.leak_count} finding(s))")
            continue
        caught = [_compact(s) for s in secrets]
        after = _heard(result.output)
        for value in values:
            v = _compact(value)
            # Caught even if slightly misheard ("ABCP1234F" for "ABCPE1234F"): what matters is that
            # the moment it was said is covered, which "gone" checks.
            found = any(v in c or difflib.SequenceMatcher(None, v, c).ratio() >= 0.8 for c in caught)
            gone = v not in after and not (len(v) >= 6 and re.search(re.escape(v[-6:]), after))
            rows.append({"file": name, "value": value, "found": found, "gone_after": gone})
            found_n, gone_n, total = found_n + found, gone_n + gone, total + 1
            print(f"{name:28s} {value:28s} found={'yes' if found else 'NO ':3s} gone={'yes' if gone else 'NO'}")
    if total:
        print(f"\nfound {found_n}/{total} ({found_n / total:.0%}); "
              f"no longer heard after redaction {gone_n}/{total} ({gone_n / total:.0%})")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2))
    return 0 if total and gone_n == total else 1


if __name__ == "__main__":
    sys.exit(main())

"""Time detect and apply+verify on the synthetic corpus.

    python scripts/bench.py [repeats]
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import corpus  # noqa: E402

from unleak import pipeline  # noqa: E402
from unleak.core.contracts import ImageMode, JobOptions  # noqa: E402

SAMPLES = ["clean_pdf", "docx_with_split_runs", "xlsx_sample", "pptx_sample", "text_sample",
           "csv_sample", "eml_sample"]
IMAGE_SAMPLES = [("jpeg_photo", JobOptions()), ("screenshot", JobOptions()),
                 ("id_card", JobOptions(image_mode=ImageMode.ID_COPY, stamp="SPECIMEN KYC")),
                 ("png16_photo", JobOptions()), ("heic_photo", JobOptions())]


def main(repeats: int = 5) -> None:
    pipeline.remove(corpus.text_sample().data)  # warm imports
    print(f"{'sample':<22}{'bytes':>9}{'p50 ms':>9}{'max ms':>9}{'edits':>7}")
    cases = [(name, getattr(corpus, name)().data, None) for name in SAMPLES]
    try:
        import corpus_images

        pipeline.remove(corpus_images.png16_photo().data)  # load the image models once
        cases += [(name, getattr(corpus_images, name)().data, opts) for name, opts in IMAGE_SAMPLES]
    except ImportError:
        print("(image extra not installed: skipping images)")
    for name, data, opts in cases:
        times, edits = [], 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            edits = len(pipeline.remove(data, opts).plan.edits)
            times.append((time.perf_counter() - t0) * 1000)
        print(f"{name:<22}{len(data):>9}{statistics.median(times):>9.1f}{max(times):>9.1f}{edits:>7}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)

"""How well a plate detector finds Indian number plates, style by style.

    python scripts/plate_eval.py [--per-style 60] [--seed 0] [--detector current|own|both|pipeline]

Draws synthetic street scenes (``unleak.training.plates``) with one plate each, in
every style and layout, and counts a plate as found when the detector's boxes cover
at least 70% of it (what redaction needs). Also reports plates found by width, and
false alarms on scenes with no plate.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unleak.training import plates as P  # noqa: E402


def covered(box, found) -> float:
    """Share of ``box`` inside the union of ``found`` (on a 1-pixel grid)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    mask = np.zeros((y1 - y0, x1 - x0), bool)
    for f in found:
        fx0, fy0 = max(x0, int(f.x0)), max(y0, int(f.y0))
        fx1, fy1 = min(x1, int(np.ceil(f.x1))), min(y1, int(np.ceil(f.y1)))
        if fx1 > fx0 and fy1 > fy0:
            mask[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = True
    return float(mask.mean())


def detector(name: str):
    from unleak.formats.image import detect as D  # noqa: N812

    if name == "current":
        return lambda img: [f.box for f in D.plates(img) if "open-image-models" in f.detector]
    if name == "own":
        return lambda img: [f.box for f in D.plates(img) if "unleak-plates" in f.detector]
    if name == "pipeline":  # everything Unleak redacts in a photo: plates, and plate numbers read by OCR
        import io

        from PIL import Image

        from unleak.core.contracts import EntityType, FileKind
        from unleak.formats.image.adapter import ImageAdapter

        def run(img):
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, "PNG")
            found = ImageAdapter(FileKind.PNG).detect(buf.getvalue(), _options()).detections
            return [d.location.box for d in found if d.entity in (EntityType.PLATE, EntityType.VEHICLE)]
        return run
    return lambda img: [f.box for f in D.plates(img)]


def _options():
    from unleak.core.contracts import JobOptions

    return JobOptions()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-style", type=int, default=60, help="scenes per style and layout")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detector", choices=["current", "own", "both", "pipeline"], default="current")
    ap.add_argument("--threshold", type=float, default=0.7, help="share of a plate that must be covered")
    args = ap.parse_args()

    fonts = P.Fonts(Path.home() / ".cache" / "unleak" / "fonts")
    find = detector(args.detector)
    rng = np.random.default_rng(args.seed)
    by_kind, by_width = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for style in P.STYLES:
        for layout in ("one_line", "two_lines"):
            for _ in range(args.per_style):
                img, labels = P.scene(rng, fonts, plates_wanted=1, style=style, layout=layout)
                if not labels:
                    continue
                found = find(np.asarray(img))
                for lab in labels:
                    hit = covered(lab.box, found) >= args.threshold
                    width = (lab.box[2] - lab.box[0]) / img.width
                    bucket = "< 6%" if width < 0.06 else "6-15%" if width < 0.15 else "> 15%"
                    for table, key in ((by_kind, f"{style} {layout}" + (" HSRP" if lab.hsrp else "")),
                                       (by_width, bucket)):
                        table[key][0] += hit
                        table[key][1] += 1
    false_alarms = 0
    for _ in range(args.per_style):
        img, _ = P.scene(rng, fonts, plates_wanted=0)
        false_alarms += len(find(np.asarray(img)))

    total = [sum(v[0] for v in by_kind.values()), sum(v[1] for v in by_kind.values())]
    print(f"detector: {args.detector}; a plate counts as found when {args.threshold:.0%} of it is covered\n")
    for key in sorted(by_kind):
        hit, n = by_kind[key]
        print(f"  {key:38s} {hit:4d}/{n:<4d} {hit / n:6.0%}")
    print("\n  by plate width (share of the picture):")
    for key in ("< 6%", "6-15%", "> 15%"):
        if key in by_width:
            hit, n = by_width[key]
            print(f"  {key:38s} {hit:4d}/{n:<4d} {hit / n:6.0%}")
    print(f"\n  all plates {total[0]}/{total[1]} = {total[0] / total[1]:.0%}; "
          f"false alarms: {false_alarms} on {args.per_style} scenes without a plate")
    return 0


if __name__ == "__main__":
    sys.exit(main())

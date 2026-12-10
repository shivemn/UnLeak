"""The Trace robustness suite from the build guide, as a table.

    python scripts/trace_robustness.py [--strength 1.6]

Attacks: JPEG 75 and 50, resize to 1080 px, crop, screenshot simulation,
re-watermarking with another key (equal and 1.5x strength), and, when the
trustmark package is installed, TrustMark's own public remover.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unleak.trace import payload, spread, trustmark_layer  # noqa: E402

KEY_S, KEY_M = b"s" * 32, b"m" * 32


def jpeg(a, q):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=q)
    return np.asarray(Image.open(b).convert("RGB"))


def resize_long(a, n):
    h, w = a.shape[:2]
    s = n / max(h, w)
    return cv2.resize(a, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def crop(a, f):
    h, w = a.shape[:2]
    ch, cw = int(h * f), int(w * f)
    y, x = int((h - ch) * 0.3), int((w - cw) * 0.6)
    return a[y:y + ch, x:x + cw]


def screenshot(a):
    img = cv2.resize(a, (1080, round(a.shape[0] * 1080 / a.shape[1])), interpolation=cv2.INTER_AREA)
    canvas = np.full((2340, 1080, 3), 245, np.uint8)
    canvas[:120] = 30
    canvas[500:500 + img.shape[0]] = img[:1840]
    canvas = np.clip(255 * (canvas / 255.0) ** 0.95, 0, 255).astype(np.uint8)
    return jpeg(canvas, 90)


def mark(a, mark_id, key_s=KEY_S, key_m=KEY_M, strength=spread.STRENGTH):
    d = spread.embed_delta(a, key_s, payload.encode(mark_id, key_m), strength)
    return np.clip(a.astype(np.float32) + d[..., None], 0, 255).round().astype(np.uint8)


def scenes():
    from skimage import data

    rng = np.random.default_rng(0)
    coffee = cv2.resize(data.coffee(), (4000, 3000), interpolation=cv2.INTER_CUBIC)
    astro = cv2.copyMakeBorder(cv2.resize(data.astronaut(), (3000, 3000), interpolation=cv2.INTER_CUBIC),
                               0, 0, 500, 500, cv2.BORDER_REFLECT)
    cat = cv2.resize(data.chelsea(), (4000, 3000), interpolation=cv2.INTER_CUBIC)
    cat = np.clip(cat.astype(np.int16) + rng.integers(-6, 7, cat.shape), 0, 255).astype(np.uint8)
    return {"coffee": coffee, "astronaut": astro, "cat+grain": cat}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strength", type=float, default=spread.STRENGTH)
    s = ap.parse_args().strength
    attacks = {
        "JPEG 75": lambda a: jpeg(a, 75),
        "JPEG 50": lambda a: jpeg(a, 50),
        "resize 1080": lambda a: resize_long(a, 1080),
        "resize 1080 + JPEG 75": lambda a: jpeg(resize_long(a, 1080), 75),
        "crop 70% + JPEG 85": lambda a: jpeg(crop(a, 0.7), 85),
        "crop 50%": lambda a: crop(a, 0.5),
        "screenshot": screenshot,
        "re-mark, same strength": lambda a: mark(a, 1, b"x" * 32, b"y" * 32, s),
        "re-mark, 1.5x strength": lambda a: mark(a, 1, b"x" * 32, b"y" * 32, s * 1.5),
    }
    if trustmark_layer.available():
        attacks["TrustMark remover"] = trustmark_layer.remove
    else:
        print("(trustmark not installed: TrustMark remover attack skipped)")
    imgs = scenes()
    print(f"strength {s}\n{'attack':<26}" + "".join(f"{n:>14}" for n in imgs))
    marked, ids = {}, {}
    for name, img in imgs.items():
        ids[name] = payload.new_mark_id()
        t = time.perf_counter()
        marked[name] = mark(img, ids[name], strength=s)
        mse = np.mean((img.astype(np.float32) - marked[name]) ** 2)
        print(f"  {name}: PSNR {10 * np.log10(255 ** 2 / mse):.1f} dB, embed {time.perf_counter() - t:.2f} s")
    for attack, fn in attacks.items():
        row = f"{attack:<26}"
        for name in imgs:
            r = spread.decode(fn(marked[name]), KEY_S, KEY_M)
            row += f"{('ok' if r.found and r.mark_id == ids[name] else 'FAIL') + f' z{r.sync_z:.0f}':>14}"
        print(row)
    row = f"{'unmarked (false positive)':<26}"
    for img in imgs.values():
        r = spread.decode(img, KEY_S, KEY_M)
        row += f"{('FALSE+' if r.found else 'none') + f' z{r.sync_z:.0f}':>14}"
    print(row)


if __name__ == "__main__":
    main()

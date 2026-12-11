"""Measure Shield against the real encoders and, optionally, a real editor.

    python scripts/shield_eval.py photo1.jpg photo2.jpg --out shield-eval/
    python scripts/shield_eval.py photo.jpg --editor runwayml/stable-diffusion-v1-5 \
        --prompt "a person in a hospital bed" --out shield-eval/

For each image and strength it reports PSNR (visibility), Shield's own
protection scores, and the VAE reconstruction of the original and shielded
image. With ``--editor`` it also runs that img2img model on both and saves them
side by side: a working Shield gives a visibly broken edit of the shielded
image. Needs ``unleak[shield]`` and the models (``unleak models --shield``);
the editor is fetched by diffusers and is slow without a GPU.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return round(float(10 * np.log10(255**2 / mse)), 1) if mse > 0 else float("inf")


def _rgb(data: bytes, size: int) -> Image.Image:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((size, size))
    w, h = (im.width // 8) * 8, (im.height // 8) * 8
    return im.crop((0, 0, w, h))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--strength", action="append", choices=["light", "standard", "strong"])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--encoder", action="append", choices=["sd", "sdxl"])
    ap.add_argument("--editor", help="diffusers img2img model id, e.g. runwayml/stable-diffusion-v1-5")
    ap.add_argument("--prompt", default="a photo of a person, different clothes, different background")
    ap.add_argument("--edit-strength", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("shield-eval"))
    args = ap.parse_args()

    from unleak.shield import core

    args.out.mkdir(parents=True, exist_ok=True)
    pipe = None
    if args.editor:
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline

        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(args.editor, safety_checker=None)
        pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for path in args.images:
        data = path.read_bytes()
        for strength in args.strength or ["light", "standard", "strong"]:
            done = core.shield(data, strength=strength, steps=args.steps, check=True,
                               surrogates=tuple(args.encoder) if args.encoder else None)
            row = {"image": path.name, "strength": strength, "psnr_db": done.psnr_db,
                   "protection": done.report["protection"], "level": done.level,
                   "reconstruction": done.report.get("reconstruction"),
                   "seconds": done.report["timings_ms"]["total"] / 1000}
            (args.out / f"{path.stem}.{strength}{Path(path).suffix}").write_bytes(done.data)
            if pipe is not None:
                import torch

                edits = []
                for src in (data, done.data):
                    gen = torch.Generator(device=pipe.device).manual_seed(0)
                    edits.append(pipe(prompt=args.prompt, image=_rgb(src, 512), strength=args.edit_strength,
                                      generator=gen).images[0])
                a, b = (np.asarray(e) for e in edits)
                row["edit_psnr_vs_unprotected_edit_db"] = _psnr(a, b)
                side = Image.new("RGB", (a.shape[1] * 2, a.shape[0]))
                side.paste(edits[0], (0, 0))
                side.paste(edits[1], (a.shape[1], 0))
                side.save(args.out / f"{path.stem}.{strength}.edits.png")
            rows.append(row)
            print(json.dumps(row))
    (args.out / "results.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

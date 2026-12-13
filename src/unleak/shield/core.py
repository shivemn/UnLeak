"""Protect a photo against AI editing, and measure how well the protection held."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from unleak.core.contracts import Box
from unleak.core.sniff import sniff
from unleak.formats.image.rewrite import add_delta, display_rgb8, write_like

# Mean L-infinity strength in 8-bit levels; the texture mask spends 0.4x to 1.6x of it.
STRENGTHS = {"light": 6, "standard": 10, "strong": 16}
WORK_SIZE = 512  # long side the encoders see: what editors themselves resize to
LEVELS = ((0.5, "strong"), (0.25, "moderate"), (0.0, "weak"))


class ShieldError(RuntimeError):
    pass


@dataclass
class Shielded:
    data: bytes
    report: dict = field(default_factory=dict)

    @property
    def psnr_db(self) -> float:
        return self.report["psnr_db"]

    @property
    def level(self) -> str:
        return self.report["level"]


def _work_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    s = min(1.0, long_side / max(h, w))
    return max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)


def _tensor(rgb8: np.ndarray, hw: tuple[int, int]):
    import cv2
    import torch

    img = cv2.resize(rgb8, (hw[1], hw[0]), interpolation=cv2.INTER_AREA) if rgb8.shape[:2] != hw else rgb8
    return torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return round(float(10 * np.log10(255.0**2 / mse)), 1) if mse > 0 else float("inf")


def _faces(view: np.ndarray) -> list[Box]:
    from unleak.formats.image import detect

    return [f.box for f in detect.faces(view)]


def _level(p: float) -> str:
    return next(name for floor, name in LEVELS if p >= floor)


def protection(models, x, x0, goal) -> float:
    """Share of the distance from the original's latent to the target that the
    shielded image covers: 0 is unprotected, 1 is fully on the target."""
    from unleak.shield.attack import distance

    d0, d = distance(models, x0, goal), distance(models, x, goal)
    return float(np.mean([max(0.0, (a - b) / a) if a > 0 else 0.0 for a, b in zip(d0, d, strict=True)]))


def _kept_area_protection(models, x, x0, goal, keep, hw) -> float:
    """``protection`` as an inpainting editor sees the photo (faces kept, the rest grey),
    counted over the kept area: the grey part is the same with or without Shield."""
    import torch

    from unleak.shield.attack import _loss, inpaint_view, keep_mask

    mask = keep_mask(keep, hw[0], hw[1], 1.3, "cpu")
    gains = []
    with torch.no_grad():
        for m, t in zip(models, goal, strict=True):
            d0 = float(_loss(m.encode(inpaint_view(x0.cpu(), mask)), t, mask))
            d = float(_loss(m.encode(inpaint_view(x, mask)), t, mask))
            gains.append(max(0.0, (d0 - d) / d0) if d0 > 0 else 0.0)
    return float(np.mean(gains))


def _robustness(models, out: bytes, x0, goal, hw, keep=()) -> dict:
    """Protection measured on the saved file, after what an upload does to it, and (with
    ``keep``) as an inpainting editor sees it: faces kept, the rest blanked."""
    import io

    from PIL import Image

    view = display_rgb8(out)[1]
    x = _tensor(view, hw)
    result = {"as_saved": protection(models, x, x0, goal)}
    buf = io.BytesIO()
    Image.fromarray(view).save(buf, "JPEG", quality=75)
    result["jpeg_75"] = protection(models, _tensor(np.asarray(Image.open(buf).convert("RGB")), hw), x0, goal)
    half = np.asarray(Image.fromarray(view).resize((max(8, view.shape[1] // 2), max(8, view.shape[0] // 2)),
                                                   Image.LANCZOS))
    result["half_size"] = protection(models, _tensor(half, hw), x0, goal)
    if keep:
        result["inpaint_view"] = _kept_area_protection(models, x, x0, goal, keep, hw)
    return {k: round(v, 3) for k, v in result.items()}


def _reconstruction(models, x0, x) -> dict:
    """What the first encoder-decoder makes of each image (an editor's starting
    point): PSNR of its reconstruction against the image itself."""
    import torch

    m = next((m for m in models if m.decode is not None), None)
    if m is None:
        return {}
    with torch.no_grad():
        def db(img):
            img = img.to(m.device)
            rec = m.decode(m.encode(img))
            mse = float(torch.mean((rec - img) ** 2))
            return round(float(10 * np.log10(1.0 / mse)), 1) if mse > 0 else float("inf")

        return {"encoder": m.name, "original_db": db(x0), "shielded_db": db(x)}


def shield(data: bytes, *, strength: str = "standard", faces_only: bool = False, steps: int = 30,
           eot: bool = True, work_size: int = WORK_SIZE, surrogates: tuple[str, ...] | None = None,
           check: bool = False, threads: int | None = None, seed: int = 0,
           progress: Callable[[int, int], None] | None = None, device: str | None = None,
           guard_inpainting: bool = False) -> Shielded:
    """Add a protective perturbation to an image. Same format, size and orientation out.

    ``guard_inpainting`` also aims at editors that keep the face and repaint the rest
    (the usual way to put a real face into a fake scene): see ``attack``."""
    import cv2
    import torch

    from unleak.shield import attack, perceptual, surrogate

    if strength not in STRENGTHS:
        raise ValueError(f"strength must be one of {', '.join(STRENGTHS)}")
    if not 1 <= steps <= 500:
        raise ValueError("steps must be between 1 and 500")
    if threads:
        torch.set_num_threads(threads)
    models = surrogate.load(surrogates or surrogate.DEFAULT, device=device)
    t0 = time.perf_counter()
    r, view = display_rgb8(data, "Shield protects images; this file is not one")
    h, w = view.shape[:2]
    hw = _work_size(h, w, work_size)
    small = cv2.resize(view, (hw[1], hw[0]), interpolation=cv2.INTER_AREA) if (h, w) != hw else view

    faces: list[Box] = []
    if faces_only:
        faces = _faces(view)
        if not faces:
            raise ShieldError("no face found; run without --faces-only to protect the whole photo")
        sy, sx = hw[0] / h, hw[1] / w
        faces = [Box(x0=b.x0 * sx, y0=b.y0 * sy, x1=b.x1 * sx, y1=b.y1 * sy) for b in faces]
    eps = STRENGTHS[strength] / 255.0
    budget = perceptual.budget(small, eps, faces, faces_only)
    keep: tuple = ()
    if guard_inpainting:
        found = faces or [Box(x0=b.x0 * hw[1] / w, y0=b.y0 * hw[0] / h, x1=b.x1 * hw[1] / w, y1=b.y1 * hw[0] / h)
                          for b in _faces(view)]
        # No face: an editor keeping "the subject" most likely keeps the middle of the picture.
        keep = tuple((b.x0, b.y0, b.x1, b.y1) for b in found) or (
            (hw[1] * 0.3, hw[0] * 0.2, hw[1] * 0.7, hw[0] * 0.8),)

    x0 = _tensor(small, hw)
    bt = torch.from_numpy(budget)[None, None]
    delta = attack.run(x0, bt, models, attack.AttackConfig(steps=steps, eot=eot, seed=seed, keep=keep), progress)
    t1 = time.perf_counter()

    # Bring the change up to full size and add it to the stored pixels.
    d = delta[0].permute(1, 2, 0).numpy() * 255.0
    if (h, w) != hw:
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        cap = cv2.resize(budget, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] * 255.0
        d = np.clip(d, -cap, cap)
    pixels = add_delta(r, d.astype(np.float32))
    out = write_like(r, pixels, data)

    goal = attack.targets(models, *hw)
    robust = _robustness(models, out, x0, goal, hw, keep)
    step = max(1, int(np.sqrt(h * w / 1_000_000)))
    after = display_rgb8(out)[1]
    report = {
        "strength": strength,
        "faces_only": faces_only,
        "guard_inpainting": guard_inpainting,
        "faces": len(faces),
        "encoders": [m.name for m in models],
        "steps": steps,
        "work_size": [hw[1], hw[0]],
        "psnr_db": _psnr(view[::step, ::step], after[::step, ::step]),
        "max_change": int(np.abs(after.astype(np.int16) - view.astype(np.int16)).max()),
        "protection": robust,
        "level": _level(min(robust.values())),
        "format": sniff(out).value,
        "timings_ms": {"attack": round((t1 - t0) * 1000), "total": round((time.perf_counter() - t0) * 1000)},
    }
    if check:
        report["reconstruction"] = _reconstruction(models, x0, _tensor(after, hw))
    return Shielded(out, report)

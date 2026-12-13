"""Encoder attack (after Salman et al., PhotoGuard, ICML 2023).

A diffusion editor first encodes the photo into a latent, edits the latent, and
decodes it. Projected gradient descent finds a small, bounded change to the
photo that drags its latent towards the latent of a meaningless pattern, so the
editor works on that pattern instead of the person: edits come out grey,
smeared or patterned rather than a convincing fake.

Expectation over transformation (Athalye et al., 2018): every step optimises
through a random JPEG recompression, rescale or noise, so the change survives
what platforms do to an upload.

Inpainting editors (keep the face, repaint everything else) do not encode the
whole photo: they encode it with the area to repaint blanked out. Optimising only
on whole photos leaves that view nearly untouched, so with ``keep`` boxes (the
faces) half of the steps also see the photo the way such an editor does, with a
randomly grown box around each face kept and the rest grey, and aim the change at
the latent of what stays visible.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from unleak.shield import jpeg
from unleak.shield.surrogate import Surrogate


@dataclass(frozen=True)
class AttackConfig:
    steps: int = 30
    eot: bool = True
    seed: int = 0
    keep: tuple[tuple[float, float, float, float], ...] = ()  # (x0, y0, x1, y1) in work pixels: faces
    mask_rate: float = 0.5  # share of steps that see an inpainting editor's masked view (with ``keep``)


def target_pattern(h: int, w: int) -> torch.Tensor:
    """A fixed, high-contrast pattern (stripes over a checkerboard). Editors pulled
    towards it produce visibly broken results rather than plausible ones."""
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                            indexing="ij")
    checker = ((torch.div(yy, 32, rounding_mode="floor") + torch.div(xx, 32, rounding_mode="floor")) % 2)
    stripes = 0.5 + 0.5 * torch.sin((xx + yy) * (2 * math.pi / 12))
    r = 0.6 * checker + 0.4 * stripes
    g = 0.6 * (1 - checker) + 0.4 * stripes
    b = 0.5 + 0.5 * torch.cos(xx * (2 * math.pi / 20))
    return torch.stack([r, g, b]).unsqueeze(0)


def _transform(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """One random, differentiable, upload-like transformation."""
    h, w = x.shape[-2:]
    choice = rng.integers(0, 4)
    if choice == 1:
        x = jpeg.jpeg(x, int(rng.integers(55, 91)))
    elif choice == 2:
        s = float(rng.uniform(0.5, 0.9))
        small = F.interpolate(x, size=(max(8, int(h * s)), max(8, int(w * s))), mode="bilinear",
                              align_corners=False, antialias=True)
        x = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    elif choice == 3:
        s = float(rng.uniform(0.6, 0.95))
        small = F.interpolate(x, size=(max(8, int(h * s)), max(8, int(w * s))), mode="bilinear",
                              align_corners=False, antialias=True)
        x = jpeg.jpeg(F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False),
                      int(rng.integers(60, 91)))
    gen = torch.Generator().manual_seed(int(rng.integers(0, 2**31)))
    return (x + torch.randn(x.shape, generator=gen).to(x.device) * (1.0 / 255)).clamp(0, 1)


def keep_mask(keep, h: int, w: int, grow: float, device) -> torch.Tensor:
    """(1, 1, H, W): 1 inside each box grown by ``grow`` about its centre, 0 elsewhere."""
    m = torch.zeros(1, 1, h, w, device=device)
    for x0, y0, x1, y1 in keep:
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * grow / 2, (y1 - y0) * grow / 2
        m[..., max(0, int(cy - hh)):min(h, int(cy + hh) + 1), max(0, int(cx - hw)):min(w, int(cx + hw) + 1)] = 1
    return m


def inpaint_view(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """What an inpainting editor encodes: the kept area, grey (0 in -1..1) elsewhere."""
    return x * mask + 0.5 * (1 - mask)


def _loss(z: torch.Tensor, t: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Distance to the target; with ``mask``, counted over the kept area only (the mask
    brought down to the latent's own size)."""
    if mask is None:
        return F.mse_loss(z, t)
    weight = F.adaptive_avg_pool2d(mask.to(z.device), z.shape[-2:])
    return ((z - t) ** 2 * weight).mean() / weight.mean().clamp_min(1e-6)


def targets(models: list[Surrogate], h: int, w: int) -> list[torch.Tensor]:
    pattern = target_pattern(h, w)
    with torch.no_grad():
        return [m.encode(pattern.to(m.device)) for m in models]


def distance(models: list[Surrogate], x: torch.Tensor, goal: list[torch.Tensor]) -> list[float]:
    """Per encoder: mean squared distance between the image's latent and the target."""
    with torch.no_grad():
        return [float(F.mse_loss(m.encode(x), t)) for m, t in zip(models, goal, strict=True)]


def run(x0: torch.Tensor, budget: torch.Tensor, models: list[Surrogate], cfg: AttackConfig,
        progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """x0: (1, 3, H, W) in 0..1, H and W multiples of 8; budget: (1, 1, H, W).
    Returns the perturbation delta, with |delta| <= budget everywhere."""
    rng = np.random.default_rng(cfg.seed)
    device = models[0].device  # the ensemble runs where its first encoder lives
    x0, budget = x0.to(device), budget.to(device)
    goal = targets(models, *x0.shape[-2:])
    start = [max(d, 1e-12) for d in distance(models, x0, goal)]
    gen = torch.Generator().manual_seed(cfg.seed)
    delta = (torch.rand(x0.shape, generator=gen).to(device) * 2 - 1) * budget * 0.5
    h, w = x0.shape[-2:]
    for i in range(cfg.steps):
        delta.requires_grad_(True)
        x = (x0 + delta).clamp(0, 1)
        if cfg.eot:
            x = _transform(x, rng)
        weight = None
        if cfg.keep and rng.random() < cfg.mask_rate:
            mask = keep_mask(cfg.keep, h, w, float(rng.uniform(1.05, 1.8)), device)
            x, weight = inpaint_view(x, mask), mask
        # Normalised per encoder, so an ensemble weighs its members equally.
        loss = sum(_loss(m.encode(x), t, weight) / s for m, t, s in zip(models, goal, start, strict=True))
        (grad,) = torch.autograd.grad(loss, delta)
        # Step size: twice the budget spread over the run, decaying (cosine) to a fine finish.
        alpha = budget * (0.25 + 1.75 * 0.5 * (1 + math.cos(math.pi * i / max(cfg.steps - 1, 1)))) * 2 / cfg.steps
        with torch.no_grad():
            delta = delta - alpha * grad.sign()
            delta = torch.max(torch.min(delta, budget), -budget)
            delta = (x0 + delta).clamp(0, 1) - x0
        if progress:
            progress(i + 1, cfg.steps)
    return delta.detach().cpu()

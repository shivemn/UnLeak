"""Encoder attack (after Salman et al., PhotoGuard, ICML 2023).

A diffusion editor first encodes the photo into a latent, edits the latent, and
decodes it. Projected gradient descent finds a small, bounded change to the
photo that drags its latent towards the latent of a meaningless pattern, so the
editor works on that pattern instead of the person: edits come out grey,
smeared or patterned rather than a convincing fake.

Expectation over transformation (Athalye et al., 2018): every step optimises
through a random JPEG recompression, rescale or noise, so the change survives
what platforms do to an upload.

It does not stop inpainting editors, which keep the face's own pixels and paint a
new scene around them (measured: notebooks/shield_eval_kaggle.ipynb).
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
    for i in range(cfg.steps):
        delta.requires_grad_(True)
        x = (x0 + delta).clamp(0, 1)
        if cfg.eot:
            x = _transform(x, rng)
        # Normalised per encoder, so an ensemble weighs its members equally.
        loss = sum(F.mse_loss(m.encode(x), t) / s for m, t, s in zip(models, goal, start, strict=True))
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

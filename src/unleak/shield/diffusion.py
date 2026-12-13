"""Diffusion attack on inpainting editors (after Salman et al., PhotoGuard, 2023).

The encoder attack (``attack``) only changes how an editor's VAE reads the photo.
Inpainting editors that keep the face and repaint the rest are hardly fooled by
that: the face is carried through almost unchanged. This attack optimises
through the editor itself, a few denoising steps end to end, so that its output
for the protected photo is pulled towards a meaningless pattern.

It needs the editor's own model (Stable Diffusion inpainting) and a GPU: one step
runs the UNet several times forwards and backwards. It is for research and for
GPU deployments; the CPU service uses the encoder attack.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from unleak.shield.attack import keep_mask, target_pattern


@dataclass(frozen=True)
class DiffusionConfig:
    eps: float = 10 / 255  # L-infinity budget (Shield's "standard")
    steps: int = 100  # attack iterations
    denoise_steps: int = 4  # editor steps backpropagated through (PhotoGuard used 4)
    guidance: float = 7.5
    seed: int = 0


def inpaint(unet, vae, scheduler, cond: torch.Tensor, image: torch.Tensor, repaint: torch.Tensor,
            denoise_steps: int, guidance: float, generator: torch.Generator) -> torch.Tensor:
    """A short, differentiable run of an SD inpainting editor.

    image: (1, 3, H, W) in 0..1; repaint: (1, 1, H, W), 1 where the editor paints;
    cond: negative and positive prompt embeddings stacked (2, tokens, dim).
    Returns the edited image (1, 3, H, W) in 0..1."""
    dtype = next(unet.parameters()).dtype
    scale = getattr(vae.config, "scaling_factor", 0.18215)
    img = (image * 2 - 1).to(dtype)
    keep = (repaint < 0.5).to(dtype)
    masked_latents = vae.encode(img * keep).latent_dist.mean * scale
    lat_hw = masked_latents.shape[-2:]
    mask_lat = F.interpolate(repaint.to(dtype), size=lat_hw)
    latents = torch.randn(masked_latents.shape, generator=generator, device="cpu").to(masked_latents)
    scheduler.set_timesteps(denoise_steps, device=image.device)
    latents = latents * scheduler.init_noise_sigma
    for t in scheduler.timesteps:
        model_in = scheduler.scale_model_input(torch.cat([latents] * 2), t)
        model_in = torch.cat([model_in, torch.cat([mask_lat] * 2), torch.cat([masked_latents] * 2)], dim=1)
        noise = unet(model_in, t, encoder_hidden_states=cond.to(dtype)).sample
        uncond, text = noise.chunk(2)
        noise = uncond + guidance * (text - uncond)
        latents = scheduler.step(noise, t, latents).prev_sample
    out = vae.decode(latents / scale).sample
    return ((out.float() + 1) / 2).clamp(0, 1)


def run(image: torch.Tensor, keep: tuple[tuple[float, float, float, float], ...], unet, vae, scheduler,
        cond: torch.Tensor, cfg: DiffusionConfig = DiffusionConfig(),
        progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Perturbation for ``image`` (1, 3, H, W) in 0..1 with |delta| <= eps, such that
    inpainting everything but the ``keep`` boxes (faces) yields the target pattern.
    The editor's exact mask is unknown, so each step grows the boxes by a random amount."""
    device = image.device
    h, w = image.shape[-2:]
    rng = np.random.default_rng(cfg.seed)
    target = target_pattern(h, w).to(device)
    delta = torch.zeros_like(image)
    alpha = cfg.eps * 2.5 / cfg.steps
    for i in range(cfg.steps):
        delta.requires_grad_(True)
        repaint = 1 - keep_mask(keep, h, w, float(rng.uniform(1.05, 1.8)), device)
        gen = torch.Generator().manual_seed(int(rng.integers(0, 2**31)))
        out = inpaint(unet, vae, scheduler, cond, (image + delta).clamp(0, 1), repaint, cfg.denoise_steps,
                      cfg.guidance, gen)
        loss = F.mse_loss(out, target)
        # Scaled so half-precision gradients do not round to zero; only their sign is used.
        (grad,) = torch.autograd.grad(loss * 1024, delta)
        with torch.no_grad():
            delta = (delta - alpha * grad.sign()).clamp(-cfg.eps, cfg.eps)
            delta = (image + delta).clamp(0, 1) - image
        if progress:
            progress(i + 1, cfg.steps)
    return delta.detach()

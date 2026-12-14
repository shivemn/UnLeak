"""The image encoders Shield attacks: the VAEs that diffusion editors use to read a
photo before they change it.

Stable Diffusion 1.x and 2.x share one VAE, and most open inpainting and
img2img tools (and many apps built on them) still use it or a fine-tune of
it. SDXL's VAE has the same architecture with different weights. Attacking both
at once (an ensemble) transfers better to editors Shield has never seen.

Needs the ``shield`` extra (PyTorch, diffusers). Weights are fetched once by
``unleak models --shield`` and checked by SHA-256 on every load.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

from unleak.formats.image.models import ModelFile, ModelUnavailable, ensure, get

# The architecture both VAEs share (diffusers' AutoencoderKL defaults for SD).
VAE_CONFIG = {
    "_class_name": "AutoencoderKL",
    "in_channels": 3,
    "out_channels": 3,
    "down_block_types": ["DownEncoderBlock2D"] * 4,
    "up_block_types": ["UpDecoderBlock2D"] * 4,
    "block_out_channels": [128, 256, 512, 512],
    "layers_per_block": 2,
    "act_fn": "silu",
    "latent_channels": 4,
    "norm_num_groups": 32,
    "sample_size": 512,
}

# Pinned to a revision, and by SHA-256; both hashes match the ones Hugging Face publishes for the files.
SURROGATES: dict[str, ModelFile] = {
    "sd": ModelFile(
        "shield-sd-vae/diffusion_pytorch_model.safetensors",
        "https://huggingface.co/stabilityai/sd-vae-ft-mse/resolve/31f26fdeee1355a5c34592e401dd41e45d25a493/diffusion_pytorch_model.safetensors",
        "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
        "MIT (stabilityai/sd-vae-ft-mse)",
    ),
    "sdxl": ModelFile(
        "shield-sdxl-vae/diffusion_pytorch_model.safetensors",
        "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/207b116dae70ace3637169f1ddd2434b91b3a8cd/diffusion_pytorch_model.safetensors",
        "1b909373b28f2137098b0fd9dbc6f97f8410854f31f84ddc9fa04b077b0ace2c",
        "MIT (madebyollin/sdxl-vae-fp16-fix)",
    ),
}
DEFAULT = ("sd",)


@dataclass
class Surrogate:
    """One differentiable encoder (and its decoder, for the reconstruction check)."""

    name: str
    encode: Callable  # (B, 3, H, W) in 0..1 -> latent (B, C, H/8, W/8), on ``device``
    decode: Callable | None = None  # latent -> (B, 3, H, W) in 0..1
    device: str = "cpu"


def default_device() -> str:
    """UNLEAK_SHIELD_DEVICE if set, else a GPU when there is one (much faster), else the CPU."""
    chosen = os.environ.get("UNLEAK_SHIELD_DEVICE")
    if chosen:
        return chosen
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def available() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def from_vae(name: str, vae, device: str = "cpu") -> Surrogate:
    """Wrap a diffusers AutoencoderKL (frozen, eval mode) on ``device``."""
    vae.eval().to(device)
    for p in vae.parameters():
        p.requires_grad_(False)

    def encode(x):
        return vae.encode(x.to(device) * 2 - 1).latent_dist.mean

    def decode(z):
        return (vae.decode(z.to(device)).sample.clamp(-1, 1) + 1) / 2

    return Surrogate(name, encode, decode, device)


def _load(name: str, download: bool, device: str = "cpu") -> Surrogate:
    from diffusers import AutoencoderKL

    path = ensure(f"shield-{name}", download=download, spec=SURROGATES[name])
    config = path.parent / "config.json"
    if not config.exists():
        config.write_text(json.dumps(VAE_CONFIG))
    # from_pretrained converts the older attention key names some VAE files use.
    vae = AutoencoderKL.from_pretrained(str(path.parent), local_files_only=True, low_cpu_mem_usage=False)
    return from_vae(name, vae, device)


_override: list[Surrogate] | None = None


@contextmanager
def use(models: list[Surrogate]):
    """Run Shield against these encoders instead of the real ones (tests, research)."""
    global _override
    before, _override = _override, models
    try:
        yield
    finally:
        _override = before


def load(names: tuple[str, ...] = DEFAULT, download: bool = True, device: str | None = None) -> list[Surrogate]:
    if _override is not None:
        return _override
    if not available():
        raise ModelUnavailable("Shield needs the shield extra: pip install 'unleak[shield]'")
    unknown = [n for n in names if n not in SURROGATES]
    if unknown:
        raise ValueError(f"unknown surrogate(s): {', '.join(unknown)}")
    device = device or default_device()
    return [get(f"shield-{n}-{device}", lambda n=n: _load(n, download, device)) for n in names]


def fetch(names: tuple[str, ...] = tuple(SURROGATES)) -> dict[str, str]:
    return {n: str(ensure(f"shield-{n}", spec=SURROGATES[n])) for n in names}

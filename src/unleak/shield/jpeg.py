"""Differentiable JPEG (after Shin and Song, 2017), for optimising perturbations
that survive the recompression every platform applies on upload.

YCbCr with 4:2:0 chroma, 8x8 DCT, the IJG tables scaled by quality, and a
rounding whose gradient is not zero: round(x) + (x - round(x))^3.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]
_CHROMA = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    *[99] * 32,
]


def table(base: list[int], quality: int) -> torch.Tensor:
    """IJG quality scaling, as libjpeg and Pillow do it."""
    q = min(max(int(quality), 1), 100)
    scale = 5000 / q if q < 50 else 200 - 2 * q
    t = torch.tensor([min(max((v * scale + 50) // 100, 1), 255) for v in base], dtype=torch.float32)
    return t.view(8, 8)


def _dct_matrix() -> torch.Tensor:
    m = torch.zeros(8, 8)
    for k in range(8):
        for n in range(8):
            a = math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)
            m[k, n] = a * math.cos(math.pi * (2 * n + 1) * k / 16)
    return m


_D = _dct_matrix()


def soft_round(x: torch.Tensor) -> torch.Tensor:
    r = torch.round(x)
    return r + (x - r) ** 3


def _blocks(c: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    b, h, w = c.shape
    t = c.view(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)
    return t, (h, w)


def _unblocks(t: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    b = t.shape[0]
    return t.permute(0, 1, 3, 2, 4).reshape(b, *hw)


def _code(c: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """One channel (B, H, W) in 0..255, H and W multiples of 8."""
    t, hw = _blocks(c - 128.0)
    d = _D.to(c)
    coef = d @ t @ d.T
    qq = q.to(c)
    coef = soft_round(coef / qq) * qq
    return _unblocks(d.T @ coef @ d, hw) + 128.0


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    """x: (B, 3, H, W) in 0..1. Returns the same shape after a JPEG round trip."""
    b, _, h, w = x.shape
    ph, pw = (-h) % 16, (-w) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    v = x * 255.0
    r, g, bl = v[:, 0], v[:, 1], v[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * bl
    cb = -0.168736 * r - 0.331264 * g + 0.5 * bl + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * bl + 128
    y = _code(y, table(_LUMA, quality))
    # 4:2:0: chroma averaged over 2x2, coded at half size, brought back up.
    chroma = []
    for c in (cb, cr):
        small = F.avg_pool2d(c.unsqueeze(1), 2).squeeze(1)
        sh, sw = small.shape[-2:]
        small = F.pad(small.unsqueeze(1), (0, (-sw) % 8, 0, (-sh) % 8), mode="replicate").squeeze(1)
        coded = _code(small, table(_CHROMA, quality))[:, :sh, :sw]
        chroma.append(F.interpolate(coded.unsqueeze(1), scale_factor=2, mode="nearest").squeeze(1))
    cb, cr = chroma
    r = y + 1.402 * (cr - 128)
    g = y - 0.344136 * (cb - 128) - 0.714136 * (cr - 128)
    bl = y + 1.772 * (cb - 128)
    out = torch.stack([r, g, bl], 1) / 255.0
    return out[:, :, :h, :w].clamp(0, 1)

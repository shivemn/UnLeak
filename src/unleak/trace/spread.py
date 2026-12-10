"""Keyed spread-spectrum layer (after Cox, Kilian, Leighton and Shamoon, 1997).

Embedding
  The image's luminance is viewed at a reference scale (short side 512 px). A
  128x128 tile is built in the DCT domain: a sync pattern and the payload chips
  are spread over mid-frequency coefficients, with positions and signs drawn
  from a pseudo-random generator seeded by the secret key. The tile is repeated
  over the image, scaled by a texture mask (stronger in busy areas, weaker in
  flat ones), upsampled to full resolution and added to every colour channel.

Decoding
  1. Reference scale, then a whitened high-pass residual removes most of the photo.
  2. Scale: the repeating tile makes the residual's autocorrelation peak at
     multiples of the period; a comb search finds it, then a fine search
     maximises the sync correlation. This undoes resizing and cropping.
  3. Position: all tiles are folded into one; FFT cross-correlation with the
     sync pattern finds the cyclic offset.
  4. Payload: correlate each chip's coefficients, then Reed-Solomon and MAC.

Without the key, the sync pattern, the coefficient positions and the signs are
unknown, so the mark can be neither read, forged nor targeted for removal.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import dctn, idctn

from unleak.trace import payload

TILE = 160
REF_SHORT_SIDE = 640
BAND = (12, 75)  # u+v range of the mid-frequency coefficients used
SYNC_SHARE = 0.18  # fraction of band coefficients that carry the sync pattern
STRENGTH = 1.6  # luminance levels (RMS) before masking; about 42 dB PSNR
MIN_SYNC_Z = 7.0


@dataclass(frozen=True)
class Layout:
    sync_pos: tuple[np.ndarray, np.ndarray]
    sync_sign: np.ndarray
    chip_pos: tuple[np.ndarray, np.ndarray]  # (CODE_BITS, per_bit)
    chip_sign: np.ndarray
    sync_tile: np.ndarray  # spatial, unit RMS


def _rng(key: bytes, label: bytes) -> np.random.Generator:
    seed = hmac.new(key, b"unleak-spread-v1:" + label, hashlib.sha256).digest()
    return np.random.default_rng(int.from_bytes(seed[:16], "big"))


@lru_cache(maxsize=8)
def layout(spread_key: bytes) -> Layout:
    u, v = np.meshgrid(np.arange(TILE), np.arange(TILE), indexing="ij")
    band = (u + v >= BAND[0]) & (u + v <= BAND[1])
    coords = np.argwhere(band)
    rng = _rng(spread_key, b"layout")
    rng.shuffle(coords)
    n_sync = int(len(coords) * SYNC_SHARE)
    per_bit = (len(coords) - n_sync) // payload.CODE_BITS
    sync = coords[:n_sync]
    chips = coords[n_sync:n_sync + per_bit * payload.CODE_BITS].reshape(payload.CODE_BITS, per_bit, 2)
    sync_sign = rng.choice([-1.0, 1.0], size=n_sync).astype(np.float32)
    chip_sign = rng.choice([-1.0, 1.0], size=(payload.CODE_BITS, per_bit)).astype(np.float32)
    coeffs = np.zeros((TILE, TILE), np.float32)
    coeffs[sync[:, 0], sync[:, 1]] = sync_sign
    sync_tile = idctn(coeffs, norm="ortho").astype(np.float32)
    sync_tile /= sync_tile.std() + 1e-9
    return Layout((sync[:, 0], sync[:, 1]), sync_sign, (chips[..., 0], chips[..., 1]), chip_sign, sync_tile)


def mark_tile(spread_key: bytes, code: np.ndarray) -> np.ndarray:
    """Spatial 128x128 tile carrying sync + codeword, unit RMS."""
    lay = layout(spread_key)
    coeffs = np.zeros((TILE, TILE), np.float32)
    coeffs[lay.sync_pos] = lay.sync_sign
    coeffs[lay.chip_pos] = lay.chip_sign * code[:, None]
    tile = idctn(coeffs, norm="ortho").astype(np.float32)
    return tile / (tile.std() + 1e-9)


def _resize(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    interp = cv2.INTER_AREA if w < arr.shape[1] else cv2.INTER_CUBIC
    return cv2.resize(arr, (w, h), interpolation=interp)


def ref_size(w: int, h: int) -> tuple[int, int]:
    short = min(w, h)
    s = min(1.0, REF_SHORT_SIDE / short)
    return max(1, round(w * s)), max(1, round(h * s))


def luminance(rgb: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float32)
    if a.ndim == 2:
        return a
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _mask(y_ref: np.ndarray) -> np.ndarray:
    """Texture masking: local contrast relative to the image's typical contrast."""
    import cv2

    mean = cv2.blur(y_ref, (9, 9))
    var = cv2.blur(y_ref * y_ref, (9, 9)) - mean * mean
    std = np.sqrt(np.maximum(var, 0))
    m = std / (np.median(std) + 1.0)
    return np.clip(m, 0.45, 2.2).astype(np.float32)


def embed_delta(rgb_display: np.ndarray, spread_key: bytes, code: np.ndarray,
                strength: float = STRENGTH) -> np.ndarray:
    """The luminance change to add to the displayed image (float32, H x W)."""
    h, w = rgb_display.shape[:2]
    rw, rh = ref_size(w, h)
    # Reduce first, then take luminance: same result, a fraction of the work.
    small = _resize(rgb_display, rw, rh) if (rw, rh) != (w, h) else rgb_display
    y_ref = luminance(small)
    tile = mark_tile(spread_key, code)
    reps = (-(-rh // TILE), -(-rw // TILE))
    pattern = np.tile(tile, reps)[:rh, :rw]
    delta_ref = strength * _mask(y_ref) * pattern
    return _resize(delta_ref, w, h) if (rw, rh) != (w, h) else delta_ref


def _residual(y_ref: np.ndarray) -> np.ndarray:
    import cv2

    hp = cv2.GaussianBlur(y_ref, (0, 0), 0.5) - cv2.GaussianBlur(y_ref, (0, 0), 4.0)
    local = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 8.0)) + 1.0
    return (hp / local).astype(np.float32)  # whitened: strong edges no longer dominate


def _period_candidates(res: np.ndarray, n: int = 4) -> list[float]:
    """Likely tile periods (in reference pixels) from the residual's autocorrelation."""
    f = np.fft.rfft2(res - res.mean())
    ac = np.fft.irfft2(np.abs(f) ** 2, s=res.shape)
    ac /= ac[0, 0] + 1e-9
    h, w = res.shape
    lo, hi = 40, min(h, w) // 2 + 1
    scores = []
    for p in range(lo, hi):
        s = 0.0
        for k in (1, 2, 3):
            q = p * k
            if q < w:
                s += ac[0, q]
            if q < h:
                s += ac[q, 0]
        scores.append((s, p))
    scores.sort(reverse=True)
    out: list[float] = []
    for _, p in scores:
        if all(abs(p - q) > 3 for q in out):
            out.append(float(p))
        if len(out) >= n:
            break
    return out


def _fold(res: np.ndarray) -> np.ndarray:
    h, w = res.shape
    ph, pw = -(-h // TILE) * TILE, -(-w // TILE) * TILE
    padded = np.zeros((ph, pw), np.float32)
    padded[:h, :w] = res
    return padded.reshape(ph // TILE, TILE, pw // TILE, TILE).sum(axis=(0, 2))


def _sync_peak(folded: np.ndarray, sync_tile: np.ndarray) -> tuple[float, int, int]:
    corr = np.fft.irfft2(np.fft.rfft2(folded) * np.conj(np.fft.rfft2(sync_tile)), s=folded.shape)
    idx = int(np.argmax(corr))
    dy, dx = divmod(idx, corr.shape[1])
    z = (corr.flat[idx] - corr.mean()) / (corr.std() + 1e-9)
    return float(z), dy, dx


@dataclass
class SpreadResult:
    found: bool
    mark_id: int | None = None
    sync_z: float = 0.0
    bit_agreement: float = 0.0
    scale: float = 1.0

    @property
    def confidence(self) -> float:
        """0..1. A valid MAC is already near-certain; this reflects signal strength."""
        if not self.found:
            return 0.0
        return float(min(1.0, 0.5 + 0.5 * min(1.0, (self.sync_z - MIN_SYNC_Z) / 10 + self.bit_agreement - 0.5)))


def _try_scale(res: np.ndarray, period: float, lay: Layout) -> tuple[float, int, int, np.ndarray]:
    s = TILE / period
    h, w = res.shape
    r = _resize(res, max(TILE, round(w * s)), max(TILE, round(h * s))) if abs(s - 1) > 1e-6 else res
    folded = _fold(r)
    z, dy, dx = _sync_peak(folded, lay.sync_tile)
    return z, dy, dx, folded


def content_box(y: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box of the photographic region when the image is mostly flat
    surroundings (a photo inside a screenshot, or with borders added)."""
    import cv2

    h, w = y.shape
    s = min(1.0, 400 / max(h, w))
    small = cv2.resize(y, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    mean = cv2.blur(small, (5, 5))
    std = np.sqrt(np.maximum(cv2.blur(small * small, (5, 5)) - mean * mean, 0))
    busy = (std > 2.0).astype(np.uint8)
    busy = cv2.morphologyEx(busy, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(busy)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y0, bw, bh = (int(v / s) for v in stats[i, :4])
    if bw * bh > 0.85 * w * h or bw < 64 or bh < 64:
        return None  # already the whole picture, or too small to carry a mark
    return x, y0, min(w, x + bw), min(h, y0 + bh)


def decode(rgb_display: np.ndarray, spread_key: bytes, mac_key: bytes) -> SpreadResult:
    h, w = rgb_display.shape[:2]
    if min(h, w) > 2 * REF_SHORT_SIDE:  # large input: halve before taking luminance
        rgb_display = _resize(rgb_display, w // 2, h // 2)
    y = luminance(rgb_display)
    result = _decode_luma(y, spread_key, mac_key)
    if not result.found:
        box = content_box(y)
        if box is not None:
            x0, y0, x1, y1 = box
            cropped = _decode_luma(y[y0:y1, x0:x1], spread_key, mac_key)
            if cropped.found or cropped.sync_z > result.sync_z:
                result = cropped
    return result


def _decode_luma(y: np.ndarray, spread_key: bytes, mac_key: bytes) -> SpreadResult:
    h, w = y.shape
    rw, rh = ref_size(w, h)
    y_ref = _resize(y, rw, rh) if (rw, rh) != (w, h) else y
    res = _residual(y_ref)
    lay = layout(spread_key)

    # Scale 1 first (the common case: the file was only re-compressed). If the sync
    # is not clearly there, try the autocorrelation's candidate periods and a
    # coarse geometric grid (crops enlarge the period, screenshots shrink it).
    best = (_try_scale(res, TILE, lay), float(TILE))
    if best[0][0] < MIN_SYNC_Z + 3:
        periods = _period_candidates(res, 8)
        p = TILE * 0.4
        while p <= TILE * 2.6:
            periods.append(p)
            p *= 1.025
        for p in periods:
            if abs(p - TILE) <= 1.0 or p * 1.05 > min(res.shape):
                continue
            cand = (_try_scale(res, p, lay), p)
            if cand[0][0] > best[0][0]:
                best = cand
    (z, dy, dx, folded), period = best
    for step in (0.8, 0.3, 0.1):
        improved = True
        while improved:
            improved = False
            for p in (period - step, period + step):
                cand = _try_scale(res, p, lay)
                if cand[0] > z + 1e-6:
                    (z, dy, dx, folded), period = cand, p
                    improved = True
    if z < MIN_SYNC_Z:
        return SpreadResult(False, sync_z=z, scale=period / TILE)

    aligned = np.roll(folded, (-dy, -dx), axis=(0, 1))
    coeffs = dctn(aligned, norm="ortho")
    soft = (coeffs[lay.chip_pos] * lay.chip_sign).sum(axis=1)
    soft = soft / (np.abs(soft).mean() + 1e-9)
    mark_id, agree = payload.decode(soft, mac_key)
    return SpreadResult(mark_id is not None, mark_id, z, agree, period / TILE)

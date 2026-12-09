"""Pixel operations for one region: solid fill, strong blur, purpose stamp.

All work on stored-orientation arrays (uint8 or uint16, gray/RGB/RGBA) and
change nothing outside the region.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unleak.core.contracts import Box
from unleak.formats.image.raster import orient, unorient


def clamp_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    """Integer pixel rectangle covering ``box`` (rounded outwards), clipped to the image."""
    x0 = max(0, int(math.floor(box.x0)))
    y0 = max(0, int(math.floor(box.y0)))
    x1 = min(width, int(math.ceil(box.x1)))
    y1 = min(height, int(math.ceil(box.y1)))
    return x0, y0, max(x0, x1), max(y0, y1)


def _max(arr: np.ndarray) -> int:
    return 65535 if arr.dtype == np.uint16 else 255


def fill(arr: np.ndarray, rect: tuple[int, int, int, int], color: int = 0) -> None:
    x0, y0, x1, y1 = rect
    if x1 <= x0 or y1 <= y0:
        return
    if arr.ndim == 2:
        arr[y0:y1, x0:x1] = color
        return
    arr[y0:y1, x0:x1, :3] = color
    if arr.shape[2] == 4:
        arr[y0:y1, x0:x1, 3] = _max(arr)  # opaque, so nothing shows through


def blur(arr: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    """Heavy blur: averaging down to a few cells, then smoothing. Only offered for
    faces and backgrounds; text and numbers always get a solid fill."""
    import cv2

    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return fill(arr, rect)
    region = arr[y0:y1, x0:x1]
    cells = (max(2, w // 24), max(2, h // 24))
    small = cv2.resize(region, cells, interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    sigma = max(w, h) / 10
    big = cv2.GaussianBlur(big, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if big.ndim == 2 and region.ndim == 3:
        big = big[:, :, None]
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr[y0:y1, x0:x1, :3] = big[:, :, :3]
        arr[y0:y1, x0:x1, 3] = _max(arr)
    else:
        arr[y0:y1, x0:x1] = big


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def stamp(arr: np.ndarray, rect: tuple[int, int, int, int], text: str, orientation: int = 1) -> None:
    """Semi-transparent text repeated across the region, upright as the viewer sees it,
    so the copy is visibly tied to one recipient and purpose."""
    x0, y0, x1, y1 = rect
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    region = arr[y0:y1, x0:x1]
    view = orient(region, orientation)
    if view.dtype == np.uint16:
        rgb8 = (view >> 8).astype(np.uint8)
    else:
        rgb8 = view
    if rgb8.ndim == 2:
        base = Image.fromarray(rgb8).convert("RGBA")
    else:
        base = Image.fromarray(np.ascontiguousarray(rgb8)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bw, bh = base.size
    # Two large parallel diagonals from bottom-left to top-right: they cross both
    # the photo and the number, cannot be cropped away, and stay legible.
    diag = math.hypot(bw, bh)
    angle = math.degrees(math.atan2(bh, bw))
    size = 40
    font = _font(size)
    width = draw.textlength(text, font=font)
    size = max(14, int(size * diag * 0.9 / max(width, 1)))
    size = min(size, int(max(bh, bw) / 6))
    font = _font(size)
    width = draw.textlength(text, font=font)
    lines = (0, int(size * 2.1)) if bh > size * 4 else (0,)  # one line on a short zone
    layer = Image.new("RGBA", (int(width) + size, size * (2 + 2 * (len(lines) - 1))), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for dy in lines:
        ld.text((size // 2, dy + size // 4), text, font=font, fill=(200, 0, 0, 130))
    turned = layer.rotate(angle, expand=True, resample=Image.BICUBIC)
    overlay.alpha_composite(turned, ((bw - turned.width) // 2, (bh - turned.height) // 2)
                            if turned.width <= bw and turned.height <= bh else (0, 0))
    if turned.width > bw or turned.height > bh:
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        crop = turned.crop(((turned.width - bw) // 2, (turned.height - bh) // 2,
                            (turned.width - bw) // 2 + bw, (turned.height - bh) // 2 + bh))
        overlay.alpha_composite(crop)
    merged = Image.alpha_composite(base, overlay)
    out = np.asarray(merged.convert("RGB") if rgb8.ndim == 3 else merged.convert("L"))
    if view.ndim == 3 and view.shape[2] == 4:
        out = np.dstack([out, np.full(out.shape[:2], 255, np.uint8)])
    if arr.dtype == np.uint16:
        out = out.astype(np.uint16) * 257
    arr[y0:y1, x0:x1] = unorient(out.astype(arr.dtype), orientation)

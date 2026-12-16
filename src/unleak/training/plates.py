"""Synthetic Indian number plates, to measure and train a plate detector.

Photos of real plates are personal data, so every training image is drawn: one to
three vehicles (a car's bumper or a two-wheeler's tail) in a street scene, each with a
plate in an Indian format and style, turned to an angle and photographed (light,
blur, noise, JPEG). Lookalikes that are not plates (shop boards, signs with phone
numbers, stickers, white rectangles) are drawn too, unlabelled.

* Text: a state code, a district (Delhi's carry a letter: "DL 3C"), a series of one to
  three letters and four digits, or the Bharat series ("22 BH 1234 AA").
* Styles: private (white, black text), commercial (yellow), electric (green, with
  white or yellow text), rental (black, yellow text), and the high-security plate's
  blue "IND" strip and chakra on any of them.
* Layouts: one line (cars), or two lines (two-wheelers, and some cars' rear plates).

Writes a YOLO dataset (one class, ``plate``); ``scene`` also returns each plate's style
and layout, so a detector can be measured style by style.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from unleak.core.pii.validators import INDIAN_STATE_CODES
from unleak.training.signatures import font_path

PLATE_FONTS = ["ofl/robotocondensed/RobotoCondensed[wght].ttf", "ofl/oswald/Oswald[wght].ttf",
               "ofl/barlowcondensed/BarlowCondensed-SemiBold.ttf", "ofl/archivonarrow/ArchivoNarrow[wght].ttf",
               "ofl/sairacondensed/SairaCondensed-Bold.ttf", "ofl/robotomono/RobotoMono[wght].ttf"]
SIGN_FONTS = ["ofl/pathwaygothicone/PathwayGothicOne-Regular.ttf", "ofl/notosans/NotoSans[wdth,wght].ttf"]

# (background, text) per style.
STYLES = {
    "private": ((245, 245, 240), (15, 15, 15)),
    "commercial": ((245, 200, 20), (15, 15, 15)),
    "electric": ((25, 140, 70), (245, 245, 245)),
    "electric_commercial": ((25, 140, 70), (245, 205, 30)),
    "rental": ((20, 20, 20), (240, 200, 30)),
}
_STATES = sorted(INDIAN_STATE_CODES - {"OR", "UA", "DD", "DN"})  # retired codes are rarely seen
_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # I and O are not issued


def plate_text(rng) -> tuple[str, str]:
    """(first line, second line) of a registration; a one-line plate joins them."""
    if rng.random() < 0.08:  # Bharat series
        year = int(rng.integers(21, 27))
        letters = "".join(rng.choice(list(_LETTERS), int(rng.integers(1, 3))))
        return f"{year} BH", f"{rng.integers(0, 10000):04d} {letters}"
    state = str(rng.choice(_STATES))
    district = f"{rng.integers(1, 14)}{rng.choice(list('CSEPRTVY'))}" if state == "DL" and rng.random() < 0.7 \
        else f"{rng.integers(1, 100):02d}"
    series = "".join(rng.choice(list(_LETTERS), int(rng.choice([1, 2, 2, 2, 3]))))
    number = f"{rng.integers(1, 10000):04d}"
    return f"{state} {district}", f"{series} {number}"


class Fonts:
    def __init__(self, cache: Path):
        self.plate = [font_path(f, cache) for f in PLATE_FONTS]
        self.sign = [font_path(f, cache) for f in SIGN_FONTS]

    def plate_font(self, rng, size: int):
        return ImageFont.truetype(str(self.plate[rng.integers(len(self.plate))]), size)

    def sign_font(self, rng, size: int):
        return ImageFont.truetype(str(self.sign[rng.integers(len(self.sign))]), size)


@dataclass
class Plate:
    image: Image.Image  # RGBA, the plate face-on
    style: str
    layout: str  # "one_line" or "two_lines"
    hsrp: bool


def _fit(draw: ImageDraw.ImageDraw, text: str, font_for, box_w: int, box_h: int):
    size = box_h
    while size > 6:
        font = font_for(size)
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
        if x1 - x0 <= box_w and y1 - y0 <= box_h:
            return font, (x0, y0, x1, y1)
        size = int(size * 0.92)
    font = font_for(6)
    return font, draw.textbbox((0, 0), text, font=font)


def plate(rng, fonts: Fonts, style: str | None = None, layout: str | None = None,
          hsrp: bool | None = None) -> Plate:
    style = style or str(rng.choice(list(STYLES), p=[0.55, 0.2, 0.1, 0.05, 0.1]))
    layout = layout or ("two_lines" if rng.random() < 0.3 else "one_line")
    hsrp = bool(rng.random() < 0.5) if hsrp is None else hsrp
    bg, ink = STYLES[style]
    w, h = (520, 112) if layout == "one_line" else (300, 170)
    img = Image.new("RGBA", (w, h), (*bg, 255))
    d = ImageDraw.Draw(img)
    border = max(3, h // 22)
    d.rounded_rectangle((1, 1, w - 2, h - 2), radius=h // 10, outline=(*ink, 255), width=border)
    left = border + 4
    if hsrp:  # the blue strip with "IND", and the chakra hologram above it
        strip = int(h * 0.30) if layout == "one_line" else int(w * 0.13)
        d.rectangle((border + 2, border + 2, border + 2 + strip, h - border - 3), fill=(20, 60, 160, 255))
        r = strip * 0.32
        cx, cy = border + 2 + strip / 2, border + 2 + strip * 0.55
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(170, 190, 235, 255), width=max(1, strip // 14))
        f = fonts.plate_font(rng, max(8, strip // 3))
        d.text((cx, h - border - 6), "IND", font=f, fill=(240, 240, 240, 255), anchor="mb")
        left += strip + 4
    first, second = plate_text(rng)
    font_for = lambda size: fonts.plate_font(rng, size)  # noqa: E731
    inner_w, inner_h = w - left - border - 8, h - 2 * border - 10
    if layout == "one_line":
        text = f"{first} {second}"
        font, (x0, y0, x1, y1) = _fit(d, text, font_for, inner_w, inner_h)
        x = left + (inner_w - (x1 - x0)) / 2 - x0
        y = border + 5 + (inner_h - (y1 - y0)) / 2 - y0
        d.text((x, y), text, font=font, fill=(*ink, 255))
    else:
        for k, text in enumerate((first, second)):
            font, (x0, y0, x1, y1) = _fit(d, text, font_for, inner_w, inner_h // 2 - 4)
            x = left + (inner_w - (x1 - x0)) / 2 - x0
            y = border + 5 + k * (inner_h // 2) + (inner_h // 2 - (y1 - y0)) / 2 - y0
            d.text((x, y), text, font=font, fill=(*ink, 255))
    if rng.random() < 0.4:  # dirt and wear
        arr = np.asarray(img, np.float32)
        arr[..., :3] *= rng.uniform(0.75, 1.0, (h, w, 1)).astype(np.float32) ** 0.3
        img = Image.fromarray(arr.astype(np.uint8), "RGBA")
    return Plate(img, style, layout, hsrp)


# ---- scenes ---------------------------------------------------------------------------

def _background(rng, w: int, h: int) -> Image.Image:
    """A street: sky or wall, buildings, road."""
    top = np.array(rng.integers(90, 230, 3), np.float32)
    road = np.array(rng.integers(40, 120, 3), np.float32)
    t = np.linspace(0, 1, h)[:, None, None]
    arr = top * (1 - t) + road * t + rng.normal(0, rng.uniform(3, 12), (h, w, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(2, 8))):  # buildings and walls
        x0, y0 = int(rng.integers(-w // 4, w)), int(rng.integers(0, h // 2))
        d.rectangle((x0, y0, x0 + int(rng.integers(w // 8, w // 2)), y0 + int(rng.integers(h // 6, h // 2))),
                    fill=tuple(int(v) for v in rng.integers(60, 220, 3)))
    return img


def _lookalike(rng, fonts: Fonts, d: ImageDraw.ImageDraw, w: int, h: int) -> None:
    """Something with letters and digits on a rectangle that is not a plate."""
    bw, bh = int(rng.integers(w // 10, w // 2)), int(rng.integers(h // 20, h // 6))
    x0, y0 = int(rng.integers(0, max(1, w - bw))), int(rng.integers(0, max(1, h - bh)))
    fill = tuple(int(v) for v in rng.integers(0, 256, 3)) if rng.random() < 0.6 else (245, 245, 240)
    ink = (15, 15, 15) if sum(fill) > 380 else (245, 245, 245)
    d.rectangle((x0, y0, x0 + bw, y0 + bh), fill=fill)
    words = ["MEDICAL STORE", "SHARMA SWEETS", "NO PARKING", "CALL 98765 43210", "OPEN 24 HRS", "TAXI STAND",
             "SALE 50% OFF", "GATE NO 4", "BUS STOP", "PIN 400001", "MOBILE REPAIR", "ATM", "HOTEL"]
    text = str(rng.choice(words))
    font = fonts.sign_font(rng, max(8, int(bh * 0.6)))
    d.text((x0 + bw / 2, y0 + bh / 2), text, font=font, fill=ink, anchor="mm")


def _vehicle(rng, d: ImageDraw.ImageDraw, x: int, y: int, pw: int, ph: int, bike: bool) -> None:
    """The body around a plate whose top-left corner is (x, y): a bumper, lights, a wheel."""
    paint = tuple(int(v) for v in rng.integers(10, 240, 3))
    if bike:
        d.rectangle((x - pw * 0.4, y - ph * 1.6, x + pw * 1.4, y + ph * 0.2), fill=paint)
        d.ellipse((x + pw * 0.1, y + ph * 1.2, x + pw * 0.9, y + ph * 2.6), fill=(20, 20, 20))
        d.rectangle((x + pw * 0.3, y - ph * 0.9, x + pw * 0.7, y - ph * 0.5), fill=(200, 30, 30))
    else:
        d.rounded_rectangle((x - pw * 0.9, y - ph * 3.5, x + pw * 1.9, y + ph * 1.6), radius=int(ph),
                            fill=paint)
        d.rectangle((x - pw * 0.9, y + ph * 1.1, x + pw * 1.9, y + ph * 1.6), fill=(30, 30, 30))
        for lx in (x - pw * 0.8, x + pw * 1.5):
            d.rectangle((lx, y - ph * 1.8, lx + pw * 0.3, y - ph * 1.1), fill=(210, 40, 40))


def _tilt(rng, img: Image.Image, strength: float) -> tuple[Image.Image, np.ndarray]:
    """The plate seen from an angle: a perspective warp; returns it and its four corners."""
    import cv2

    w, h = img.size
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    j = strength * np.array([w, h], np.float32)
    dst = src + rng.uniform(-1, 1, (4, 2)).astype(np.float32) * j
    if rng.random() < 0.5:  # yaw: one side nearer the camera
        side = rng.uniform(-0.25, 0.25) * h
        dst[1, 1] -= side
        dst[2, 1] += side
    dst -= dst.min(0)
    out_w, out_h = (dst.max(0) + 1).astype(int)
    m = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(np.asarray(img), m, (int(out_w), int(out_h)), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return Image.fromarray(warped, "RGBA"), dst


@dataclass
class Labelled:
    box: tuple[float, float, float, float]
    style: str
    layout: str
    hsrp: bool


def scene(rng, fonts: Fonts, size: int = 960, plates_wanted: int | None = None,
          style: str | None = None, layout: str | None = None) -> tuple[Image.Image, list[Labelled]]:
    w, h = size, int(size * rng.uniform(0.56, 1.0))
    img = _background(rng, w, h)
    d = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(0, 4))):
        _lookalike(rng, fonts, d, w, h)
    labels: list[Labelled] = []
    n = plates_wanted if plates_wanted is not None else int(rng.choice([0, 1, 2, 3], p=[0.08, 0.72, 0.15, 0.05]))
    for _ in range(n):
        p = plate(rng, fonts, style=style, layout=layout)
        # Plate width from a distant car to a close-up: 3% to 45% of the picture.
        pw = int(w * math.exp(rng.uniform(math.log(0.03), math.log(0.45))))
        ph = max(4, int(pw * p.image.height / p.image.width))
        face = p.image.resize((pw, ph), Image.LANCZOS)
        tilted, corners = _tilt(rng, face, rng.uniform(0.0, 0.12))
        x = int(rng.integers(0, max(1, w - tilted.width)))
        y = int(rng.integers(h // 4, max(h // 4 + 1, h - tilted.height)))
        box = (x + corners[:, 0].min(), y + corners[:, 1].min(), x + corners[:, 0].max(), y + corners[:, 1].max())
        if any(_overlap(box, other.box) > 0.05 for other in labels):
            continue
        _vehicle(rng, d, x, y, tilted.width, tilted.height, bike=p.layout == "two_lines" and rng.random() < 0.8)
        img.paste(tilted, (x, y), tilted)
        d = ImageDraw.Draw(img)
        labels.append(Labelled(box, p.style, p.layout, p.hsrp))
    return _photograph(rng, img), labels


def _overlap(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def _photograph(rng, img: Image.Image) -> Image.Image:
    arr = np.asarray(img, np.float32)
    if rng.random() < 0.5:  # light from one side, or dusk
        h, w = arr.shape[:2]
        xx = np.linspace(0, 1, w)[None, :, None]
        arr = arr * (1 - rng.uniform(0, 0.4) * (xx if rng.random() < 0.5 else 1 - xx))
    if rng.random() < 0.2:
        arr = arr * rng.uniform(0.35, 0.7)
    arr += rng.normal(0, rng.uniform(0, 7), arr.shape)
    pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:
        pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.6)))
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=int(rng.integers(40, 95)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


# ---- the dataset ------------------------------------------------------------------------

_FONTS: Fonts | None = None


def _init(cache: Path) -> None:
    global _FONTS
    _FONTS = Fonts(cache)


def _one(job: tuple[Path, str, int, int]) -> None:
    root, split, i, seed = job
    rng = np.random.default_rng([seed, i, 0 if split == "train" else 1])
    img, labels = scene(rng, _FONTS)
    img.save(root / "images" / split / f"{i:06d}.jpg", quality=92)
    w, h = img.size
    lines = [f"0 {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} "
             f"{(b[3] - b[1]) / h:.6f}" for b in (lab.box for lab in labels)]
    (root / "labels" / split / f"{i:06d}.txt").write_text("\n".join(lines))


def write_dataset(root: Path, n_train: int = 8000, n_val: int = 800, seed: int = 0, fonts_cache: Path | None = None,
                  workers: int = 1, progress=None) -> Path:
    """A YOLO dataset under ``root``; returns the path of its data.yaml. Each image depends only on
    ``seed`` and its index, so the result is the same whatever the number of workers."""
    cache = fonts_cache or root / "fonts"
    Fonts(cache)  # fetch the fonts once, before any worker starts
    jobs = []
    for split, n in (("train", n_train), ("val", n_val)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        jobs += [(root, split, i, seed) for i in range(n)]
    if workers > 1:
        import multiprocessing

        # fork where there is one: spawn re-imports the main module, which a notebook or stdin does not have
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with multiprocessing.get_context(method).Pool(workers, _init, (cache,)) as pool:
            for done, _ in enumerate(pool.imap_unordered(_one, jobs, chunksize=16), 1):
                if progress:
                    progress(done, len(jobs))
    else:
        _init(cache)
        for done, job in enumerate(jobs, 1):
            _one(job)
            if progress:
                progress(done, len(jobs))
    data = root / "data.yaml"
    data.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n")
    return data

"""Synthetic training data for the signature detector.

Real signatures cannot be collected and shared, so each training image is drawn:
a page (letter, form, cheque, ID card or plain paper), printed text, lines,
stamps and logos, and one or more signatures, then scanned or photographed
(rotation, perspective, blur, noise, shadows, JPEG). Signatures are a mix of
names in handwriting fonts with a flourish, and pen strokes drawn from random
curves with varying pressure. Lookalikes that are not signatures (printed text,
headings in script fonts, stamps, underlines) are drawn too, unlabelled, so the
detector learns the difference.

Writes a YOLO dataset (images/ and labels/ for train and val, plus data.yaml).
Fonts are open-licensed (OFL, Apache) and fetched from Google Fonts' repository
at a pinned commit.
"""

from __future__ import annotations

import io
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS_COMMIT = "97b86ff6f36da243cc5de16185f9e82eebec2970"
HANDWRITING = ["ofl/dancingscript/DancingScript[wght].ttf", "ofl/greatvibes/GreatVibes-Regular.ttf",
               "ofl/allura/Allura-Regular.ttf", "ofl/sacramento/Sacramento-Regular.ttf",
               "apache/homemadeapple/HomemadeApple-Regular.ttf", "ofl/mrdafoe/MrDafoe-Regular.ttf",
               "ofl/alexbrush/AlexBrush-Regular.ttf", "ofl/parisienne/Parisienne-Regular.ttf",
               "ofl/caveat/Caveat[wght].ttf", "ofl/kalam/Kalam-Regular.ttf"]
PRINT = ["ofl/notoserif/NotoSerif[wdth,wght].ttf", "ofl/roboto/Roboto[wdth,wght].ttf"]

FIRST = ["Rahul", "Priya", "Amit", "Sneha", "Vikram", "Anjali", "Ravi", "Pooja", "Arjun", "Kavya", "Suresh",
         "Meera", "Rohan", "Neha", "Karan", "Divya", "Sanjay", "Asha", "Manoj", "Lakshmi", "John", "Sarah"]
LAST = ["Sharma", "Patel", "Iyer", "Reddy", "Singh", "Nair", "Gupta", "Desai", "Kulkarni", "Menon", "Rao",
        "Joshi", "Verma", "Das", "Pillai", "Mehta", "Khan", "Fernandes", "Bose", "Chatterjee", "Smith"]
WORDS = ("the of and to in for is on that by this with you it not or be are from at as your all have new more "
         "an was we will home can us about if page my has search free but our one other do no information time "
         "they site he up may what which their news out use any there see only so his when contact here "
         "business who web also now help get pm view online first am been would how were me services some "
         "these click its like service than find price date back top people had list name just over state year "
         "day into email two health world next used go work last most products music buy data make them should "
         "account payment amount bank branch customer reference agreement terms signed witness").split()
INKS = [(20, 30, 110), (10, 10, 40), (30, 30, 30), (15, 40, 140), (60, 20, 90)]


def font_path(rel: str, cache: Path) -> Path:
    path = cache / Path(rel).name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        quoted = rel.replace("[", "%5B").replace("]", "%5D").replace(",", "%2C")
        url = f"https://raw.githubusercontent.com/google/fonts/{FONTS_COMMIT}/{quoted}"
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https URL, pinned commit
            tmp = path.with_name(f"{path.name}.{os.getpid()}.part")  # several processes may fetch at once
            tmp.write_bytes(resp.read())
            os.replace(tmp, path)
    return path


class Fonts:
    def __init__(self, cache: Path):
        self.hand = [font_path(f, cache) for f in HANDWRITING]
        self.print = [font_path(f, cache) for f in PRINT]

    def handwriting(self, rng, size: int):
        return ImageFont.truetype(str(self.hand[rng.integers(len(self.hand))]), size)

    def printed(self, rng, size: int):
        return ImageFont.truetype(str(self.print[rng.integers(len(self.print))]), size)


# ---- signatures ------------------------------------------------------------------------

def _stroke_points(rng, width: int, height: int) -> np.ndarray:
    """A cursive-looking pen path: a baseline that wanders, with loops and spikes."""
    n = int(rng.integers(4, 12))
    xs = np.sort(rng.uniform(0, width, n))
    ys = height / 2 + rng.normal(0, height * 0.22, n)
    t = np.linspace(0, 1, 60 * n)
    x = np.interp(t, np.linspace(0, 1, n), xs)
    y = np.interp(t, np.linspace(0, 1, n), ys)
    loops = rng.uniform(3, 9)
    amp = rng.uniform(0.08, 0.3) * height
    x = x + amp * 0.6 * np.sin(2 * math.pi * loops * t + rng.uniform(0, 6))
    y = y + amp * np.cos(2 * math.pi * loops * t * rng.uniform(0.8, 1.2))
    return np.stack([x, y], 1)


def _draw_path(draw: ImageDraw.ImageDraw, pts: np.ndarray, ink, base: float, rng) -> None:
    widths = base * (0.6 + 0.8 * np.abs(np.sin(np.linspace(0, rng.uniform(3, 8), len(pts)))))
    for (x0, y0), (x1, y1), w in zip(pts[:-1], pts[1:], widths, strict=False):
        draw.line([(x0, y0), (x1, y1)], fill=(*ink, 255), width=max(1, int(round(w))))


def signature(rng, fonts: Fonts, target_w: int) -> Image.Image:
    """An RGBA signature roughly ``target_w`` pixels wide, transparent around the ink."""
    h = int(target_w * rng.uniform(0.28, 0.5))
    ink = INKS[rng.integers(len(INKS))]
    style = rng.random()
    name = font = None
    width = target_w
    if style < 0.6:  # a name in a handwriting font
        name = (f"{FIRST[rng.integers(len(FIRST))]} {LAST[rng.integers(len(LAST))]}" if rng.random() < 0.6
                else f"{FIRST[rng.integers(len(FIRST))][0]}. {LAST[rng.integers(len(LAST))]}")
        font = fonts.handwriting(rng, int(h * rng.uniform(0.6, 1.0)))
        width = max(width, int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(name, font=font)))
    canvas = Image.new("RGBA", (width + target_w, h * 3), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    ox, oy = target_w // 2, h
    if name:
        d.text((ox, oy), name, font=font, fill=(*ink, 255))
    if style >= 0.4:  # pen strokes, alone or over the name
        pts = _stroke_points(rng, int(target_w * rng.uniform(0.5, 1.0)), h) + (ox, oy)
        _draw_path(d, pts, ink, max(1.5, h * rng.uniform(0.02, 0.05)), rng)
    if rng.random() < 0.6:  # a flourish underneath
        bbox = canvas.getbbox() or (ox, oy, ox + target_w, oy + h)
        y = bbox[3] - rng.uniform(0, h * 0.2)
        pts = np.stack([np.linspace(bbox[0] - 10, bbox[2] + 10, 80),
                        y + np.sin(np.linspace(0, rng.uniform(1, 3) * math.pi, 80)) * h * 0.08], 1)
        _draw_path(d, pts, ink, max(1.2, h * 0.025), rng)
    canvas = canvas.rotate(float(rng.uniform(-14, 14)), resample=Image.BICUBIC, expand=True)
    canvas = canvas.crop(canvas.getbbox() or (0, 0, 1, 1))
    if canvas.width > target_w * 1.2:
        scale = target_w / canvas.width
        canvas = canvas.resize((target_w, max(1, int(canvas.height * scale))), Image.LANCZOS)
    return canvas


# ---- pages -------------------------------------------------------------------------------

def _paper(rng, w: int, h: int) -> Image.Image:
    tone = rng.uniform(225, 252)
    tint = rng.uniform(-6, 6, 3)
    base = np.clip(np.full((h, w, 3), tone) + tint + rng.normal(0, 2.5, (h, w, 3)), 0, 255)
    return Image.fromarray(base.astype(np.uint8))


def _text_lines(d: ImageDraw.ImageDraw, rng, fonts: Fonts, box, size: int) -> None:
    x0, y0, x1, y1 = box
    font = fonts.printed(rng, size)
    y = y0
    while y < y1 - size:
        words, line = int(rng.integers(4, 14)), []
        for _ in range(words):
            line.append(WORDS[rng.integers(len(WORDS))])
        text = " ".join(line).capitalize()
        d.text((x0, y), text, font=font, fill=tuple(int(v) for v in rng.integers(10, 60, 3)))
        y += int(size * rng.uniform(1.4, 1.9))
        if d.textlength(text, font=font) > x1 - x0:
            continue


def _stamp(d: ImageDraw.ImageDraw, rng, fonts: Fonts, cx: int, cy: int, r: int) -> None:
    color = [(160, 30, 40), (40, 60, 160), (90, 40, 140)][rng.integers(3)]
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=max(2, r // 15))
    d.ellipse((cx - r * 0.75, cy - r * 0.75, cx + r * 0.75, cy + r * 0.75), outline=color, width=max(1, r // 25))
    d.text((cx - r * 0.55, cy - r * 0.15), "APPROVED" if rng.random() < 0.5 else "RECEIVED",
           font=fonts.printed(rng, max(8, r // 4)), fill=color)


def _lookalikes(d: ImageDraw.ImageDraw, rng, fonts: Fonts, w: int, h: int) -> None:
    """Things a careless detector mistakes for signatures; never labelled."""
    for _ in range(int(rng.integers(0, 3))):
        kind = rng.random()
        x, y = int(rng.uniform(0, w * 0.7)), int(rng.uniform(0, h * 0.9))
        if kind < 0.35:  # a heading or greeting in a script font, printed
            d.text((x, y), ["Thank you", "With best wishes", "Welcome", "Certificate", "Invitation"][rng.integers(5)],
                   font=fonts.handwriting(rng, int(h * rng.uniform(0.03, 0.06))), fill=(30, 30, 30))
        elif kind < 0.6:
            _stamp(d, rng, fonts, x + 60, y + 60, int(min(w, h) * rng.uniform(0.05, 0.1)))
        elif kind < 0.8:  # a logo
            s = int(min(w, h) * rng.uniform(0.05, 0.1))
            d.rectangle((x, y, x + s, y + s), fill=tuple(int(v) for v in rng.integers(0, 200, 3)))
            d.ellipse((x + s // 4, y + s // 4, x + s * 3 // 4, y + s * 3 // 4), fill=(255, 255, 255))
        else:  # a ruled line, alone
            d.line((x, y, x + int(w * 0.3), y), fill=(60, 60, 60), width=2)


def page(rng, fonts: Fonts, size: int = 960) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """A page and the boxes of the signatures on it."""
    kind = rng.choice(["letter", "form", "cheque", "id", "plain", "crop"], p=[0.28, 0.24, 0.18, 0.1, 0.12, 0.08])
    if kind == "crop":  # a signature on its own, as a picture pasted into a document
        sig = signature(rng, fonts, int(size * rng.uniform(0.3, 0.6)))
        mx, my = int(sig.width * rng.uniform(0.03, 0.4)), int(sig.height * rng.uniform(0.05, 0.6))
        img = _paper(rng, sig.width + 2 * mx, sig.height + 2 * my) if rng.random() < 0.6 else \
            Image.new("RGB", (sig.width + 2 * mx, sig.height + 2 * my), (255, 255, 255))
        img.paste(sig, (mx, my), sig)
        return img, [(mx, my, mx + sig.width, my + sig.height)]
    if kind == "cheque":
        w, h = size, int(size * 0.45)
    elif kind == "id":
        w, h = size, int(size * 0.63)
    else:
        w, h = int(size * 0.72), size
    img = _paper(rng, w, h)
    d = ImageDraw.Draw(img)
    slots = []  # where signatures go: (x, y, width)
    pt = max(10, int(h * rng.uniform(0.014, 0.022)))
    if kind == "letter":
        _text_lines(d, rng, fonts, (int(w * 0.08), int(h * 0.1), int(w * 0.92), int(h * 0.65)), pt)
        sx, sy = int(w * rng.uniform(0.08, 0.55)), int(h * rng.uniform(0.7, 0.82))
        slots.append((sx, sy, int(w * rng.uniform(0.18, 0.32))))
        d.text((sx, sy + int(h * 0.09)), f"{FIRST[rng.integers(len(FIRST))]} {LAST[rng.integers(len(LAST))]}",
               font=fonts.printed(rng, pt), fill=(20, 20, 20))
    elif kind == "form":
        for i in range(int(rng.integers(5, 11))):
            y = int(h * (0.1 + i * 0.065))
            d.text((int(w * 0.08), y), WORDS[rng.integers(len(WORDS))].capitalize() + ":",
                   font=fonts.printed(rng, pt), fill=(20, 20, 20))
            d.line((int(w * 0.35), y + pt + 2, int(w * 0.9), y + pt + 2), fill=(90, 90, 90), width=1)
        for left in (0.06, 0.52)[: int(rng.integers(1, 3))]:  # one or two places to sign, side by side
            sx, sy = int(w * rng.uniform(left, left + 0.08)), int(h * rng.uniform(0.75, 0.88))
            d.line((sx, sy + int(h * 0.06), sx + int(w * 0.36), sy + int(h * 0.06)), fill=(60, 60, 60), width=2)
            d.text((sx, sy + int(h * 0.065)), "Signature", font=fonts.printed(rng, pt), fill=(40, 40, 40))
            slots.append((sx, sy - int(h * 0.01), int(w * rng.uniform(0.2, 0.34))))
    elif kind == "cheque":
        for i in range(0, w, 8):  # a security pattern
            d.line((i, 0, i - h, h), fill=(200, 215, 230), width=1)
        d.text((int(w * 0.05), int(h * 0.08)), "SPECIMEN BANK", font=fonts.printed(rng, int(h * 0.07)),
               fill=(20, 40, 90))
        for i, label in enumerate(["Pay", "Rupees", "A/c No."]):
            y = int(h * (0.3 + i * 0.16))
            d.text((int(w * 0.05), y), label, font=fonts.printed(rng, int(h * 0.05)), fill=(30, 30, 30))
            d.line((int(w * 0.18), y + int(h * 0.06), int(w * 0.7), y + int(h * 0.06)), fill=(80, 80, 80), width=1)
        slots.append((int(w * rng.uniform(0.62, 0.72)), int(h * rng.uniform(0.62, 0.7)),
                      int(w * rng.uniform(0.18, 0.26))))
        d.text((int(w * 0.05), int(h * 0.88)), "C123456C  A400002011A  000123C", font=fonts.printed(rng, int(h * 0.05)),
               fill=(20, 20, 20))
    elif kind == "id":
        d.rectangle((0, 0, w, int(h * 0.15)), fill=tuple(int(v) for v in rng.integers(80, 230, 3)))
        d.rectangle((int(w * 0.05), int(h * 0.22), int(w * 0.28), int(h * 0.78)),
                    fill=tuple(int(v) for v in rng.integers(120, 200, 3)))
        _text_lines(d, rng, fonts, (int(w * 0.33), int(h * 0.24), int(w * 0.95), int(h * 0.62)), int(h * 0.04))
        slots.append((int(w * rng.uniform(0.35, 0.55)), int(h * rng.uniform(0.68, 0.76)),
                      int(w * rng.uniform(0.2, 0.3))))
    else:
        if rng.random() < 0.5:
            _text_lines(d, rng, fonts, (int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.4)), pt)
        if rng.random() < 0.85:
            slots.append((int(w * rng.uniform(0.1, 0.6)), int(h * rng.uniform(0.45, 0.8)),
                          int(w * rng.uniform(0.25, 0.5))))
    _lookalikes(d, rng, fonts, w, h)
    if rng.random() < 0.3 and slots:  # a stamp overlapping the signature, as officials do
        sx, sy, sw = slots[0]
        _stamp(d, rng, fonts, sx + sw // 2, sy + sw // 5, int(sw * 0.35))
    if rng.random() < 0.12:  # unsigned: an empty place to sign is a useful negative
        slots = []
    boxes = []
    for sx, sy, sw in slots:
        sig = signature(rng, fonts, max(40, sw))
        if sig.width >= w or sig.height >= h:
            sig.thumbnail((int(w * 0.6), int(h * 0.3)))
        x = int(np.clip(sx, 0, w - sig.width - 1))
        y = int(np.clip(sy - sig.height * rng.uniform(0.3, 0.7), 0, h - sig.height - 1))
        img.paste(sig, (x, y), sig)
        boxes.append((x, y, x + sig.width, y + sig.height))
    return img, boxes


# ---- scanning and photographing ------------------------------------------------------------

def capture(rng, img: Image.Image, boxes, out: int = 640):
    """Scan or photograph the page: perspective, rotation, light, blur, noise, JPEG. Boxes follow."""
    import cv2

    arr = np.asarray(img)
    h, w = arr.shape[:2]
    digital = rng.random() < 0.3  # a rendered PDF page or a pasted picture: no camera, no scanner bed
    pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    j = 0 if digital else rng.uniform(0, 0.06 if rng.random() < 0.5 else 0.015) * min(w, h)
    dst = (pts + rng.uniform(-j, j, pts.shape)).astype(np.float32)
    ang = 0 if digital else math.radians(rng.uniform(-4, 4))
    c, s = math.cos(ang), math.sin(ang)
    dst = (dst - [w / 2, h / 2]) @ np.array([[c, -s], [s, c]], np.float32) + [w / 2, h / 2]
    margin = 0 if digital else rng.uniform(0.02, 0.12) * max(w, h)
    dst = dst - dst.min(0) + margin
    W, H = (dst.max(0) + margin).astype(int)  # noqa: N806
    m = cv2.getPerspectiveTransform(pts, dst.astype(np.float32))
    bg = tuple(int(v) for v in rng.integers(40, 200, 3)) if rng.random() < 0.5 else (235, 235, 235)
    warped = cv2.warpPerspective(arr, m, (int(W), int(H)), borderValue=bg)
    new_boxes = []
    for x0, y0, x1, y1 in boxes:
        corners = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], np.float32)
        t = cv2.perspectiveTransform(corners, m)[0]
        new_boxes.append((*t.min(0), *t.max(0)))
    if not digital and rng.random() < 0.5:  # uneven light, as from a phone camera
        yy, xx = np.mgrid[0:warped.shape[0], 0:warped.shape[1]]
        grad = 1 - rng.uniform(0, 0.35) * (xx / warped.shape[1] if rng.random() < 0.5 else yy / warped.shape[0])
        warped = np.clip(warped * grad[..., None], 0, 255).astype(np.uint8)
    pil = Image.fromarray(warped)
    if rng.random() < 0.4:
        pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.25:
        pil = pil.convert("L").convert("RGB")
    scale = out / max(pil.size)
    pil = pil.resize((max(1, int(pil.width * scale)), max(1, int(pil.height * scale))), Image.LANCZOS)
    noisy = np.clip(np.asarray(pil, np.float32) + rng.normal(0, rng.uniform(0, 6), (pil.height, pil.width, 3)), 0, 255)
    buf = io.BytesIO()
    Image.fromarray(noisy.astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(45, 95)))
    final = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return final, [tuple(v * scale for v in b) for b in new_boxes]


_FONTS: Fonts | None = None


def _init(cache: Path) -> None:
    global _FONTS
    _FONTS = Fonts(cache)


def _one(job: tuple[Path, str, int, int]) -> None:
    root, split, i, seed = job
    rng = np.random.default_rng([seed, 0 if split == "train" else 1, i])
    img, boxes = page(rng, _FONTS)
    img, boxes = capture(rng, img, boxes)
    w, h = img.size
    img.save(root / "images" / split / f"{i:06d}.jpg", quality=92)
    lines = []
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 > 4 and y1 - y0 > 4:
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            lines.append(f"0 {cx:.6f} {cy:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    (root / "labels" / split / f"{i:06d}.txt").write_text("\n".join(lines))


def write_dataset(root: Path, n_train: int = 6000, n_val: int = 600, seed: int = 0, fonts_cache: Path | None = None,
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
    data.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: signature\n")
    return data

"""Find what to redact in an image: faces, number plates, QR codes and text.

Detect small, edit big: detectors run on a reduced copy of the displayed image;
their boxes are scaled back to full resolution, then mapped to the stored
orientation before anything is edited.

Text is read with RapidOCR and passed to the same recognisers that handle
documents, so an Aadhaar number in a photo is validated exactly like one in a PDF.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from unleak.core.contracts import Box, EntityType, ImageMode
from unleak.core.pii.recognisers import find_all
from unleak.formats.image import models

DETECT_MAX_SIDE = 1280
OCR_MAX_SIDE = 1280


@dataclass
class Found:
    entity: EntityType
    box: Box  # full-resolution displayed coordinates
    confidence: float
    detector: str
    preview: str = ""
    secret: str | None = None  # recognised text, kept in memory for Verify only


def scaled(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    import cv2

    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def _box(x0, y0, x1, y1, s: float, pad: float, w: int, h: int) -> Box:
    x0, y0, x1, y1 = x0 / s, y0 / s, x1 / s, y1 / s
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return Box(x0=max(0.0, x0 - px), y0=max(0.0, y0 - py), x1=min(float(w), x1 + px), y1=min(float(h), y1 + py))


_pool = None


def run_all(**jobs):
    """Run detectors side by side; ONNX Runtime releases the GIL while it works."""
    global _pool
    from concurrent.futures import ThreadPoolExecutor

    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="unleak-detect")
    futures = {name: _pool.submit(fn) for name, fn in jobs.items()}
    return {name: f.result() for name, f in futures.items()}


# ---- faces --------------------------------------------------------------------

def _yunet():
    import cv2

    path = models.ensure("yunet")
    return cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.6, 0.3, 5000)


def faces(img: np.ndarray, min_score: float = 0.6) -> list[Found]:
    import cv2

    small, s = scaled(img, DETECT_MAX_SIDE)
    det = models.get("yunet", _yunet)
    h, w = small.shape[:2]
    with models._lock:  # one detector object per process; it is not re-entrant
        det.setInputSize((w, h))
        det.setScoreThreshold(min_score)
        _, out = det.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    found = []
    H, W = img.shape[:2]  # noqa: N806
    for row in out if out is not None else []:
        x, y, bw, bh, score = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[14])
        found.append(Found(EntityType.FACE, _box(x, y, x + bw, y + bh, s, 0.2, W, H),
                           round(score, 3), "yunet", "face"))
    return found


# ---- number plates --------------------------------------------------------------

def _plates():
    from open_image_models import create_detector

    path = models.ensure("plates")
    return create_detector(str(path), backend="yolo_v9", class_labels=["License Plate"], conf_thresh=0.35)


def plates(img: np.ndarray) -> list[Found]:
    """Plates the open model finds, and those Unleak's own model finds (``plate_model``,
    trained on Indian plates; when installed). Boxes the two share become one."""
    from unleak.formats.image import plate_model

    found = _open_plates(img)
    for own in plate_model.plates(img):
        same = next((i for i, f in enumerate(found)
                     if f.box.overlap_ratio(own.box) > 0.5 or own.box.overlap_ratio(f.box) > 0.5), None)
        if same is None:
            found.append(own)
            continue
        f = found[same]
        box = Box(x0=min(f.box.x0, own.box.x0), y0=min(f.box.y0, own.box.y0),
                  x1=max(f.box.x1, own.box.x1), y1=max(f.box.y1, own.box.y1))
        found[same] = Found(EntityType.PLATE, box, max(f.confidence, own.confidence),
                            f"{f.detector}+{own.detector}", "plate")
    return found


def _open_plates(img: np.ndarray) -> list[Found]:
    import cv2

    det = models.get("plates", _plates)
    small, s = scaled(img, DETECT_MAX_SIDE)
    with models._lock:
        results = det.predict(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    H, W = img.shape[:2]  # noqa: N806
    out = []
    for r in results or []:
        b = r.bounding_box
        out.append(Found(EntityType.PLATE, _box(b.x1, b.y1, b.x2, b.y2, s, 0.12, W, H),
                         round(float(r.confidence), 3), "open-image-models", "plate"))
    return out


# ---- QR codes -----------------------------------------------------------------

def qr_codes(img: np.ndarray) -> list[Found]:
    """QR codes carry data: a UPI ID, or the Aadhaar secure QR (name, address, photo)."""
    import cv2

    small, s = scaled(img, DETECT_MAX_SIDE)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    H, W = img.shape[:2]  # noqa: N806
    out = []
    try:
        ok, points = cv2.QRCodeDetector().detectMulti(gray)
    except cv2.error:
        ok, points = False, None
    if ok and points is not None:
        for quad in points:
            xs, ys = quad[:, 0], quad[:, 1]
            out.append(Found(EntityType.QR_CODE, _box(xs.min(), ys.min(), xs.max(), ys.max(), s, 0.08, W, H),
                             0.9, "opencv-qr", "qr code"))
    return out


# ---- text ---------------------------------------------------------------------

@dataclass
class Piece:
    start: int
    end: int
    box: Box  # full-resolution displayed coordinates


@dataclass
class Row:
    text: str
    pieces: list[Piece] = field(default_factory=list)

    @property
    def box(self) -> Box:
        return Box(x0=min(p.box.x0 for p in self.pieces), y0=min(p.box.y0 for p in self.pieces),
                   x1=max(p.box.x1 for p in self.pieces), y1=max(p.box.y1 for p in self.pieces))

    def span_box(self, start: int, end: int) -> Box:
        """Box for characters ``start:end``, assuming even character widths within a piece,
        widened by one character either side because that assumption is approximate."""
        boxes = []
        for p in self.pieces:
            lo, hi = max(start, p.start), min(end, p.end)
            if lo >= hi:
                continue
            n = max(p.end - p.start, 1)
            cw = p.box.width / n
            x0 = p.box.x0 + (lo - p.start) * cw - cw
            x1 = p.box.x0 + (hi - p.start) * cw + cw
            boxes.append(Box(x0=max(p.box.x0 - cw, x0), y0=p.box.y0, x1=min(p.box.x1 + cw, x1), y1=p.box.y1))
        if not boxes:
            return self.box
        pad = (boxes[0].y1 - boxes[0].y0) * 0.15
        return Box(x0=min(b.x0 for b in boxes), y0=min(b.y0 for b in boxes) - pad,
                   x1=max(b.x1 for b in boxes), y1=max(b.y1 for b in boxes) + pad)


def _ocr():
    from rapidocr_onnxruntime import RapidOCR

    # "max" caps the long side; the default ("min", 736) upscales wide images.
    return RapidOCR(det_model_path="", det_limit_side_len=OCR_MAX_SIDE, det_limit_type="max")


def ocr_rows(img: np.ndarray) -> list[Row]:
    """OCR, then join segments that sit on the same line, so a phone number split
    into two segments ("+91 98765" and "43210") is read as one."""
    small, s = scaled(img, OCR_MAX_SIDE)
    engine = models.get("ocr", _ocr)
    result, _ = engine(small)
    segs = []
    for quad, text, score in result or []:
        if float(score) < 0.4 or not text.strip():
            continue
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        segs.append((Box(x0=min(xs) / s, y0=min(ys) / s, x1=max(xs) / s, y1=max(ys) / s), text.strip()))
    segs.sort(key=lambda t: (t[0].y0 + t[0].y1) / 2)
    lines: list[list[tuple[Box, str]]] = []
    for box, text in segs:
        cy, hgt = (box.y0 + box.y1) / 2, box.height
        for line in lines:
            lb = line[-1][0]
            same_band = abs((lb.y0 + lb.y1) / 2 - cy) < 0.5 * max(hgt, lb.height)
            near = min(abs(box.x0 - b.x1) for b, _ in line) < 2.5 * max(hgt, lb.height) or any(
                b.x0 <= box.x1 and box.x0 <= b.x1 for b, _ in line)
            if same_band and near:
                line.append((box, text))
                break
        else:
            lines.append([(box, text)])
    rows = []
    for line in lines:
        line.sort(key=lambda t: t[0].x0)
        row = Row("")
        for box, text in line:
            if row.text:
                row.text += " "
            row.pieces.append(Piece(len(row.text), len(row.text) + len(text), box))
            row.text += text
        rows.append(row)
    return rows


# Characters OCR commonly confuses inside identifiers.
_OCR_FIX = str.maketrans({"l": "I", "|": "I"})


def _snap_to_gap(img: np.ndarray, row_box: Box, x_est: float, char_w: float) -> float:
    """Move an estimated cut between characters to the middle of the nearest blank
    gap in the pixels, so a partial mask neither clips a kept digit nor leaves a
    sliver of a hidden one."""
    y0, y1 = int(max(0, row_box.y0)), int(min(img.shape[0], row_box.y1))
    lo = int(max(0, x_est - 1.6 * char_w))
    hi = int(min(img.shape[1], x_est + 1.2 * char_w))
    if y1 - y0 < 4 or hi - lo < 4:
        return x_est
    gray = img[y0:y1, lo:hi].mean(axis=2) if img.ndim == 3 else img[y0:y1, lo:hi].astype(float)
    background = np.median(gray)
    ink = (np.abs(gray - background) > 40).any(axis=0)
    best, run_start, best_mid = 0, None, None
    for i, has_ink in enumerate(list(ink) + [True]):
        if not has_ink and run_start is None:
            run_start = i
        elif has_ink and run_start is not None:
            if i - run_start > best:
                best, best_mid = i - run_start, lo + (run_start + i) / 2
            run_start = None
    return best_mid if best_mid is not None and best >= 2 else x_est


def text_pii(rows: list[Row], entities=None, partial_aadhaar: bool = False,
             img: np.ndarray | None = None) -> list[Found]:
    out = []
    for row in rows:
        for text in {row.text, row.text.translate(_OCR_FIX)}:
            for m in find_all(text, entities):
                value = text[m.start:m.end]
                start, end = m.start, m.end
                box = row.span_box(start, end)
                if partial_aadhaar and m.entity is EntityType.AADHAAR:
                    # Cover everything up to the last four digits, cut at the gap before them.
                    digits = [i for i, c in enumerate(value) if c.isdigit()]
                    keep_from = m.start + digits[-4]
                    piece = next((p for p in row.pieces if p.start <= keep_from < p.end), row.pieces[-1])
                    cw = piece.box.width / max(piece.end - piece.start, 1)
                    x_est = piece.box.x0 + (keep_from - piece.start) * cw
                    cut = _snap_to_gap(img, piece.box, x_est, cw) if img is not None else x_est - cw * 0.5
                    box = Box(x0=box.x0, y0=box.y0, x1=max(box.x0 + 1, cut), y1=box.y1)
                if any(f.box.overlap_ratio(box) > 0.8 and f.entity is m.entity for f in out):
                    continue
                keep = 4 if m.entity in (EntityType.AADHAAR, EntityType.CARD) else 0
                preview = ("•" * max(3, len(value) - keep)) + (value[-keep:] if keep else "")
                out.append(Found(m.entity, box, round(m.confidence, 3), f"ocr+{m.detector}", preview, value))
    if entities is None or EntityType.VEHICLE in entities:
        out += _two_line_plates(rows, out)
    return out


def _two_line_plates(rows: list[Row], found: list[Found]) -> list[Found]:
    """Two-wheelers (and some cars' rear plates) carry the registration on two lines,
    "MH 12" over "AB 1234": OCR reads two rows, and neither alone is a vehicle number.
    A short row read together with the one just below it, of about its height and
    overlapping it across, is checked as one; the box covers both."""
    out = []
    short = [r for r in rows if len(r.text.replace(" ", "")) <= 8]
    for a in short:
        for b in short:
            if b is a:
                continue
            ha, hb = a.box.height, b.box.height
            gap = b.box.y0 - a.box.y1
            across = min(a.box.x1, b.box.x1) - max(a.box.x0, b.box.x0)
            if not (-0.2 * ha <= gap <= 0.9 * ha and 0.5 <= hb / max(ha, 1e-6) <= 2.0
                    and across >= 0.4 * min(a.box.width, b.box.width)):
                continue
            joined = f"{a.text} {b.text}"
            for text in {joined, joined.translate(_OCR_FIX)}:
                for m in find_all(text, (EntityType.VEHICLE,)):
                    if m.start >= len(a.text) or m.end <= len(a.text) + 1:
                        continue  # within one row: already found there
                    box = Box(x0=min(a.box.x0, b.box.x0), y0=a.box.y0, x1=max(a.box.x1, b.box.x1), y1=b.box.y1)
                    if any(f.box.overlap_ratio(box) > 0.8 for f in found + out):
                        continue
                    value = text[m.start:m.end]
                    out.append(Found(EntityType.VEHICLE, box, round(m.confidence, 3), f"ocr+{m.detector}",
                                     "•" * max(3, len(value)), value))
    return out


# ---- screenshots ----------------------------------------------------------------

_TIME = re.compile(r"\b([01]?\d|2[0-3]) ?[:.] ?[0-5]\d\b")  # OCR often adds a space
_UI_WORDS = {"chats", "calls", "status", "updates", "search", "back", "online", "typing...", "today",
             "yesterday", "pay", "paid", "send", "request", "home", "history", "contacts", "settings"}


def classify(rows: list[Row], img: np.ndarray, camera_exif: bool) -> ImageMode:
    """Photo, screenshot or ID copy, from what the image contains."""
    joined = " ".join(r.text.lower() for r in rows)
    id_cues = sum(cue in joined for cue in (
        "government of india", "आधार", "aadhaar", "income tax department", "permanent account number",
        "driving licence", "election commission", "republic of india", "unique identification",
        "dob", "date of birth", "year of birth"))
    if id_cues >= 2:
        return ImageMode.ID_COPY
    h, w = img.shape[:2]
    top = [r for r in rows if r.box.y1 < h * 0.06]
    if not camera_exif and h > w and any(_TIME.search(r.text) for r in top):
        return ImageMode.SCREENSHOT
    return ImageMode.PHOTO


def screenshot_regions(img: np.ndarray, rows: list[Row]) -> list[Found]:
    """Status bar, the chat or payment header (contact name and avatar), and
    avatar circles beside messages."""
    import cv2

    h, w = img.shape[:2]
    out: list[Found] = []
    top_rows = [r for r in rows if r.box.y1 < h * 0.06]
    bar_bottom = max((r.box.y1 for r in top_rows), default=h * 0.035) + h * 0.005
    out.append(Found(EntityType.STATUS_BAR, Box(x0=0, y0=0, x1=float(w), y1=min(bar_bottom, h * 0.07)),
                     0.9, "screenshot", "status bar"))
    header_bottom = h * 0.13
    for r in rows:
        if r.box.y0 >= bar_bottom and r.box.y1 <= header_bottom:
            words = r.text.lower().strip()
            if words and words not in _UI_WORDS and not _TIME.fullmatch(words):
                out.append(Found(EntityType.PERSON, r.box.expanded(r.box.height * 0.2), 0.7,
                                 "screenshot-header", "contact name", r.text))
    # Round avatars: in the header, and down the left edge beside messages.
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    small, s = scaled(gray, 900)
    sh, sw = small.shape[:2]
    circles = cv2.HoughCircles(cv2.medianBlur(small, 5), cv2.HOUGH_GRADIENT, dp=1.2, minDist=sw * 0.06,
                               param1=120, param2=38, minRadius=int(sw * 0.025), maxRadius=int(sw * 0.075))
    for cx, cy, rad in (circles[0] if circles is not None else []):
        in_header = bar_bottom * s <= cy <= header_bottom * s
        left_edge = cx < sw * 0.2
        if in_header or left_edge:
            out.append(Found(EntityType.AVATAR, _box(cx - rad, cy - rad, cx + rad, cy + rad, s, 0.1, w, h),
                             0.6, "screenshot-avatar", "avatar"))
    return out


# ---- ID copies -------------------------------------------------------------------

def card_type(rows: list[Row]) -> str:
    joined = " ".join(r.text.lower() for r in rows)
    if "aadhaar" in joined or "आधार" in joined or "unique identification" in joined:
        return "aadhaar"
    if "income tax" in joined or "permanent account number" in joined:
        return "pan"
    if "driving licence" in joined or "driving license" in joined:
        return "driving_licence"
    if "election commission" in joined or "epic" in joined:
        return "voter_id"
    if "p<ind" in joined.replace(" ", "") or "republic of india" in joined:
        return "passport"
    return "unknown"

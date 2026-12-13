"""Scanned pages: pages whose content is a picture of paper.

Their text is pixels, so the text layer is empty (or an OCR layer that may not
match). Each such page is rendered and read with the same OCR, face and QR
detectors that handle photos; matches are mapped back to PDF coordinates, and
redaction deletes the image pixels under them (and any text layer there).

Detection runs on the page as displayed; boxes are mapped through the page's
derotation matrix, because PyMuPDF places redactions in unrotated coordinates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pymupdf

from unleak.core.contracts import Box, EntityType

COVERAGE = 0.5  # a page is a scan when images cover at least half of it
RENDER_LONG_SIDE = 2000  # OCR reads a downscaled copy of this (sharper than rendering small)
PART = "scan"


def part_name(page_number: int) -> str:
    return f"{PART}:{page_number}"


def is_scanned(page: pymupdf.Page) -> bool:
    """Images cover most of the page. Overlapping images are counted once, on a coarse grid."""
    area = page.rect.width * page.rect.height
    if area <= 0:
        return False
    rects = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if not r.is_empty:
            rects.append(r)
    if not rects:
        return False
    grid = np.zeros((50, 50), bool)
    sx, sy = 50 / page.rect.width, 50 / page.rect.height
    for r in rects:
        x0, y0 = int((r.x0 - page.rect.x0) * sx), int((r.y0 - page.rect.y0) * sy)
        x1, y1 = int(np.ceil((r.x1 - page.rect.x0) * sx)), int(np.ceil((r.y1 - page.rect.y0) * sy))
        grid[y0:y1, x0:x1] = True
    return grid.mean() >= COVERAGE


MIN_PICTURE_FRACTION = 0.015  # of the page: smaller pictures (logos, icons) are not read
MIN_PICTURE_SIDE = 40.0  # points


def pictures(page: pymupdf.Page) -> list[Box]:
    """Pictures on a page that is not a scan, big enough to hold an ID, a face or a
    screenshot: a photo of an Aadhaar card pasted into a typed letter."""
    area = page.rect.width * page.rect.height
    out = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if r.is_empty or min(r.width, r.height) < MIN_PICTURE_SIDE or r.width * r.height < MIN_PICTURE_FRACTION * area:
            continue
        out.append(Box(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1))
    return out


def _inside(box: Box, areas: list[Box]) -> bool:
    return any(box.overlap_ratio(a) > 0.5 for a in areas)


@dataclass
class Rendered:
    img: np.ndarray  # RGB, as displayed (rotation applied)
    zoom: float
    derotate: pymupdf.Matrix
    origin: tuple[float, float] = (0.0, 0.0)  # top-left of a clipped render, in page coordinates

    def to_pdf(self, box: Box) -> Box:
        ox, oy = self.origin
        r = pymupdf.Rect(ox + box.x0 / self.zoom, oy + box.y0 / self.zoom,
                         ox + box.x1 / self.zoom, oy + box.y1 / self.zoom)
        r = r * self.derotate
        return Box(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1)


def render(page: pymupdf.Page, long_side: int = RENDER_LONG_SIDE) -> Rendered:
    zoom = long_side / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).copy()
    return Rendered(img, zoom, page.derotation_matrix)


def render_area(page: pymupdf.Page, area: Box, long_side: int = 1280) -> Rendered:
    """One picture on an unrotated page, at up to the size the detectors read, so a
    small pasted picture is not shrunk away with the rest of the page."""
    clip = pymupdf.Rect(area.x0, area.y0, area.x1, area.y1)
    zoom = min(8.0, max(1.0, long_side / max(clip.width, clip.height)))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).copy()
    return Rendered(img, zoom, pymupdf.Identity, (clip.x0, clip.y0))


@dataclass
class ScanHit:
    entity: EntityType
    box: Box  # PDF coordinates, unrotated
    confidence: float
    detector: str
    preview: str
    secret: str | None


@dataclass
class ScanRead:
    hits: list[ScanHit]
    text: str  # everything OCR saw, compacted: for finding known values and checking OCR layers


def available() -> bool:
    try:
        import cv2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


_WORD = re.compile(r"[0-9a-z]+")


def norm_words(text: str) -> set[str]:
    """Lower-case alphanumeric runs of three or more, with the letters OCR confuses
    with digits folded together."""
    folded = text.lower().translate(str.maketrans({"l": "1", "i": "1", "|": "1", "o": "0"}))
    return {w for w in _WORD.findall(folded) if len(w) >= 3}


def compact(text: str) -> str:
    """For comparing a known value with OCR output: alphanumerics only, with the same folding."""
    folded = text.lower().translate(str.maketrans({"l": "1", "i": "1", "|": "1", "o": "0"}))
    return "".join(_WORD.findall(folded))


def read(page: pymupdf.Page, entities=None, partial_aadhaar: bool = False, visual: bool = True,
         within: list[Box] | None = None) -> ScanRead:
    """OCR the page and find identifiers, faces, QR codes and signatures on it. With ``within``,
    only what lies inside those areas (the pictures on a typed page) counts: the
    typed text is handled by the text layer."""
    if within is not None and page.rotation == 0:
        renders = [render_area(page, a) for a in within]
    else:
        renders = [render(page)]
    hits, texts = [], []
    for rendered in renders:
        found, rows = _detect(rendered.img, entities, partial_aadhaar, visual)
        hits += [ScanHit(f.entity, rendered.to_pdf(f.box), f.confidence, f.detector, f.preview, f.secret)
                 for f in found]
        texts.append(" ".join(r.text for r in rows))
    if within is not None:
        hits = [h for h in hits if _inside(h.box, within)]
    return ScanRead(hits, compact(" ".join(texts)))


def signature_note() -> str | None:
    """Why signatures were not looked for, if they were not (call only when OCR is available)."""
    from unleak.formats.image import signature

    return None if signature.available() else signature.NOT_CHECKED


def _detect(img: np.ndarray, entities, partial_aadhaar: bool, visual: bool):
    from unleak.formats.image import detect as D  # noqa: N812
    from unleak.formats.image import signature

    jobs = {"rows": lambda: D.ocr_rows(img)}
    if visual:
        jobs["qr"] = lambda: D.qr_codes(img)
        jobs["faces"] = lambda: D.faces(img)
        jobs["signatures"] = lambda: signature.signatures(img)
    res = D.run_all(**jobs)
    found = D.text_pii(res["rows"], entities, partial_aadhaar, img)
    found += res.get("qr", []) + res.get("faces", []) + (res.get("signatures") or [])
    return [f for f in found if entities is None or f.entity in entities], res["rows"]

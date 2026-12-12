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


@dataclass
class Rendered:
    img: np.ndarray  # RGB, as displayed (rotation applied)
    zoom: float
    derotate: pymupdf.Matrix

    def to_pdf(self, box: Box) -> Box:
        r = pymupdf.Rect(box.x0 / self.zoom, box.y0 / self.zoom, box.x1 / self.zoom, box.y1 / self.zoom)
        r = r * self.derotate
        return Box(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1)


def render(page: pymupdf.Page, long_side: int = RENDER_LONG_SIDE) -> Rendered:
    zoom = long_side / max(page.rect.width, page.rect.height)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3).copy()
    return Rendered(img, zoom, page.derotation_matrix)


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


def read(page: pymupdf.Page, entities=None, partial_aadhaar: bool = False, visual: bool = True) -> ScanRead:
    """OCR the page and find identifiers, faces and QR codes on it."""
    from unleak.formats.image import detect as D  # noqa: N812

    rendered = render(page)
    img = rendered.img
    jobs = {"rows": lambda: D.ocr_rows(img)}
    if visual:
        jobs["qr"] = lambda: D.qr_codes(img)
        jobs["faces"] = lambda: D.faces(img)
    res = D.run_all(**jobs)
    found = D.text_pii(res["rows"], entities, partial_aadhaar, img)
    found += res.get("qr", []) + res.get("faces", [])
    hits = [ScanHit(f.entity, rendered.to_pdf(f.box), f.confidence, f.detector, f.preview, f.secret)
            for f in found if entities is None or f.entity in entities]
    return ScanRead(hits, compact(" ".join(r.text for r in res["rows"])))

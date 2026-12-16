"""Image adapter: JPEG, PNG, WebP, TIFF and HEIC.

Detect: OCR text through the document recognisers, faces, number plates and QR
codes, plus screenshot and ID-copy rules. Apply: solid fill (blur only for
faces, on request), block-level JPEG editing, lossless writes for other formats,
metadata stripped except colour profile and orientation. Verify: decode the
output with a different decoder (OpenCV), run detection again, look for every
original value in the recognised text and inspect what metadata remains.
"""

from __future__ import annotations

import io
import re
from datetime import date

import numpy as np
from PIL import Image

from unleak.core.contracts import (
    Box,
    Detection,
    Edit,
    EditAction,
    EntityType,
    FileKind,
    Finding,
    FindingType,
    ImageMode,
    JobOptions,
    Location,
    Plan,
    QualityReport,
    RedactStyle,
    Severity,
    VerifyReport,
)
from unleak.core.sniff import sniff
from unleak.formats.base import DetectResult, register
from unleak.formats.image import detect as D  # noqa: N812
from unleak.formats.image import jpeg, paint, signature, tiff_pages
from unleak.formats.image.raster import (
    Raster,
    check_size,
    decode,
    display_to_stored,
    encode,
    to_display_rgb8,
)

PART = "image"
_CAMERA_TAGS = {0x010F: "camera make", 0x0110: "camera model", 0xA431: "body serial number",
                0xA435: "lens serial number", 0xA430: "camera owner", 0x013B: "artist",
                0x0131: "software", 0x9003: "time taken", 0x0132: "date"}


# Baseline TIFF tags that describe the pixels themselves, not the photo or its owner.
_TIFF_STRUCTURE = {254, 255, 256, 257, 258, 259, 262, 266, 273, 277, 278, 279, 282, 283, 284, 296,
                   317, 320, 322, 323, 324, 325, 338, 339, 340, 341, 530, 531, 532, 34675}


def box_token(box: Box) -> str:
    return f"box:{box.x0:.0f},{box.y0:.0f},{box.x1:.0f},{box.y1:.0f}"


def _camera_exif(data: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(data)) as im:
            exif = im.getexif()
            return bool(exif.get(0x010F) or exif.get(0x0110) or exif.get_ifd(0x8769))
    except Exception:  # noqa: BLE001
        return False


def _relabel(item, part: str):
    return item.model_copy(update={"location": item.location.model_copy(update={"part": part})})


def _multi_page(data: bytes) -> bool:
    try:
        return sniff(data) is FileKind.TIFF and tiff_pages.count(data) > 1
    except Exception:  # noqa: BLE001
        return False


class ImageAdapter:
    def __init__(self, kind: FileKind):
        self.kind = kind

    def work_units(self, data: bytes) -> int:
        return tiff_pages.count(data) if self.kind is FileKind.TIFF else 1

    # ---- multi-page TIFF: every page as an image of its own -------------------------------

    def _detect_pages(self, data: bytes, options: JobOptions) -> DetectResult:
        page_adapter = ImageAdapter(FileKind.TIFF)
        detections, secrets, extra, kept, notes = [], [], [], [], []
        pages = tiff_pages.split(data)
        for i, page in enumerate(pages):
            found = page_adapter.detect(page, options)
            detections += [_relabel(d, tiff_pages.part(i)) for d in found.detections]
            extra += [_relabel(e, tiff_pages.part(i)) for e in found.extra_edits]
            secrets += found.secrets
            kept += found.kept
            notes += [n for n in found.notes if n not in notes]
        notes.append(f"{len(pages)} pages read one by one")
        return DetectResult(detections, secrets, extra_edits=extra, kept=kept, notes=notes)

    def _page_plans(self, plan: Plan, n: int) -> list[Plan]:
        plans = [[] for _ in range(n)]
        for e in plan.edits:
            i = tiff_pages.index(e.location.part)
            if i is not None and 0 <= i < n:
                plans[i].append(_relabel(e, PART))
        return [Plan(kind=FileKind.TIFF, edits=tuple(p), strip_metadata=plan.strip_metadata) for p in plans]

    def _apply_pages(self, data: bytes, plan: Plan) -> bytes:
        page_adapter = ImageAdapter(FileKind.TIFF)
        pages = tiff_pages.split(data)
        plans = self._page_plans(plan, len(pages))
        return tiff_pages.join([page_adapter.apply(page, p) if p.edits else page
                                for page, p in zip(pages, plans, strict=True)])

    def _verify_pages(self, data: bytes, secrets: list[str]) -> VerifyReport:
        page_adapter = ImageAdapter(FileKind.TIFF)
        findings = [f for f in metadata_findings(data, FileKind.TIFF)]
        for i, page in enumerate(tiff_pages.split(data)):
            report = page_adapter.verify(page, secrets)
            findings += [_relabel(f, tiff_pages.part(i)) for f in report.findings
                         if f.type is not FindingType.METADATA]
        return VerifyReport(kind=FileKind.TIFF, findings=tuple(findings), parser="opencv+rapidocr (per page)")

    def _quality_pages(self, original: bytes, output: bytes, plan: Plan) -> QualityReport:
        page_adapter = ImageAdapter(FileKind.TIFF)
        before, after = tiff_pages.split(original), tiff_pages.split(output)
        if len(before) != len(after):
            return QualityReport(untouched_identical=False, notes=(f"{len(before)} pages became {len(after)}",))
        reports = [page_adapter.quality(a, b, p)
                   for a, b, p in zip(before, after, self._page_plans(plan, len(before)), strict=True)]
        same = all(r.untouched_identical for r in reports)
        return QualityReport(untouched_identical=same,
                             notes=(f"{len(before)} pages; untouched pixels {'identical' if same else 'differ'}",))

    # ---- detect -----------------------------------------------------------------

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        if _multi_page(data):
            return self._detect_pages(data, options)
        r = decode(data, self.kind)
        img = to_display_rgb8(r)
        sw, sh = r.size

        def stored(box: Box) -> Box:
            return display_to_stored(box, r.orientation, sw, sh)

        mode = options.image_mode
        want_plates = mode in (ImageMode.AUTO, ImageMode.PHOTO)
        res = D.run_all(rows=lambda: D.ocr_rows(img), qr=lambda: D.qr_codes(img),
                        faces=lambda: D.faces(img), signatures=lambda: signature.signatures(img),
                        plates=(lambda: D.plates(img)) if want_plates else (lambda: []))
        rows = res["rows"]
        if mode is ImageMode.AUTO:
            mode = D.classify(rows, img, _camera_exif(data))
            if mode is ImageMode.ID_COPY:
                # Auto never weakens redaction: an ID found by chance is fully
                # redacted, face included. ID copy mode is an explicit choice.
                mode = ImageMode.PHOTO
        partial = options.partial_aadhaar or mode is ImageMode.ID_COPY

        found: list[D.Found] = D.text_pii(rows, options.entities, partial, img)
        found += res["qr"] + (res["signatures"] or [])
        face_hits = res["faces"]
        kept: list[str] = []
        extra: list[Edit] = []
        if mode is ImageMode.ID_COPY:
            # The holder's photo stays (the recipient needs it) under the stamp.
            kept += [box_token(stored(f.box)) for f in face_hits]
            H, W = img.shape[:2]  # noqa: N806
            zones = []
            for f in face_hits:  # the photo: the face box grown to roughly the printed photo
                b = f.box
                gx, gy = b.width * 0.45, b.height * 0.35
                zones.append(Box(x0=max(0, b.x0 - gx), y0=max(0, b.y0 - gy),
                                 x1=min(W, b.x1 + gx), y1=min(H, b.y1 + gy)))
            for f in found:  # the number line, masked part and kept digits together
                if f.entity is EntityType.AADHAAR:
                    row = next((r for r in rows if r.box.overlap_ratio(f.box) > 0 or f.box.overlap_ratio(r.box) > 0),
                               None)
                    b = row.box if row else f.box
                    zones.append(Box(x0=max(0, b.x0 - b.height), y0=max(0, b.y0 - b.height * 0.8),
                                     x1=min(W, b.x1 + b.height), y1=min(H, b.y1 + b.height * 0.8)))
            if not zones:
                zones = [Box(x0=0, y0=0, x1=float(W), y1=float(H))]
            text = f"{options.stamp or 'Copy for stated purpose only'} · {date.today():%d %b %Y}"
            for zone in zones:
                extra.append(Edit(action=EditAction.STAMP, location=Location(part=PART, box=stored(zone)),
                                  replacement=text, reason=f"purpose stamp ({D.card_type(rows)})"))
        else:
            found += face_hits
        if mode is ImageMode.PHOTO:
            found += res["plates"]
        if mode is ImageMode.SCREENSHOT:
            found += D.screenshot_regions(img, rows)

        detections, secrets = [], []
        for f in found:
            if options.entities is not None and f.entity not in options.entities:
                continue
            detections.append(Detection(entity=f.entity, location=Location(part=PART, box=stored(f.box)),
                                        confidence=min(f.confidence, 0.99), detector=f.detector,
                                        preview=f.preview))
            secrets.append(f.secret or "")
        notes = [f"image mode: {mode.value}"]
        if res["signatures"] is None:
            notes.append(signature.NOT_CHECKED)
        return DetectResult(detections, secrets, extra_edits=extra, kept=kept, notes=notes)

    # ---- apply ------------------------------------------------------------------

    def apply(self, data: bytes, plan: Plan) -> bytes:
        if _multi_page(data):
            return self._apply_pages(data, plan)
        kind = sniff(data)
        r = decode(data, kind)
        w, h = r.size
        ops = []
        for e in plan.edits:
            if e.location.box is None:
                continue
            rect = paint.clamp_box(e.location.box, w, h)
            ops.append((rect, e))
        # Fills and blurs first, stamps last so they sit on top.
        ops.sort(key=lambda t: t[1].action is EditAction.STAMP)

        def painter(arr: np.ndarray) -> None:
            for rect, e in ops:
                if e.action is EditAction.STAMP:
                    paint.stamp(arr, rect, e.replacement or "", r.orientation)
                elif e.style is RedactStyle.BLUR and e.entity is EntityType.FACE:
                    paint.blur(arr, rect)
                else:
                    paint.fill(arr, rect)

        if kind is FileKind.JPEG:
            try:
                out, _ = jpeg.edit(data, [rect for rect, _ in ops], painter,
                                   plan.strip_metadata, r.orientation)
                return out
            except jpeg.NotBlockEditable:
                return jpeg.reencode(data, painter, r.orientation)
        arr = r.pixels.copy()
        painter(arr)
        if r.has_alpha and plan.strip_metadata:
            hidden = arr[:, :, 3] == 0
            arr[hidden, :3] = 0  # colour data under fully transparent pixels can hide content
        out, _ = encode(r, arr)
        return out

    # ---- verify -----------------------------------------------------------------

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        if _multi_page(data):
            return self._verify_pages(data, secrets)
        kind = sniff(data)
        r = _decode_independently(data, kind)
        img = to_display_rgb8(r)
        sw, sh = r.size
        findings = metadata_findings(data, kind)

        def loc(box: Box) -> Location:
            return Location(part=PART, box=display_to_stored(box, r.orientation, sw, sh))

        res = D.run_all(rows=lambda: D.ocr_rows(img), faces=lambda: D.faces(img, min_score=0.75),
                        qr=lambda: D.qr_codes(img), plates=lambda: D.plates(img),
                        signatures=lambda: signature.signatures(img, min_score=0.5))
        rows = res["rows"]
        text = _norm(" ".join(row.text for row in rows))
        for value in secrets:
            v = _norm(value)
            if len(v) >= 4 and v in text:
                findings.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.CRITICAL,
                                        location=Location(part=PART),
                                        detail="a redacted value can still be read in the image",
                                        preview="•" * min(len(value), 12), recovered_length=len(value)))
        for f in D.text_pii(rows):
            findings.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.MEDIUM,
                                    location=loc(f.box), detail=f"visible {f.entity.value}", preview=f.preview))
        for f in res["faces"] + res["qr"] + (res["signatures"] or []):
            findings.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.MEDIUM,
                                    location=loc(f.box), detail=f"visible {f.entity.value}", preview=f.preview))
        for f in res["plates"]:
            if f.confidence >= 0.5:
                findings.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.MEDIUM,
                                        location=loc(f.box), detail="visible number plate", preview=f.preview))
        if r.has_alpha:
            hidden = r.pixels[:, :, 3] == 0
            if hidden.any() and int(r.pixels[hidden, :3].std()) > 0:
                findings.append(Finding(type=FindingType.HIDDEN_LAYER, severity=Severity.LOW,
                                        location=Location(part=PART),
                                        detail="colour data under fully transparent pixels"))
        return VerifyReport(kind=kind, findings=tuple(findings), parser="opencv+rapidocr")

    # ---- quality -------------------------------------------------------------

    def quality(self, original: bytes, output: bytes, plan: Plan) -> QualityReport:
        if _multi_page(original):
            return self._quality_pages(original, output, plan)
        kind_in, kind_out = sniff(original), sniff(output)
        a, b = decode(original, kind_in), decode(output, kind_out)
        notes = []
        if a.pixels.shape != b.pixels.shape or a.pixels.dtype != b.pixels.dtype:
            # Grayscale/RGB shape changes are reported; resolution must never change.
            notes.append(f"shape {a.pixels.shape} {a.pixels.dtype} -> {b.pixels.shape} {b.pixels.dtype}")
        if a.size != b.size:
            return QualityReport(untouched_identical=False, notes=(*notes, "resolution changed"))
        if kind_in is FileKind.JPEG and kind_out is FileKind.JPEG:
            if jpeg.is_cmyk(original) and not jpeg.cmyk_block_editable():
                notes.append("CMYK JPEG re-encoded as CMYK with its own quantisation tables, subsampling "
                             "and colour profile: untouched areas are close to, not bit-identical with, "
                             "the original (this jpeglib loses edits to black; Unleak's image has the fix)")
                return QualityReport(untouched_identical=False, notes=tuple(notes))
            if not jpeg.available():
                notes.append("re-encoded at quality 95: block-level JPEG editing needs jpeglib, "
                             "which is not installed (it has no Linux ARM64 build)")
                return QualityReport(untouched_identical=False, notes=tuple(notes))
            changed, total = jpeg.block_diff(original, output)
            budget = _jpeg_block_budget(original, plan)
            ok = 0 <= changed <= budget
            notes.append(f"{changed} of {total} JPEG blocks changed; every other block is bit-identical")
            return QualityReport(untouched_identical=ok, notes=tuple(notes))
        mask = np.ones(a.pixels.shape[:2], bool)
        for e in plan.edits:
            if e.location.box is not None:
                x0, y0, x1, y1 = paint.clamp_box(e.location.box, *a.size)
                mask[y0:y1, x0:x1] = False
        pa, pb = a.pixels, b.pixels
        if pa.ndim == 3 and pa.shape[2] == 4 and plan.strip_metadata:
            mask &= pa[:, :, 3] != 0  # colour under transparent pixels is cleared on purpose
        same = pa.shape == pb.shape and bool(np.array_equal(pa[mask], pb[mask]))
        if kind_in is FileKind.HEIC:
            notes.append("HEIC delivered as PNG so that no pixel is re-compressed")
        if kind_in is FileKind.WEBP and not a.info.get("lossless"):
            notes.append("lossy WebP delivered losslessly: pixels unchanged, file larger")
        notes.append("untouched pixels identical" if same else "untouched pixels differ")
        return QualityReport(untouched_identical=same, notes=tuple(notes))


def _jpeg_block_budget(original: bytes, plan: Plan) -> int:
    """Upper bound on blocks a plan may change: all blocks of every MCU it touches."""
    with Image.open(io.BytesIO(original)) as im:
        w, h = im.size
        bands = len(im.getbands())
    per_mcu = {1: 1, 4: 8}.get(bands, 6)  # blocks in one 4:2:0 MCU; CMYK up to 4 + 4
    mcus = set()
    for e in plan.edits:
        if e.location.box is None:
            continue
        x0, y0, x1, y1 = paint.clamp_box(e.location.box, w, h)
        for my in range(y0 // 16, max(y0, y1 - 1) // 16 + 1):
            for mx in range(x0 // 16, max(x0, x1 - 1) // 16 + 1):
                mcus.add((my, mx))
    return len(mcus) * per_mcu * 4  # x4: allows 8x8 MCUs counted against a 16x16 grid


def _norm(s: str) -> str:
    return re.sub(r"[\s\-:.]", "", s).lower()


def _decode_independently(data: bytes, kind: FileKind) -> Raster:
    """OpenCV decodes for Verify; Apply used Pillow, jpeglib and tifffile."""
    import cv2

    if kind is FileKind.HEIC:
        return decode(data, kind)
    check_size(data, kind)
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if arr is None:
        return decode(data, kind)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA if arr.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    meta = decode(data, kind) if kind is FileKind.TIFF else None
    if meta is not None:
        o = meta.orientation
    else:
        try:
            with Image.open(io.BytesIO(data)) as im:
                o = int(im.getexif().get(0x0112, 1))
        except Exception:  # noqa: BLE001
            o = 1
    return Raster(kind, arr, o if 1 <= o <= 8 else 1)


def metadata_findings(data: bytes, kind: FileKind) -> list[Finding]:
    out: list[Finding] = []

    def add(sev: Severity, detail: str, part: str = "metadata") -> None:
        out.append(Finding(type=FindingType.METADATA, severity=sev, location=Location(part=part),
                           detail=detail))

    try:
        im = Image.open(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return out
    with im:
        info = im.info
        raw_exif = info.get("exif") or b""
        try:
            exif = im.getexif()
        except Exception:  # noqa: BLE001
            exif = Image.Exif()
        if exif.get_ifd(0x8825):
            add(Severity.HIGH, "GPS location of where the photo was taken", "exif:gps")
        named = {name for tag, name in _CAMERA_TAGS.items() if exif.get(tag)}
        named |= {name for tag, name in _CAMERA_TAGS.items() if exif.get_ifd(0x8769).get(tag)}
        if named:
            add(Severity.MEDIUM, "camera details: " + ", ".join(sorted(named)), "exif")
        if b"\xff\xd8\xff" in raw_exif[8:]:
            add(Severity.HIGH, "embedded EXIF thumbnail can show the unredacted picture", "exif:thumbnail")
        other = set(exif) - {0x0112, 0x8825, 0x8769} - set(_CAMERA_TAGS)
        if kind is FileKind.TIFF:
            other -= _TIFF_STRUCTURE
        if other:
            add(Severity.LOW, f"{len(other)} other EXIF tag(s)", "exif")
        if info.get("xmp") or info.get("XML:com.adobe.xmp") or b"http://ns.adobe.com/xap/1.0/" in data[:65536]:
            add(Severity.MEDIUM, "XMP metadata (can include edit history and the original file name)", "xmp")
        if info.get("photoshop") or b"Photoshop 3.0\x00" in data[:65536]:
            add(Severity.MEDIUM, "IPTC/Photoshop metadata", "iptc")
        if info.get("comment"):
            add(Severity.LOW, "embedded comment", "comment")
        text = getattr(im, "text", None) if kind is FileKind.PNG else None
        if text:
            add(Severity.LOW, f"{len(text)} PNG text chunk(s)", "png:text")
    return out


for _k in (FileKind.JPEG, FileKind.PNG, FileKind.WEBP, FileKind.TIFF, FileKind.HEIC):
    register(ImageAdapter(_k))

"""Phase 3: photos, screenshots and ID copies.

Checks the build guide's gate: untouched JPEG blocks bit-identical, resolution and
bit depth unchanged, every planted value gone, and the mode-specific rules.
"""

import io

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("rapidocr_onnxruntime")
pytest.importorskip("skimage")

from PIL import Image  # noqa: E402

import corpus_images as ci  # noqa: E402
from corpus import AADHAAR  # noqa: E402
from unleak import pipeline  # noqa: E402
from unleak.core.contracts import (  # noqa: E402
    Box,
    EntityType,
    FileKind,
    FindingType,
    ImageMode,
    JobOptions,
    RedactStyle,
    Severity,
)
from unleak.core.sniff import sniff  # noqa: E402
from unleak.formats.image import detect as D  # noqa: E402, N812
from unleak.formats.image import jpeg, paint  # noqa: E402
from unleak.formats.image.raster import decode, display_to_stored, orient  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def models_available():
    from unleak.formats.image.models import ModelUnavailable, fetch_all

    try:
        fetch_all()
    except ModelUnavailable as exc:
        pytest.skip(f"image models unavailable: {exc}")


def _ocr_text(data: bytes) -> str:
    r = decode(data, sniff(data))
    from unleak.formats.image.raster import to_display_rgb8

    return " ".join(row.text for row in D.ocr_rows(to_display_rgb8(r))).replace(" ", "")


def _entities(result) -> set[EntityType]:
    return {e.entity for e in result.plan.edits if e.entity}


# ---- orientation ---------------------------------------------------------------

@pytest.mark.parametrize("o", range(1, 9))
def test_orientation_matches_pillow(o):
    from PIL import ImageOps

    arr = (np.random.default_rng(o).random((30, 50, 3)) * 255).astype(np.uint8)
    exif = Image.Exif()
    exif[0x0112] = o
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG", exif=exif.tobytes())
    expected = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(buf.getvalue()))))
    assert np.array_equal(orient(arr, o), expected)


@pytest.mark.parametrize("o", range(1, 9))
def test_box_maps_back_to_the_same_pixels(o):
    stored = np.zeros((40, 60), np.uint8)
    shown = orient(stored, o).copy()
    shown[5:12, 20:31] = 255  # mark a region in the displayed image
    box = display_to_stored(Box(x0=20, y0=5, x1=31, y1=12), o, 60, 40)
    back = np.zeros_like(stored)
    x0, y0, x1, y1 = paint.clamp_box(box, 60, 40)
    back[y0:y1, x0:x1] = 255
    assert np.array_equal(orient(back, o), shown)


# ---- JPEG block editing ----------------------------------------------------------

needs_jpeglib = pytest.mark.skipif(not jpeg.available(), reason="jpeglib has no Linux ARM64 build")


@needs_jpeglib
@pytest.mark.parametrize("subsampling", [0, 1, 2])
def test_jpeg_untouched_blocks_are_bit_identical(subsampling):
    rng = np.random.default_rng(3)
    buf = io.BytesIO()
    Image.fromarray((rng.random((300, 400, 3)) * 255).astype(np.uint8)).save(
        buf, "JPEG", quality=85, subsampling=subsampling)
    data = buf.getvalue()
    rect = (50, 40, 130, 95)
    out, changed = jpeg.edit(data, [rect], lambda a: paint.fill(a, rect))
    diff, total = jpeg.block_diff(data, out)
    mw, mh, per_mcu = {0: (8, 8, 3), 1: (16, 8, 4), 2: (16, 16, 6)}[subsampling]
    mcus = (-(-95 // mh) - 40 // mh) * (-(-130 // mw) - 50 // mw)
    assert 0 < diff <= changed == mcus * per_mcu  # exactly the touched MCUs, nothing else
    assert diff < total * 0.1
    a, b = Image.open(io.BytesIO(data)), Image.open(io.BytesIO(out))
    assert a.size == b.size and a.quantization == b.quantization
    inside = np.asarray(b.convert("L"))[rect[1] + 6:rect[3] - 6, rect[0] + 6:rect[2] - 6]
    assert inside.mean() < 30  # filled (block edges may ring slightly)


def test_jpeg_without_jpeglib_is_reencoded_and_says_so(monkeypatch):
    monkeypatch.setattr(jpeg, "available", lambda: False)
    sample = ci.jpeg_photo(orientation=6)
    result = pipeline.remove(sample.data)
    assert result.verify.clean and result.quality.untouched_identical is False
    assert any("needs jpeglib" in n for n in result.quality.notes)
    out = Image.open(io.BytesIO(result.output))
    assert out.size == Image.open(io.BytesIO(sample.data)).size and dict(out.getexif()) == {0x0112: 6}


def test_jpeg_metadata_stripped_profile_and_orientation_kept():
    sample = ci.jpeg_photo(orientation=6)
    result = pipeline.remove(sample.data)
    out = Image.open(io.BytesIO(result.output))
    assert dict(out.getexif()) == {0x0112: 6}
    assert out.info.get("icc_profile")
    assert out.size == Image.open(io.BytesIO(sample.data)).size
    assert not [f for f in pipeline.audit(result.output).findings if f.type is FindingType.METADATA]


def test_audit_reports_gps_and_camera_details():
    report = pipeline.audit(ci.jpeg_photo().data)
    meta = {f.location.part: f.severity for f in report.findings if f.type is FindingType.METADATA}
    assert meta["exif:gps"] is Severity.HIGH
    assert meta["exif"] in (Severity.MEDIUM, Severity.LOW)


# ---- photos --------------------------------------------------------------------

@pytest.mark.parametrize("orientation", [1, 6, 8])
def test_photo_face_plate_and_phone_removed(orientation):
    sample = ci.jpeg_photo(orientation=orientation)
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    assert {EntityType.FACE, EntityType.PHONE} <= _entities(result)
    assert EntityType.PLATE in _entities(result) or EntityType.VEHICLE in _entities(result)
    assert result.quality.untouched_identical is jpeg.available()
    text = _ocr_text(result.output)
    assert "98765" not in text and "MH12" not in text.upper()
    from unleak.formats.image.raster import to_display_rgb8

    assert not D.faces(to_display_rgb8(decode(result.output, FileKind.JPEG)), min_score=0.6)


def test_blur_faces_only_blurs_faces():
    result = pipeline.remove(ci.jpeg_photo().data, JobOptions(blur_faces=True))
    styles = {e.entity: e.style for e in result.plan.edits if e.entity}
    assert styles[EntityType.FACE] is RedactStyle.BLUR
    assert styles[EntityType.PHONE] is RedactStyle.FILL
    assert result.verify.clean


def test_png_16_bit_kept():
    sample = ci.png16_photo()
    result = pipeline.remove(sample.data)
    before, after = decode(sample.data, FileKind.PNG), decode(result.output, FileKind.PNG)
    assert after.pixels.dtype == np.uint16 and after.pixels.shape == before.pixels.shape
    assert result.quality.untouched_identical and result.verify.clean


def test_tiff_16_bit_and_webp_and_heic():
    import tifffile

    arr, _ = ci.photo_scene(1200, 900)
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr.astype(np.uint16) * 257, photometric="rgb", compression="zlib")
    tiff = pipeline.remove(buf.getvalue())
    assert decode(tiff.output, FileKind.TIFF).pixels.dtype == np.uint16
    assert tiff.quality.untouched_identical and tiff.verify.clean

    webp = pipeline.remove(ci.webp_photo().data)
    assert sniff(webp.output) is FileKind.WEBP and webp.output[12:16] == b"VP8L"  # lossless
    assert webp.quality.untouched_identical and webp.verify.clean

    heic = pipeline.remove(ci.heic_photo().data)
    assert sniff(heic.output) is FileKind.PNG
    assert heic.quality.untouched_identical and heic.verify.clean


def test_transparent_pixels_cannot_hide_text():
    sample = ci.transparent_png()
    findings = pipeline.audit(sample.data).findings
    assert any(f.type is FindingType.HIDDEN_LAYER for f in findings)
    result = pipeline.remove(sample.data)
    arr = decode(result.output, FileKind.PNG).pixels
    assert not arr[arr[:, :, 3] == 0, :3].any()


# ---- screenshots ---------------------------------------------------------------

def test_screenshot_mode_detected_and_applied():
    sample = ci.screenshot()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    found = _entities(result)
    assert {EntityType.STATUS_BAR, EntityType.OTP, EntityType.UPI, EntityType.PHONE,
            EntityType.EMAIL, EntityType.PERSON} <= found
    text = _ocr_text(result.output).lower()
    for secret in ("482913", "okaxis", "98765", "rahulsharma"):
        assert secret not in text


# ---- ID copies -----------------------------------------------------------------

def test_id_copy_masks_aadhaar_keeps_photo_and_stamps():
    import cv2

    sample = ci.id_card()
    result = pipeline.remove(sample.data, JobOptions(image_mode=ImageMode.ID_COPY, stamp="SPECIMEN Bank KYC"))
    assert result.verify.clean
    actions = {e.action.value for e in result.plan.edits}
    assert "stamp" in actions
    assert EntityType.QR_CODE in _entities(result)
    text = _ocr_text(result.output)
    digits = AADHAAR.replace(" ", "")
    assert digits[-4:] in text and digits[:8] not in text  # masked Aadhaar: last four only
    from unleak.formats.image.raster import to_display_rgb8

    img = to_display_rgb8(decode(result.output, FileKind.JPEG))
    assert D.faces(img, min_score=0.5)  # holder's photo stays for the recipient
    ok, _ = cv2.QRCodeDetector().detect(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    assert not ok
    reds = (img[:, :, 0].astype(int) - img[:, :, 1]) > 60
    assert reds.sum() > 2000  # the stamp is visible


def test_auto_mode_never_weakens_an_id():
    result = pipeline.remove(ci.id_card().data)
    assert {EntityType.AADHAAR, EntityType.FACE, EntityType.QR_CODE} <= _entities(result)
    assert not any(e.action.value == "stamp" for e in result.plan.edits)
    assert AADHAAR.replace(" ", "")[-4:] not in _ocr_text(result.output)


def test_reviewer_can_keep_a_face():
    sample = ci.jpeg_photo()
    outcome = pipeline.detect(sample.data)
    face = next(d for d in outcome.detections if d.entity is EntityType.FACE)
    plan = outcome.plan.model_copy(update={"edits": tuple(
        e for e in outcome.plan.edits if e.location != face.location)})
    secrets = [s for d, s in zip(outcome.detections, outcome.secrets, strict=True) if d is not face]
    out, _, report = pipeline.apply_and_verify(sample.data, outcome.kind, plan, secrets,
                                               pipeline.kept_tokens([face]))
    assert report.clean
    from unleak.formats.image.raster import to_display_rgb8

    assert D.faces(to_display_rgb8(decode(out, FileKind.JPEG)))  # the kept face is still there


def test_card_type():
    rows = [D.Row("Government of India"), D.Row("Aadhaar - Mera Aadhaar")]
    assert D.card_type(rows) == "aadhaar"
    assert D.card_type([D.Row("INCOME TAX DEPARTMENT")]) == "pan"


def test_api_returns_png_for_heic(tmp_path):
    from fastapi.testclient import TestClient

    from unleak.service.api import create_app
    from unleak.service.settings import Settings

    s = Settings(database_url=f"sqlite:///{tmp_path}/j.db", scratch_root=str(tmp_path / "s"),
                 token_key="k", rate_salt="s", requests_per_minute=100)
    client = TestClient(create_app(s))
    r = client.post("/v1/quick", files={"file": ("x.heic", ci.heic_photo().data, "image/heic")})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    r = client.post("/v1/quick", files={"file": ("c.jpg", ci.id_card().data, "image/jpeg")},
                    data={"image_mode": "id_copy", "stamp": "SPECIMEN KYC"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"


# ---- multi-page TIFF (fax and scanner output) ------------------------------------------------

def _multipage_tiff() -> bytes:
    """A typed page with identifiers (8-bit), the same page as a 1-bit fax, and a blank page."""
    import corpus_scans as cs

    page = cs.page_image()
    fax = page.point(lambda v: 255 if v > 160 else 0).convert("1")
    buf = io.BytesIO()
    page.save(buf, "TIFF", compression="tiff_deflate", save_all=True,
              append_images=[fax, Image.new("L", page.size, 255)])
    return buf.getvalue()


def test_multi_page_tiff_is_redacted_page_by_page():
    pytest.importorskip("imagecodecs")
    import tifffile

    from unleak.formats.image import tiff_pages

    data = _multipage_tiff()
    assert tiff_pages.count(data) == 3
    result = pipeline.remove(data)
    parts = {d.location.part for d in result.detections}
    assert {"page:1", "page:2"} <= parts and "page:3" not in parts
    assert result.verify.clean and result.quality.untouched_identical
    with tifffile.TiffFile(io.BytesIO(result.output)) as tf:
        assert len(tf.pages) == 3
        assert tf.pages[1].asarray().dtype == np.bool_  # the 1-bit page stayed 1-bit
        assert np.array_equal(tf.pages[2].asarray(), np.full_like(tf.pages[2].asarray(), 255))
    text = " ".join(" ".join(r.text for r in D.ocr_rows(np.asarray(Image.open(io.BytesIO(p)).convert("RGB"))))
                    for p in tiff_pages.split(result.output))
    assert AADHAAR.replace(" ", "") not in text.replace(" ", "")


def test_a_fax_tiff_compressed_with_ccitt_is_read():
    pytest.importorskip("imagecodecs")
    import corpus_scans as cs

    fax = cs.page_image().convert("L").point(lambda v: 255 if v > 160 else 0).convert("1")
    buf = io.BytesIO()
    fax.save(buf, "TIFF", compression="group4")
    result = pipeline.remove(buf.getvalue())
    assert any(d.entity is EntityType.AADHAAR for d in result.detections) and result.verify.clean


# ---- CMYK ---------------------------------------------------------------------------

needs_full_jpeglib = pytest.mark.skipif(not jpeg.writes_all_components(),
                                        reason="this jpeglib loses edits to a fourth component (unpatched 1.0.2)")


def _black_inside(sample, result) -> np.ndarray:
    edit = next(e for e in result.plan.edits if e.location.box is not None and e.entity is EntityType.PHONE)
    x0, y0, x1, y1 = (int(v) for v in (edit.location.box.x0, edit.location.box.y0,
                                        edit.location.box.x1, edit.location.box.y1))
    return np.asarray(Image.open(io.BytesIO(result.output))).astype(int)[y0 + 8:y1 - 8, x0 + 8:x1 - 8]


@needs_full_jpeglib
@pytest.mark.parametrize("ycck", [False, True])
def test_a_cmyk_jpeg_is_edited_block_by_block(ycck):
    """Print files (plain CMYK, or YCCK as Photoshop writes them) stay CMYK, and only the
    blocks under a redaction change: every other block is bit-identical."""
    sample = ci.cmyk_jpeg(ycck=ycck)
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    assert result.quality.untouched_identical, result.quality.notes
    assert any("every other block is bit-identical" in n for n in result.quality.notes)
    diff, total = jpeg.block_diff(sample.data, result.output)
    assert 0 < diff < total * 0.2
    a, b = Image.open(io.BytesIO(sample.data)), Image.open(io.BytesIO(result.output))
    assert b.mode == "CMYK" and a.size == b.size and a.quantization == b.quantization
    inside = _black_inside(sample, result)
    # Black ink and no colour (block edges ring a little).
    assert np.median(inside[..., 3]) > 245 and np.median(inside[..., :3]) < 10


def test_a_cmyk_jpeg_stays_cmyk_where_jpeglib_cannot_write_black(monkeypatch):
    """With the published jpeglib, which loses edits to the black component, a CMYK file is
    re-encoded instead: still CMYK, with its own tables, untouched areas close."""
    monkeypatch.setattr(jpeg, "writes_all_components", lambda: False)
    sample = ci.cmyk_jpeg()
    result = pipeline.remove(sample.data)
    assert result.verify.clean
    assert any("CMYK JPEG re-encoded as CMYK" in n for n in result.quality.notes)
    a, b = Image.open(io.BytesIO(sample.data)), Image.open(io.BytesIO(result.output))
    assert b.mode == "CMYK" and a.size == b.size and a.quantization == b.quantization
    inside = _black_inside(sample, result)
    assert np.median(inside[..., 3]) > 245 and np.median(inside[..., :3]) < 10
    far = (slice(700, 1000), slice(100, 600))  # nowhere near any redaction
    assert np.abs(np.asarray(a).astype(int)[far] - np.asarray(b).astype(int)[far]).mean() < 2.0


def test_cmyk_ink_and_rgb_round_trip():
    rgb = np.random.default_rng(1).integers(0, 256, (50, 50, 3), dtype=np.uint8)
    back = jpeg.ink_to_rgb(jpeg.rgb_to_ink(rgb))
    assert np.abs(back.astype(int) - rgb).max() <= 1
    assert (jpeg.rgb_to_ink(np.zeros((1, 1, 3), np.uint8)) == [[[0, 0, 0, 255]]]).all()

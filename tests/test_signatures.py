"""Signatures: the detector's plumbing (with a stand-in model) and the synthetic training data.

The trained model is not part of the repository; a stand-in that finds blue ink checks
everything around it: letterboxing, decoding, coordinates, redaction and verification
for photos, scanned PDFs and pictures inside documents.
"""

import io
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("rapidocr_onnxruntime")
pytest.importorskip("skimage")

import pymupdf  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from unleak import pipeline  # noqa: E402
from unleak.core.contracts import EntityType, FindingType  # noqa: E402
from unleak.formats.image import signature  # noqa: E402

INK = (20, 30, 150)


def _ink_boxes(x: np.ndarray) -> np.ndarray:
    """The stand-in model: one box around the blue ink in a letterboxed input, as a raw
    YOLO output (1, 5, anchors), plus weak boxes that must be dropped."""
    img = (x[0].transpose(1, 2, 0) * 255).astype(int)
    blue = (img[:, :, 2] > 110) & (img[:, :, 0] < 70) & (img[:, :, 1] < 80)
    out = np.zeros((1, 5, 50), np.float32)
    out[0, :, 1:] = [[320], [320], [40], [40], [0.05]]  # noise below the threshold
    if blue.any():
        ys, xs = np.nonzero(blue)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        out[0, :, 0] = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.9]
    return out


@pytest.fixture
def stand_in(monkeypatch):
    sess = SimpleNamespace(side=640, name="images",
                           session=SimpleNamespace(run=lambda _o, feed: [_ink_boxes(feed["images"])]))
    monkeypatch.setattr(signature, "_session", lambda: sess)
    monkeypatch.setattr(signature, "available", lambda: True)


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.delenv("UNLEAK_SIGNATURE_MODEL", raising=False)
    monkeypatch.setattr(signature, "SPEC", signature.SPEC.__class__(signature.SPEC.name, signature.SPEC.url, "",
                                                                    signature.SPEC.licence))


def _scribble(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    t = np.linspace(0, 1, 400)
    xs = x + t * w + 0.08 * w * np.sin(2 * np.pi * 6 * t)
    ys = y + h / 2 + 0.4 * h * np.cos(2 * np.pi * 5 * t)
    draw.line(list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=INK, width=4)
    return x - int(0.08 * w) - 4, y + int(0.1 * h) - 4, x + w + int(0.08 * w) + 4, y + int(0.9 * h) + 4


def _letter(w: int = 1240, h: int = 1754) -> tuple[Image.Image, tuple]:
    img = Image.new("RGB", (w, h), (250, 250, 248))
    d = ImageDraw.Draw(img)
    for i in range(12):
        d.rectangle((120, 200 + i * 60, 1100 - (i % 3) * 150, 222 + i * 60), fill=(40, 40, 40))  # "text"
    return img, _scribble(d, 160, 1250, 380, 140)


def _blue_left(arr: np.ndarray) -> int:
    a = arr.astype(int)
    return int(((a[:, :, 2] > 110) & (a[:, :, 0] < 70) & (a[:, :, 1] < 80)).sum())


def test_decode_raw_output_with_nms():
    out = np.zeros((1, 5, 4), np.float32)
    out[0, :, 0] = [100, 100, 50, 20, 0.9]
    out[0, :, 1] = [102, 101, 50, 20, 0.8]  # the same signature again
    out[0, :, 2] = [400, 300, 80, 30, 0.6]
    out[0, :, 3] = [200, 200, 10, 10, 0.1]
    boxes, scores = signature.decode(out, 0.4)
    assert len(boxes) == 2 and scores.tolist() == pytest.approx([0.9, 0.6])
    assert boxes[0].tolist() == pytest.approx([75, 90, 125, 110])


def test_decode_output_with_nms_built_in():
    out = np.zeros((1, 300, 6), np.float32)
    out[0, 0] = [10, 20, 110, 60, 0.85, 0]
    out[0, 1] = [0, 0, 5, 5, 0.2, 0]
    boxes, scores = signature.decode(out, 0.4)
    assert boxes.tolist() == [[10, 20, 110, 60]] and scores.tolist() == pytest.approx([0.85])


def test_no_model_means_not_checked_and_said_so(no_model):
    assert not signature.available()
    img, _ = _letter(600, 800)
    assert signature.signatures(np.asarray(img)) is None
    buf = io.BytesIO()
    img.save(buf, "PNG")
    outcome = pipeline.detect(buf.getvalue())
    assert signature.NOT_CHECKED in outcome.notes


def test_own_model_path(monkeypatch, tmp_path):
    monkeypatch.setenv("UNLEAK_SIGNATURE_MODEL", str(tmp_path / "missing.onnx"))
    assert not signature.available()
    (tmp_path / "mine.onnx").write_bytes(b"x")
    monkeypatch.setenv("UNLEAK_SIGNATURE_MODEL", str(tmp_path / "mine.onnx"))
    assert signature.available()


def test_box_maps_back_through_the_letterbox(stand_in):
    img, (x0, y0, x1, y1) = _letter()
    found = signature.signatures(np.asarray(img))
    assert len(found) == 1 and found[0].entity is EntityType.SIGNATURE
    b = found[0].box
    assert b.x0 <= x0 + 6 and b.y0 <= y0 + 6 and b.x1 >= x1 - 6 and b.y1 >= y1 - 6
    assert b.width < (x1 - x0) * 1.4 and b.height < (y1 - y0) * 1.5


def test_signature_removed_from_a_photo(stand_in):
    img, _ = _letter()
    buf = io.BytesIO()
    img.save(buf, "PNG")
    result = pipeline.remove(buf.getvalue())
    assert EntityType.SIGNATURE in {d.entity for d in result.detections}
    assert _blue_left(np.asarray(Image.open(io.BytesIO(result.output)).convert("RGB"))) == 0
    assert not [f for f in result.verify.findings if f.type is FindingType.REMAINING_PII]


def _pdf_with(img: Image.Image, whole_page: bool) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if whole_page:
        page.insert_image(page.rect, stream=buf.getvalue())
    else:  # a typed letter with a picture of the signature pasted in
        page.insert_text((60, 100), "Dear Sir, please find the agreement attached.", fontsize=11)
        page.insert_image(pymupdf.Rect(60, 600, 260, 680), stream=buf.getvalue())
    return doc.tobytes()


@pytest.mark.parametrize("whole_page", [True, False], ids=["scanned", "pasted picture"])
def test_signature_removed_from_a_pdf(stand_in, whole_page):
    if whole_page:
        img, _ = _letter()
    else:
        img = Image.new("RGB", (500, 200), (255, 255, 255))
        _scribble(ImageDraw.Draw(img), 40, 30, 420, 140)
    result = pipeline.remove(_pdf_with(img, whole_page))
    assert EntityType.SIGNATURE in {d.entity for d in result.detections}
    with pymupdf.open(stream=result.output, filetype="pdf") as doc:
        pix = doc[0].get_pixmap(dpi=100)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    assert _blue_left(arr) == 0


# ---- training data -------------------------------------------------------------------

@pytest.fixture(scope="module")
def fonts(tmp_path_factory):
    from unleak.formats.image.models import model_dir
    from unleak.training import signatures as S  # noqa: N812

    cache = model_dir().parent / "fonts"
    try:
        S.Fonts(cache)
    except OSError as exc:
        pytest.skip(f"fonts not available: {exc}")
    return cache


def test_training_data_is_labelled_and_reproducible(fonts, tmp_path):
    from unleak.training import signatures as S  # noqa: N812

    a = S.write_dataset(tmp_path / "a", n_train=12, n_val=2, seed=7, fonts_cache=fonts, workers=1)
    S.write_dataset(tmp_path / "b", n_train=12, n_val=2, seed=7, fonts_cache=fonts, workers=2)
    assert "names:\n  0: signature" in a.read_text()
    labelled = 0
    for split, n in (("train", 12), ("val", 2)):
        for i in range(n):
            name = f"{i:06d}"
            la = (tmp_path / "a" / "labels" / split / f"{name}.txt").read_text()
            assert la == (tmp_path / "b" / "labels" / split / f"{name}.txt").read_text()
            with Image.open(tmp_path / "a" / "images" / split / f"{name}.jpg") as im:
                assert max(im.size) == 640
            for line in la.splitlines():
                cls, *vals = line.split()
                assert cls == "0" and all(0 <= float(v) <= 1 for v in vals)
                labelled += 1
    assert labelled >= 8


# ---- the published model -----------------------------------------------------------------

@pytest.fixture(scope="module")
def real_model():
    if not signature.available():
        pytest.skip("the signature model is not installed (unleak models --signatures)")


@pytest.mark.parametrize("name", ["astronaut", "chelsea", "coffee", "rocket"])
def test_photos_have_no_signatures(real_model, name):
    from skimage import data

    assert signature.signatures(getattr(data, name)()) == []


def test_a_hand_drawn_signature_is_found_and_removed(real_model):
    img, (x0, y0, x1, y1) = _letter()
    found = signature.signatures(np.asarray(img))
    assert len(found) == 1 and found[0].confidence > 0.8
    b = found[0].box
    assert b.x0 <= x0 + 10 and b.x1 >= x1 - 10 and b.y0 <= y0 + 10 and b.y1 >= y1 - 10
    buf = io.BytesIO()
    img.save(buf, "PNG")
    result = pipeline.remove(buf.getvalue())
    assert _blue_left(np.asarray(Image.open(io.BytesIO(result.output)).convert("RGB"))) == 0
    assert result.verify.clean


def test_the_published_model_on_fresh_synthetic_pages(real_model, fonts):
    from unleak.training import signatures as S  # noqa: N812

    f = S.Fonts(fonts)
    rng = np.random.default_rng(31337)
    truths = hits = 0
    for _ in range(40):
        page, boxes = S.capture(rng, *S.page(rng, f))
        found = signature.signatures(np.asarray(page))
        for x0, y0, x1, y1 in boxes:
            truths += 1
            hits += any(max(0, min(x1, g.box.x1) - max(x0, g.box.x0)) * max(0, min(y1, g.box.y1) - max(y0, g.box.y0))
                        > 0.5 * (x1 - x0) * (y1 - y0) for g in found)
    assert truths >= 25 and hits >= 0.95 * truths

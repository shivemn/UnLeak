"""Indian number plates: the synthetic generator, two-line plates read by OCR, and Unleak's
own plate model beside the open one."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from unleak.core.contracts import Box, EntityType  # noqa: E402
from unleak.core.pii.recognisers import find_all  # noqa: E402
from unleak.formats.image import detect as D  # noqa: E402, N812
from unleak.formats.image import plate_model  # noqa: E402
from unleak.training import plates as P  # noqa: E402


@pytest.fixture(scope="module")
def fonts():
    return P.Fonts(Path.home() / ".cache" / "unleak" / "fonts")


def test_every_generated_registration_is_one_unleak_recognises():
    rng = np.random.default_rng(0)
    for _ in range(300):
        first, second = P.plate_text(rng)
        text = f"{first} {second}"
        assert any(m.entity is EntityType.VEHICLE and text[m.start:m.end] == text for m in find_all(text)), text


def test_every_style_and_layout_is_drawn(fonts):
    rng = np.random.default_rng(1)
    for style in P.STYLES:
        for layout in ("one_line", "two_lines"):
            p = P.plate(rng, fonts, style, layout)
            assert p.style == style and p.layout == layout
            w, h = p.image.size
            assert (w > 3 * h) if layout == "one_line" else (w < 2 * h)


def test_training_data_is_labelled_and_reproducible(fonts, tmp_path):
    cache = Path.home() / ".cache" / "unleak" / "fonts"
    a = P.write_dataset(tmp_path / "a", n_train=6, n_val=2, seed=3, fonts_cache=cache)
    b = P.write_dataset(tmp_path / "b", n_train=6, n_val=2, seed=3, fonts_cache=cache)
    labelled = 0
    for split, n in (("train", 6), ("val", 2)):
        for i in range(n):
            la = (a.parent / "labels" / split / f"{i:06d}.txt").read_text()
            assert la == (b.parent / "labels" / split / f"{i:06d}.txt").read_text()
            for line in la.splitlines():
                cls, cx, cy, w, h = line.split()
                assert cls == "0" and all(0 <= float(v) <= 1 for v in (cx, cy, w, h))
                labelled += 1
    assert labelled >= 4


def test_a_two_line_plate_is_read_as_one_registration(fonts):
    """"MH 12" over "AB 1234": two OCR rows, neither a vehicle number alone."""
    pytest.importorskip("rapidocr_onnxruntime")
    from PIL import Image

    rng = np.random.default_rng(3)
    face = P.plate(rng, fonts, "private", "two_lines", hsrp=False).image.convert("RGB")
    canvas = Image.new("RGB", (900, 600), (120, 120, 130))
    canvas.paste(face.resize((450, 255)), (200, 150))
    img = np.asarray(canvas)
    rows = D.ocr_rows(img)
    assert len(rows) >= 2
    found = [f for f in D.text_pii(rows, None, False, img) if f.entity is EntityType.VEHICLE]
    assert len(found) == 1
    box = found[0].box
    assert box.y0 < 200 and box.y1 > 360  # both lines


def test_without_the_model_only_the_open_one_runs(monkeypatch, tmp_path):
    import dataclasses

    monkeypatch.delenv("UNLEAK_PLATE_MODEL", raising=False)
    monkeypatch.setattr(plate_model, "SPEC", dataclasses.replace(plate_model.SPEC, sha256=""))
    # Nothing published and nothing installed: no boxes, and no error.
    assert not plate_model.available() and plate_model.plates(np.zeros((64, 64, 3), np.uint8)) == []
    monkeypatch.setenv("UNLEAK_PLATE_MODEL", str(tmp_path / "missing.onnx"))
    assert not plate_model.available()
    (tmp_path / "mine.onnx").write_bytes(b"x")
    monkeypatch.setenv("UNLEAK_PLATE_MODEL", str(tmp_path / "mine.onnx"))
    assert plate_model.available()


def test_the_two_models_boxes_are_merged_where_they_agree(monkeypatch):
    def found(x0, x1, who):
        return D.Found(EntityType.PLATE, Box(x0=x0, y0=10, x1=x1, y1=30), 0.6, who, "plate")

    monkeypatch.setattr(D, "_open_plates", lambda img: [found(10, 110, "open-image-models")])
    monkeypatch.setattr(plate_model, "plates", lambda img: [found(20, 120, "unleak-plates"),
                                                            found(300, 400, "unleak-plates")])
    out = D.plates(np.zeros((100, 500, 3), np.uint8))
    assert len(out) == 2
    merged = next(f for f in out if f.box.x0 < 200)
    assert merged.detector == "open-image-models+unleak-plates"
    assert (merged.box.x0, merged.box.x1) == (10, 120)  # covers both
    assert any(f.box.x0 == 300 and f.detector == "unleak-plates" for f in out)


@pytest.mark.parametrize("text", ["DL 3C AB 1234", "DL 8CAF 5030", "DL3CAB1234", "MH 12 AB 1234", "MH12AB1234",
                                  "KA 05 M 7788", "22 BH 1234 AA"])
def test_vehicle_numbers_in_text_including_delhis(text):
    assert any(m.entity is EntityType.VEHICLE and text[m.start:m.end] == text for m in find_all(text)), text


@pytest.mark.parametrize("text", ["ZZ 12 AB 1234", "Invoice 12 AB 1234"])
def test_not_vehicle_numbers(text):
    assert not any(m.entity is EntityType.VEHICLE for m in find_all(text))


# ---- Unleak's own model, where it has been fetched (CI does) --------------------------------

own_model = pytest.mark.skipif(not plate_model.available(), reason="unleak models --plates not run")


@own_model
@pytest.mark.parametrize("name", ["astronaut", "chelsea", "coffee", "rocket", "cat", "hubble_deep_field"])
def test_the_own_model_leaves_everyday_photos_alone(name):
    # Trained on synthetic scenes only, it fired on faces, a rocket and a sky photo before its
    # gates (confidence, shape, share of the picture): a box there would black out the photo.
    import cv2

    skdata = pytest.importorskip("skimage.data")
    img = getattr(skdata, name)()
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    for scale in (0.5, 1.0, 2.0):
        assert plate_model.plates(np.ascontiguousarray(cv2.resize(img[..., :3], None, fx=scale, fy=scale))) == []


@own_model
def test_the_own_model_finds_plates_it_has_not_seen(fonts):
    rng = np.random.default_rng(20261217)  # not a seed used in training
    found = wanted = 0
    for _ in range(12):
        img, labels = P.scene(rng, fonts, plates_wanted=1)
        boxes = plate_model.plates(np.asarray(img))
        for label in labels:
            wanted += 1
            x0, y0, x1, y1 = label.box
            found += any(b.box.x0 <= x0 + 4 and b.box.y0 <= y0 + 4 and b.box.x1 >= x1 - 4 and b.box.y1 >= y1 - 4
                         for b in boxes)
    assert found >= wanted - 1, f"{found} of {wanted}"

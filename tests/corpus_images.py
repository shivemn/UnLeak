"""Synthetic images with planted leaks. Every card and screenshot is marked SPECIMEN
and uses the invented identifiers from ``corpus``. The only real photograph is
scikit-image's astronaut (NASA, public domain), used because face detectors need
a real face."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from corpus import AADHAAR, EMAIL, PAN, PHONE, UPI, Sample

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size=size)


def astronaut() -> np.ndarray:
    from skimage import data

    return data.astronaut()


def _exif(orientation: int = 1, gps: bool = True) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = "SpecimenCam"
    exif[0x0110] = "Model S"
    if gps:
        exif[0x8825] = {1: "N", 2: (19.0, 4.0, 0.0), 3: "E", 4: (72.0, 52.0, 0.0)}
    return exif.tobytes()


def _plate(draw: ImageDraw.ImageDraw, x: int, y: int, text: str = "MH 12 AB 1234", scale: float = 1.0) -> tuple:
    w, h = int(330 * scale), int(78 * scale)
    draw.rectangle((x, y, x + w, y + h), fill="white", outline="black", width=max(2, int(5 * scale)))
    draw.text((x + int(16 * scale), y + int(12 * scale)), text, fill="black", font=_font(int(48 * scale)))
    return (x, y, x + w, y + h)


def photo_scene(width: int = 1600, height: int = 1100) -> tuple[np.ndarray, dict]:
    """A street-ish scene: a person (astronaut photo), a car with a plate, a sign with a
    phone number. Drawn at 1600x1100, then resized."""
    arr, boxes = _scene()
    if (width, height) != (1600, 1100):
        sx, sy = width / 1600, height / 1100
        arr = np.asarray(Image.fromarray(arr).resize((width, height), Image.LANCZOS))
        boxes = {k: (int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)) for k, b in boxes.items()}
    return arr, boxes


def _scene() -> tuple[np.ndarray, dict]:
    width, height = 1600, 1100
    rng = np.random.default_rng(7)
    base = (rng.random((height, width, 3)) * 40 + 90).astype(np.uint8)
    img = Image.fromarray(base)
    face = Image.fromarray(astronaut()).resize((420, 420))
    img.paste(face, (80, 120))
    d = ImageDraw.Draw(img)
    d.rectangle((700, 560, 1450, 960), fill=(40, 60, 140))  # car body
    d.ellipse((760, 900, 900, 1040), fill=(20, 20, 20))
    d.ellipse((1250, 900, 1390, 1040), fill=(20, 20, 20))
    plate = _plate(d, 910, 820)
    d.rectangle((700, 120, 1500, 330), fill="white")
    d.text((730, 150), "SPECIMEN SIGN", fill="black", font=_font(44))
    d.text((730, 230), f"Call {PHONE}", fill="black", font=_font(52))
    return np.asarray(img), {"face": (80, 120, 500, 540), "plate": plate}


def jpeg_photo(orientation: int = 1, subsampling: int = 2) -> Sample:
    arr, _ = photo_scene()
    stored = arr
    # Store the pixels rotated so that EXIF orientation brings them upright.
    if orientation == 6:
        stored = np.rot90(arr, 1)  # displaying applies a clockwise turn
    elif orientation == 8:
        stored = np.rot90(arr, -1)
    elif orientation == 3:
        stored = arr[::-1, ::-1]
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(stored)).save(
        buf, "JPEG", quality=90, subsampling=subsampling, exif=_exif(orientation),
        icc_profile=_srgb_icc())
    return Sample(buf.getvalue(), [PHONE])


def _srgb_icc() -> bytes:
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def png16_photo() -> Sample:
    arr, _ = photo_scene(1200, 900)
    arr16 = arr.astype(np.uint16) * 257 + np.random.default_rng(1).integers(0, 200, arr.shape, dtype=np.uint16)
    import cv2

    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr16, cv2.COLOR_RGB2BGR))
    assert ok
    return Sample(buf.tobytes(), [PHONE])


def webp_photo() -> Sample:
    arr, _ = photo_scene(1200, 900)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "WEBP", quality=90, exif=_exif(1))
    return Sample(buf.getvalue(), [PHONE])


def tiff_photo() -> Sample:
    import tifffile

    arr, _ = photo_scene(1200, 900)
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr, photometric="rgb", compression="zlib", software="SpecimenScan 1.0")
    return Sample(buf.getvalue(), [PHONE])


def heic_photo() -> Sample:
    import pillow_heif

    pillow_heif.register_heif_opener()
    arr, _ = photo_scene(1200, 900)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "HEIF", quality=92)
    return Sample(buf.getvalue(), [PHONE])


def screenshot() -> Sample:
    """A chat screen: status bar, contact header with avatar, messages with an OTP,
    a UPI ID and a phone number. PNG, no camera EXIF."""
    w, h = 1080, 2340
    img = Image.new("RGB", (w, h), (236, 229, 221))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, w, 80), fill=(7, 94, 84))
    d.text((40, 18), "9:41", fill="white", font=_font(40))
    d.text((800, 18), "Jio 4G  82%", fill="white", font=_font(36))
    d.rectangle((0, 80, w, 260), fill=(7, 94, 84))
    d.ellipse((110, 110, 230, 230), fill=(180, 200, 220), outline="white", width=4)
    d.text((260, 125), "Rahul Sharma", fill="white", font=_font(54))
    d.text((260, 195), "online", fill=(200, 230, 220), font=_font(34))
    msgs = [
        (300, "Your OTP is 482913. Do not share it."),
        (520, f"Pay me at {UPI} please"),
        (740, f"My number is {PHONE}"),
        (960, f"Mail me: {EMAIL}"),
        (1180, "SPECIMEN screenshot for tests"),
    ]
    for y, text in msgs:
        d.rounded_rectangle((60, y, 1020, y + 150), radius=24, fill="white")
        d.text((100, y + 45), text, fill="black", font=_font(46))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return Sample(buf.getvalue(), ["482913", UPI, PHONE, EMAIL, "Rahul Sharma"])


def id_card(qr: bool = True) -> Sample:
    """An Aadhaar-style card: photo, name, DOB, number and a QR code."""
    import cv2

    w, h = 1400, 880
    img = Image.new("RGB", (w, h), (250, 250, 245))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, w, 120), fill=(255, 153, 51))
    d.text((40, 30), "Government of India", fill="black", font=_font(56))
    d.text((900, 40), "SPECIMEN", fill=(160, 0, 0), font=_font(48))
    face = Image.fromarray(astronaut()).crop((130, 20, 370, 300)).resize((300, 350))
    img.paste(face, (60, 170))
    d.text((420, 190), "Name: Specimen Kumar", fill="black", font=_font(46))
    d.text((420, 270), "DOB: 01/01/1990", fill="black", font=_font(46))
    d.text((420, 350), "Gender: Male", fill="black", font=_font(46))
    d.text((360, 640), AADHAAR, fill="black", font=_font(82))
    d.text((440, 760), "Aadhaar - Mera Aadhaar, Meri Pehchan", fill="black", font=_font(34))
    if qr:
        enc = cv2.QRCodeEncoder.create()
        q = enc.encode("SPECIMEN-AADHAAR-SECURE-QR-DATA-0000")
        q = cv2.resize(q, (240, 240), interpolation=cv2.INTER_NEAREST)
        img.paste(Image.fromarray(q).convert("RGB"), (1100, 170))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return Sample(buf.getvalue(), [AADHAAR])


def pan_card_png() -> Sample:
    img = Image.new("RGB", (1200, 760), (230, 240, 250))
    d = ImageDraw.Draw(img)
    d.text((40, 30), "INCOME TAX DEPARTMENT", fill="black", font=_font(50))
    d.text((40, 110), "Permanent Account Number", fill="black", font=_font(40))
    d.text((40, 200), PAN, fill="black", font=_font(80))
    d.text((40, 360), "SPECIMEN", fill=(160, 0, 0), font=_font(48))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return Sample(buf.getvalue(), [PAN])


def transparent_png() -> Sample:
    """RGBA where secret text is painted into the colour channels of fully transparent pixels."""
    arr = np.zeros((300, 900, 4), np.uint8)
    arr[:, :, :3] = 255
    hidden = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(hidden).text((30, 100), f"PAN {PAN}", fill="black", font=_font(60))
    arr[:, :, :3] = np.asarray(hidden)
    arr[:, :, 3] = 0
    arr[200:, :, 3] = 255  # bottom strip visible
    buf = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(buf, "PNG")
    return Sample(buf.getvalue(), [PAN])




def cmyk_jpeg(ycck: bool = False) -> Sample:
    """The photo scene as a print-ready CMYK JPEG, as Pillow writes it (Adobe, inverted),
    with its own (non-default) quantisation tables; or as YCCK (Photoshop's default): the
    same picture with every block rebuilt from YCbCr and black and the Adobe marker saying
    so (needs a jpeglib that writes all four components)."""
    from unleak.formats.image import jpeg

    arr, _ = _scene()
    buf = io.BytesIO()
    Image.fromarray(jpeg.ink_to_rgb(jpeg.rgb_to_ink(arr))).convert("CMYK").save(buf, "JPEG", quality=83)
    data = buf.getvalue()
    if not ycck:
        return Sample(data, [PHONE])
    import os
    import tempfile

    import jpeglib

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "a.jpg"), os.path.join(tmp, "b.jpg")
        with open(src, "wb") as f:
            f.write(data)
        j = jpeglib.read_dct(src)
        with Image.open(io.BytesIO(data)) as im:
            ink = np.array(im)
        h, w = ink.shape[:2]
        jpeg._requantise(j, ink, [(0, 0, w, h)], jpeg._cmyk_planes(2))  # every block, as YCbCr and K
        for m in j.markers:
            c = bytearray(m.content)
            if str(m.type) == "JPEG_APP14" and c[:5] == b"Adobe":
                c[11] = 2  # YCCK
                m.content = bytes(c)
        j.write_dct(dst)
        with open(dst, "rb") as f:
            out = f.read()
    # libjpeg adds an Adobe marker of its own for the source's colour space (plain CMYK): take
    # it out, so that one marker, saying YCCK, is left.
    return Sample(_drop_app14(out, transform=0), [PHONE])


def _drop_app14(data: bytes, transform: int) -> bytes:
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF and data[pos + 1] != 0xDA:  # up to the scan
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        seg = data[pos + 4:pos + 2 + length]
        if data[pos + 1] == 0xEE and seg[:5] == b"Adobe" and len(seg) > 11 and seg[11] == transform:
            return data[:pos] + data[pos + 2 + length:]
        pos += 2 + length
    return data

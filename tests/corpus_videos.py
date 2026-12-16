"""Synthetic videos with planted leaks: a moving face (scikit-image's public-domain
astronaut), a car's number plate, and SPECIMEN cards with invented identifiers
that appear part-way through. Short and small, so tests stay quick."""

from __future__ import annotations

import io
import os
import tempfile
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from corpus import AADHAAR, PHONE
from corpus_images import _font, photo_scene

W, H, FPS, SECONDS = 960, 660, 10, 3
PAN = 140  # the camera pans this many pixels right over the clip, so everything moves


@dataclass
class Clip:
    data: bytes
    secrets: list[str]
    face_frames: dict[int, tuple[int, int, int, int]]  # frame -> where the face is
    card_frames: range  # frames that show the Aadhaar card


def _frames(fps: int = FPS, seconds: int = SECONDS, card: range | None = None):
    """The photo scene (face, car with plate, sign with a phone number), filmed with a
    slow pan; a SPECIMEN Aadhaar card is held up from 1.0 s to 2.5 s (or in ``card``)."""
    scene = Image.fromarray(photo_scene(1100, 756)[0])
    card = range(fps, int(2.5 * fps)) if card is None else card
    faces = {}
    n = fps * seconds
    for i in range(n):
        x = round(PAN * i / (n - 1))
        img = scene.crop((x, 40, x + W, 40 + H))
        faces[i] = (170 - x, 80, 230 - x, 150)  # the middle of the astronaut's face, panned
        if i in card:
            d = ImageDraw.Draw(img)
            d.rectangle((300, 380, 940, 520), fill="white")
            d.text((320, 395), "SPECIMEN Aadhaar", fill="black", font=_font(30))
            d.text((320, 445), AADHAAR, fill="black", font=_font(48))
        yield np.asarray(img)
    return faces, card


def _speech() -> np.ndarray:
    """The committed speech fixture (19 s, 16 kHz mono) as float32 at 48 kHz."""
    import av

    path = os.path.join(os.path.dirname(__file__), "fixtures", "speech_kyc.flac")
    out = []
    with av.open(path) as c:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=48000)
        for frame in c.decode(audio=0):
            out += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        out += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(out).astype(np.float32)


def _encode(container: str, codec: str, rotate: int = 0, audio: bool = True, gps: bool = True,
            speech: bool = False, card: range | None = None) -> bytes:
    """``rotate``: the rotation flag. As phones do, frames are stored turned the other
    way, so the clip still plays upright."""
    import av

    k = rotate // 90
    w, h = (H, W) if k % 2 else (W, H)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"clip.{container}")
        with av.open(path, "w") as out:
            if gps:
                out.metadata["location"] = "+19.0760+072.8777/"
            fps, seconds = (2, 20) if speech else (FPS, SECONDS)
            v = out.add_stream(codec, rate=fps)
            v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = w, h, "yuv420p"
            if rotate:
                v.set_display_rotation(rotate)
            a = out.add_stream("libopus" if container == "webm" else "aac", rate=48000) if audio else None
            for arr in _frames(fps, seconds, card):
                stored = np.ascontiguousarray(np.rot90(arr, -k)) if k else arr
                for p in v.encode(av.VideoFrame.from_ndarray(stored, format="rgb24")):
                    out.mux(p)
            for p in v.encode():
                out.mux(p)
            if a is not None:
                if speech:
                    tone = _speech()[None, :]
                else:
                    t = np.arange(48000 * seconds) / 48000
                    tone = (np.sin(2 * np.pi * 440 * t) * 0.2).astype(np.float32)[None, :]
                frame = av.AudioFrame.from_ndarray(tone, format="flt", layout="mono")
                frame.sample_rate, frame.pts = 48000, 0
                for p in a.encode(frame):
                    out.mux(p)
                for p in a.encode():
                    out.mux(p)
        with open(path, "rb") as f:
            return f.read()


def _faces_and_card():
    gen = _frames()
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


def speech_clip(container: str = "mp4") -> bytes:
    """20 s at 2 fps whose soundtrack is the speech fixture (Aadhaar, phone, OTP read out)."""
    return _encode(container, "libvpx-vp9" if container == "webm" else "libx264", speech=True, gps=False)


def clip(container: str = "mp4", rotate: int = 0, audio: bool = True, gps: bool = True) -> Clip:
    codec = "libvpx-vp9" if container == "webm" else "libx264"
    data = _encode(container, codec, rotate, audio, gps and container in ("mp4", "mov", "mkv"))
    faces, card = _faces_and_card()
    return Clip(data, [AADHAAR, PHONE], faces, card)


def frame_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


FLASH = range(13, 16)  # 0.3 s: between Detect's reads (frames 10, 20) and Verify's (12, 17)


def flash_clip() -> Clip:
    """The card shown for only 0.3 s, at no moment the regular reads look at."""
    data = _encode("mp4", "libx264", audio=False, gps=False, card=FLASH)
    return Clip(data, [AADHAAR], {}, FLASH)


HDR10 = (9, 16, 9, 1)  # BT.2020 primaries, PQ transfer, BT.2020 matrix, limited range


def hdr_clip(container: str = "mp4") -> Clip:
    """The scene as 10-bit HDR10: HEVC Main 10 in MP4, AV1 in WebM (as phones and the web
    carry HDR). Only the numbers' meaning is HDR; the picture is the usual one, at 16 bits."""
    import av

    codec = {"webm": "libsvtav1"}.get(container, "libx265")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"clip.{container}")
        with av.open(path, "w") as out:
            v = out.add_stream(codec, rate=FPS)
            v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = W, H, "yuv420p10le"
            cc = v.codec_context
            cc.color_primaries, cc.color_trc, cc.colorspace, cc.color_range = HDR10
            if codec == "libx265":
                cc.options = {"x265-params": "log-level=error", "preset": "ultrafast"}
            else:
                cc.options = {"preset": "12"}
            for arr in _frames():
                frame = av.VideoFrame.from_ndarray(arr.astype(np.uint16) * 257, format="rgb48le")
                for p in v.encode(frame):
                    out.mux(p)
            for p in v.encode():
                out.mux(p)
        with open(path, "rb") as f:
            data = f.read()
    faces, card = _faces_and_card()
    return Clip(data, [AADHAAR, PHONE], faces, card)


def two_track_clip() -> Clip:
    """An MP4 with two video tracks, as some phones and screen recorders write: the scene, and
    the scene played backwards (so the card shows at other moments), and a cover picture."""
    import av

    frames = list(_frames())
    second = frames[::-1]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "clip.mp4")
        with av.open(path, "w") as out:
            tracks = []
            for _ in range(2):
                v = out.add_stream("libx264", rate=FPS)
                v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = W, H, "yuv420p"
                tracks.append(v)
            cover = out.add_stream("mjpeg")
            cover.codec_context.width, cover.codec_context.height, cover.codec_context.pix_fmt = 64, 64, "yuvj420p"
            cover.disposition = av.stream.Disposition.attached_pic
            for v, seq in zip(tracks, (frames, second), strict=True):
                for arr in seq:
                    for p in v.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                        out.mux(p)
                for p in v.encode():
                    out.mux(p)
            for p in cover.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")):
                out.mux(p)
            for p in cover.encode():
                out.mux(p)
        with open(path, "rb") as f:
            data = f.read()
    faces, card = _faces_and_card()
    return Clip(data, [AADHAAR, PHONE], faces, card)

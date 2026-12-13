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


def _frames():
    """The photo scene (face, car with plate, sign with a phone number), filmed with a
    slow pan; a SPECIMEN Aadhaar card is held up from 1.0 s to 2.5 s."""
    scene = Image.fromarray(photo_scene(1100, 756)[0])
    card = range(FPS, int(2.5 * FPS))
    faces = {}
    n = FPS * SECONDS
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


def _encode(container: str, codec: str, rotate: int = 0, audio: bool = True, gps: bool = True) -> bytes:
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
            v = out.add_stream(codec, rate=FPS)
            v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = w, h, "yuv420p"
            if rotate:
                v.set_display_rotation(rotate)
            a = out.add_stream("libopus" if container == "webm" else "aac", rate=48000) if audio else None
            for arr in _frames():
                stored = np.ascontiguousarray(np.rot90(arr, -k)) if k else arr
                for p in v.encode(av.VideoFrame.from_ndarray(stored, format="rgb24")):
                    out.mux(p)
            for p in v.encode():
                out.mux(p)
            if a is not None:
                t = np.arange(48000 * SECONDS) / 48000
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


def clip(container: str = "mp4", rotate: int = 0, audio: bool = True, gps: bool = True) -> Clip:
    codec = "libvpx-vp9" if container == "webm" else "libx264"
    data = _encode(container, codec, rotate, audio, gps and container in ("mp4", "mov", "mkv"))
    faces, card = _faces_and_card()
    return Clip(data, [AADHAAR, PHONE], faces, card)


def frame_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()

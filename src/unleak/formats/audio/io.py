"""Read audio for the recogniser, and write it back with chosen moments replaced by a tone.

Frames are streamed, never held whole, so hour-long recordings use little memory.
Lossless input (WAV, FLAC) stays lossless, so every untouched sample is
bit-identical; lossy input is re-encoded once with the same codec at a similar
bit rate. Tags (names, titles, comments, location) and cover art are dropped.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from unleak.core.contracts import FileKind

RATE16K = 16000
CONTAINER = {FileKind.WAV: "wav", FileKind.MP3: "mp3", FileKind.FLAC: "flac", FileKind.OGG: "ogg",
             FileKind.M4A: "ipod"}
_OPUS_RATES = {8000, 12000, 16000, 24000, 48000}
TONE_HZ, TONE_LEVEL, FADE_S = 1000.0, 0.12, 0.01  # about -18 dBFS: plainly a bleep, not painful


class AudioError(ValueError):
    pass


def max_seconds() -> float:
    return float(os.environ.get("UNLEAK_AUDIO_MAX_SECONDS", "3600"))


@dataclass
class Info:
    codec: str
    rate: int
    channels: int
    duration: float
    bit_rate: int
    metadata: dict[str, str]
    extra_streams: list[str]  # cover art and anything that is not the audio


def _open(path: str):
    import av

    try:
        return av.open(path)
    except (av.FFmpegError, UnicodeDecodeError) as exc:  # PyAV 18 decodes damaged metadata on open
        raise AudioError("the audio could not be read") from exc


def probe(path: str) -> Info:
    with _open(path) as c:
        if not c.streams.audio:
            raise AudioError("no audio stream")
        a = c.streams.audio[0]
        cc = a.codec_context
        tags = dict(c.metadata)
        for s in c.streams:
            tags.update({f"{s.type}:{k}": v for k, v in s.metadata.items()})
        duration = float(c.duration / 1_000_000) if c.duration else (
            float(a.duration * a.time_base) if a.duration else 0.0)
        extra = [s.type for s in c.streams if s is not a]
        codec = {"mp3float": "mp3", "aac_fixed": "aac"}.get(cc.name, cc.name)
        return Info(codec, cc.sample_rate, cc.channels, duration, int(cc.bit_rate or c.bit_rate or 0),
                    tags, extra)


def decode_16k(path: str, stream_index: int = 0) -> np.ndarray:
    """Mono float32 at 16 kHz, for the recogniser."""
    import av

    out = []
    with _open(path) as c:
        if not c.streams.audio:
            return np.zeros(0, np.float32)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE16K)
        # The header's duration can lie: stop at the limit, counted on what is decoded.
        cap, total = int((max_seconds() + 1) * RATE16K), 0
        for frame in c.decode(c.streams.audio[stream_index]):
            for f in resampler.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
                total += out[-1].size
            if total > cap:
                raise AudioError(f"recording longer than {max_seconds():.0f} s")
        for f in resampler.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


def encoder_for(kind: FileKind, info_codec: str, rate: int) -> tuple[str, int, dict]:
    """(codec, sample rate, options) to write ``kind`` with."""
    if kind is FileKind.WAV:
        return (info_codec if info_codec.startswith("pcm_") else "pcm_s16le"), rate, {}
    if kind is FileKind.FLAC:
        return "flac", rate, {}
    if kind is FileKind.MP3:
        return "libmp3lame", rate, {}
    if kind is FileKind.OGG:
        # FFmpeg's own Vorbis encoder is stereo-only and experimental: Ogg comes back as Opus.
        return "libopus", rate if rate in _OPUS_RATES else 48000, {}
    return "aac", rate, {}


class ToneEditor:
    """Streams decoded frames through: samples inside ``ranges`` (seconds) become a
    tone with short fades, everything else passes through untouched."""

    def __init__(self, ranges: list[tuple[float, float]], rate: int, layout: str):
        self.ranges = sorted(ranges)
        self.rate = rate
        self.layout = layout
        self.pos = 0  # samples seen so far

    def edit(self, frame):
        import av

        if not self.ranges:
            self.pos += frame.samples
            return frame
        arr = frame.to_ndarray()
        planar = frame.format.is_planar
        n = frame.samples
        s0, s1 = self.pos, self.pos + n
        self.pos = s1
        hit = [(max(s0, int(a * self.rate)), min(s1, int(np.ceil(b * self.rate)))) for a, b in self.ranges]
        hit = [(a, b) for a, b in hit if a < b]
        if not hit:
            return frame
        data = arr if planar else arr.reshape(-1, len(frame.layout.channels)).T
        data = data.astype(np.float64)
        scale = _full_scale(frame.format.name)
        for a, b in hit:
            idx = np.arange(a, b)
            t = idx / self.rate
            tone = np.sin(2 * np.pi * TONE_HZ * t) * TONE_LEVEL
            # Fade in and out over 10 ms at the range edges, so there is no click.
            for ra, rb in self.ranges:
                ra_s, rb_s = int(ra * self.rate), int(np.ceil(rb * self.rate))
                if ra_s <= a and b <= rb_s:
                    fade = np.minimum(1.0, np.minimum(idx - ra_s, rb_s - idx) / max(1, FADE_S * self.rate))
                    tone *= np.clip(fade, 0.0, 1.0)
                    break
            data[:, a - s0:b - s0] = tone * scale
        out = data.astype(arr.dtype) if planar else data.T.reshape(1, -1).astype(arr.dtype)
        new = av.AudioFrame.from_ndarray(out, format=frame.format.name, layout=frame.layout.name)
        new.sample_rate, new.pts, new.time_base = frame.sample_rate, frame.pts, frame.time_base
        return new


def _full_scale(fmt: str) -> float:
    return {"s16": 32767.0, "s16p": 32767.0, "s32": 2147483647.0, "s32p": 2147483647.0,
            "u8": 127.0, "u8p": 127.0}.get(fmt, 1.0)


def rewrite(src: str, dst: str, kind: FileKind, ranges: list[tuple[float, float]]) -> None:
    import av

    info = probe(src)
    codec, rate, options = encoder_for(kind, info.codec, info.rate)
    with _open(src) as inp, av.open(dst, "w", format=CONTAINER[kind]) as out:
        ain = inp.streams.audio[0]
        layout = ain.codec_context.layout.name
        aout = out.add_stream(codec, rate=rate)
        aout.codec_context.layout = layout
        if info.bit_rate and codec in ("libmp3lame", "aac", "libopus"):
            aout.codec_context.bit_rate = min(max(info.bit_rate, 64_000), 320_000)
        if options:
            aout.codec_context.options = options
        editor = ToneEditor(ranges, info.rate, layout)
        to_enc = av.AudioResampler(format=aout.codec_context.format.name, layout=layout, rate=rate)

        def push(frames):
            for f in frames:  # PyAV buffers to the encoder's frame size itself
                f.pts = None
                for p in aout.encode(f):
                    out.mux(p)

        for frame in inp.decode(ain):
            push(to_enc.resample(editor.edit(frame)))
        push(to_enc.resample(None))
        for p in aout.encode():
            out.mux(p)

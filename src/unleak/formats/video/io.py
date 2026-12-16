"""Decode a video frame by frame, and write it back with only the redacted pixels changed.

* Frames are handed out as the viewer sees them (rotation applied) and written
  that way, with no rotation flag left to trip up a player.
* 10-bit and HDR video stays 10-bit, with its colour primaries, transfer curve and
  matrix (HEVC Main 10; WebM as AV1). Frames are painted at 16 bits per channel.
* Every frame keeps its timestamp, so variable frame rates and the audio stay in sync.
* Audio is copied packet for packet (bit-identical), or dropped on request.
* Nothing else is carried over: container and stream metadata (GPS location,
  camera make and model, creation time), subtitle, data and attachment streams
  (camera telemetry, cover art) are all left out.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from unleak.core.contracts import FileKind

# Output container and video codec per input kind.
CONTAINER = {FileKind.MP4: "mp4", FileKind.MOV: "mov", FileKind.MKV: "matroska", FileKind.WEBM: "webm"}
CODEC = {FileKind.MP4: "libx264", FileKind.MOV: "libx264", FileKind.MKV: "libx264", FileKind.WEBM: "libvpx-vp9"}
# 10-bit and HDR video stays 10-bit: HEVC Main 10, which is what phones record HDR in (and
# tagged hvc1, which Apple players need); WebM, whose VP9 here is 8-bit only, as AV1.
DEEP_CODEC = {FileKind.MP4: "libx265", FileKind.MOV: "libx265", FileKind.MKV: "libx265", FileKind.WEBM: "libsvtav1"}
# Visually lossless at normal viewing; redacted areas are solid anyway.
ENCODER_OPTIONS = {
    "libx264": {"crf": "18", "preset": "fast"},
    "libvpx-vp9": {"crf": "30", "b": "0", "deadline": "good", "cpu-used": "4", "row-mt": "1"},
    "libx265": {"crf": "18", "preset": "fast", "x265-params": "log-level=error"},
    "libsvtav1": {"crf": "28", "preset": "8"},
}
# How the picture's numbers become colours: carried over, so HDR (BT.2020 with PQ or HLG)
# stays HDR instead of being shown as washed-out SDR.
_COLOUR = ("color_primaries", "color_trc", "colorspace", "color_range")
WEBM_AUDIO = {"opus", "vorbis"}


class VideoError(ValueError):
    pass


def max_seconds() -> float:
    return float(os.environ.get("UNLEAK_VIDEO_MAX_SECONDS", "600"))


MAX_FRAME_PIXELS = 3840 * 2160  # 4K
MAX_FPS = 240  # with max_seconds, a bound on frames whatever the container claims


def _check_frame(width: int, height: int) -> None:
    if width * height > MAX_FRAME_PIXELS:
        raise VideoError("video larger than 4K")


@dataclass
class Info:
    width: int  # displayed (rotation applied)
    height: int
    frames: int
    fps: float
    duration: float
    rotation: int
    audio: str | None  # codec name of the first audio stream
    extra_streams: list[str]  # subtitle, data and attachment streams (never written out)
    metadata: dict[str, str]  # container and stream tags
    codec: str = ""
    depth: int = 8  # bits per sample
    colour: tuple = ()  # primaries, transfer, matrix, range
    tracks: int = 1  # video streams that are moving pictures (cover art is not one)


def _tracks(c) -> list:
    """Video streams that are moving pictures: a still attached as cover art is not one."""
    import av

    attached = getattr(getattr(av.stream, "Disposition", None), "attached_pic", 0)
    return [s for s in c.streams.video if not (int(getattr(s, "disposition", 0) or 0) & int(attached))]


def _open(path: str):
    import av

    try:
        return av.open(path)
    except (av.FFmpegError, UnicodeDecodeError) as exc:  # PyAV 18 decodes damaged metadata on open
        raise VideoError("the video could not be read") from exc


def probe(path: str, track: int = 0) -> Info:
    """What video track ``track`` holds (the container's tags and other streams with it)."""
    with _open(path) as c:
        tracks = _tracks(c)
        if not tracks:
            raise VideoError("no video stream")
        if track >= len(tracks):
            raise VideoError(f"no video track {track + 1}")
        v = tracks[track]
        if v.codec_context is None:
            raise VideoError("the video's codec could not be opened")
        _check_frame(v.codec_context.width, v.codec_context.height)
        frames, rotation, depth, limit = 0, 0, 8, max_seconds()
        # The container's duration and size can lie: count and measure what is decoded.
        for frame in c.decode(v):
            if frames == 0:
                rotation, depth = int(frame.rotation or 0) % 360, bits(frame)
            frames += 1
            _check_frame(frame.width, frame.height)
            if frames > limit * MAX_FPS or (frame.time is not None and frame.time > limit + 1):
                raise VideoError(f"video longer than {limit:.0f} s")
        if frames == 0:
            raise VideoError("no frame of the video could be decoded")
        cc = v.codec_context
        w, h = (cc.height, cc.width) if rotation in (90, 270) else (cc.width, cc.height)
        duration = float(c.duration / 1_000_000) if c.duration else (
            float(v.duration * v.time_base) if v.duration else 0.0)
        audio = c.streams.audio[0].codec_context.name if c.streams.audio else None
        extra = [s.type for s in c.streams if s.type not in ("video", "audio")]
        extra += ["cover picture"] * (len(c.streams.video) - len(tracks))
        tags = dict(c.metadata)
        for s in c.streams:
            tags.update({f"{s.type}:{k}": val for k, val in s.metadata.items()})
        fps = float(v.average_rate) if v.average_rate else (frames / duration if duration else 0.0)
        colour = tuple(int(getattr(cc, name) or 0) for name in _COLOUR)
        return Info(w, h, frames, fps, duration, rotation, audio, extra, tags, cc.name, depth, colour,
                    len(tracks))


def frames(path: str, track: int = 0) -> Iterator[tuple[int, np.ndarray]]:
    """(index, RGB frame as displayed) for every frame of video track ``track``."""
    with _open(path) as c:
        v = _tracks(c)[track]
        v.thread_type = "AUTO"
        for i, frame in enumerate(c.decode(v)):
            yield i, _upright(frame)


class _Soundtrack:
    """Re-encodes a video's audio with tones over the given moments (same codec family:
    AAC, or Opus in WebM)."""

    def __init__(self, out, ain, kind: FileKind, bleeps: list[tuple[float, float]]):
        import av

        from unleak.formats.audio.io import ToneEditor

        cc = ain.codec_context
        codec = "libopus" if kind is FileKind.WEBM else "aac"
        rate = cc.sample_rate if (codec != "libopus" or cc.sample_rate in (8000, 12000, 16000, 24000, 48000)) \
            else 48000
        self.out = out
        self.stream = out.add_stream(codec, rate=rate)
        self.stream.codec_context.layout = cc.layout.name
        if cc.bit_rate:
            self.stream.codec_context.bit_rate = min(max(cc.bit_rate, 64_000), 320_000)
        self.editor = ToneEditor(bleeps, cc.sample_rate, cc.layout.name)
        self.resampler = av.AudioResampler(format=self.stream.codec_context.format.name, layout=cc.layout.name,
                                           rate=rate)

    def _push(self, frames) -> None:
        for f in frames:  # PyAV buffers to the encoder's frame size itself
            f.pts = None
            for p in self.stream.encode(f):
                self.out.mux(p)

    def feed(self, packet) -> None:
        for frame in packet.decode():
            self._push(self.resampler.resample(self.editor.edit(frame)))

    def finish(self) -> None:
        self._push(self.resampler.resample(None))
        for p in self.stream.encode():
            self.out.mux(p)


def _first_frame(path: str, track: int = 0) -> tuple[int, int]:
    """(rotation, bits per sample) of a track's first frame."""
    with _open(path) as c:
        for frame in c.decode(_tracks(c)[track]):
            return int(frame.rotation or 0) % 360, bits(frame)
    return 0, 8


def bits(frame) -> int:
    return max((c.bits for c in frame.format.components), default=8)


def output_codec(kind: FileKind, deep: bool) -> str:
    return DEEP_CODEC[kind] if deep else CODEC[kind]


def _upright(frame, fmt: str = "rgb24") -> np.ndarray:
    arr = frame.to_ndarray(format=fmt)
    k = (int(frame.rotation or 0) % 360) // 90  # rotation is anticlockwise
    return np.ascontiguousarray(np.rot90(arr, k)) if k else arr


class _Track:
    """One video track being rewritten: its encoder, size and frame count."""

    def __init__(self, out, vin, src: str, n: int, kind: FileKind, threads: int):
        rotation, depth = _first_frame(src, n)
        cw, ch = vin.codec_context.width, vin.codec_context.height
        self.w, self.h = (ch, cw) if rotation in (90, 270) else (cw, ch)
        even = self.w % 2 == 0 and self.h % 2 == 0
        # AV1 here takes 4:2:0 only: an odd-sized 10-bit WebM stays 8-bit VP9.
        deep = depth > 8 and (even or kind is not FileKind.WEBM)
        codec = output_codec(kind, deep)
        self.n, self.vin, self.index = n, vin, 0
        self.out = out.add_stream(codec, rate=vin.average_rate or 30)
        self.out.time_base = vin.time_base
        cc = self.out.codec_context
        cc.time_base = vin.time_base
        cc.options = dict(ENCODER_OPTIONS[codec])
        if threads:
            cc.thread_count = threads
        if codec == "libx265" and kind in (FileKind.MP4, FileKind.MOV):
            self.out.codec_tag = "hvc1"
        for name in _COLOUR:
            setattr(cc, name, getattr(vin.codec_context, name))
        cc.width, cc.height = self.w, self.h
        # 4:2:0 needs even sizes; odd sizes keep full chroma rather than lose a pixel.
        cc.pix_fmt = ("yuv420p" if even else "yuv444p") + ("10le" if deep else "")
        self.fmt = "rgb48le" if deep else "rgb24"


def rewrite(src: str, dst: str, kind: FileKind, paint: Callable[[int, int, np.ndarray], None],
            keep_audio: bool = True, threads: int = 0, bleeps: list[tuple[float, float]] | None = None) -> None:
    """Decode ``src``, let ``paint(track, index, frame)`` edit each displayed frame of every
    video track in place, and encode the result to ``dst`` with the same timestamps.

    Audio is copied packet for packet, unless ``bleeps`` (seconds) is given: then it is
    decoded, those moments are replaced with a tone, and it is encoded again."""
    import av

    with _open(src) as inp:
        vins = _tracks(inp)
        for v in vins:
            v.thread_type = "AUTO"
        ain = inp.streams.audio[0] if (keep_audio and inp.streams.audio) else None
        if ain is not None and kind is FileKind.WEBM and ain.codec_context.name not in WEBM_AUDIO and not bleeps:
            raise VideoError(f"WebM cannot carry {ain.codec_context.name} audio; run with the audio dropped")
        with av.open(dst, "w", format=CONTAINER[kind]) as out:
            # Sizes and depths must be set before anything is written, and audio may come first.
            tracks = {v.index: _Track(out, v, src, n, kind, threads) for n, v in enumerate(vins)}
            sound = _Soundtrack(out, ain, kind, bleeps) if (ain is not None and bleeps) else None
            aout = out.add_stream_from_template(ain) if (ain is not None and sound is None) else None
            for packet in inp.demux(*vins, *([ain] if ain is not None else [])):
                t = tracks.get(packet.stream.index) if packet.stream.type == "video" else None
                if t is not None:
                    for frame in packet.decode():  # frames come out of the decoder in display order
                        arr = _upright(frame, t.fmt)
                        if arr.shape[:2] != (t.h, t.w):
                            raise VideoError("the frame size changes mid-video")
                        paint(t.n, t.index, arr)
                        t.index += 1
                        new = av.VideoFrame.from_ndarray(arr, format=t.fmt)
                        new.pts, new.time_base = frame.pts, frame.time_base
                        # The same matrix and range back as on the way in: untouched pixels
                        # return to the numbers they came from.
                        new.colorspace, new.color_range = frame.colorspace, frame.color_range
                        for p in t.out.encode(new):
                            out.mux(p)
                elif sound is not None:
                    sound.feed(packet)
                elif aout is not None and packet.dts is not None:
                    packet.stream = aout
                    out.mux(packet)
            for t in tracks.values():
                if t.index == 0:
                    raise VideoError("no frame of the video could be decoded")
                for p in t.out.encode():
                    out.mux(p)
            if sound is not None:
                sound.finish()

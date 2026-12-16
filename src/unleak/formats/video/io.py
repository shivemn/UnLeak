"""Decode a video frame by frame, and write it back with only the redacted pixels changed.

* Frames are handed out as the viewer sees them (rotation applied) and written
  that way, with no rotation flag left to trip up a player.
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
# Visually lossless at normal viewing; redacted areas are solid anyway.
ENCODER_OPTIONS = {
    "libx264": {"crf": "18", "preset": "fast"},
    "libvpx-vp9": {"crf": "30", "b": "0", "deadline": "good", "cpu-used": "4", "row-mt": "1"},
}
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


def _open(path: str):
    import av

    try:
        return av.open(path)
    except (av.FFmpegError, UnicodeDecodeError) as exc:  # PyAV 18 decodes damaged metadata on open
        raise VideoError("the video could not be read") from exc


def probe(path: str) -> Info:
    with _open(path) as c:
        if not c.streams.video:
            raise VideoError("no video stream")
        v = c.streams.video[0]
        if v.codec_context is None:
            raise VideoError("the video's codec could not be opened")
        _check_frame(v.codec_context.width, v.codec_context.height)
        frames, rotation, limit = 0, 0, max_seconds()
        # The container's duration and size can lie: count and measure what is decoded.
        for frame in c.decode(v):
            if frames == 0:
                rotation = int(frame.rotation or 0) % 360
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
        extra += [f"video #{i + 1}" for i in range(1, len(c.streams.video))]
        tags = dict(c.metadata)
        for s in c.streams:
            tags.update({f"{s.type}:{k}": val for k, val in s.metadata.items()})
        fps = float(v.average_rate) if v.average_rate else (frames / duration if duration else 0.0)
        return Info(w, h, frames, fps, duration, rotation, audio, extra, tags)


def frames(path: str) -> Iterator[tuple[int, np.ndarray]]:
    """(index, RGB frame as displayed) for every frame of the first video stream."""
    with _open(path) as c:
        v = c.streams.video[0]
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


def _first_rotation(path: str) -> int:
    with _open(path) as c:
        for frame in c.decode(video=0):
            return int(frame.rotation or 0) % 360
    return 0


def _upright(frame) -> np.ndarray:
    arr = frame.to_ndarray(format="rgb24")
    k = (int(frame.rotation or 0) % 360) // 90  # rotation is anticlockwise
    return np.ascontiguousarray(np.rot90(arr, k)) if k else arr


def rewrite(src: str, dst: str, kind: FileKind, paint: Callable[[int, np.ndarray], None],
            keep_audio: bool = True, threads: int = 0, bleeps: list[tuple[float, float]] | None = None) -> None:
    """Decode ``src``, let ``paint(index, frame)`` edit each displayed frame in place,
    and encode the result to ``dst`` with the same timestamps.

    Audio is copied packet for packet, unless ``bleeps`` (seconds) is given: then it is
    decoded, those moments are replaced with a tone, and it is encoded again."""
    import av

    with _open(src) as inp:
        vin = inp.streams.video[0]
        vin.thread_type = "AUTO"
        ain = inp.streams.audio[0] if (keep_audio and inp.streams.audio) else None
        if ain is not None and kind is FileKind.WEBM and ain.codec_context.name not in WEBM_AUDIO and not bleeps:
            raise VideoError(f"WebM cannot carry {ain.codec_context.name} audio; run with the audio dropped")
        with av.open(dst, "w", format=CONTAINER[kind]) as out:
            codec = CODEC[kind]
            vout = out.add_stream(codec, rate=vin.average_rate or 30)
            vout.time_base = vin.time_base
            vout.codec_context.time_base = vin.time_base
            vout.codec_context.options = dict(ENCODER_OPTIONS[codec])
            if threads:
                vout.codec_context.thread_count = threads
            # The size must be set before anything is written, and audio may come first.
            rotation = _first_rotation(src)
            cw, ch = vin.codec_context.width, vin.codec_context.height
            w, h = (ch, cw) if rotation in (90, 270) else (cw, ch)
            vout.codec_context.width, vout.codec_context.height = w, h
            # 4:2:0 needs even sizes; odd sizes keep full chroma rather than lose a pixel.
            vout.codec_context.pix_fmt = "yuv420p" if w % 2 == 0 and h % 2 == 0 else "yuv444p"
            sound = _Soundtrack(out, ain, kind, bleeps) if (ain is not None and bleeps) else None
            aout = out.add_stream_from_template(ain) if (ain is not None and sound is None) else None
            index = 0  # frames come out of the decoder in display order
            streams = [vin] + ([ain] if ain is not None else [])
            for packet in inp.demux(*streams):
                if packet.stream is vin:
                    for frame in packet.decode():
                        arr = _upright(frame)
                        if arr.shape[:2] != (h, w):
                            raise VideoError("the frame size changes mid-video")
                        paint(index, arr)
                        index += 1
                        new = av.VideoFrame.from_ndarray(arr, format="rgb24")
                        new.pts, new.time_base = frame.pts, frame.time_base
                        for p in vout.encode(new):
                            out.mux(p)
                elif sound is not None:
                    sound.feed(packet)
                elif aout is not None and packet.dts is not None:
                    packet.stream = aout
                    out.mux(packet)
            if index == 0:
                raise VideoError("no frame of the video could be decoded")
            for p in vout.encode():
                out.mux(p)
            if sound is not None:
                sound.finish()


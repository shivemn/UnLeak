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
    except av.FFmpegError as exc:
        raise VideoError("the video could not be read") from exc


def probe(path: str) -> Info:
    with _open(path) as c:
        if not c.streams.video:
            raise VideoError("no video stream")
        v = c.streams.video[0]
        frames, rotation = 0, 0
        for frame in c.decode(v):
            if frames == 0:
                rotation = int(frame.rotation or 0) % 360
            frames += 1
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
            keep_audio: bool = True, threads: int = 0) -> None:
    """Decode ``src``, let ``paint(index, frame)`` edit each displayed frame in place,
    and encode the result to ``dst`` with the same timestamps."""
    import av

    with _open(src) as inp:
        vin = inp.streams.video[0]
        vin.thread_type = "AUTO"
        ain = inp.streams.audio[0] if (keep_audio and inp.streams.audio) else None
        if ain is not None and kind is FileKind.WEBM and ain.codec_context.name not in WEBM_AUDIO:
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
            aout = out.add_stream_from_template(ain) if ain is not None else None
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
                elif aout is not None and packet.dts is not None:
                    packet.stream = aout
                    out.mux(packet)
            for p in vout.encode():
                out.mux(p)


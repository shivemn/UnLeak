"""Video adapter: find faces, number plates, QR codes and on-screen identifiers in
every frame, redact them, and check the result by watching it again.

* Faces are looked for in every frame, plates in every second frame, and text
  and QR codes about once a second (OCR is slow), and also wherever part of the
  picture jumps (a cut, a caption popping up: see ``_Jumps``), so text shown for
  a moment between those reads is not missed. Detections are linked into tracks
  and turned into short, time-ranged edits (see ``track``).
* Apply re-encodes the video with the edits painted in (solid fill; faces may be
  blurred), keeps every frame's timestamp, and copies the audio unchanged, or
  drops it. Metadata, subtitles and data streams are never carried over.
* Verify decodes the output again and samples it at other moments than Detect
  did, and wherever the picture jumps, so a detector that missed something on one
  frame gets another chance.
* Every video track is handled this way and kept (part ``video`` for the first,
  ``video:1`` and so on for the others); a cover picture is dropped.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections import defaultdict

import numpy as np

from unleak.core.contracts import (
    Box,
    Detection,
    Edit,
    EditAction,
    EntityType,
    FileKind,
    Finding,
    FindingType,
    JobOptions,
    Location,
    Plan,
    QualityReport,
    RedactStyle,
    Severity,
    VerifyReport,
    mask,
)
from unleak.formats.base import DetectResult, register
from unleak.formats.video import io
from unleak.formats.video import track as T  # noqa: N812

PART = "video"  # the first video track; others are "video:1", "video:2" and so on
AUDIO_PART = "audio"


def track_part(n: int) -> str:
    return PART if n == 0 else f"{PART}:{n}"


def track_of(part: str) -> int | None:
    if part == PART:
        return 0
    head, _, n = part.partition(":")
    return int(n) if head == PART and n.isdigit() else None
DETECT_SIDE = 960  # faces and plates per frame: smaller is faster, and faces in video are large enough
OCR_EVERY_S = 1.0
VERIFY_EVERY_S = 0.5
BRIDGE_S = 3.0  # an object back in the same place within this long was there all along
_TEXT = frozenset(EntityType) - {EntityType.FACE, EntityType.PLATE, EntityType.QR_CODE}
# Tags any muxer writes: no personal data. Everything else is reported.
_BENIGN_TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder", "language", "vendor_id",
                "handler_name", "duration"}
_GENERIC_HANDLERS = {"VideoHandler", "SoundHandler", "Core Media Video", "Core Media Audio", ""}
_LOCATION_HINTS = ("location", "gps", "xyz", "iso6709")


def _scratch_dir() -> str | None:
    return os.environ.get("UNLEAK_TMPDIR") or ("/dev/shm" if os.path.isdir("/dev/shm") else None)  # noqa: S108


class _Files:
    """The input (and output) as files: FFmpeg reads containers by seeking."""

    def __init__(self, data: bytes):
        self.dir = tempfile.TemporaryDirectory(dir=_scratch_dir())
        self.src = os.path.join(self.dir.name, "in")
        self.dst = os.path.join(self.dir.name, "out")
        with open(self.src, "wb") as f:
            f.write(data)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.dir.cleanup()


class _Jumps:
    """Frames where part of the picture jumps from one frame to the next: a cut, or a
    caption or a card popping up. Text there is read even between the regular reads, so
    something shown for less than a second is not missed. Reads beyond the regular ones
    are limited to about one a second on average (a fast pan makes jumps everywhere)."""

    THUMB = (64, 36)  # 16 x 9 cells of 4 x 4 pixels
    # Mean change of a cell, out of 255, in at least two cells. Measured on a panning clip:
    # edges sliding by move a cell by up to about 30, a card appearing by about 190; the
    # strokes of a caption popping up move their cells by roughly 50 to 100.
    JUMP, CELLS = 45.0, 2
    PER_SECOND, BURST = 1.0, 3.0

    def __init__(self, fps: float):
        self.prev = None
        self.per_frame = self.PER_SECOND / max(fps, 1.0)
        self.credit = self.BURST

    def __call__(self, img: np.ndarray) -> bool:
        """Whether to read this frame too (call it for every frame, in order)."""
        import cv2

        grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        thumb = cv2.resize(grey, self.THUMB, interpolation=cv2.INTER_AREA).astype(np.int16)
        prev, self.prev = self.prev, thumb
        self.credit = min(self.BURST, self.credit + self.per_frame)
        if prev is None or self.credit < 1.0:
            return False
        h, w = self.THUMB[1] // 4, self.THUMB[0] // 4
        cells = np.abs(thumb - prev).reshape(h, 4, w, 4).mean(axis=(1, 3))
        if np.count_nonzero(cells > self.JUMP) < self.CELLS:
            return False
        self.credit -= 1.0
        return True


def _small(img: np.ndarray):
    from unleak.formats.image.detect import scaled

    return scaled(img, DETECT_SIDE)


def _up(box: Box, s: float) -> Box:
    return Box(x0=box.x0 / s, y0=box.y0 / s, x1=box.x1 / s, y1=box.y1 / s)


def _when(frame: int, fps: float) -> str:
    t = frame / fps if fps else 0.0
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _check_size(info: io.Info) -> None:
    if info.duration > io.max_seconds():
        raise io.VideoError(f"video longer than {io.max_seconds():.0f} s")
    if info.width * info.height > 3840 * 2160:
        raise io.VideoError("video larger than 4K")


def _read_frame(img: np.ndarray, faces: bool, plates: bool, text: bool, entities, face_score: float = 0.6):
    """Everything the detectors find on one frame, in full-frame coordinates."""
    from unleak.formats.image import detect as D  # noqa: N812

    small, s = _small(img)
    jobs = {}
    if faces:
        jobs["faces"] = lambda: D.faces(small, min_score=face_score)
    if plates:
        jobs["plates"] = lambda: D.plates(small)
    if text:
        jobs["rows"] = lambda: D.ocr_rows(img)
        jobs["qr"] = lambda: D.qr_codes(img)
    res = D.run_all(**jobs) if jobs else {}
    found = [f.__class__(f.entity, _up(f.box, s), f.confidence, f.detector, f.preview, f.secret)
             for f in res.get("faces", []) + res.get("plates", [])]
    rows = res.get("rows", [])
    if text:
        found += D.text_pii(rows, entities, False, img) + res.get("qr", [])
    return found, rows


class VideoAdapter:
    def __init__(self, kind: FileKind):
        self.kind = kind

    # ---- detect -----------------------------------------------------------------

    def _detect_track(self, src: str, n: int, options: JobOptions) -> tuple[list, list, str, io.Info]:
        info = io.probe(src, n)
        _check_size(info)
        fps = info.fps or 30.0
        ocr_every = max(1, round(fps * OCR_EVERY_S))
        sightings: dict[EntityType, list[T.Sighting]] = defaultdict(list)
        jumped = _Jumps(fps)
        for i, img in io.frames(src, n):
            jump = jumped(img)
            found, _ = _read_frame(img, faces=True, plates=i % 2 == 0, text=i % ocr_every == 0 or jump,
                                   entities=options.entities)
            for d in found:
                if options.entities is None or d.entity in options.entities:
                    sightings[d.entity].append(T.Sighting(i, d.box, d.confidence, d.detector,
                                                          d.preview, d.secret))
        visual_gap, text_gap = max(2, round(fps * 0.5)), ocr_every * 2
        tracks = T.link(sightings, {e: (text_gap if e in _TEXT or e is EntityType.QR_CODE else visual_gap)
                                    for e in sightings}, bridge=round(fps * BRIDGE_S))
        hold = {e: (ocr_every if e in _TEXT or e is EntityType.QR_CODE else max(2, round(fps * 0.2)))
                for e in sightings}
        segs = T.segments(tracks, hold, max(4, round(fps * 0.25)), info.frames, info.width, info.height)
        detections, secrets = [], []
        label = "" if info.tracks == 1 else f" (video track {n + 1})"
        for s in segs:
            detections.append(Detection(
                entity=s.entity, location=Location(part=track_part(n), start=s.start, end=s.end, box=s.box),
                confidence=min(s.confidence, 0.99), detector=s.detector,
                preview=f"{s.preview or s.entity.value} {_when(s.start, fps)}-{_when(s.end, fps)}{label}"))
            secrets.append(s.secret or "")
        note = (f"video{label}: {info.frames} frames, {info.duration:.1f} s at {fps:.2f} fps, "
                f"{len(tracks)} object track(s)")
        return detections, secrets, note, info

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        detections, secrets, notes = [], [], []
        with _Files(data) as f:
            info = io.probe(f.src)
            for n in range(info.tracks):
                found, values, note, _ = self._detect_track(f.src, n, options)
                detections += found
                secrets += values
                notes.append(note)
        extra = []
        if info.audio and options.drop_audio:
            extra.append(Edit(action=EditAction.REDACT, location=Location(part=AUDIO_PART),
                              reason="audio track removed"))
        elif info.audio and _speech_available():
            from unleak.formats.audio import adapter as audio
            from unleak.formats.audio import io as audio_io

            with _Files(data) as f:
                said, said_secrets, n_words = audio.detections(audio_io.decode_16k(f.src), options.entities,
                                                               part=AUDIO_PART, use_ner=options.use_ner)
            detections += said
            secrets += said_secrets
            notes.append(f"speech: {n_words} words transcribed, {len(said)} identifier(s) heard")
        elif info.audio:
            notes.append("audio kept unchanged: speech not checked (it needs unleak[speech] and its model)")
        return DetectResult(detections, secrets, extra_edits=extra, notes=notes)

    # ---- apply ------------------------------------------------------------------

    def apply(self, data: bytes, plan: Plan) -> bytes:
        by_frame: dict[tuple[int, int], list[tuple[Box, Edit]]] = defaultdict(list)
        for e in plan.edits:
            loc = e.location
            n = track_of(loc.part)
            if n is None or loc.box is None or loc.start is None or loc.end is None:
                continue
            for i in range(loc.start, loc.end):
                by_frame[(n, i)].append((loc.box, e))
        keep_audio = not any(e.location.part == AUDIO_PART and e.location.start is None for e in plan.edits)
        from unleak.formats.audio.adapter import ranges

        bleeps = ranges(plan, AUDIO_PART) if keep_audio else []

        from unleak.formats.image import paint

        def painter(n: int, i: int, arr: np.ndarray) -> None:
            h, w = arr.shape[:2]
            for box, e in by_frame.get((n, i), ()):
                rect = paint.clamp_box(box, w, h)
                if e.style is RedactStyle.BLUR and e.entity is EntityType.FACE:
                    paint.blur(arr, rect)
                else:
                    paint.fill(arr, rect)

        with _Files(data) as f:
            io.rewrite(f.src, f.dst, self.kind, painter, keep_audio=keep_audio, bleeps=bleeps)
            with open(f.dst, "rb") as out:
                return out.read()

    # ---- verify -----------------------------------------------------------------

    @staticmethod
    def _verify_track(src: str, n: int, seen_text: list[str]) -> list[Finding]:
        from unleak.formats.pdf.scan import compact

        info = io.probe(src, n)
        fps = info.fps or 30.0
        every = max(1, round(fps * VERIFY_EVERY_S))
        offset = every // 2  # between the frames Detect read text on
        half = max(every, round(fps * 0.25))
        label = "" if info.tracks == 1 else f" in video track {n + 1}"
        findings = []
        jumped = _Jumps(fps)
        for i, img in io.frames(src, n):
            if jumped(img) is False and (i - offset) % every:
                continue
            found, rows = _read_frame(img, faces=True, plates=True, text=True, entities=None, face_score=0.75)
            seen_text.append(compact(" ".join(r.text for r in rows)))
            h, w = img.shape[:2]
            for d in found:
                if d.entity is EntityType.PLATE and d.confidence < 0.35:
                    continue
                box = T._union([d.box], 0.1, w, h)
                findings.append(Finding(
                    type=FindingType.REMAINING_PII, severity=Severity.MEDIUM,
                    location=Location(part=track_part(n), start=max(0, i - half),
                                      end=min(info.frames, i + half + 1), box=box),
                    detail=f"visible {d.entity.value} at {_when(i, fps)}{label}", preview=d.preview))
        return findings

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        from unleak.formats.pdf.scan import compact

        findings = []
        seen_text = []
        with _Files(data) as f:
            info = io.probe(f.src)
            findings += _metadata_findings(info)
            for n in range(info.tracks):
                findings += self._verify_track(f.src, n, seen_text)
            if info.audio and _speech_available():
                from unleak.formats.audio import adapter as audio
                from unleak.formats.audio import io as audio_io

                findings = [x for x in findings if x.type is not FindingType.NOT_CHECKED]
                findings += audio.speech_findings(audio_io.decode_16k(f.src), secrets, part=AUDIO_PART)
        text = " ".join(seen_text)
        for value in secrets:
            c = compact(value)
            if len(c) >= 6 and c in text:
                findings.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.CRITICAL,
                                        location=Location(part=PART),
                                        detail="a redacted value can still be read in the video",
                                        preview=mask(value), recovered_length=len(value)))
        return VerifyReport(kind=self.kind, findings=tuple(findings), parser="pyav+opencv+rapidocr")

    # ---- quality ----------------------------------------------------------------

    def quality(self, original: bytes, output: bytes, plan: Plan) -> QualityReport:
        with _Files(original) as a, _Files(output) as b:
            ia, ib = io.probe(a.src), io.probe(b.src)
            notes = [f"re-encoded as {ib.codec} ({ib.depth}-bit): untouched areas look the same but are not "
                     "bit-identical"]
            if ia.depth > 8 or ia.colour[:3] != ib.colour[:3]:
                kept = ib.depth >= ia.depth and ia.colour[:3] == ib.colour[:3]
                notes.append(f"{ia.depth}-bit video, colour {ia.colour[:3]}: "
                             + ("depth and colour kept" if kept else f"now {ib.depth}-bit, colour {ib.colour[:3]}"))
            same = (ia.width, ia.height, ia.frames, ia.tracks) == (ib.width, ib.height, ib.frames, ib.tracks)
            if ia.tracks > 1:
                notes.append(f"{ib.tracks} of {ia.tracks} video tracks kept, each redacted")
            notes.append(f"{ib.frames} frames at {ib.width}x{ib.height}" if same else
                         f"frames or size changed: {ia.frames} at {ia.width}x{ia.height} -> "
                         f"{ib.frames} at {ib.width}x{ib.height}")
            if ia.rotation:
                notes.append(f"rotation ({ia.rotation} degrees) applied to the pixels; no rotation flag kept")
            bleeped = sum(1 for e in plan.edits if e.location.part == AUDIO_PART and e.location.start is not None)
            if ia.audio and ib.audio and bleeped:
                notes.append(f"speech: {bleeped} moment(s) replaced with a tone; audio re-encoded")
            elif ia.audio and ib.audio:
                notes.append("audio copied unchanged" if _audio_hash(a.src) == _audio_hash(b.src)
                             else "audio differs")
            elif ia.audio:
                notes.append("audio removed")
        return QualityReport(untouched_identical=None if same else False, notes=tuple(notes))


def _speech_available() -> bool:
    from unleak.formats.audio import speech

    return speech.ready()


def _audio_hash(path: str) -> str:
    import av

    h = hashlib.sha256()
    with av.open(path) as c:
        if not c.streams.audio:
            return ""
        for p in c.demux(c.streams.audio[0]):
            if p.size:
                h.update(bytes(p))
    return h.hexdigest()


def _metadata_findings(info: io.Info) -> list[Finding]:
    out = []
    for key, value in info.metadata.items():
        name = key.split(":")[-1].split("-")[0].lower()
        if name in _BENIGN_TAGS and not (name == "handler_name" and value not in _GENERIC_HANDLERS):
            continue
        location = any(h in name for h in _LOCATION_HINTS)
        out.append(Finding(type=FindingType.METADATA, severity=Severity.HIGH if location else Severity.MEDIUM,
                           location=Location(part=f"metadata:{key}"),
                           detail="GPS location in the video's metadata" if location else f"metadata tag '{key}'",
                           preview=mask(str(value)), recovered_length=len(str(value))))
    for kind in info.extra_streams:
        out.append(Finding(type=FindingType.HIDDEN_LAYER, severity=Severity.MEDIUM, location=Location(part="streams"),
                           detail=f"{kind} stream (subtitles, telemetry or attachments can hold personal data)"))
    if info.audio:
        out.append(Finding(type=FindingType.NOT_CHECKED, severity=Severity.LOW, location=Location(part=AUDIO_PART),
                           detail="audio track not checked for spoken personal data"))
    return out


for _kind in (FileKind.MP4, FileKind.MOV, FileKind.WEBM, FileKind.MKV):
    register(VideoAdapter(_kind))

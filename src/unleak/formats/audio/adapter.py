"""Audio adapter: find identifiers spoken in a recording, bleep them, and check by
listening again.

Detect transcribes the recording (with a time for every word), turns read-out
numbers and spelled letters into text, and runs the same recognisers as for
documents, plus a rule for long digit runs. Apply replaces each match, padded a
little, with a tone and writes the same format back. Verify transcribes the output
again: anything still recognisable, or any removed value still heard, fails it.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from unleak.core.contracts import (
    Detection,
    FileKind,
    Finding,
    FindingType,
    JobOptions,
    Location,
    Plan,
    QualityReport,
    Severity,
    VerifyReport,
    mask,
)
from unleak.formats.audio import detect, io, speech
from unleak.formats.base import DetectResult, register

PART = "audio"
_BENIGN = {"encoder", "major_brand", "minor_version", "compatible_brands", "language", "handler_name",
           "vendor_id", "duration"}
_LOSSLESS = {FileKind.WAV, FileKind.FLAC}
NOT_READY = "speech not checked: it needs unleak[speech] and its model (unleak models --speech)"


def _scratch_dir() -> str | None:
    return os.environ.get("UNLEAK_TMPDIR") or ("/dev/shm" if os.path.isdir("/dev/shm") else None)  # noqa: S108


class _Files:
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


def ms(t: float) -> int:
    return int(round(t * 1000))


def when(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def ranges(plan: Plan, part: str = PART) -> list[tuple[float, float]]:
    """Time ranges (seconds) a plan replaces with a tone."""
    return [(e.location.start / 1000, e.location.end / 1000) for e in plan.edits
            if e.location.part == part and e.location.start is not None and e.location.end is not None]


def detections(samples: np.ndarray, entities, part: str = PART,
               use_ner: bool = False) -> tuple[list[Detection], list[str], int]:
    found, text = detect.find(samples, entities, use_ner)
    dets, secrets = [], []
    for s in found:
        keep = 4 if s.entity.value in ("aadhaar", "card") else 0
        preview = "•" * max(3, len(s.value) - keep) + (s.value[-keep:] if keep else "")
        dets.append(Detection(entity=s.entity, location=Location(part=part, start=ms(s.start), end=ms(s.end)),
                              confidence=min(s.confidence, 0.99), detector=s.detector,
                              preview=f"{preview} at {when(s.start)}"))
        secrets.append(s.value)
    return dets, secrets, len(text.split())


def speech_findings(samples: np.ndarray, secrets: list[str], part: str = PART) -> list[Finding]:
    """What a fresh transcription of (redacted) audio still gives away."""
    from unleak.formats.pdf.scan import compact

    found, text = detect.find(samples)
    out = [Finding(type=FindingType.REMAINING_PII, severity=Severity.MEDIUM,
                   location=Location(part=part, start=ms(s.start), end=ms(s.end)),
                   detail=f"{s.entity.value} still heard at {when(s.start)}", preview=mask(s.value))
           for s in found]
    from unleak.core.pii import wordmatch

    heard = compact(text)
    for value in secrets:
        if wordmatch.still_there(value, text, heard, compact):
            out.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.CRITICAL, location=Location(part=part),
                               detail="a removed value can still be heard", preview=mask(value),
                               recovered_length=len(value)))
    return out


def tag_findings(info) -> list[Finding]:
    out = []
    for key, value in info.metadata.items():
        name = key.split(":")[-1].split("-")[0].lower()
        if name in _BENIGN:
            continue
        location = any(h in name for h in ("location", "gps", "xyz"))
        out.append(Finding(type=FindingType.METADATA, severity=Severity.HIGH if location else Severity.MEDIUM,
                           location=Location(part=f"metadata:{key}"),
                           detail="location in the file's tags" if location else f"tag '{key}'",
                           preview=mask(str(value)), recovered_length=len(str(value))))
    for kind in info.extra_streams:
        out.append(Finding(type=FindingType.HIDDEN_LAYER, severity=Severity.MEDIUM, location=Location(part="streams"),
                           detail=f"{kind} stream (cover art or other embedded content)"))
    return out


class AudioAdapter:
    def __init__(self, kind: FileKind):
        self.kind = kind

    def detect(self, data: bytes, options: JobOptions) -> DetectResult:
        with _Files(data) as f:
            info = io.probe(f.src)
            if info.duration > io.max_seconds():
                raise io.AudioError(f"recording longer than {io.max_seconds():.0f} s")
            if not speech.ready():
                return DetectResult([], [], notes=[NOT_READY])
            samples = io.decode_16k(f.src)
        dets, secrets, n_words = detections(samples, options.entities, use_ner=options.use_ner)
        return DetectResult(dets, secrets, notes=[
            f"audio: {info.duration:.1f} s, {n_words} words transcribed ({speech.model_name()})"])

    def apply(self, data: bytes, plan: Plan) -> bytes:
        with _Files(data) as f:
            io.rewrite(f.src, f.dst, self.kind, ranges(plan))
            with open(f.dst, "rb") as out:
                return out.read()

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport:
        with _Files(data) as f:
            info = io.probe(f.src)
            findings = tag_findings(info)
            if not speech.ready():
                findings.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.HIGH,
                                        location=Location(part=PART),
                                        detail=NOT_READY))
            else:
                findings += speech_findings(io.decode_16k(f.src), secrets)
        return VerifyReport(kind=self.kind, findings=tuple(findings), parser="pyav+sherpa-onnx")

    def quality(self, original: bytes, output: bytes, plan: Plan) -> QualityReport:
        with _Files(original) as a, _Files(output) as b:
            ia, ib = io.probe(a.src), io.probe(b.src)
            notes = [f"{ib.codec}, {ib.rate} Hz, {ib.channels} channel(s), {ib.duration:.2f} s"]
            if ia.codec != ib.codec:
                notes.append(f"{ia.codec} written as {ib.codec}")
            if ia.rate != ib.rate or ia.channels != ib.channels:
                notes.append(f"was {ia.rate} Hz, {ia.channels} channel(s)")
            n = len(ranges(plan))
            notes.append(f"{n} moment(s) replaced with a tone")
            identical = None
            if self.kind in _LOSSLESS:
                identical = _untouched_identical(a.src, b.src, ranges(plan), ia.rate)
                notes.append("every other sample is bit-identical" if identical else "other samples differ")
            else:
                notes.append(f"re-encoded once with {ib.codec}: the rest sounds the same but is not bit-identical")
        return QualityReport(untouched_identical=identical, notes=tuple(notes))


def _samples(path: str) -> np.ndarray:
    import av

    out = []
    with av.open(path) as c:
        for frame in c.decode(audio=0):
            arr = frame.to_ndarray()
            out.append(arr if frame.format.is_planar else arr.reshape(-1, len(frame.layout.channels)).T)
    return np.concatenate(out, axis=1)


def _untouched_identical(a: str, b: str, rs: list[tuple[float, float]], rate: int) -> bool:
    x, y = _samples(a), _samples(b)
    if x.shape != y.shape:
        return False
    keep = np.ones(x.shape[1], bool)
    for t0, t1 in rs:
        keep[int(t0 * rate):int(np.ceil(t1 * rate))] = False
    return bool(np.array_equal(x[:, keep], y[:, keep]))


for _kind in (FileKind.WAV, FileKind.MP3, FileKind.FLAC, FileKind.OGG, FileKind.M4A):
    register(AudioAdapter(_kind))

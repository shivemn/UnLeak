"""Phase 8: identifiers spoken in audio files and in videos' sound.

The speech fixtures are synthetic (Piper voice, invented SPECIMEN numbers; see
scripts/make_speech_fixtures.py). Tests that transcribe need the speech model
(`unleak models --speech`); the rest run without it.
"""

import hashlib
import io as bytes_io
import os
import tarfile
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")

from corpus import AADHAAR, PHONE  # noqa: E402
from unleak import pipeline  # noqa: E402
from unleak.core.contracts import EntityType, FileKind, FindingType, JobOptions, Severity  # noqa: E402
from unleak.core.sniff import sniff  # noqa: E402
from unleak.formats.audio import io as aio  # noqa: E402
from unleak.formats.audio import speech  # noqa: E402
from unleak.formats.audio.normalise import normalise  # noqa: E402
from unleak.formats.audio.speech import Word  # noqa: E402
from unleak.formats.pdf.scan import compact  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
OTP = "482913"
SAID = [AADHAAR, PHONE, OTP]
needs_speech = pytest.mark.skipif(not speech.ready(), reason="speech model not installed")


def _fixture(name: str = "speech_kyc") -> bytes:
    return (FIXTURES / f"{name}.flac").read_bytes()


def _as(fmt: str, data: bytes, tags: bool = True) -> bytes:
    """Re-encode the fixture into another format, with tags a voice recorder might add."""
    codec = {"wav": "pcm_s16le", "mp3": "libmp3lame", "ogg": "libopus", "m4a": "aac", "flac": "flac"}[fmt]
    container = {"m4a": "ipod"}.get(fmt, fmt)
    src, out_buf = bytes_io.BytesIO(data), bytes_io.BytesIO()
    with av.open(src) as inp, av.open(out_buf, "w", format=container) as out:
        if tags:
            out.metadata.update({"artist": "Specimen Person", "comment": f"call {PHONE}"})
        rate = 48000 if fmt == "ogg" else 16000
        stream = out.add_stream(codec, rate=rate)
        stream.codec_context.layout = "mono"
        resampler = av.AudioResampler(format=stream.codec_context.format.name, layout="mono", rate=rate)
        for frame in inp.decode(audio=0):
            for f in resampler.resample(frame):
                f.pts = None
                for p in stream.encode(f):
                    out.mux(p)
        for f in resampler.resample(None):
            f.pts = None
            for p in stream.encode(f):
                out.mux(p)
        for p in stream.encode():
            out.mux(p)
    return out_buf.getvalue()


class _File:
    def __init__(self, data: bytes):
        self.data = data

    def __enter__(self) -> str:
        import tempfile

        fd, self.path = tempfile.mkstemp()
        with os.fdopen(fd, "wb") as f:
            f.write(self.data)
        return self.path

    def __exit__(self, *exc):
        os.unlink(self.path)


def _heard(data: bytes) -> str:
    with _File(data) as path:
        return compact(normalise(speech.transcribe(aio.decode_16k(path))).text)


# ---- normalising what was said ---------------------------------------------------------

def _words(text: str) -> list[Word]:
    return [Word(w, i, i + 0.5) for i, w in enumerate(text.split())]


@pytest.mark.parametrize("said,expected", [
    ("nine eight seven six five, four three two one zero", "9876543210"),
    ("call nine eight double seven six", "call 98776"),
    ("triple five one", "5551"),
    ("my PAN is A B C P E one two three four F.", "my PAN is ABCPE1234F"),
    ("THE ONE TIME PASSWORD IS FOUR EIGHT TWO NINE ONE THREE", "THE ONE TIME PASSWORD IS 482913"),
    ("one of them is a two-wheeler", "one of them is A two-wheeler"),
    ("234567890124. You", "234567890124 You"),
])
def test_normalise(said, expected):
    assert normalise(_words(said)).text == expected


def test_normalise_keeps_each_characters_time():
    words = [Word("call", 0.0, 0.4), Word("nine", 1.0, 1.3), Word("eight", 1.3, 1.6), Word("seven", 1.6, 2.0)]
    spoken = normalise(words)
    start = spoken.text.index("987")
    assert spoken.span(start, start + 3) == (1.0, 2.0)


# ---- formats ------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt,kind", [("wav", FileKind.WAV), ("mp3", FileKind.MP3), ("flac", FileKind.FLAC),
                                      ("ogg", FileKind.OGG), ("m4a", FileKind.M4A)])
def test_sniffs_audio(fmt, kind):
    assert sniff(_as(fmt, _fixture("speech_clean"), tags=False)) is kind


@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_tone_editor_leaves_every_other_sample_alone(fmt):
    data = _as(fmt, _fixture("speech_clean"), tags=False)
    with _File(data) as src, _File(b"") as dst:
        aio.rewrite(src, dst, sniff(data), [(1.0, 1.5), (4.0, 4.25)])
        from unleak.formats.audio.adapter import _samples, _untouched_identical

        assert _untouched_identical(src, dst, [(1.0, 1.5), (4.0, 4.25)], 16000)
        out = _samples(dst)[0].astype(float)
        mid = out[int(1.2 * 16000):int(1.3 * 16000)]
        spectrum = np.abs(np.fft.rfft(mid))
        assert abs(np.argmax(spectrum) * 16000 / len(mid) - aio.TONE_HZ) < 20  # it is the tone


def test_model_archive_is_pinned_and_extracted_safely(tmp_path, monkeypatch):
    """Only the listed files, from the expected folder, are written; nothing else."""
    from unleak.formats.image.models import ModelFile, ModelUnavailable

    archive = tmp_path / "m.tar.bz2"
    with tarfile.open(archive, "w:bz2") as tar:
        for name, body in (("m/encoder.onnx", b"e"), ("m/tokens.txt", b"t"), ("../evil.txt", b"x"),
                           ("m/extra.bin", b"z")):
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, bytes_io.BytesIO(body))
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("UNLEAK_OFFLINE", raising=False)
    spec = speech.SpeechModel(ModelFile("speech/m.tar.bz2", archive.as_uri(), sha, "test"), "m",
                              {"encoder": "encoder.onnx", "tokens": "tokens.txt"}, "")
    monkeypatch.setitem(speech.MODELS, "test", spec)
    folder = speech.model_path("test")
    assert sorted(p.name for p in folder.iterdir()) == ["encoder.onnx", "tokens.txt"]
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "models" / "evil.txt").exists()
    bad = speech.SpeechModel(ModelFile("speech/n.tar.bz2", archive.as_uri(), "0" * 64, "test"), "n",
                             spec.files, "")
    monkeypatch.setitem(speech.MODELS, "bad", bad)
    with pytest.raises(ModelUnavailable):
        speech.model_path("bad")


# ---- redaction (needs the speech model) --------------------------------------------------------

@needs_speech
@pytest.mark.parametrize("fmt", ["flac", "wav", "mp3", "ogg", "m4a"])
def test_spoken_identifiers_are_bleeped(fmt):
    data = _as(fmt, _fixture(), tags=True)
    result = pipeline.remove(data)
    assert {EntityType.AADHAAR, EntityType.PHONE, EntityType.OTP} <= {e.entity for e in result.plan.edits}
    assert result.verify.clean
    heard = _heard(result.output)
    for value in SAID:
        assert compact(value) not in heard, value
    for words in ("specimen recording", "weather is lovely"):
        assert compact(words) in heard  # the rest of the recording is still there
    if fmt in ("flac", "wav"):
        assert result.quality.untouched_identical
    assert not [f for f in pipeline.audit(result.output).findings if f.type is FindingType.METADATA]


@needs_speech
def test_audit_reports_what_is_said_and_the_tags():
    report = pipeline.audit(_as("mp3", _fixture(), tags=True))
    heard = {f.detail.split(" still")[0] for f in report.findings if f.type is FindingType.REMAINING_PII}
    assert {"aadhaar", "phone"} <= heard
    assert [f for f in report.findings if f.type is FindingType.METADATA]


@needs_speech
def test_a_clean_recording_passes_untouched():
    result = pipeline.remove(_fixture("speech_clean"))
    assert not result.plan.edits and result.verify.clean


@needs_speech
def test_only_some_entities():
    result = pipeline.remove(_fixture(), JobOptions(entities=(EntityType.PHONE,)))
    heard = _heard(result.output)
    assert compact(PHONE) not in heard


@needs_speech
def test_speech_in_a_videos_sound():
    import corpus_videos as cv

    data = cv.speech_clip()
    result = pipeline.remove(data)
    audio_edits = [e for e in result.plan.edits if e.location.part == "audio"]
    assert {e.entity for e in audio_edits} >= {EntityType.AADHAAR, EntityType.PHONE, EntityType.OTP}
    assert result.verify.clean
    assert not [f for f in result.verify.findings if f.type is FindingType.NOT_CHECKED]
    assert any("moment(s) replaced with a tone" in n for n in result.quality.notes)
    heard = _heard(result.output)
    assert not any(compact(v) in heard for v in SAID)
    assert compact("specimen recording") in heard


def test_without_speech_audio_fails_closed(monkeypatch):
    monkeypatch.setattr(speech, "ready", lambda: False)
    outcome = pipeline.detect(_fixture())
    assert any("speech not checked" in n for n in outcome.notes)
    with pytest.raises(pipeline.LeakRemains):
        pipeline.remove(_fixture())
    report = pipeline.audit(_fixture())
    assert not report.clean and report.findings[-1].severity is Severity.HIGH


def test_api_audio_is_a_job(tmp_path):
    from fastapi.testclient import TestClient

    from unleak.service.api import create_app
    from unleak.service.settings import Settings

    settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                        token_key="k", rate_salt="s", requests_per_minute=1000)
    client = TestClient(create_app(settings))
    files = {"file": ("note.flac", _fixture("speech_clean"), "audio/flac")}
    assert client.post("/v1/quick", files=files).status_code == 422
    if speech.ready():
        st = client.post("/v1/jobs", files=files).json()
        assert st["state"] == "ready"
        out = client.get(st["download"])
        assert out.headers["content-type"] == "audio/flac" and "redacted.flac" in out.headers["content-disposition"]


def test_worker_gives_audio_the_media_limits():
    from unleak.service.settings import Settings
    from unleak.service.worker import limits

    s = Settings()
    assert limits("detect", s, "mp3")[0] == s.video_memory_mb

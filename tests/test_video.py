"""Phase 7: video (faces, number plates, QR codes and on-screen identifiers, frame by frame)."""

import hashlib
import os
import tempfile

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("cv2")
pytest.importorskip("rapidocr_onnxruntime")
pytest.importorskip("skimage")

import corpus_videos as cv  # noqa: E402
from corpus import AADHAAR, PHONE  # noqa: E402
from unleak import pipeline  # noqa: E402
from unleak.core.contracts import Box, EntityType, FileKind, FindingType, JobOptions, Severity  # noqa: E402
from unleak.core.sniff import sniff  # noqa: E402
from unleak.formats.pdf.scan import compact  # noqa: E402
from unleak.formats.video import io, track  # noqa: E402

ENTITIES = {EntityType.FACE, EntityType.PLATE, EntityType.PHONE, EntityType.AADHAAR}


class _File:
    def __init__(self, data: bytes):
        self.data = data

    def __enter__(self) -> str:
        fd, self.path = tempfile.mkstemp()
        with os.fdopen(fd, "wb") as f:
            f.write(self.data)
        return self.path

    def __exit__(self, *exc):
        os.unlink(self.path)


def _frames(data: bytes) -> dict[int, np.ndarray]:
    with _File(data) as path:
        return dict(io.frames(path))


def _probe(data: bytes) -> io.Info:
    with _File(data) as path:
        return io.probe(path)


@pytest.fixture(scope="module")
def clip():
    return cv.clip()


@pytest.fixture(scope="module")
def redacted(clip):
    return pipeline.remove(clip.data)


# ---- building blocks ----------------------------------------------------------------

def test_sniffs_every_container():
    for container, kind in (("mp4", FileKind.MP4), ("mov", FileKind.MOV), ("webm", FileKind.WEBM),
                            ("mkv", FileKind.MKV)):
        assert sniff(cv.clip(container, audio=False).data) is kind


def test_tracks_bridge_a_short_occlusion_and_interpolate():
    b = Box(x0=100, y0=100, x1=200, y1=150)
    moved = Box(x0=130, y0=100, x1=230, y1=150)
    seen = {EntityType.PLATE: [track.Sighting(0, b, 0.9, "t"), track.Sighting(3, moved, 0.9, "t"),
                               track.Sighting(40, moved, 0.9, "t")]}
    tracks = track.link(seen, {EntityType.PLATE: 5}, bridge=60)
    assert len(tracks) == 1  # back in the same place after 37 frames: one track
    per_frame = track.boxes_per_frame(tracks[0], hold=2, frames=100)
    assert set(per_frame) == set(range(0, 43))
    assert per_frame[1].x0 == pytest.approx(110)  # moved linearly between sightings
    assert len(track.link(seen, {EntityType.PLATE: 5})) == 2  # without bridging the gap splits it


def test_segments_are_short_and_cover_every_frame():
    seen = {EntityType.FACE: [track.Sighting(i, Box(x0=10 * i, y0=0, x1=10 * i + 50, y1=50), 0.9, "t")
                              for i in range(0, 30, 3)]}
    segs = track.segments(track.link(seen, {EntityType.FACE: 5}), {EntityType.FACE: 2}, 8, 100, 1000, 500)
    covered = set()
    for s in segs:
        assert s.end - s.start <= 8
        covered |= set(range(s.start, s.end))
    assert covered == set(range(0, 30))


# ---- redaction ---------------------------------------------------------------------------

def test_finds_every_kind_of_leak(clip):
    outcome = pipeline.detect(clip.data)
    found = {d.entity for d in outcome.detections}
    # OCR readings differ slightly between platforms: the plate's text may also be read
    # as a vehicle number, and the sign's phone number may only be caught by Verify on
    # its own frames (test_every_frame_is_clean checks the end result on every frame).
    assert {EntityType.FACE, EntityType.PLATE, EntityType.AADHAAR} <= found
    assert found <= ENTITIES | {EntityType.VEHICLE}
    assert all(d.location.part == "video" and d.location.end > d.location.start for d in outcome.detections)
    assert any("audio kept unchanged" in n or n.startswith("speech:") for n in outcome.notes)


def test_every_frame_is_clean(clip, redacted):
    """Not just the sampled frames: OCR and the detectors on every frame of the output."""
    from unleak.formats.image import detect as D  # noqa: N812

    assert redacted.verify.leak_count == 0
    for i, img in _frames(redacted.output).items():
        text = compact(" ".join(r.text for r in D.ocr_rows(img)))
        assert compact(AADHAAR) not in text and compact(PHONE) not in text, i
        assert "ab1234" not in text and "mh12" not in text, i  # the plate
        assert not D.faces(img, min_score=0.6), i
        x0, y0, x1, y1 = clip.face_frames[i]
        assert img[y0:y1, x0:x1].mean() < 40, i  # the face area is filled


def test_untouched_parts_survive(clip, redacted):
    before, after = _frames(clip.data), _frames(redacted.output)
    assert len(before) == len(after) == 30
    # The sign's heading and the car body are not personal data: still there.
    for i in (0, 15, 29):
        a, b = before[i][300:360, 700:900].astype(int), after[i][300:360, 700:900].astype(int)
        assert np.abs(a - b).mean() < 6


def test_timing_audio_and_metadata(clip, redacted):
    a, b = _probe(clip.data), _probe(redacted.output)
    assert (b.frames, b.width, b.height) == (a.frames, a.width, a.height)
    assert b.duration == pytest.approx(a.duration, abs=0.05)
    assert not [k for k in b.metadata if "location" in k]
    notes = " ".join(redacted.quality.notes)
    assert "audio copied unchanged" in notes
    from unleak.formats.audio import speech

    unchecked = [f for f in redacted.verify.findings if f.type is FindingType.NOT_CHECKED]
    assert bool(unchecked) is not speech.ready()  # the sound is listened to when the speech model is there


def test_audit_reports_gps_and_visible_people(clip):
    report = pipeline.audit(clip.data)
    gps = [f for f in report.findings if f.type is FindingType.METADATA]
    assert gps and gps[0].severity is Severity.HIGH
    visible = {f.detail.split(" at ")[0] for f in report.findings if f.type is FindingType.REMAINING_PII}
    assert {"visible face", "visible aadhaar"} <= visible


def test_rotated_clip_is_written_upright(clip):
    rotated = cv.clip(rotate=90, audio=False)
    result = pipeline.remove(rotated.data)
    info = _probe(result.output)
    assert info.rotation == 0 and (info.width, info.height) == (cv.W, cv.H)
    assert any("rotation (90 degrees)" in n for n in result.quality.notes)
    assert {e.entity for e in result.plan.edits} >= {EntityType.FACE, EntityType.AADHAAR}


@pytest.mark.parametrize("container", ["webm", "mkv", "mov"])
def test_other_containers(container):
    c = cv.clip(container)
    result = pipeline.remove(c.data)
    assert sniff(result.output).value == container
    assert result.verify.leak_count == 0
    assert {e.entity for e in result.plan.edits} >= {EntityType.FACE, EntityType.AADHAAR}


def test_drop_audio(clip):
    result = pipeline.remove(clip.data, JobOptions(drop_audio=True))
    assert _probe(result.output).audio is None
    assert any("audio removed" in n for n in result.quality.notes)


def test_blur_faces_option(clip):
    result = pipeline.remove(clip.data, JobOptions(blur_faces=True))
    img = _frames(result.output)[5]
    x0, y0, x1, y1 = clip.face_frames[5]
    face = img[y0:y1, x0:x1]
    assert face.mean() > 40 and face.std() < 40  # blurred, not filled black


def test_only_some_entities(clip):
    result = pipeline.remove(clip.data, JobOptions(entities=(EntityType.FACE, EntityType.PLATE)))
    assert {e.entity for e in result.plan.edits if e.entity} <= {EntityType.FACE, EntityType.PLATE}


def test_too_long_is_refused(clip, monkeypatch):
    monkeypatch.setenv("UNLEAK_VIDEO_MAX_SECONDS", "1")
    with pytest.raises(io.VideoError):
        pipeline.detect(clip.data)


def test_plan_replays_to_the_same_video(clip):
    """The plan is the contract: applying it twice gives the same bytes."""
    from unleak.formats.base import get_adapter

    outcome = pipeline.detect(clip.data)
    adapter = get_adapter(outcome.kind)
    one, two = adapter.apply(clip.data, outcome.plan), adapter.apply(clip.data, outcome.plan)
    assert hashlib.sha256(one).digest() == hashlib.sha256(two).digest()


# ---- service, API and CLI ------------------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient

    from unleak.service.api import create_app
    from unleak.service.settings import Settings

    settings = Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                        token_key="k", rate_salt="s", requests_per_minute=1000)
    return TestClient(create_app(settings))


def test_api_video_job(client, clip):
    files = {"file": ("clip.mp4", clip.data, "video/mp4")}
    assert client.post("/v1/quick", files=files).status_code == 422  # videos are jobs
    st = client.post("/v1/jobs", files=files, data={"drop_audio": "true"}).json()
    assert st["state"] == "ready"
    out = client.get(st["download"])
    assert out.headers["content-type"] == "video/mp4" and "redacted.mp4" in out.headers["content-disposition"]
    assert _probe(out.content).audio is None


def test_worker_gives_video_its_own_limits():
    from unleak.service.settings import Settings
    from unleak.service.worker import limits

    s = Settings()
    assert limits("detect", s, "mp4")[1] == s.video_cpu_s
    assert limits("detect", s, "pdf")[1] == s.sandbox_cpu_s


def test_cli_redacts_a_video(tmp_path, clip):
    from typer.testing import CliRunner

    from unleak.cli import app

    src = tmp_path / "clip.mp4"
    src.write_bytes(clip.data)
    res = CliRunner().invoke(app, ["redact", str(src), "--drop-audio"])
    assert res.exit_code == 0, res.output
    assert _probe((tmp_path / "clip.redacted.mp4").read_bytes()).audio is None


# ---- a moment on screen -------------------------------------------------------------------

@pytest.mark.parametrize("watch", [True, False])
def test_a_card_shown_for_a_moment_is_caught(monkeypatch, watch):
    """The card is up for 0.3 s, at none of the moments the regular reads look at: it is
    read because the picture jumps when it appears. Without that, it is missed."""
    from unleak.formats.image import detect as D  # noqa: N812
    from unleak.formats.video import adapter

    flash = cv.flash_clip()
    if not watch:
        monkeypatch.setattr(adapter._Jumps, "__call__", lambda self, img: False)
    found = pipeline.detect(flash.data, JobOptions(entities=(EntityType.AADHAAR,)))
    covered = {i for d in found.detections if d.entity is EntityType.AADHAAR
               for i in range(d.location.start, d.location.end)}
    if not watch:
        assert not covered & set(flash.card_frames)
        return
    assert set(flash.card_frames) <= covered
    out = pipeline.remove(flash.data, JobOptions(entities=(EntityType.AADHAAR,)))
    assert out.verify.clean
    frames = _frames(out.output)
    for i in flash.card_frames:
        assert compact(AADHAAR) not in compact(" ".join(r.text for r in D.ocr_rows(frames[i]))), i


def test_reads_between_the_regular_ones_are_limited():
    """A pan makes every frame jump a little: the extra reads stay near one a second."""
    from unleak.formats.video.adapter import _Jumps

    rng = np.random.default_rng(0)
    jumps = _Jumps(fps=30)
    hits = sum(jumps(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)) for _ in range(300))  # 10 s of noise
    assert hits <= 10 + _Jumps.BURST


# ---- 10-bit and HDR ---------------------------------------------------------------------

@pytest.mark.parametrize(("container", "decoders"), [("mp4", {"hevc"}), ("webm", {"av1", "libdav1d", "libaom-av1"})])
def test_hdr_video_stays_10_bit_hdr(container, decoders):
    hdr = cv.hdr_clip(container)
    before = _probe(hdr.data)
    assert before.depth == 10 and before.colour == cv.HDR10
    result = pipeline.remove(hdr.data)
    assert result.verify.clean
    after = _probe(result.output)
    assert after.codec in decoders and after.depth == 10 and after.colour == cv.HDR10
    assert after.frames == before.frames and (after.width, after.height) == (before.width, before.height)
    assert any("depth and colour kept" in n for n in result.quality.notes), result.quality.notes
    if container == "mp4":
        import av

        with _File(result.output) as path, av.open(path) as c:
            assert c.streams.video[0].codec_tag == "hvc1"  # what Apple players need for HEVC


# ---- more than one video track -----------------------------------------------------------

def test_every_video_track_is_redacted_and_kept():
    """Both tracks of a two-track video are read and redacted (the card shows at other moments
    in the second), both are kept, and the cover picture is dropped."""
    from unleak.formats.image import detect as D  # noqa: N812

    clip = cv.two_track_clip()
    result = pipeline.remove(clip.data, JobOptions(entities=(EntityType.AADHAAR,)))
    assert result.verify.clean
    parts = {d.location.part for d in result.detections}
    assert parts == {"video", "video:1"}
    with _File(result.output) as path:
        first, second = io.probe(path, 0), io.probe(path, 1)
        assert first.tracks == 2 and first.frames == second.frames == 30
        assert "cover picture" not in first.extra_streams
        for n, shown in ((0, set(clip.card_frames)), (1, {29 - i for i in clip.card_frames})):
            frames = dict(io.frames(path, n))
            for i in sorted(shown)[::3]:
                text = compact(" ".join(r.text for r in D.ocr_rows(frames[i])))
                assert compact(AADHAAR) not in text, (n, i)
    assert any("2 of 2 video tracks kept" in note for note in result.quality.notes)


def test_a_cover_picture_is_reported_and_not_read_as_a_track():
    report = pipeline.audit(cv.two_track_clip().data)
    assert any(f.type is FindingType.HIDDEN_LAYER and "cover picture" in f.detail for f in report.findings)

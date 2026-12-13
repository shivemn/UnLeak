"""Phase 5: Shield (protection against AI editing).

The real encoders (Stable Diffusion's VAEs) are not downloaded in tests. A small
VAE with random weights stands in: the same code path and the same kind of
differentiable encoder. These tests check the mechanics (budget, formats,
robustness, ordering with Trace, service plumbing), not effectiveness against
real editors; scripts/shield_eval.py measures that with the real models.
"""

import hashlib
import io
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("skimage")

from PIL import Image  # noqa: E402

import corpus_images as C  # noqa: E402
from unleak.core.contracts import Box, FileKind, JobOptions  # noqa: E402
from unleak.core.sniff import UnsupportedFile, sniff  # noqa: E402
from unleak.formats.image import models as M  # noqa: E402
from unleak.shield import attack, core, perceptual, surrogate  # noqa: E402
from unleak.shield import jpeg as djpeg  # noqa: E402

FAST = {"steps": 12, "work_size": 192}


def _tiny_vae(seed: int = 0):
    from diffusers import AutoencoderKL

    torch.manual_seed(seed)
    return AutoencoderKL(block_out_channels=(16, 32, 32), down_block_types=("DownEncoderBlock2D",) * 3,
                         up_block_types=("UpDecoderBlock2D",) * 3, layers_per_block=1, latent_channels=4,
                         norm_num_groups=8)


@pytest.fixture(scope="module")
def tiny():
    return surrogate.from_vae("tiny", _tiny_vae())


@pytest.fixture(autouse=True)
def _use_tiny(tiny):
    with surrogate.use([tiny]):
        yield


def _encode(arr, fmt="PNG", **kw) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, fmt, **kw)
    return buf.getvalue()


def _arr(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@pytest.fixture(scope="module")
def face_png():
    return _encode(C.astronaut())


@pytest.fixture(scope="module")
def shielded_png(face_png, tiny):
    with surrogate.use([tiny]):
        return core.shield(face_png, **FAST)


# ---- building blocks ---------------------------------------------------------------

def test_differentiable_jpeg_matches_libjpeg():
    img = cv2.resize(C.astronaut(), (256, 256), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float() / 255
    for q in (50, 75, 90):
        ours = (djpeg.jpeg(x, q)[0].permute(1, 2, 0).numpy() * 255).astype(np.float32)
        real = _arr(_encode(img, "JPEG", quality=q, subsampling=2)).astype(np.float32)
        psnr = 10 * np.log10(255**2 / np.mean((ours - real) ** 2))
        assert psnr > 30, (q, psnr)


def test_soft_rounding_passes_gradients():
    x = torch.tensor([0.2, 1.4, 2.5], requires_grad=True)
    djpeg.soft_round(x).sum().backward()
    assert torch.all(x.grad > 0)
    assert torch.allclose(djpeg.soft_round(torch.tensor([3.0])), torch.tensor([3.0]))


def test_budget_follows_texture():
    flat = np.full((128, 256, 3), 128, np.uint8)
    flat[:, 128:] = np.random.default_rng(0).integers(0, 255, (128, 128, 3))
    b = perceptual.budget(flat, 10 / 255)
    assert b[:, 20:100].mean() < 0.6 * 10 / 255 < b[:, 160:240].mean()
    assert b.max() <= perceptual.HIGH * 10 / 255 + 1e-6 and b.min() >= 0


def test_budget_faces_only():
    img = C.astronaut()[:256, :256]
    b = perceptual.budget(img, 10 / 255, [Box(x0=96, y0=64, x1=192, y1=176)], faces_only=True)
    assert b[100:140, 120:170].mean() > 2.5 * b[220:, :60].mean()


def test_target_pattern_is_fixed():
    a, b = attack.target_pattern(64, 96), attack.target_pattern(64, 96)
    assert a.shape == (1, 3, 64, 96) and torch.equal(a, b) and a.min() >= 0 and a.max() <= 1


# ---- the attack ---------------------------------------------------------------------

def test_stays_within_budget_and_keeps_png(face_png, shielded_png):
    assert sniff(shielded_png.data) is FileKind.PNG
    before, after = _arr(face_png), _arr(shielded_png.data)
    assert before.shape == after.shape
    limit = int(np.ceil(core.STRENGTHS["standard"] * perceptual.HIGH)) + 1
    assert np.abs(after.astype(int) - before.astype(int)).max() <= limit
    assert shielded_png.psnr_db > 30


def test_moves_latent_towards_target(shielded_png):
    p = shielded_png.report["protection"]
    assert p["as_saved"] > 0.3 and p["half_size"] > 0.2
    assert shielded_png.level in ("moderate", "strong")


def test_random_noise_of_same_budget_does_nothing(face_png, tiny):
    img = C.astronaut()
    hw = core._work_size(*img.shape[:2], FAST["work_size"])
    small = cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    x0 = core._tensor(small, hw)
    budget = torch.from_numpy(perceptual.budget(small, 10 / 255))[None, None]
    noise = (torch.randint(0, 2, x0.shape, generator=torch.Generator().manual_seed(1)).float() * 2 - 1) * budget
    goal = attack.targets([tiny], *hw)
    assert core.protection([tiny], (x0 + noise).clamp(0, 1), x0, goal) < 0.05


def test_eot_survives_recompression_better(face_png):
    plain = core.shield(face_png, eot=False, **FAST).report["protection"]
    robust = core.shield(face_png, eot=True, **FAST).report["protection"]
    assert robust["jpeg_75"] > plain["jpeg_75"]


def test_stronger_is_more_protective(face_png):
    light = core.shield(face_png, strength="light", **FAST)
    strong = core.shield(face_png, strength="strong", **FAST)
    assert strong.report["protection"]["jpeg_75"] > light.report["protection"]["jpeg_75"]
    assert strong.psnr_db < light.psnr_db


def test_deterministic(face_png):
    a = core.shield(face_png, steps=3, work_size=96)
    b = core.shield(face_png, steps=3, work_size=96)
    assert a.data == b.data


def test_ensemble(face_png, tiny):
    other = surrogate.from_vae("tiny2", _tiny_vae(seed=7))
    with surrogate.use([tiny, other]):
        done = core.shield(face_png, steps=8, work_size=128)
    assert done.report["encoders"] == ["tiny", "tiny2"] and done.report["protection"]["as_saved"] > 0.2


def test_reconstruction_check(face_png):
    rec = core.shield(face_png, steps=2, work_size=96, check=True).report["reconstruction"]
    assert rec["encoder"] == "tiny" and rec["original_db"] > 0 and rec["shielded_db"] > 0


# ---- formats ------------------------------------------------------------------------------

def test_jpeg_orientation_and_quality_tables_kept():
    sample = C.jpeg_photo(orientation=6)
    done = core.shield(sample.data, steps=4, work_size=160)
    assert sniff(done.data) is FileKind.JPEG
    with Image.open(io.BytesIO(sample.data)) as a, Image.open(io.BytesIO(done.data)) as b:
        assert a.size == b.size and b.getexif().get(0x0112) == 6
        assert a.quantization == b.quantization
        assert b.getexif().get(0x8825) is None  # no GPS block carried over


def test_alpha_and_16bit_kept():
    t = C.transparent_png()
    done = core.shield(t.data, steps=3, work_size=128)
    a = np.asarray(Image.open(io.BytesIO(t.data)))
    b = np.asarray(Image.open(io.BytesIO(done.data)))
    assert b.shape == a.shape and np.array_equal(a[..., 3], b[..., 3])
    p16 = C.png16_photo()
    done16 = core.shield(p16.data, steps=3, work_size=128)
    from unleak.formats.image.raster import decode

    assert decode(done16.data, FileKind.PNG).pixels.dtype == np.uint16


def test_documents_refused():
    import corpus

    with pytest.raises(UnsupportedFile):
        core.shield(corpus.clean_pdf().data, steps=1)


def test_bad_arguments(face_png):
    with pytest.raises(ValueError):
        core.shield(face_png, strength="maximum")
    with pytest.raises(ValueError):
        core.shield(face_png, steps=0)


def test_faces_only():
    flat = _encode(np.full((200, 300, 3), 180, np.uint8))
    with pytest.raises(core.ShieldError):
        core.shield(flat, faces_only=True, steps=1)
    done = core.shield(_encode(C.astronaut()), faces_only=True, steps=4, work_size=192)
    assert done.report["faces"] >= 1


# ---- with Trace and the pipeline ------------------------------------------------------------

def test_trace_mark_survives_shield_and_shield_survives_trace(shielded_png, tiny, face_png):
    from unleak.trace import core as trace
    from unleak.trace.keys import Keyring, TraceKeys

    ring = Keyring(TraceKeys(bytes(range(32))))
    img = cv2.resize(C.astronaut(), (1024, 1024), interpolation=cv2.INTER_CUBIC)
    data = _encode(img, "JPEG", quality=92)
    shielded = core.shield(data, **FAST)
    marked = trace.mark(shielded.data, ring, recipient="SPECIMEN Bank")
    assert trace.read(marked.data, ring).mark_id == f"{marked.mark_id:016x}"
    hw = core._work_size(1024, 1024, FAST["work_size"])
    x0 = core._tensor(_arr(data), hw)
    after = core.protection([tiny], core._tensor(_arr(marked.data), hw), x0, attack.targets([tiny], *hw))
    assert after > 0.5 * shielded.report["protection"]["as_saved"]


def test_pipeline_redacts_then_shields(monkeypatch):
    import functools

    from unleak import pipeline

    # The plumbing, not the protection (tested above): 2 steps at 128 px instead of 30 at 512.
    monkeypatch.setattr(pipeline, "shield_output", functools.partial(pipeline.shield_output, steps=2, work_size=128))
    sample = C.jpeg_photo()
    result = pipeline.remove(sample.data, JobOptions(shield=True, shield_strength="light"))
    assert result.shield and result.shield["strength"] == "light"
    assert any("Shield (light)" in n for n in result.quality.notes)
    assert "shield" in result.timings_ms


# ---- model files ---------------------------------------------------------------------------------

def test_unpinned_model_is_pinned_on_first_download(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("UNLEAK_OFFLINE", raising=False)
    src = tmp_path / "weights.bin"
    src.write_bytes(b"first")
    spec = M.ModelFile("sub/weights.bin", src.as_uri(), "", "test")
    path = M.ensure("t", spec=spec)
    pin = path.with_name("weights.bin.sha256")
    assert pin.read_text().strip() == hashlib.sha256(b"first").hexdigest()
    path.write_bytes(b"tampered")  # a changed local file is fetched again...
    src.write_bytes(b"second")  # ...and a changed upstream file is refused
    with pytest.raises(M.ModelUnavailable):
        M.ensure("t", spec=spec)


def test_loads_a_vae_with_old_attention_names(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("UNLEAK_OFFLINE", "1")
    # The real entry is pinned to the real weights; this stand-in is pinned on first use.
    from dataclasses import replace

    monkeypatch.setitem(surrogate.SURROGATES, "sd", replace(surrogate.SURROGATES["sd"], sha256=""))
    vae = _tiny_vae()
    folder = tmp_path / "shield-sd-vae"
    vae.save_pretrained(folder)
    f = folder / "diffusion_pytorch_model.safetensors"
    legacy = {k.replace("to_q", "query").replace("to_k", "key").replace("to_v", "value")
              .replace("to_out.0", "proj_attn"): v for k, v in load_file(f).items()}
    save_file(legacy, f)
    f.with_name(f.name + ".sha256").write_text(hashlib.sha256(f.read_bytes()).hexdigest())
    loaded = surrogate._load("sd", download=False)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded.encode(x), vae.encode(x * 2 - 1).latent_dist.mean, atol=1e-5)


def test_missing_model_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("UNLEAK_OFFLINE", "1")
    with surrogate.use(None), pytest.raises(M.ModelUnavailable):
        surrogate._load("sd", download=False)


# ---- service, API and CLI ------------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path):
    from unleak.service.settings import Settings

    return Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                    token_key="test-key", rate_salt="salt", requests_per_minute=1000,
                    shield_steps=4, shield_work_size=128, shield_threads=1)


@pytest.fixture
def client(settings):
    from fastapi.testclient import TestClient

    from unleak.service.api import create_app

    return TestClient(create_app(settings))


def test_api_shield(client, face_png):
    r = client.post("/v1/shield", files={"file": ("p.png", face_png, "image/png")}, data={"strength": "light"})
    assert r.status_code == 202
    st = r.json()
    assert st["state"] == "ready" and st["summary"]["edits"] == 0
    assert st["shield"]["strength"] == "light" and st["shield"]["steps"] == 4
    d = client.get(st["download"])
    assert d.headers["content-type"] == "image/png" and "shielded.png" in d.headers["content-disposition"]
    # Nothing was redacted: the face is still there, only slightly changed.
    assert np.abs(_arr(d.content).astype(int) - _arr(face_png).astype(int)).max() <= 12
    assert client.get(st["download"]).status_code == 404  # one download only
    assert client.post("/v1/shield", files={"file": ("p.png", face_png, "image/png")},
                       data={"strength": "max"}).status_code == 422
    import corpus

    assert client.post("/v1/shield", files={"file": ("a.pdf", corpus.clean_pdf().data, "x")}).status_code == 415


def test_api_shield_unavailable(client, face_png, monkeypatch):
    def missing(*_a, **_k):
        raise M.ModelUnavailable("no")

    monkeypatch.setattr(surrogate, "load", missing)
    st = client.post("/v1/shield", files={"file": ("p.png", face_png, "image/png")}).json()
    assert st["state"] == "failed" and st["error"] == "Shield is not installed on this server"


def test_job_with_shield_and_trace(client, settings):
    sample = C.jpeg_photo()
    r = client.post("/v1/jobs", files={"file": ("p.jpg", sample.data, "image/jpeg")},
                    data={"shield": "true", "trace_to": "SPECIMEN Bank"})
    assert r.status_code == 202
    st = client.get(f"/v1/jobs/{r.json()['id']}").json()
    assert st["state"] == "ready"
    assert st["shield"]["steps"] == 4 and st["summary"]["shield"]["level"] == st["shield"]["level"]
    out = client.get(st["download"]).content
    assert sniff(out) is FileKind.JPEG
    # Marked after shielding, so the receipt is bound to the file actually delivered.
    assert st["receipt"]["signed"]["file_sha256"] == hashlib.sha256(out).hexdigest()
    from pathlib import Path

    assert not list(Path(settings.scratch_root).rglob("applied.bin"))
    import corpus

    r = client.post("/v1/jobs", files={"file": ("a.pdf", corpus.clean_pdf().data, "x")}, data={"shield": "true"})
    assert r.status_code == 415


def test_worker_runs_shield_as_its_own_task(settings):
    import fakeredis

    from unleak.service.jobs import JobService
    from unleak.service.queue import StreamQueue
    from unleak.service.scratch import Scratch
    from unleak.service.store import JobStore
    from unleak.service.worker import process

    queue = StreamQueue(fakeredis.FakeRedis())
    api_side = JobService(settings, JobStore(settings.database_url), Scratch(settings.scratch_root), queue)
    job_id = api_side.submit(C.jpeg_photo().data, JobOptions(shield=True))
    worker = JobService(settings, api_side.store, api_side.scratch, queue)  # as a worker sets itself up
    stages = []
    for _ in range(4):
        for d in queue.consume("w", count=5, block_ms=10):
            stages.append(d.task.stage)
            process(worker, queue, d, isolate=False, settings=settings)
    assert stages == ["detect", "apply", "shield"]  # each stage queued, so each gets its own child and limits
    assert api_side.store.get(job_id).state == "ready" and queue.depth() == 0


def test_worker_gives_shield_its_own_limits(settings):
    from unleak.service.worker import limits

    assert limits("shield", settings) == (settings.shield_memory_mb, settings.shield_cpu_s,
                                          settings.shield_cpu_s * 1.5, 1)
    assert limits("apply", settings)[0] == settings.sandbox_memory_mb


def test_cli_shield(tmp_path, face_png):
    from typer.testing import CliRunner

    from unleak.cli import app

    src = tmp_path / "me.png"
    src.write_bytes(face_png)
    res = CliRunner().invoke(app, ["shield", str(src), "--steps", "3", "--work-size", "96", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output[res.output.index("{"):])
    assert out["steps"] == 3 and (tmp_path / "me.shielded.png").exists()
    pdf = tmp_path / "a.pdf"
    import corpus

    pdf.write_bytes(corpus.clean_pdf().data)
    assert CliRunner().invoke(app, ["shield", str(pdf), "--steps", "1"]).exit_code == 2


# ---- inpainting editors ----------------------------------------------------------------

def _kept_area(model, data: bytes, keep, size: int = 192) -> float:
    from unleak.shield.core import _kept_area_protection, _tensor

    hw = (size, size)
    x0 = core._tensor(C.astronaut(), hw)
    x = _tensor(_arr(data), hw)
    return _kept_area_protection([model], x, x0, attack.targets([model], *hw), keep, hw)


def test_guarding_inpainting_protects_the_view_such_editors_see(face_png, tiny):
    from unleak.shield.core import _faces

    s = FAST["work_size"] / 512
    keep = tuple((b.x0 * s, b.y0 * s, b.x1 * s, b.y1 * s) for b in _faces(C.astronaut()))
    plain = core.shield(face_png, **FAST)
    guarded = core.shield(face_png, guard_inpainting=True, **FAST)
    assert _kept_area(tiny, guarded.data, keep) > 1.3 * _kept_area(tiny, plain.data, keep)
    assert guarded.report["guard_inpainting"] and "inpaint_view" in guarded.report["protection"]
    assert "inpaint_view" not in plain.report["protection"]
    assert guarded.report["protection"]["as_saved"] > 0.3  # whole-photo protection is kept
    assert guarded.psnr_db > 30


def test_guarding_without_a_face_keeps_the_middle(tiny):
    flat = _encode((np.random.default_rng(0).random((200, 300, 3)) * 255).astype(np.uint8))
    done = core.shield(flat, guard_inpainting=True, steps=4, work_size=128)
    assert "inpaint_view" in done.report["protection"]


def _tiny_editor():
    from diffusers import DDIMScheduler, UNet2DConditionModel

    torch.manual_seed(0)
    vae = _tiny_vae().eval()
    unet = UNet2DConditionModel(sample_size=16, in_channels=9, out_channels=4, layers_per_block=1,
                                block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=16,
                                norm_num_groups=8, attention_head_dim=4).eval()
    for p in list(vae.parameters()) + list(unet.parameters()):
        p.requires_grad_(False)
    return unet, vae, DDIMScheduler(), torch.randn(2, 7, 16)


def test_diffusion_attack_stays_in_budget_and_moves_the_edit():
    from unleak.shield import diffusion

    unet, vae, scheduler, cond = _tiny_editor()
    img = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    keep = ((20.0, 16.0, 44.0, 48.0),)
    cfg = diffusion.DiffusionConfig(eps=8 / 255, steps=6, denoise_steps=2)
    delta = diffusion.run(img, keep, unet, vae, scheduler, cond, cfg)
    assert float(delta.abs().max()) <= 8 / 255 + 1e-6
    assert float(delta.abs().mean()) > 1 / 255  # it moved: gradients reach the photo through the editor
    repaint = 1 - attack.keep_mask(keep, 64, 64, 1.3, "cpu")
    out = diffusion.inpaint(unet, vae, scheduler, cond, (img + delta).clamp(0, 1), repaint, 2, 7.5,
                            torch.Generator().manual_seed(0))
    assert out.shape == img.shape and 0 <= float(out.min()) and float(out.max()) <= 1

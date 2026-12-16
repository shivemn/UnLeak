"""Phase 4: Trace (keyed spread-spectrum mark, receipts, decoding, evidence)."""

import base64
import io
import json
import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("skimage")
pytest.importorskip("reedsolo")

from PIL import Image  # noqa: E402

from unleak.trace import core, evidence, payload, receipt, spread, takedown  # noqa: E402
from unleak.trace.keys import Keyring, TraceKeys, load_keyring  # noqa: E402

RING = Keyring(TraceKeys(bytes(range(32))))
OTHER = Keyring(TraceKeys(bytes(range(1, 33))))


def _photo(w=2000, h=1500) -> np.ndarray:
    from skimage import data

    return cv2.resize(data.chelsea(), (w, h), interpolation=cv2.INTER_CUBIC)


def _jpeg(arr, q=90, **kw) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q, **kw)
    return buf.getvalue()


def _arr(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@pytest.fixture(scope="module")
def marked():
    return core.mark(_jpeg(_photo()), RING, recipient="SPECIMEN Bank", purpose="KYC")


# ---- payload ---------------------------------------------------------------------

def test_payload_round_trip_and_error_correction():
    mid = payload.new_mark_id()
    code = payload.encode(mid, b"k" * 32)
    assert len(code) == payload.CODE_BITS
    noisy = code.copy()
    for byte in (0, 5, 11, 17):  # four corrupted bytes
        noisy[byte * 8 + 3] *= -1
    assert payload.decode(noisy, b"k" * 32)[0] == mid


def test_payload_rejects_wrong_key_and_noise():
    code = payload.encode(123456789, b"k" * 32)
    assert payload.decode(code, b"x" * 32)[0] is None
    rng = np.random.default_rng(0)
    assert all(payload.decode(rng.normal(size=payload.CODE_BITS), b"k" * 32)[0] is None for _ in range(50))


# ---- robustness (the build guide's suite) -------------------------------------------

def _resize_long(a, n):
    h, w = a.shape[:2]
    s = n / max(h, w)
    return cv2.resize(a, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _screenshot(a):
    img = cv2.resize(a, (1080, round(a.shape[0] * 1080 / a.shape[1])), interpolation=cv2.INTER_AREA)
    canvas = np.full((2340, 1080, 3), 245, np.uint8)
    canvas[:120] = 30
    canvas[500:500 + img.shape[0]] = img
    canvas = np.clip(255 * (canvas / 255.0) ** 0.95, 0, 255).astype(np.uint8)
    return _arr(_jpeg(canvas, 90))


ATTACKS = {
    "jpeg75": lambda a: _arr(_jpeg(a, 75)),
    "jpeg50": lambda a: _arr(_jpeg(a, 50)),
    "resize1080": lambda a: _resize_long(a, 1080),
    "resize1080+jpeg75": lambda a: _arr(_jpeg(_resize_long(a, 1080), 75)),
    "crop70": lambda a: _arr(_jpeg(a[int(a.shape[0] * .1):int(a.shape[0] * .8), int(a.shape[1] * .2):int(a.shape[1] * .9)], 85)),
    "screenshot": _screenshot,
}


@pytest.mark.parametrize("attack", list(ATTACKS))
def test_keyed_layer_survives(marked, attack):
    suspect = ATTACKS[attack](_arr(marked.data))
    got = spread.decode(suspect, RING.current.spread_key, RING.current.mac_key)
    assert got.found and got.mark_id == marked.mark_id, (attack, got)


def test_keyed_layer_survives_rewatermarking(marked):
    """Destructive multi-embedding: someone marks the copy again with their own key."""
    again = core.mark(marked.data, OTHER, recipient="attacker")
    got = core.read(again.data, RING)
    assert got.found and got.mark_id == f"{marked.mark_id:016x}"
    assert core.read(again.data, OTHER).mark_id == f"{again.mark_id:016x}"


def test_rotated_and_mirrored_copies(marked):
    a = _arr(marked.data)
    for turned in (np.rot90(a, 1), a[::-1, ::-1], a[:, ::-1]):
        got = core.read(_jpeg(np.ascontiguousarray(turned), 85), RING)
        assert got.found and got.mark_id == f"{marked.mark_id:016x}"


def test_no_false_positives():
    photo = _jpeg(_photo())
    assert not core.read(photo, RING).found
    assert not core.read(core.mark(photo, OTHER, recipient="x").data, RING).found  # someone else's key


def test_quality(marked):
    assert marked.psnr_db >= 40.0
    original = _arr(_jpeg(_photo()))
    assert _arr(marked.data).shape == original.shape


def test_twelve_megapixel_speed():
    data = _jpeg(_photo(4000, 3000))
    core.mark(data, RING, recipient="warm-up")
    t = time.perf_counter()
    m = core.mark(data, RING, recipient="x")
    embed_s = time.perf_counter() - t
    t = time.perf_counter()
    assert core.read(m.data, RING).found
    read_s = time.perf_counter() - t
    print(f"12 MP: embed {embed_s:.2f} s, read {read_s:.2f} s")
    # The target is under 1 s each (the benchmark job measures it). This runs beside three
    # other test processes on four cores, so it only guards against a large slowdown.
    assert embed_s < 4.0 and read_s < 2.0


# ---- formats ---------------------------------------------------------------------

def test_png16_and_orientation_kept():
    arr16 = (cv2.resize(_photo(), (1600, 1200)).astype(np.uint16) * 257)
    ok, png = cv2.imencode(".png", cv2.cvtColor(arr16, cv2.COLOR_RGB2BGR))
    m = core.mark(png.tobytes(), RING, recipient="x")
    out = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert out.dtype == np.uint16 and out.shape == arr16.shape
    assert core.read(m.data, RING).mark_id == f"{m.mark_id:016x}"

    exif = Image.Exif()
    exif[0x0112] = 6
    rotated = _jpeg(np.ascontiguousarray(np.rot90(_photo(1600, 1200), 1)), exif=exif.tobytes())
    m = core.mark(rotated, RING, recipient="x")
    assert dict(Image.open(io.BytesIO(m.data)).getexif()) == {0x0112: 6}
    upright = np.asarray(Image.open(io.BytesIO(m.data)).transpose(Image.Transpose.ROTATE_270))
    assert spread.decode(upright, RING.current.spread_key, RING.current.mac_key).found


def test_files_it_cannot_mark_are_refused():
    from corpus import text_sample
    from unleak.core.sniff import UnsupportedFile

    with pytest.raises(UnsupportedFile):
        core.mark(text_sample().data, RING, recipient="x")
    with pytest.raises(UnsupportedFile):
        core.read(text_sample().data, RING)


# ---- receipts --------------------------------------------------------------------

def test_receipt_checks(marked):
    chk = receipt.check(marked.receipt)
    assert chk.ok and chk.label_valid and chk.mark_id == f"{marked.mark_id:016x}"
    edited = json.loads(json.dumps(marked.receipt))
    edited["label"]["recipient"] = "Someone else"
    assert receipt.check(edited).label_valid is False and not receipt.check(edited).ok
    forged = json.loads(json.dumps(marked.receipt))
    forged["signed"]["mark_id"] = "0" * 16
    assert not receipt.check(forged).signature_valid
    private = json.loads(json.dumps(marked.receipt))
    del private["label"]
    assert receipt.check(private).ok and receipt.check(private).label_valid is None


def test_label_hash_only_keeps_names_off_the_server():
    label = receipt.make_label("SPECIMEN Bank", "KYC")
    m = core.mark(_jpeg(_photo(1200, 900)), RING, label_sha256=receipt.label_digest(label))
    assert "label" not in m.receipt
    m.receipt["label"] = label  # added on the user's device
    assert receipt.check(m.receipt).ok


def test_match_picks_the_right_receipt(marked):
    other = core.mark(_jpeg(_photo(1200, 900)), RING, recipient="Other Ltd")
    result = core.read(marked.data, RING)
    rec, chk = core.match(result, [other.receipt, marked.receipt])
    assert rec["label"]["recipient"] == "SPECIMEN Bank" and chk.ok


def test_previous_keys_still_decode(marked):
    rotated = Keyring(TraceKeys(b"\x07" * 32), (RING.current,))
    assert core.read(marked.data, rotated).key_id == RING.current.key_id


def test_local_key_file(tmp_path, monkeypatch):
    monkeypatch.delenv("UNLEAK_TRACE_SECRET", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    ring = load_keyring()
    path = tmp_path / "unleak" / "trace-secret"
    assert path.exists() and (path.stat().st_mode & 0o777) == 0o600
    assert load_keyring().current.key_id == ring.current.key_id


# ---- evidence and takedown ---------------------------------------------------------

def test_evidence_pack(marked):
    import pymupdf

    leaked = _arr(_jpeg(_resize_long(_arr(marked.data), 1080), 70))
    data = _jpeg(leaked, 85)
    result = core.read(data, RING)
    rec, chk = core.match(result, [marked.receipt])
    pdf = evidence.build(suspect_sha256=core.sha256(data), suspect_size=len(data), suspect_type="image/jpeg",
                         result=result, receipt=rec, check=chk, keys=RING.current,
                         case=takedown.Case(platform="SpecimenGram", intimate=True))
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    text = "".join(p.get_text() for p in doc)
    assert f"{marked.mark_id:016x}" in text and "SPECIMEN Bank" in text
    assert "2 hours" in text and "3(2)(b)" in text and "StopNCII" in text
    assert "receipt.json" in doc.embfile_names()
    try:
        import c2pa
    except ImportError:
        return
    manifest = json.loads(c2pa.Reader("application/pdf", io.BytesIO(pdf)).json())
    active = manifest["manifests"][manifest["active_manifest"]]
    assert "org.unleak.trace.examination" in [a["label"] for a in active["assertions"]]


def test_templates():
    plain = takedown.grievance(takedown.Case(platform="P"))
    assert "3(2)(a)" in plain and "24 hours" in plain
    ncii = takedown.grievance(takedown.Case(platform="P", intimate=True, mark_id="ab" * 8))
    assert "3(2)(b)" in ncii and "2 hours" in ncii and "abababababababab" in ncii
    guide = takedown.stopncii_guidance(takedown.Case())
    assert "18" in guide and "Take It Down" in guide and "1930" in guide


# ---- API and CLI -------------------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient

    from unleak.service.api import create_app
    from unleak.service.settings import Settings

    s = Settings(database_url=f"sqlite:///{tmp_path}/j.db", scratch_root=str(tmp_path / "s"), token_key="k",
                 rate_salt="s", requests_per_minute=1000, trace_secret=bytes(range(32)).hex())
    return TestClient(create_app(s))


def _receipt_header(resp) -> dict:
    return json.loads(base64.urlsafe_b64decode(resp.headers["x-unleak-receipt"]))


def test_api_mark_decode_evidence(client):
    photo = _jpeg(_photo(1600, 1200))
    r = client.post("/v1/trace/mark", files={"file": ("p.jpg", photo, "image/jpeg")},
                    data={"recipient": "SPECIMEN Bank", "purpose": "KYC"})
    assert r.status_code == 200, r.text
    rec = _receipt_header(r)
    assert rec["signed"]["key_id"] == client.get("/v1/trace/public-key").json()["key_id"]
    leaked = _jpeg(_resize_long(_arr(r.content), 1080), 75)
    d = client.post("/v1/trace/decode", files={"file": ("x.jpg", leaked, "image/jpeg")},
                    data={"receipt": json.dumps(rec)}).json()
    assert d["found"] and d["authenticated"] and d["receipt"]["matched"]
    assert d["receipt"]["label"]["recipient"] == "SPECIMEN Bank"
    e = client.post("/v1/trace/evidence", files={"file": ("x.jpg", leaked, "image/jpeg")},
                    data={"receipt": json.dumps(rec), "platform": "SpecimenGram"})
    assert e.status_code == 200 and e.content[:4] == b"%PDF"
    assert client.post("/v1/trace/mark", files={"file": ("p.jpg", photo, "image/jpeg")}).status_code == 422


def test_api_id_copy_with_trace(client):
    import corpus_images as ci

    r = client.post("/v1/quick", files={"file": ("c.jpg", ci.id_card().data, "image/jpeg")},
                    data={"image_mode": "id_copy", "stamp": "SPECIMEN KYC", "trace_to": "SPECIMEN Bank"})
    assert r.status_code == 200, r.text
    rec = _receipt_header(r)
    assert rec["label"]["recipient"] == "SPECIMEN Bank"
    d = client.post("/v1/trace/decode", files={"file": ("c.jpg", r.content, "image/jpeg")}).json()
    assert d["found"] and d["mark_id"] == rec["signed"]["mark_id"]


def test_cli_trace(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from unleak.cli import app

    monkeypatch.setenv("UNLEAK_TRACE_SECRET", bytes(range(32)).hex())
    src = tmp_path / "photo.jpg"
    src.write_bytes(_jpeg(_photo(1600, 1200)))
    run = CliRunner()
    r = run.invoke(app, ["trace", "mark", str(src), "--to", "SPECIMEN Bank", "--purpose", "KYC"])
    assert r.exit_code == 0, r.output
    marked_path = tmp_path / "photo.marked.jpg"
    leaked = tmp_path / "leaked.jpg"
    leaked.write_bytes(_jpeg(_resize_long(_arr(marked_path.read_bytes()), 1080), 75))
    r = run.invoke(app, ["trace", "read", str(leaked), "--receipt", str(tmp_path)])
    assert r.exit_code == 0 and "SPECIMEN Bank" in r.output and "valid" in r.output, r.output
    r = run.invoke(app, ["trace", "evidence", str(leaked), "--receipt", str(tmp_path), "-o", str(tmp_path / "e.pdf")])
    assert r.exit_code == 0 and (tmp_path / "e.pdf").read_bytes()[:4] == b"%PDF"
    r = run.invoke(app, ["trace", "read", str(src)])
    assert r.exit_code == 1  # unmarked original

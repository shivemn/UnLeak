"""StopNCII: the guidance Unleak gives when an intimate image or video is out, and the
fact it rests on, that Unleak's marks keep a photo matchable by StopNCII.

StopNCII has no API for others to submit to (the person makes the case on their own
device), so Unleak's part is to say clearly what to do and which copy to use.
"""

import io
import re

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from unleak.service.api import create_app
from unleak.service.integrations import whatsapp
from unleak.service.settings import Settings
from unleak.trace import core, takedown
from unleak.trace.keys import Keyring, TraceKeys

RING = Keyring(TraceKeys(bytes(range(32))))


def _photo(name: str, size=(1200, 900)) -> np.ndarray:
    cv2 = pytest.importorskip("cv2")
    skdata = pytest.importorskip("skimage.data")
    return cv2.resize(getattr(skdata, name)(), size, interpolation=cv2.INTER_CUBIC)


def _bytes(img: np.ndarray, fmt: str, **kw) -> bytes:
    out = io.BytesIO()
    Image.fromarray(img).save(out, fmt, **kw)
    return out.getvalue()


def _rgb(data: bytes) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")))


@pytest.mark.parametrize("name", ["chelsea", "coffee", "astronaut"])
@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_a_traced_copy_keeps_the_photos_stopncii_fingerprint(name, fmt):
    pdqhash = pytest.importorskip("pdqhash")

    def pdq(img):
        return pdqhash.compute(img)[0]

    original = _photo(name)
    marked = _rgb(core.mark(_bytes(original, fmt, **({"quality": 92} if fmt == "JPEG" else {})), RING,
                            recipient="Bank").data)
    reposted = _rgb(_bytes(marked, "JPEG", quality=75))  # what a platform's recompression does
    for copy in (marked, reposted):
        changed = int(np.count_nonzero(pdq(original) != pdq(copy)))
        assert changed <= takedown.PDQ_BITS_CHANGED  # what the guidance tells people
    assert takedown.PDQ_BITS_CHANGED < takedown.PDQ_MATCH_THRESHOLD


def test_which_copy_follows_how_stopncii_matches():
    photo = takedown.which_copy("image")
    assert "your original also catches the copies you sent" in photo and "2 of 256 bits" in photo
    video = takedown.which_copy("video")
    assert "file-for-file" in video and "exact copy that is circulating" in video
    assert "photo" in takedown.which_copy(None) and "video" in takedown.which_copy(None)


def test_every_version_sends_minors_to_take_it_down_and_names_the_helpline():
    for kind in ("image", "video", None):
        for in_report in (True, False):
            text = takedown.stopncii_guidance(takedown.Case(intimate=True, suspect_kind=kind), in_report)
            assert "takeitdown.ncmec.org" in text and "1930" in text and "112" in text
            assert ("this report" in text) is in_report


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_TRACE_SECRET", "ab" * 32)
    return TestClient(create_app(Settings(database_url=f"sqlite:///{tmp_path}/j.db", scratch_root=str(tmp_path / "s"),
                                          token_key="k" * 32, rate_salt="s" * 16)))


def test_the_guidance_is_offered_to_pages_bots_and_apps(client):
    body = client.get("/v1/trace/stopncii", params={"kind": "video"}).json()
    assert body["as_of"] == takedown.AS_OF and body["links"]["stopncii"] == "https://stopncii.org"
    assert any("file-for-file" in s for s in body["steps"]) and "this report" not in body["text"]
    assert client.get("/v1/trace/stopncii").status_code == 200
    assert client.get("/v1/trace/stopncii", params={"kind": "pdf"}).status_code == 422


def _report_text(client, photo: bytes, intimate: bool) -> str:
    marked = client.post("/v1/trace/mark", files={"file": ("p.jpg", photo)}, data={"recipient": "Bank"})
    assert marked.status_code == 200, marked.text
    r = client.post("/v1/trace/evidence", files={"file": ("suspect.jpg", marked.content)},
                    data={"intimate": str(intimate).lower()})
    assert r.status_code == 200, r.text
    with pymupdf.open(stream=r.content, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc).replace("\ufb01", "fi")  # the font's fi ligature


def test_in_an_intimate_image_case_the_report_starts_with_stopping_the_spread(client):
    photo = _bytes(_photo("chelsea", (800, 600)), "JPEG", quality=90)
    text = re.sub(r"\s+", " ", _report_text(client, photo, intimate=True))
    assert text.index("First: stop it spreading") < text.index("Suspect file")
    assert "StopNCII matches photos by how they look" in text  # the advice for a photo
    assert "Appendix B" not in text
    plain = re.sub(r"\s+", " ", _report_text(client, photo, intimate=False))
    assert "First: stop it spreading" not in plain and "Appendix B" in plain


class _Said:
    def __init__(self):
        self.texts = []

    def __call__(self, to, text, reply_to=None):
        self.texts.append(text)


@pytest.mark.parametrize("text, spread", [
    ("someone leaked my photos", True), ("My ex is threatening to share my nudes", True),
    ("a morphed picture of me is on instagram", True), ("my private videos are online", True),
    ("hi", False), ("how do I redact a PDF?", False),
])
def test_the_whatsapp_bot_answers_a_leak_with_the_guidance(text, spread):
    bot = whatsapp.WhatsApp.__new__(whatsapp.WhatsApp)
    bot.send_text = said = _Said()
    bot.handle({"from": "910000000000", "id": "m1", "type": "text", "text": {"body": text}})
    [reply] = said.texts
    assert ("StopNCII" in reply) is spread and ("Send me a document" in reply) is not spread
    if spread:
        assert "don't have to send the image to anyone, including me" in reply and "takeitdown" in reply

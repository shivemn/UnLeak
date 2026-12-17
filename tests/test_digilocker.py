"""DigiLocker masked copies, against a stand-in for DigiLocker's partner API.

The stand-in checks what the real one would: the PKCE verifier against the challenge sent at
sign-in, the client secret and redirect URI at the token exchange, and the bearer token on
every request. The documents in it are synthetic.
"""

import base64
import hashlib
from dataclasses import replace
from urllib.parse import parse_qs, urlparse

import httpx
import pymupdf
import pytest
from fastapi import FastAPI, Form, Header, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.testclient import TestClient
from test_outlook_addin import _serve

import corpus
from unleak.service.api import create_app
from unleak.service.integrations import digilocker
from unleak.service.settings import Settings

PREFIX = digilocker.PREFIX
DOCS = {
    "in.gov.uidai-ADHAR-0000": ("Aadhaar Card", "application/pdf", corpus.clean_pdf().data),
    "in.gov.cbse-HSCER-0000": ("Class XII Marksheet", "application/xml", b"<x/>"),
}


def fake_digilocker(client_id="unleak-test", secret="s3cret", token="dl-token-1"):  # noqa: S107 - a stand-in
    """DigiLocker's Requester API, as far as Unleak uses it."""
    app = FastAPI()
    app.state.challenges = {}
    app.state.token = token

    @app.get("/public/oauth2/1/authorize")
    def authorize(request: Request):
        q = request.query_params
        assert q["response_type"] == "code" and q["client_id"] == client_id and q["code_challenge_method"] == "S256"
        code = f"code-{len(app.state.challenges)}"
        app.state.challenges[code] = (q["code_challenge"], q["redirect_uri"])
        return RedirectResponse(f"{q['redirect_uri']}?code={code}&state={q['state']}", status_code=302)

    @app.post("/public/oauth2/1/token")
    def exchange(grant_type: str = Form(...), code: str = Form(...), redirect_uri: str = Form(...),
                 client_id_: str = Form(..., alias="client_id"), client_secret: str = Form(...),
                 code_verifier: str = Form(...)):
        challenge, sent_to = app.state.challenges.pop(code, (None, None))
        made = base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode()).digest()).rstrip(b"=").decode()
        if (grant_type != "authorization_code" or client_id_ != client_id or client_secret != secret
                or challenge != made or redirect_uri != sent_to):
            raise HTTPException(400, "invalid_grant")
        return {"access_token": app.state.token, "expires_in": 3600, "token_type": "Bearer"}

    def bearer(authorization: str | None):
        if authorization != f"Bearer {app.state.token}":
            raise HTTPException(401, "invalid_token")

    @app.get("/public/oauth2/2/files/issued")
    def issued(authorization: str | None = Header(None)):
        bearer(authorization)
        return {"items": [{"name": name, "type": "file", "uri": uri, "mime": mime, "doctype": uri.split("-")[1],
                           "issuer": "UIDAI" if "uidai" in uri else "CBSE"} for uri, (name, mime, _) in DOCS.items()]}

    @app.get("/public/oauth2/1/file/{uri:path}")
    def file(uri: str, authorization: str | None = Header(None)):
        bearer(authorization)
        if uri not in DOCS:
            raise HTTPException(404)
        return Response(DOCS[uri][2], media_type=DOCS[uri][1])

    return app


def bridge(fake) -> httpx.Client:
    """A real httpx client (the one Unleak uses) whose requests the stand-in answers."""
    inner = TestClient(fake, base_url="https://digilocker.test")

    def handle(request: httpx.Request) -> httpx.Response:
        r = inner.request(request.method, str(request.url), headers=dict(request.headers), content=request.content,
                          follow_redirects=False)
        return httpx.Response(r.status_code, headers=r.headers.multi_items(), content=r.content)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    client.inner = inner
    return client


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_TRACE_SECRET", "ab" * 32)
    return Settings(database_url=f"sqlite:///{tmp_path}/jobs.db", scratch_root=str(tmp_path / "scratch"),
                    token_key="k" * 32, rate_salt="s" * 16, digilocker_client_id="unleak-test",
                    digilocker_client_secret="s3cret", digilocker_base="https://digilocker.test/public")


@pytest.fixture
def unleak(settings):
    fake = fake_digilocker()
    app = create_app(settings)
    app.state.digilocker.http = bridge(fake)
    c = TestClient(app)
    c.fake = fake
    return c


def _sign_in(c: TestClient):
    start = c.get(PREFIX + "/start", follow_redirects=False)
    assert start.status_code == 303
    to = urlparse(start.headers["location"])
    assert to.netloc == "digilocker.test" and to.path == "/public/oauth2/1/authorize"
    query = parse_qs(to.query)
    assert query["redirect_uri"] == ["http://testserver" + PREFIX + "/callback"]
    assert len(query["code_challenge"][0]) == 43 and "code_verifier" not in query  # the verifier stays here
    back = c.app.state.digilocker.http.get(start.headers["location"], follow_redirects=False)
    done = c.get(back.headers["location"].removeprefix("http://testserver"), follow_redirects=False)
    return done


def _text(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return " ".join(p.get_text() for p in doc)


def test_sign_in_list_and_mask_an_aadhaar(unleak):
    done = _sign_in(unleak)
    assert done.status_code == 303 and done.headers["location"] == "/digilocker.html"
    cookie = done.headers["set-cookie"]
    assert "unleak_dl=" in cookie and "HttpOnly" in cookie and "samesite=lax" in cookie.lower()
    assert "dl-token-1" not in cookie  # the token is sealed, not readable
    docs = unleak.get(PREFIX + "/documents").json()["documents"]
    assert [d["name"] for d in docs] == ["Aadhaar Card"]  # the XML marksheet is left out
    r = unleak.post(PREFIX + "/masked", json={"uri": docs[0]["uri"], "name": "Aadhaar Card", "keep_last_four": True})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert 'filename="Aadhaar Card-masked.pdf"' in r.headers["content-disposition"]
    assert int(r.headers["x-unleak-edits"]) > 0
    text = _text(r.content).replace(" ", "")
    assert corpus.AADHAAR.replace(" ", "") not in text and corpus.PAN not in text and corpus.EMAIL not in text
    assert corpus.AADHAAR.replace(" ", "")[-4:] in text  # masked Aadhaar: the last four stay


def test_without_the_last_four_the_whole_number_goes(unleak):
    _sign_in(unleak)
    r = unleak.post(PREFIX + "/masked", json={"uri": "in.gov.uidai-ADHAR-0000", "keep_last_four": False})
    text = _text(r.content).replace(" ", "")
    assert corpus.AADHAAR.replace(" ", "")[-4:] not in text
    assert 'filename="document-masked.pdf"' in r.headers["content-disposition"]


def test_nothing_without_signing_in_and_a_forged_cookie_is_refused(unleak):
    assert unleak.get(PREFIX + "/documents").status_code == 401
    assert unleak.post(PREFIX + "/masked", json={"uri": "in.gov.uidai-ADHAR-0000"}).status_code == 401
    unleak.cookies.set("unleak_dl", base64.urlsafe_b64encode(b"\0" * 60).decode(), path=PREFIX)
    assert unleak.get(PREFIX + "/documents").status_code == 401


def test_a_sign_in_must_come_back_to_the_browser_that_started_it(unleak, settings):
    start = unleak.get(PREFIX + "/start", follow_redirects=False)
    state = parse_qs(urlparse(start.headers["location"]).query)["state"][0]
    other = TestClient(unleak.app)  # another browser: no sign-in cookie
    r = other.get(f"{PREFIX}/callback?code=code-0&state={state}", follow_redirects=False)
    assert r.headers["location"] == "/digilocker.html?signin=expired"
    r = unleak.get(f"{PREFIX}/callback?code=code-0&state=wrong", follow_redirects=False)
    assert r.headers["location"] == "/digilocker.html?signin=expired"
    r = unleak.get(f"{PREFIX}/callback?error=access_denied&state={state}", follow_redirects=False)
    assert r.headers["location"] == "/digilocker.html?signin=cancelled"


def test_a_wrong_verifier_or_secret_fails_the_sign_in(settings):
    app = create_app(replace(settings, digilocker_client_secret="not-it"))
    app.state.digilocker.http = bridge(fake_digilocker())
    c = TestClient(app)
    assert _sign_in(c).headers["location"] == "/digilocker.html?signin=failed"
    assert c.get(PREFIX + "/documents").status_code == 401


def test_an_expired_digilocker_token_asks_to_sign_in_again(unleak):
    _sign_in(unleak)
    unleak.fake.state.token = "rotated"
    assert unleak.get(PREFIX + "/documents").status_code == 401
    assert unleak.post(PREFIX + "/masked", json={"uri": "in.gov.uidai-ADHAR-0000"}).status_code == 401


def test_only_a_json_request_can_mask(unleak):
    # A form on another site could post with the cookie; it cannot send JSON without asking first.
    _sign_in(unleak)
    r = unleak.post(PREFIX + "/masked", data={"uri": "in.gov.uidai-ADHAR-0000"})
    assert r.status_code == 422


def test_signing_out_forgets_the_token(unleak):
    _sign_in(unleak)
    assert unleak.get(PREFIX + "/documents").status_code == 200
    unleak.post(PREFIX + "/signout")
    assert unleak.get(PREFIX + "/documents").status_code == 401


def test_masking_counts_against_the_rate_limit(settings):
    app = create_app(replace(settings, requests_per_minute=2))
    app.state.digilocker.http = bridge(fake_digilocker())
    c = TestClient(app)
    _sign_in(c)  # /start and /callback count too
    assert c.post(PREFIX + "/masked", json={"uri": "x"}).status_code == 429


def test_off_until_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_TRACE_SECRET", "ab" * 32)
    c = TestClient(create_app(Settings(database_url=f"sqlite:///{tmp_path}/j.db", scratch_root=str(tmp_path / "s"),
                                       token_key="k" * 32, rate_salt="s" * 16)))
    assert c.get(PREFIX + "/start", follow_redirects=False).status_code == 404
    assert c.get("/v1/config").json()["digilocker"] is False
    assert c.get("/digilocker.html").status_code == 200  # the page says it is not set up


# ---- in a browser: the whole sign-in, with DigiLocker on its own address ----------------------

def test_the_page_signs_in_and_downloads_a_masked_copy(settings, tmp_path):
    sync_api = pytest.importorskip("playwright.sync_api")
    fake_server, fake_url = _serve(fake_digilocker())
    app = create_app(replace(settings, digilocker_base=fake_url + "/public"))
    app.state.digilocker.http = httpx.Client(trust_env=False, timeout=60)  # 127.0.0.1, not through a proxy
    server, url = _serve(app)
    try:
        with sync_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except Exception as exc:  # noqa: BLE001 - no browser on this machine
                pytest.skip(f"no browser: {exc}")
            page = browser.new_context(accept_downloads=True).new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url + "/digilocker.html")
            page.click("#signin a")
            page.wait_for_selector("#doc-list li")
            assert "Aadhaar Card (UIDAI)" in page.inner_text("#doc-list")
            with page.expect_download() as dl:
                page.click("#doc-list li button")
            out = tmp_path / "masked.pdf"
            dl.value.save_as(out)
            assert dl.value.suggested_filename == "Aadhaar Card-masked.pdf"
            text = _text(out.read_bytes()).replace(" ", "")
            assert corpus.AADHAAR.replace(" ", "") not in text and corpus.PAN not in text
            page.wait_for_function("document.querySelector('#doc-status').textContent.includes('masked')")
            page.click("#signout")
            page.wait_for_selector("#signin:not([hidden])")
            assert "Signed out" in page.inner_text("#signin-note")
            page.reload()
            page.wait_for_selector("#signin:not([hidden])")
            assert not errors, errors
            browser.close()
    finally:
        server.should_exit = True
        fake_server.should_exit = True

"""The S3 trigger (integrations/s3/handler.py): S3 simulated by moto, the Unleak server real."""

import importlib
import sys
from pathlib import Path

import pymupdf
import pytest
from test_outlook_addin import _serve, settings  # noqa: F401 - the settings fixture

import corpus
from unleak.service.api import create_app

moto = pytest.importorskip("moto")
boto3 = pytest.importorskip("boto3")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sdk" / "python" / "src"))
sys.path.insert(0, str(ROOT / "integrations" / "s3"))


@pytest.fixture
def world(settings, monkeypatch):  # noqa: F811 - the imported fixture
    server, url = _serve(create_app(settings))
    for k, v in {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test", "AWS_DEFAULT_REGION": "ap-south-1",
                 "UNLEAK_SERVER": url}.items():
        monkeypatch.setenv(k, v)
    for k in ("INPUT_PREFIX", "OUTPUT_PREFIX", "OUTPUT_BUCKET", "DELETE_ORIGINAL", "KEEP_LAST_FOUR_AADHAAR", "MAX_MB"):
        monkeypatch.delenv(k, raising=False)
    with moto.mock_aws():
        s3 = boto3.client("s3")
        s3.create_bucket(Bucket="files", CreateBucketConfiguration={"LocationConstraint": "ap-south-1"})
        handler = importlib.reload(importlib.import_module("handler"))
        handler._s3 = None
        yield handler, s3
    server.should_exit = True


def _event(bucket: str, *keys: str) -> dict:
    from urllib.parse import quote_plus

    return {"Records": [{"eventSource": "aws:s3", "eventName": "ObjectCreated:Put",
                         "s3": {"bucket": {"name": bucket}, "object": {"key": quote_plus(k, safe="/")}}}
                        for k in keys]}


def _tags(s3, key: str) -> dict:
    return {t["Key"]: t["Value"] for t in s3.get_object_tagging(Bucket="files", Key=key)["TagSet"]}


def test_a_file_put_in_the_inbox_comes_out_redacted(world):
    handler, s3 = world
    key = "inbox/2026/Lease – flat 4.pdf"  # a space and a dash, as S3 encodes them in events
    s3.put_object(Bucket="files", Key=key, Body=corpus.clean_pdf().data)
    result = handler.handler(_event("files", key))
    [done] = result["processed"]
    out_key = "redacted/2026/Lease – flat 4.redacted.pdf"
    assert done["output"] == f"s3://files/{out_key}" and done["removed"] >= 6
    got = s3.get_object(Bucket="files", Key=out_key)
    assert got["ContentType"] == "application/pdf" and int(got["Metadata"]["unleak-removed"]) >= 6
    with pymupdf.open(stream=got["Body"].read(), filetype="pdf") as doc:
        text = " ".join(p.get_text() for p in doc)
    assert corpus.PAN not in text and corpus.AADHAAR not in text
    assert _tags(s3, key) == {"unleak": "redacted"}  # the original stays, marked as done


def test_our_own_copies_and_other_folders_are_left_alone(world):
    handler, s3 = world
    for key in ("redacted/a.redacted.pdf", "elsewhere/b.pdf"):
        s3.put_object(Bucket="files", Key=key, Body=corpus.clean_pdf().data)
    result = handler.handler(_event("files", "redacted/a.redacted.pdf", "elsewhere/b.pdf"))
    assert [r["skipped"] for r in result["processed"]] == ["an output of this function", "not under inbox/"]
    assert s3.list_objects_v2(Bucket="files")["KeyCount"] == 2


def test_unreadable_and_oversized_files_are_tagged_not_failed(world, monkeypatch):
    handler, s3 = world
    s3.put_object(Bucket="files", Key="inbox/data.bin", Body=b"\x00\x01\x02 opaque")
    s3.put_object(Bucket="files", Key="inbox/big.pdf", Body=corpus.clean_pdf().data)
    [unread] = handler.handler(_event("files", "inbox/data.bin"))["processed"]
    monkeypatch.setenv("MAX_MB", "0")
    [big] = handler.handler(_event("files", "inbox/big.pdf"))["processed"]
    assert (unread["skipped"], big["skipped"]) == ("not a kind of file Unleak reads", "over 0 MB")
    assert _tags(s3, "inbox/data.bin") == {"unleak": "unsupported"}
    assert _tags(s3, "inbox/big.pdf") == {"unleak": "too-large"}


def test_another_bucket_deleting_originals_and_eventbridge(world, monkeypatch):
    handler, s3 = world
    s3.create_bucket(Bucket="clean", CreateBucketConfiguration={"LocationConstraint": "ap-south-1"})
    monkeypatch.setenv("OUTPUT_BUCKET", "clean")
    monkeypatch.setenv("OUTPUT_PREFIX", "")
    monkeypatch.setenv("DELETE_ORIGINAL", "true")
    monkeypatch.setenv("KEEP_LAST_FOUR_AADHAAR", "true")
    s3.put_object(Bucket="files", Key="inbox/id.pdf", Body=corpus.clean_pdf().data)
    event = {"detail-type": "Object Created", "detail": {"bucket": {"name": "files"}, "object": {"key": "inbox/id.pdf"}}}
    [done] = handler.handler(event)["processed"]
    assert done["output"] == "s3://clean/id.redacted.pdf"
    assert s3.list_objects_v2(Bucket="files")["KeyCount"] == 0  # the original is gone
    body = s3.get_object(Bucket="clean", Key="id.redacted.pdf")["Body"].read()
    with pymupdf.open(stream=body, filetype="pdf") as doc:
        text = " ".join(p.get_text() for p in doc).replace(" ", "")
    assert corpus.AADHAAR.replace(" ", "")[-4:] in text and corpus.AADHAAR.replace(" ", "") not in text


def test_a_server_that_cannot_be_reached_fails_so_lambda_retries(world, monkeypatch):
    handler, s3 = world
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        monkeypatch.setenv("UNLEAK_SERVER", f"http://127.0.0.1:{sock.getsockname()[1]}")
    s3.put_object(Bucket="files", Key="inbox/a.pdf", Body=corpus.clean_pdf().data)
    with pytest.raises(Exception):  # noqa: B017 - any failure: Lambda retries, then the failure queue
        handler.handler(_event("files", "inbox/a.pdf"))
    assert _tags(s3, "inbox/a.pdf") == {}

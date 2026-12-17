"""Unleak's S3 trigger: an AWS Lambda function that redacts files as they arrive in a bucket.

A file put under the input prefix (inbox/ by default) is sent to your Unleak server; its
redacted copy is written under the output prefix (redacted/), keeping the rest of its path,
as NAME.redacted.EXT. The original is then tagged unleak=redacted, or deleted if asked. Files
Unleak does not read are tagged unleak=unsupported and left alone. Failures raise, so Lambda
retries them and, after that, hands them to the failure queue (template.yaml).

Settings, as environment variables: UNLEAK_SERVER (required), UNLEAK_TOKEN, INPUT_PREFIX,
OUTPUT_PREFIX, OUTPUT_BUCKET (default: the same bucket), DELETE_ORIGINAL, KEEP_LAST_FOUR_AADHAAR,
MAX_MB. Works with S3 event notifications and with EventBridge's "Object Created" events.
"""

from __future__ import annotations

import logging
import os
import posixpath
import urllib.parse

import boto3
from unleak_client import Unleak, Unsupported

log = logging.getLogger()
log.setLevel(logging.INFO)

_s3 = None


def s3():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3")
    return _s3


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _prefix(name: str, default: str) -> str:
    value = os.environ.get(name, default).strip().lstrip("/")
    return value if not value or value.endswith("/") else value + "/"


def objects(event: dict) -> list[tuple[str, str]]:
    """(bucket, key) for each new object in an S3 notification or an EventBridge event."""
    if event.get("detail-type") == "Object Created":
        detail = event["detail"]
        return [(detail["bucket"]["name"], detail["object"]["key"])]
    out = []
    for record in event.get("Records", []):
        if record.get("eventSource") == "aws:s3" and record.get("eventName", "").startswith("ObjectCreated"):
            # S3 notifications send keys URL-encoded, with + for spaces.
            out.append((record["s3"]["bucket"]["name"], urllib.parse.unquote_plus(record["s3"]["object"]["key"])))
    return out


def target(key: str, input_prefix: str, output_prefix: str, content_type: str = "") -> str:
    rest = key[len(input_prefix):] if input_prefix and key.startswith(input_prefix) else key
    folder, name = posixpath.split(rest)
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    ext = {"application/pdf": "pdf", "image/jpeg": "jpg", "image/png": "png"}.get(content_type, ext)
    return posixpath.join(output_prefix + folder, f"{stem}.redacted.{ext}" if ext else f"{stem}.redacted")


def _tag(bucket: str, key: str, value: str) -> None:
    current = s3().get_object_tagging(Bucket=bucket, Key=key).get("TagSet", [])
    tags = [t for t in current if t["Key"] != "unleak"] + [{"Key": "unleak", "Value": value}]
    s3().put_object_tagging(Bucket=bucket, Key=key, Tagging={"TagSet": tags[:10]})


def process(unleak: Unleak, bucket: str, key: str) -> dict:
    input_prefix, output_prefix = _prefix("INPUT_PREFIX", "inbox/"), _prefix("OUTPUT_PREFIX", "redacted/")
    out_bucket = os.environ.get("OUTPUT_BUCKET", "").strip() or bucket
    if out_bucket == bucket and output_prefix and key.startswith(output_prefix):
        return {"key": key, "skipped": "an output of this function"}  # never redact our own copies again
    if input_prefix and not key.startswith(input_prefix):
        return {"key": key, "skipped": f"not under {input_prefix}"}
    if key.endswith("/"):
        return {"key": key, "skipped": "a folder"}
    head = s3().head_object(Bucket=bucket, Key=key)
    limit = int(os.environ.get("MAX_MB", "100")) << 20
    if head["ContentLength"] > limit:
        _tag(bucket, key, "too-large")
        return {"key": key, "skipped": f"over {limit >> 20} MB"}
    data = s3().get_object(Bucket=bucket, Key=key)["Body"].read()
    try:
        done = unleak.redact(data, filename=posixpath.basename(key),
                             keep_last_four_aadhaar=_flag("KEEP_LAST_FOUR_AADHAAR"))
    except Unsupported:
        _tag(bucket, key, "unsupported")
        return {"key": key, "skipped": "not a kind of file Unleak reads"}
    out_key = target(key, input_prefix, output_prefix, done.content_type)
    s3().put_object(Bucket=out_bucket, Key=out_key, Body=done.data, ContentType=done.content_type or
                    "application/octet-stream",
                    Metadata={"unleak-removed": str(done.removed if done.removed is not None else ""),
                              "unleak-source": urllib.parse.quote(key, safe="/")})
    if _flag("DELETE_ORIGINAL"):
        s3().delete_object(Bucket=bucket, Key=key)
    else:
        _tag(bucket, key, "redacted")
    log.info("redacted s3://%s/%s -> s3://%s/%s (%s removed)", bucket, key, out_bucket, out_key, done.removed)
    return {"key": key, "output": f"s3://{out_bucket}/{out_key}", "removed": done.removed}


def handler(event: dict, context=None) -> dict:
    server = os.environ["UNLEAK_SERVER"]
    # Leave a little of Lambda's time for writing the result.
    remaining = context.get_remaining_time_in_millis() / 1000 - 20 if context else 840
    with Unleak(server, token=os.environ.get("UNLEAK_TOKEN") or None, timeout=max(30.0, remaining)) as unleak:
        return {"processed": [process(unleak, bucket, key) for bucket, key in objects(event)]}

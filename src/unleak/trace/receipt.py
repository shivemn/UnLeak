"""Receipts: the only record that links a mark to a person, and it stays with the user.

A receipt has three parts:
  signed     what the server vouches for: mark ID, file hashes, time, and a hash
             of the label (recipient and purpose). Signed with Ed25519.
  label      recipient, purpose and a random nonce, in plain text. The server
             signs only its hash, so a client can keep the names entirely local.
  signature, public_key, key_id

Anyone can check a receipt with the public key; the server keeps nothing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ed25519

from unleak.trace.keys import TraceKeys

VERSION = 1


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def make_label(recipient: str, purpose: str = "") -> dict:
    return {"recipient": recipient.strip(), "purpose": purpose.strip(), "nonce": secrets.token_hex(12)}


def label_digest(label: dict) -> str:
    return hashlib.sha256(canonical({k: label[k] for k in ("recipient", "purpose", "nonce")})).hexdigest()


def issue(keys: TraceKeys, *, mark_id: int, file_sha256: str, source_sha256: str, label_sha256: str,
          media_type: str, layers: list[str], label: dict | None = None) -> dict:
    signed = {
        "version": VERSION,
        "mark_id": f"{mark_id:016x}",
        "issued_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "file_sha256": file_sha256,
        "source_sha256": source_sha256,
        "label_sha256": label_sha256,
        "media_type": media_type,
        "layers": sorted(layers),
        "key_id": keys.key_id,
    }
    receipt = {
        "unleak_receipt": VERSION,
        "signed": signed,
        "signature": base64.b64encode(keys.signing_key.sign(canonical(signed))).decode(),
        "public_key": base64.b64encode(keys.public_key_raw).decode(),
    }
    if label is not None:
        receipt["label"] = label
    return receipt


@dataclass
class ReceiptCheck:
    signature_valid: bool
    label_valid: bool | None  # None: the receipt carries no plain-text label
    mark_id: str | None
    key_id: str | None
    issued_at: str | None
    problem: str = ""

    @property
    def ok(self) -> bool:
        return self.signature_valid and self.label_valid is not False


def check(receipt: dict) -> ReceiptCheck:
    try:
        signed = receipt["signed"]
        sig = base64.b64decode(receipt["signature"], validate=True)
        pub = base64.b64decode(receipt["public_key"], validate=True)
        key = ed25519.Ed25519PublicKey.from_public_bytes(pub)
    except (KeyError, TypeError, ValueError) as exc:
        return ReceiptCheck(False, None, None, None, None, f"malformed receipt: {exc}")
    try:
        key.verify(sig, canonical(signed))
        sig_ok = True
    except InvalidSignature:
        sig_ok = False
    key_id_ok = hashlib.sha256(pub).hexdigest()[:16] == signed.get("key_id")
    label = receipt.get("label")
    label_ok = None if label is None else (label_digest(label) == signed.get("label_sha256"))
    problem = "" if sig_ok and key_id_ok else "signature does not match the receipt's contents"
    if label_ok is False:
        problem = "recipient or purpose was changed after the receipt was issued"
    return ReceiptCheck(sig_ok and key_id_ok, label_ok, signed.get("mark_id"), signed.get("key_id"),
                        signed.get("issued_at"), problem)

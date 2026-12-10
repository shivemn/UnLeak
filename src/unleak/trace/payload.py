"""Payload: a random 64-bit mark ID and a 32-bit MAC, protected by Reed-Solomon.

The MAC (HMAC-SHA256 under the server's key, truncated) means a random or forged
bit pattern is accepted with probability 2^-32, and a decoder without the key
cannot produce a valid mark.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

import numpy as np
from reedsolo import ReedSolomonError, RSCodec

ID_BYTES = 8
MAC_BYTES = 4
PARITY = 8  # corrects 4 byte errors, or 8 erasures
MESSAGE_BYTES = ID_BYTES + MAC_BYTES
CODE_BYTES = MESSAGE_BYTES + PARITY
CODE_BITS = CODE_BYTES * 8

_rs = RSCodec(PARITY)


def new_mark_id() -> int:
    return secrets.randbits(64)


def _mac(key: bytes, mark_id: int) -> bytes:
    return hmac.new(key, b"unleak-trace-v1" + mark_id.to_bytes(ID_BYTES, "big"), hashlib.sha256).digest()[:MAC_BYTES]


def encode(mark_id: int, mac_key: bytes) -> np.ndarray:
    """Codeword as a vector of +1/-1 chips (bit 1 -> +1)."""
    msg = mark_id.to_bytes(ID_BYTES, "big") + _mac(mac_key, mark_id)
    code = bytes(_rs.encode(msg))
    bits = np.unpackbits(np.frombuffer(code, np.uint8))
    return bits.astype(np.float32) * 2 - 1


def decode(soft: np.ndarray, mac_key: bytes) -> tuple[int | None, float]:
    """Soft bits (positive means 1) -> (mark ID, fraction of bits that agree with the
    corrected codeword), or (None, 0) if no valid, authentic codeword is found."""
    hard = (soft > 0).astype(np.uint8)
    data = np.packbits(hard).tobytes()
    # Least confident bytes first, to try as erasures.
    byte_conf = np.abs(soft).reshape(CODE_BYTES, 8).min(axis=1)
    order = list(np.argsort(byte_conf))
    for n_erase in range(0, PARITY + 1):
        erase = sorted(int(i) for i in order[:n_erase])
        try:
            msg, full, _ = _rs.decode(data, erase_pos=erase or None)
        except ReedSolomonError:
            continue
        mark_id = int.from_bytes(bytes(msg[:ID_BYTES]), "big")
        if hmac.compare_digest(bytes(msg[ID_BYTES:MESSAGE_BYTES]), _mac(mac_key, mark_id)):
            expected = np.unpackbits(np.frombuffer(bytes(full), np.uint8))
            agree = float((expected == hard).mean())
            return mark_id, agree
    return None, 0.0

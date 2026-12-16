"""Rule-based recognisers for Indian and common personal identifiers.

Each recogniser is a compiled pattern plus a validator. Confidence starts from a
base value, rises when the validator passes or a context word ("aadhaar",
"ifsc", ...) appears nearby, and the match is dropped when validation fails for
formats that define a checksum.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from unleak.core.contracts import EntityType
from unleak.core.pii import validators as v


@dataclass(frozen=True)
class Match:
    entity: EntityType
    start: int
    end: int
    confidence: float
    detector: str


@dataclass(frozen=True)
class Recogniser:
    name: str
    entity: EntityType
    pattern: re.Pattern[str]
    base: float
    validate: Callable[[str], bool] | None = None
    # When True a failed validation drops the match; otherwise it lowers confidence.
    strict: bool = True
    context: tuple[str, ...] = ()
    context_boost: float = 0.25


_B = r"(?<![A-Za-z0-9])"  # left boundary
_E = r"(?![A-Za-z0-9])"  # right boundary


def _upi_ok(value: str) -> bool:
    handle = value.rsplit("@", 1)[1].lower()
    return handle in v.UPI_HANDLES


def _vehicle_ok(value: str) -> bool:
    compact = re.sub(r"[\s-]", "", value.upper())
    if re.fullmatch(r"\d{2}BH\d{4}[A-Z]{1,2}", compact):
        return True
    return compact[:2] in v.INDIAN_STATE_CODES


def _pan_ok(value: str) -> bool:
    return value[3].upper() in v.PAN_HOLDER_TYPES


def _phone_ok(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if digits.startswith("0091"):
        digits = digits[4:]
    elif digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    return len(digits) == 10 and digits[0] in "6789" and len(set(digits)) > 2


RECOGNISERS: tuple[Recogniser, ...] = (
    Recogniser(
        name="aadhaar",
        entity=EntityType.AADHAAR,
        pattern=re.compile(_B + r"[2-9]\d{3}[ \-]?\d{4}[ \-]?\d{4}" + _E),
        base=0.75,
        validate=v.aadhaar_valid,
        context=("aadhaar", "aadhar", "uidai", "uid", "आधार"),
    ),
    Recogniser(
        name="aadhaar_vid",
        entity=EntityType.AADHAAR_VID,
        pattern=re.compile(_B + r"\d{4}[ \-]?\d{4}[ \-]?\d{4}[ \-]?\d{4}" + _E),
        base=0.55,
        validate=lambda s: v.verhoeff_valid(re.sub(r"\D", "", s)),
        context=("vid", "virtual id"),
    ),
    Recogniser(
        name="card",
        entity=EntityType.CARD,
        pattern=re.compile(_B + r"(?:\d[ \-]?){12,18}\d" + _E),
        base=0.6,
        validate=v.luhn_valid,
        context=("card", "visa", "mastercard", "rupay", "credit", "debit"),
    ),
    Recogniser(
        name="pan",
        entity=EntityType.PAN,
        pattern=re.compile(_B + r"[A-Z]{3}[A-Z][A-Z]\d{4}[A-Z]" + _E),
        base=0.8,
        validate=_pan_ok,
        context=("pan", "permanent account", "income tax"),
    ),
    Recogniser(
        name="gstin",
        entity=EntityType.GSTIN,
        pattern=re.compile(_B + r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]" + _E),
        base=0.8,
        validate=v.gstin_valid,
        context=("gst", "gstin"),
    ),
    Recogniser(
        name="ifsc",
        entity=EntityType.IFSC,
        pattern=re.compile(_B + r"[A-Z]{4}0[A-Z0-9]{6}" + _E),
        base=0.75,
        context=("ifsc", "branch", "bank"),
    ),
    Recogniser(
        name="email",
        entity=EntityType.EMAIL,
        pattern=re.compile(
            r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}(?![\w-])"
        ),
        base=0.9,
    ),
    Recogniser(
        name="upi",
        entity=EntityType.UPI,
        pattern=re.compile(r"(?<![\w.+-])[A-Za-z0-9._-]{2,64}@[A-Za-z]{2,32}(?![\w.@-])"),
        base=0.6,
        validate=_upi_ok,
        strict=False,
        context=("upi", "vpa", "gpay", "phonepe", "paytm", "bhim"),
    ),
    Recogniser(
        name="phone",
        entity=EntityType.PHONE,
        pattern=re.compile(
            r"(?<![\w+])(?:\+91[\-\s]?|0091[\-\s]?|0)?[6-9]\d{4}[\-\s]?\d{5}(?!\d)"
        ),
        base=0.7,
        validate=_phone_ok,
        context=("mobile", "phone", "contact", "whatsapp", "call", "tel", "mob"),
    ),
    Recogniser(
        name="vehicle",
        entity=EntityType.VEHICLE,
        pattern=re.compile(
            _B
            # Delhi's districts carry a category letter: "DL 3C AB 1234", "DL 8CAF 5030".
            + r"(?:[A-Z]{2}[ \-]?\d{1,2}[A-Z]?[ \-]?[A-Z]{1,3}[ \-]?\d{4}|\d{2}[ \-]?BH[ \-]?\d{4}[ \-]?[A-Z]{1,2})"
            + _E
        ),
        base=0.6,
        validate=_vehicle_ok,
        context=("vehicle", "registration", "reg no", "car", "bike", "number plate"),
    ),
    Recogniser(
        # One-time passwords: only with a nearby keyword, or every number would match.
        name="otp",
        entity=EntityType.OTP,
        pattern=re.compile(_B + r"\d{4,8}" + _E),
        base=0.2,
        strict=False,
        context=("otp", "one time", "one-time", "1 time", "1-time", "verification code", "passcode", "code is",
                 "your code", "security code"),
        context_boost=0.55,
    ),
    Recogniser(
        name="passport",
        entity=EntityType.PASSPORT,
        pattern=re.compile(_B + r"[A-PR-WY][1-9]\d{6}" + _E),
        base=0.4,
        strict=False,
        context=("passport",),
        context_boost=0.4,
    ),
    Recogniser(
        name="voter_id",
        entity=EntityType.VOTER_ID,
        pattern=re.compile(_B + r"[A-Z]{3}\d{7}" + _E),
        base=0.4,
        strict=False,
        context=("voter", "epic", "election"),
        context_boost=0.4,
    ),
)

_CONTEXT_WINDOW = 48
MIN_CONFIDENCE = 0.5


def _has_context(text: str, start: int, end: int, words: Iterable[str]) -> bool:
    window = text[max(0, start - _CONTEXT_WINDOW) : end + _CONTEXT_WINDOW].lower()
    return any(w in window for w in words)


def find_all(
    text: str,
    entities: Iterable[EntityType] | None = None,
    min_confidence: float = MIN_CONFIDENCE,
) -> list[Match]:
    """All non-overlapping matches, highest confidence and longest first on conflicts."""
    wanted = set(entities) if entities is not None else None
    candidates: list[Match] = []
    for rec in RECOGNISERS:
        if wanted is not None and rec.entity not in wanted:
            continue
        for m in rec.pattern.finditer(text):
            value = m.group(0)
            conf = rec.base
            if rec.validate is not None:
                ok = rec.validate(value)
                if not ok and rec.strict:
                    continue
                conf += 0.15 if ok else -0.2
            if rec.context and _has_context(text, m.start(), m.end(), rec.context):
                conf += rec.context_boost
            conf = max(0.0, min(conf, 0.99))
            if conf >= min_confidence:
                candidates.append(Match(rec.entity, m.start(), m.end(), conf, rec.name))
    return resolve_overlaps(candidates)


def resolve_overlaps(matches: list[Match]) -> list[Match]:
    ordered = sorted(matches, key=lambda m: (-m.confidence, -(m.end - m.start), m.start))
    kept: list[Match] = []
    for m in ordered:
        if all(m.end <= k.start or m.start >= k.end for k in kept):
            kept.append(m)
    return sorted(kept, key=lambda m: m.start)

from hypothesis import given
from hypothesis import strategies as st

from unleak.core.contracts import EntityType
from unleak.core.pii.recognisers import find_all
from unleak.core.pii.validators import (
    aadhaar_valid,
    gstin_check_char,
    gstin_valid,
    luhn_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)

digits = st.text(alphabet="0123456789", min_size=11, max_size=11).filter(lambda s: s[0] not in "01")


@given(digits)
def test_verhoeff_check_digit_round_trips(body):
    assert verhoeff_valid(body + verhoeff_check_digit(body))


@given(digits, st.integers(0, 11), st.integers(1, 9))
def test_verhoeff_catches_single_digit_errors(body, pos, delta):
    good = body + verhoeff_check_digit(body)
    bad = good[:pos] + str((int(good[pos]) + delta) % 10) + good[pos + 1:]
    assert not verhoeff_valid(bad)


def test_aadhaar_rules():
    assert aadhaar_valid("234567890124")
    assert not aadhaar_valid("134567890124")  # cannot start with 0 or 1
    assert not aadhaar_valid("234567890125")


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


def test_gstin():
    assert gstin_valid("27AAPFU0939F1ZV")
    body = "27AAPFU0939F1Z"
    assert gstin_check_char(body) == "V"
    assert not gstin_valid("27AAPFU0939F1ZX")
    assert not gstin_valid("99AAPFU0939F1ZV")  # not a state code


def test_invalid_numbers_are_not_reported_as_aadhaar():
    assert not [m for m in find_all("ref 2345 6789 0125", None) if m.entity is EntityType.AADHAAR]


def test_context_raises_confidence():
    bare = find_all("2345 6789 0124", None)
    ctx = find_all("Aadhaar: 2345 6789 0124", None)
    assert max(m.confidence for m in ctx) >= max(m.confidence for m in bare)


def test_every_entity_on_sample():
    from corpus import PARAGRAPH

    found = {m.entity for m in find_all(PARAGRAPH, None)}
    for e in (EntityType.AADHAAR, EntityType.PAN, EntityType.PHONE, EntityType.EMAIL,
              EntityType.UPI, EntityType.IFSC, EntityType.GSTIN):
        assert e in found, e

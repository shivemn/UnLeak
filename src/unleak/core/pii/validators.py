"""Checksum and structure validators for Indian identifiers.

Patterns alone produce false positives; these checks are what separate a real
Aadhaar number from any twelve digits.
"""

from __future__ import annotations

# Verhoeff tables (used by Aadhaar and Aadhaar VID).
_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(digits: str) -> str:
    """Digit to append so the result is Verhoeff-valid (used to build test data)."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def aadhaar_valid(number: str) -> bool:
    digits = "".join(ch for ch in number if ch.isdigit())
    return len(digits) == 12 and digits[0] not in "01" and verhoeff_valid(digits)


def luhn_valid(number: str) -> bool:
    digits = [int(ch) for ch in number if ch.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_check_char(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        product = (1 if i % 2 == 0 else 2) * _GST_CHARS.index(ch)
        total += product // 36 + product % 36
    return _GST_CHARS[(36 - total % 36) % 36]


def gstin_valid(gstin: str) -> bool:
    gstin = gstin.upper()
    if len(gstin) != 15 or any(ch not in _GST_CHARS for ch in gstin):
        return False
    state = int(gstin[:2])
    if not 1 <= state <= 38 and state != 97:
        return False
    return gstin_check_char(gstin[:14]) == gstin[14]


# Fourth PAN character: holder type.
PAN_HOLDER_TYPES = set("ABCFGHJLPTE")

INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CH", "CG", "DD", "DL", "DN", "GA", "GJ", "HR", "HP",
    "JK", "JH", "KA", "KL", "LA", "LD", "MP", "MH", "MN", "ML", "MZ", "NL", "OD", "OR",
    "PB", "PY", "RJ", "SK", "TN", "TS", "TR", "UP", "UK", "UA", "WB",
}

# Common UPI handles (the part after @). Unknown handles still match, with lower confidence.
UPI_HANDLES = {
    "okaxis", "okhdfcbank", "okicici", "oksbi", "ybl", "ibl", "axl", "paytm", "upi", "apl",
    "yapl", "rapl", "axisbank", "icici", "hdfcbank", "sbi", "kotak", "kmbl", "ptyes",
    "ptsbi", "ptaxis", "pthdfc", "fbl", "waicici", "wahdfcbank", "waaxis", "wasbi",
    "idfcbank", "idfcfirst", "jupiteraxis", "freecharge", "airtel", "ikwik", "abfspay",
    "axisb", "barodampay", "dbs", "federal", "indus", "kbl", "pnb", "rbl", "sib", "uco",
    "unionbank", "yesbank", "yesbankltd", "zoicici", "okbizaxis", "naviaxis", "superyes",
    "cnrb", "boi", "mahb", "centralbank", "aubank", "equitas", "hsbc", "citi", "sc",
}

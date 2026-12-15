"""One rule for finding a removed value made only of words (a name, an address without
numbers) again: as whole words, in any case, with any spacing between them.

Detection uses it to remove every occurrence of a name the model flagged once, and
Verify uses it to look for leftovers, so the two agree. Identifiers keep the stricter
check (spaces and hyphens dropped, matched anywhere), which catches "9876 54 3210".
A name matched that way would be found inside longer words ("Ravi" in "Ravindra").
"""

from __future__ import annotations

import re
from functools import lru_cache

_LETTERS = re.compile(r"[^\W\d_]+")
MIN_LETTERS = 3


def wordlike(value: str) -> bool:
    """Only words: letters, with spaces, dots, apostrophes or hyphens between them."""
    v = value.strip()
    return bool(_LETTERS.search(v)) and re.fullmatch(r"[^\W\d_]+(?:[\s.'’\-]+[^\W\d_]+)*\.?", v) is not None


@lru_cache(maxsize=4096)
def pattern(value: str) -> re.Pattern[str] | None:
    words = _LETTERS.findall(value)
    if sum(len(w) for w in words) < MIN_LETTERS:
        return None
    body = r"[\s.'’\-]*".join(re.escape(w) for w in words)
    return re.compile(rf"(?<![^\W\d_]){body}(?![^\W\d_])", re.IGNORECASE)


def find(value: str, text: str) -> list[tuple[int, int]]:
    p = pattern(value)
    return [(m.start(), m.end()) for m in p.finditer(text)] if p else []


def present(value: str, text: str) -> bool:
    p = pattern(value)
    return bool(p and p.search(text))


def still_there(value: str, text: str, hay: str, squash, min_len: int = 4) -> bool:
    """Whether a removed value can still be found: words as whole words (above), anything
    else with the format's own ``squash`` normalisation, inside ``hay`` (``text`` squashed)."""
    if wordlike(value):
        return present(value, text)
    v = squash(value)
    return len(v) >= min_len and v in hay


def find_anywhere(value: str, text: str, min_len: int = 4) -> list[tuple[int, int]]:
    """Every place ``still_there`` would find ``value`` (with the usual squashing: spaces and
    hyphens dropped, any case): words as whole words, anything else anywhere, even glued to
    the next word ("rahul.s@okaxis4F"), where the detector, which needs a boundary, misses it."""
    if wordlike(value):
        return find(value, text)
    chars = [c for c in value if not c.isspace() and c != "-"]
    if len(chars) < min_len:
        return []
    rx = re.compile(r"[\s\-]*".join(re.escape(c) for c in chars), re.IGNORECASE)
    return [(m.start(), m.end()) for m in rx.finditer(text)]

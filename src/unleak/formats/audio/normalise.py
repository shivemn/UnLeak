"""From spoken words to text the recognisers understand, keeping every character's time.

People read numbers out digit by digit, in groups, with "double" and "oh"; some
recognisers write them as words. This turns "nine eight seven, double six" into
"98766", joins spelled-out letters ("A B C P E" -> "ABCPE"), puts spoken
addresses back together ("rahul dot sharma at the rate example dot com" ->
"rahul.sharma@example.com", "rahul at okaxis" -> "rahul@okaxis"), and remembers
which words each character came from, so a match in the text maps back to the
exact stretch of audio to cover.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from unleak.core.pii.validators import UPI_HANDLES
from unleak.formats.audio.speech import Word

_DIGITS = {"zero": "0", "oh": "0", "o": "0", "nought": "0", "one": "1", "two": "2", "three": "3", "four": "4",
           "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_REPEAT = {"double": 2, "triple": 3}
_STRIP = re.compile(r"^[^\w@+]+|[^\w]+$")  # leading and trailing punctuation


# Spoken connectors inside an address.
_CONNECT = {"dot": ".", "underscore": "_", "dash": "-", "hyphen": "-"}
# An email is only assumed when the domain ends in one of these, so "meet at five dot
# thirty" stays as it is.
_TLDS = {"com", "in", "org", "net", "edu", "gov", "co", "io", "ac", "info", "me", "biz", "app", "dev", "ai",
         "uk", "us", "au", "ca", "de", "sg", "ae", "nic", "res"}


def _bare(word: str) -> str:
    return re.sub(r"^[^\w@.]+|[^\w@]+$", "", word).lower()


def _join_addresses(words: list[Word]) -> list[Word]:
    """Merge a spoken email address or UPI ID into one word spanning all of it."""
    out: list[Word] = []
    i, n = 0, len(words)
    while i < n:
        at_len = 0
        if _bare(words[i].text) == "at":
            at_len = 1
            if i + 2 < n and _bare(words[i + 1].text) == "the" and _bare(words[i + 2].text) == "rate":
                at_len = 3 + (1 if i + 3 < n and _bare(words[i + 3].text) == "of" else 0)
        if not at_len or not out:
            out.append(words[i])
            i += 1
            continue
        # Domain: a word, then ("dot" word)+ ending in a known TLD, or a known UPI handle.
        # Recognisers often write "example dot com" as "example.com" already.
        j = i + at_len
        parts = _bare(words[j].text).split(".") if j < n else []
        k = j + 1
        while k + 1 < n and _bare(words[k].text) in ("dot", ".") and _bare(words[k + 1].text).isalnum():
            parts += _bare(words[k + 1].text).split(".")
            k += 2
        parts = [p for p in parts if p]
        is_email = len(parts) >= 2 and parts[-1] in _TLDS and all(p.isalnum() for p in parts)
        is_upi = False
        if len(parts) == 1 and parts[0].isalpha():
            # A misheard handle ("occaxis" for "okaxis") still marks a UPI ID in this shape.
            near = difflib.get_close_matches(parts[0], UPI_HANDLES, n=1, cutoff=0.75)
            if near:
                parts, is_upi = [near[0]], True
        domain = ".".join(parts)
        if not parts or not (is_email or is_upi):
            out.append(words[i])
            i += 1
            continue
        # Local part: the word before "at", extended back over spoken connectors.
        local = [_bare(out[-1].text)]
        first = len(out) - 1
        while first >= 2 and _bare(out[first - 1].text) in _CONNECT and _bare(out[first - 2].text).isalnum():
            local[:0] = [_bare(out[first - 2].text), _CONNECT[_bare(out[first - 1].text)]]
            first -= 2
        if not local[-1] or not re.fullmatch(r"[\w.\-]+", "".join(local)):
            out.append(words[i])
            i += 1
            continue
        start = out[first].start
        del out[first:]
        out.append(Word("".join(local) + "@" + domain, start, words[k - 1].end))
        i = k
    return out


@dataclass
class Spoken:
    text: str
    times: list[tuple[float, float]]  # per character of ``text``

    def span(self, start: int, end: int) -> tuple[float, float]:
        ts = self.times[start:end]
        return min(t[0] for t in ts), max(t[1] for t in ts)


def _kind(word: str) -> tuple[str, str]:
    """('digits', '987') for a number, ('letter', 'A') for a spelled letter, else ('word', w)."""
    bare = _STRIP.sub("", word)
    low = bare.lower()
    if bare.isdigit():
        return "digits", bare
    if low in _DIGITS:
        return "spoken", _DIGITS[low]
    if low in _REPEAT:
        return "repeat", low
    if len(bare) == 1 and bare.isalpha():
        return "letter", bare.upper()
    return "word", word


def normalise(words: list[Word]) -> Spoken:
    words = _join_addresses(words)
    out: list[str] = []
    times: list[tuple[float, float]] = []
    prev = None  # kind of the previous piece, to decide whether to join without a space
    letters = 0  # spelled letters in a row: two or more start an identifier (PAN: A B C P E 1 2 3 4 F)
    repeat = 1

    def emit(piece: str, t: tuple[float, float], join: bool) -> None:
        if out and not join:
            out.append(" ")
            times.append(times[-1])
        out.append(piece)
        times.extend([t] * len(piece))

    kinds = [_kind(w.text) for w in words]
    # A lone number word ("one time password", "a two-wheeler") stays a word; two or
    # more in a row (or with "double") are digits being read out.
    for i, (kind, value) in enumerate(kinds):
        if kind == "spoken":
            near = [kinds[j][0] for j in (i - 1, i + 1) if 0 <= j < len(kinds)]
            run = any(k in ("spoken", "digits", "repeat") for k in near)
            kinds[i] = ("digits", value) if run else ("word", words[i].text)
    for w, (kind, value) in zip(words, kinds, strict=True):
        t = (w.start, w.end)
        if kind == "repeat":
            repeat = _REPEAT[value]
            continue
        if kind == "digits":
            join = prev == "digits" or (prev == "letter" and letters >= 2)
            emit(value[0] * repeat + value[1:] if repeat > 1 and len(value) == 1 else value, t, join)
        elif kind == "letter":
            emit(value, t, prev == "letter" or (prev == "digits" and _joinable(out)))
            letters += 1
        else:
            emit(value, t, False)
        if kind != "letter":
            letters = 0 if kind == "word" else letters
        prev = kind if kind != "word" or not w.text.endswith((",", ".")) else "word"
        if kind == "digits" and w.text.endswith("."):
            prev = "word"  # a sentence ended after the number
        repeat = 1
    return Spoken("".join(out), times)


def _joinable(out: list[str]) -> bool:
    """Letters join digits only inside an identifier-like run (PAN: ABCPE1234F)."""
    tail = "".join(out[-3:])
    return bool(re.search(r"[A-Z0-9]$", tail))

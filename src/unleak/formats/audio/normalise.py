"""From spoken words to text the recognisers understand, keeping every character's time.

People read numbers out digit by digit, in groups, with "double" and "oh"; some
recognisers write them as words. This turns "nine eight seven, double six" into
"98766", joins spelled-out letters ("A B C P E" -> "ABCPE"), and remembers which
words each character came from, so a match in the text maps back to the exact
stretch of audio to cover.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from unleak.formats.audio.speech import Word

_DIGITS = {"zero": "0", "oh": "0", "o": "0", "nought": "0", "one": "1", "two": "2", "three": "3", "four": "4",
           "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_REPEAT = {"double": 2, "triple": 3}
_STRIP = re.compile(r"^[^\w@+]+|[^\w]+$")  # leading and trailing punctuation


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

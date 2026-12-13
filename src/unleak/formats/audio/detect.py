"""Identifiers in speech, with when they were said."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from unleak.core.contracts import EntityType
from unleak.core.pii.engine import ner
from unleak.core.pii.recognisers import find_all, resolve_overlaps
from unleak.formats.audio import speech
from unleak.formats.audio.normalise import normalise

# Seconds: a word starts a little before its timestamp; its end already includes the pause after it.
PAD_BEFORE, PAD_AFTER = 0.15, 0.1
_LONG_NUMBER = re.compile(r"(?<!\d)\d{6,}(?!\d)")  # read out digit by digit, six or more is an identifier
# Letters and digits read out together, 8 or more: a PAN, passport, vehicle or account number,
# even when a letter was misheard and it no longer fits its exact format.
_MIXED_ID = re.compile(r"(?<![A-Za-z0-9])(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Z])[A-Z0-9]{8,}(?![A-Za-z0-9])")


@dataclass
class Spoken:
    entity: EntityType
    start: float  # seconds, padded
    end: float
    value: str
    confidence: float
    detector: str


def find(samples: np.ndarray, entities=None, use_ner: bool = False) -> tuple[list[Spoken], str]:
    """Identifiers in mono 16 kHz audio, and the normalised transcript."""
    return find_in_words(speech.transcribe(samples), entities, use_ner)


def find_in_words(words, entities=None, use_ner: bool = False) -> tuple[list[Spoken], str]:
    """Identifiers in a transcript with word times; with ``use_ner``, names and
    addresses too (the same model that reads documents)."""
    spoken = normalise(words)
    text = spoken.text
    matches = find_all(text, entities)
    backend = ner() if use_ner else None
    if backend is not None:
        named = [m for m in backend.find(text) if entities is None or m.entity in entities]
        matches = resolve_overlaps(matches + named)
    out: list[Spoken] = []
    taken: list[tuple[int, int]] = []
    for m in matches:
        t0, t1 = spoken.span(m.start, m.end)
        out.append(Spoken(m.entity, max(0.0, t0 - PAD_BEFORE), t1 + PAD_AFTER, text[m.start:m.end],
                          m.confidence, f"speech+{m.detector}"))
        taken.append((m.start, m.end))
    if entities is None or EntityType.NUMBER in entities:
        for rx, detector in ((_LONG_NUMBER, "speech+digits"), (_MIXED_ID, "speech+identifier")):
            for m in rx.finditer(text):
                if any(a < m.end() and m.start() < b for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                t0, t1 = spoken.span(m.start(), m.end())
                out.append(Spoken(EntityType.NUMBER, max(0.0, t0 - PAD_BEFORE), t1 + PAD_AFTER, m.group(),
                                  0.8, detector))
    return out, text

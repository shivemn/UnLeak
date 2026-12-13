"""Identifiers in speech, with when they were said."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from unleak.core.contracts import EntityType
from unleak.core.pii.recognisers import find_all
from unleak.formats.audio import speech
from unleak.formats.audio.normalise import normalise

# Seconds: a word starts a little before its timestamp; its end already includes the pause after it.
PAD_BEFORE, PAD_AFTER = 0.15, 0.1
_LONG_NUMBER = re.compile(r"(?<!\d)\d{6,}(?!\d)")  # read out digit by digit, six or more is an identifier


@dataclass
class Spoken:
    entity: EntityType
    start: float  # seconds, padded
    end: float
    value: str
    confidence: float
    detector: str


def find(samples: np.ndarray, entities=None) -> tuple[list[Spoken], str]:
    """Identifiers in mono 16 kHz audio, and the normalised transcript."""
    words = speech.transcribe(samples)
    spoken = normalise(words)
    text = spoken.text
    out: list[Spoken] = []
    taken: list[tuple[int, int]] = []
    for m in find_all(text, entities):
        t0, t1 = spoken.span(m.start, m.end)
        out.append(Spoken(m.entity, max(0.0, t0 - PAD_BEFORE), t1 + PAD_AFTER, text[m.start:m.end],
                          m.confidence, f"speech+{m.detector}"))
        taken.append((m.start, m.end))
    if entities is None or EntityType.NUMBER in entities:
        for m in _LONG_NUMBER.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            t0, t1 = spoken.span(m.start(), m.end())
            out.append(Spoken(EntityType.NUMBER, max(0.0, t0 - PAD_BEFORE), t1 + PAD_AFTER, m.group(),
                              0.8, "speech+digits"))
    return out, text

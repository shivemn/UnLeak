"""Turn text into ``Detection`` objects: rules first, an optional NER model second."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

from unleak.core.contracts import Detection, EntityType, Location, mask
from unleak.core.pii.recognisers import Match, find_all, resolve_overlaps

# Last characters kept in previews, per entity (UIDAI's masked format keeps four).
_PREVIEW_KEEP = {EntityType.AADHAAR: 4, EntityType.CARD: 4, EntityType.PHONE: 2}


class NerBackend(Protocol):
    """A named-entity model such as GLiNER. Must return character spans."""

    name: str

    def find(self, text: str) -> list[Match]: ...


_ner: NerBackend | None = None
_ner_tried = False


def set_ner_backend(backend: NerBackend | None) -> None:
    """Install a model-based recogniser (names, addresses, organisations)."""
    global _ner, _ner_tried
    _ner, _ner_tried = backend, True


def ner() -> NerBackend | None:
    """The names-and-addresses model, loaded on first use; None if it cannot be loaded
    (the ``ner`` extra is not installed, or the model is missing while offline). The
    pinned default, or UNLEAK_NER_MODEL: a folder or Hugging Face id of the operator's own."""
    global _ner, _ner_tried
    if _ner is None and not _ner_tried:
        _ner_tried = True
        import logging

        from unleak.core.pii import names

        try:
            _ner = names.load()
        except Exception as exc:  # noqa: BLE001 - not installed, no network, bad model: names are skipped, and said so
            logging.getLogger("unleak").warning("names and addresses are not checked: %s", type(exc).__name__)
    return _ner


class _Seen:
    """Names found so far in one document, and the model's answer for each text it read."""

    def __init__(self):
        self.values: dict = {}
        self.cache: dict[str, list[Match]] = {}
        self.again = False  # a name found late also stands in a part already read


_seen: ContextVar[_Seen | None] = ContextVar("unleak_names_seen", default=None)


@contextmanager
def one_document() -> Iterator[_Seen]:
    """Within it, a name found in one part of a document (a page, a header, a sheet) is
    looked for in every part read afterwards, and each text goes to the model once."""
    token = _seen.set(_Seen())
    try:
        yield _seen.get()
    finally:
        _seen.reset(token)


def _names(backend: NerBackend, text: str) -> list[Match]:
    from unleak.core.pii import names

    seen = _seen.get()
    if seen is None:
        return backend.find(text)
    if text not in seen.cache:
        seen.cache[text] = backend.find(text)
    found = seen.cache[text]
    new = {v: e for v, e in names.values_of(text, found).items() if v not in seen.values}
    if new and any(names.everywhere(t, new) for t in seen.cache if t != text):
        seen.again = True
    seen.values.update(new)
    return names.merge(found + names.everywhere(text, seen.values))


def detect_text(
    text: str,
    part: str,
    entities: Iterable[EntityType] | None = None,
    use_ner: bool = False,
    offset: int = 0,
) -> list[Detection]:
    """Detections for one block of text. Offsets are relative to ``part``'s text."""
    wanted = list(entities) if entities is not None else None
    matches = find_all(text, wanted)
    backend = ner() if use_ner else None
    if backend is not None:
        from unleak.core.planner import MIN_CONFIDENCE

        # Below the planner's minimum a hit would be reported but not removed, and Verify would
        # then rightly find it still there: whatever the model's own threshold, drop those.
        ner_matches = [m for m in _names(backend, text)
                       if m.confidence >= MIN_CONFIDENCE and (wanted is None or m.entity in wanted)]
        matches = resolve_overlaps(matches + ner_matches)
    return [
        Detection(
            entity=m.entity,
            location=Location(part=part, start=m.start + offset, end=m.end + offset),
            confidence=round(m.confidence, 3),
            detector=m.detector,
            preview=mask(text[m.start : m.end], _PREVIEW_KEEP.get(m.entity, 0)),
        )
        for m in matches
    ]

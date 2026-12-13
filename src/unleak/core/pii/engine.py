"""Turn text into ``Detection`` objects: rules first, an optional NER model second."""

from __future__ import annotations

from collections.abc import Iterable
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
        ner_matches = [m for m in backend.find(text) if wanted is None or m.entity in wanted]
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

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


def set_ner_backend(backend: NerBackend | None) -> None:
    """Install a model-based recogniser (names, addresses, organisations)."""
    global _ner
    _ner = backend


def load_gliner(model: str = "urchade/gliner_multi_pii-v1", threshold: float = 0.5) -> NerBackend:
    """Load GLiNER lazily. Requires the ``ner`` extra and a vendored model."""
    from gliner import GLiNER  # imported here: optional, heavy

    labels = {"person": EntityType.PERSON, "address": EntityType.ADDRESS,
              "organization": EntityType.ORGANISATION}
    gl = GLiNER.from_pretrained(model)

    class _Gliner:
        name = "gliner"

        def find(self, text: str) -> list[Match]:
            out = []
            for ent in gl.predict_entities(text, list(labels), threshold=threshold):
                out.append(Match(labels[ent["label"]], ent["start"], ent["end"],
                                 float(ent["score"]), "gliner"))
            return out

    return _Gliner()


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
    if use_ner and _ner is not None:
        ner_matches = [m for m in _ner.find(text) if wanted is None or m.entity in wanted]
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

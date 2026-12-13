"""Build a deterministic ``Plan`` from detections and a policy.

The plan is the contract between detecting and editing: Review mode shows it to
the user, Apply executes it, and a retry applies exactly the same plan again.
"""

from __future__ import annotations

from collections.abc import Iterable

from unleak.core.contracts import (
    Detection,
    Edit,
    EditAction,
    EntityType,
    FileKind,
    Location,
    Plan,
    RedactStyle,
)
from unleak.core.pii.recognisers import MIN_CONFIDENCE as RULES_MIN_CONFIDENCE

DEFAULT_ENTITIES: frozenset[EntityType] = frozenset(EntityType) - {EntityType.CUSTOM}
# Detections below this are not redacted, so no detector may report anything below it as found
# (Verify would then look for a value that was never removed). The rules use the same minimum.
MIN_CONFIDENCE = RULES_MIN_CONFIDENCE
REDACTED_TOKEN = "[redacted]"  # noqa: S105 - not a credential


def _sort_key(loc: Location) -> tuple:
    box = loc.box
    return (
        loc.part,
        loc.start if loc.start is not None else -1,
        round(box.y0, 2) if box else 0.0,
        round(box.x0, 2) if box else 0.0,
    )


def build_plan(
    kind: FileKind,
    detections: Iterable[Detection],
    entities: Iterable[EntityType] | None = None,
    min_confidence: float = MIN_CONFIDENCE,
    partial_aadhaar: bool = False,
    strip_metadata: bool = True,
    blur_faces: bool = False,
) -> Plan:
    allowed = frozenset(entities) if entities is not None else DEFAULT_ENTITIES
    edits: list[Edit] = []
    seen: set[tuple] = set()
    for det in detections:
        if det.entity not in allowed or det.confidence < min_confidence:
            continue
        key = (det.location.part, det.location.start, det.location.end, det.location.box)
        if key in seen:
            continue
        seen.add(key)
        if partial_aadhaar and det.entity is EntityType.AADHAAR:
            edits.append(Edit(action=EditAction.MASK_PARTIAL, location=det.location,
                              entity=det.entity, replacement=masked_aadhaar(det.preview),
                              reason="aadhaar shown as last four digits"))
        else:
            style = RedactStyle.BLUR if blur_faces and det.entity is EntityType.FACE else RedactStyle.FILL
            edits.append(Edit(action=EditAction.REDACT, location=det.location,
                              entity=det.entity, replacement=REDACTED_TOKEN, style=style,
                              reason=f"{det.entity.value} ({det.detector})"))
    edits.sort(key=lambda e: _sort_key(e.location))
    return Plan(kind=kind, edits=tuple(edits), strip_metadata=strip_metadata)


def masked_aadhaar(value: str) -> str:
    digits = [c for c in value if c.isdigit()]
    return "XXXX XXXX " + "".join(digits[-4:])


def extend_plan(plan: Plan, extra: Iterable[Edit]) -> Plan:
    edits = list(plan.edits)
    existing = {(e.location.part, e.location.start, e.location.end, e.location.box) for e in edits}
    for e in extra:
        key = (e.location.part, e.location.start, e.location.end, e.location.box)
        if key not in existing:
            edits.append(e)
            existing.add(key)
    edits.sort(key=lambda e: _sort_key(e.location))
    return plan.model_copy(update={"edits": tuple(edits)})

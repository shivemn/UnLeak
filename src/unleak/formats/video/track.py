"""Turn per-frame detections into redaction edits that cover every frame.

Detectors run on some frames only (OCR about once a second) and miss the odd
frame even when they run on all of them. So detections are linked into tracks
by overlap, gaps inside a track are filled by moving the box linearly, and each
track is held a little before its first and after its last sighting. A track is
then cut into short segments, each covered by one box (the union of the boxes in
it, padded), which keeps the plan small enough to review.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from unleak.core.contracts import Box, EntityType


@dataclass
class Sighting:
    frame: int
    box: Box
    confidence: float
    detector: str
    preview: str = ""
    secret: str | None = None


@dataclass
class Track:
    entity: EntityType
    sightings: list[Sighting] = field(default_factory=list)

    @property
    def last(self) -> Sighting:
        return self.sightings[-1]


@dataclass
class Segment:
    entity: EntityType
    start: int  # first frame
    end: int  # one past the last frame
    box: Box
    confidence: float
    detector: str
    preview: str
    secret: str | None


def _iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def _near(a: Box, b: Box) -> bool:
    """Same object a little later: overlapping, or its centre moved less than its size."""
    if _iou(a, b) > 0.2:
        return True
    ca, cb = ((a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2), ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)
    size = max(a.width, a.height, b.width, b.height)
    return abs(ca[0] - cb[0]) < size and abs(ca[1] - cb[1]) < size


def link(sightings: dict[EntityType, list[Sighting]], max_gap: dict[EntityType, int],
         bridge: int = 0) -> list[Track]:
    """Greedy, per entity: each sighting joins the nearest open track it fits, else starts one.

    ``bridge``: a longer gap allowed when the object is back in the same place (a parked
    car, a sign, a seated person). It was almost certainly there all along, hidden for a
    moment or missed by the detector, so the gap is covered too."""
    tracks: list[Track] = []
    for entity, items in sightings.items():
        gap = max_gap.get(entity, 5)
        open_: list[Track] = []
        for s in sorted(items, key=lambda s: s.frame):
            open_ = [t for t in open_ if s.frame - t.last.frame <= max(gap, bridge)]
            best = None
            for t in open_:
                d = s.frame - t.last.frame
                fits = _near(t.last.box, s.box) if d <= gap else _iou(t.last.box, s.box) > 0.5
                if t.last.frame < s.frame and fits:
                    if best is None or _iou(t.last.box, s.box) > _iou(best.last.box, s.box):
                        best = t
            if best is None:
                best = Track(entity)
                open_.append(best)
                tracks.append(best)
            best.sightings.append(s)
    return tracks


def _lerp(a: Box, b: Box, t: float) -> Box:
    return Box(x0=a.x0 + (b.x0 - a.x0) * t, y0=a.y0 + (b.y0 - a.y0) * t,
               x1=a.x1 + (b.x1 - a.x1) * t, y1=a.y1 + (b.y1 - a.y1) * t)


def boxes_per_frame(track: Track, hold: int, frames: int) -> dict[int, Box]:
    """Every frame the track covers, with the box interpolated between sightings
    and held for ``hold`` frames before the first and after the last."""
    out: dict[int, Box] = {}
    ss = track.sightings
    for a, b in zip(ss, ss[1:], strict=False):
        span = b.frame - a.frame
        for f in range(a.frame, b.frame):
            out[f] = _lerp(a.box, b.box, (f - a.frame) / span)
    out[ss[-1].frame] = ss[-1].box
    for f in range(max(0, ss[0].frame - hold), ss[0].frame):
        out[f] = ss[0].box
    for f in range(ss[-1].frame + 1, min(frames, ss[-1].frame + hold + 1)):
        out[f] = ss[-1].box
    return out


def _union(boxes: list[Box], pad: float, width: int, height: int) -> Box:
    x0, y0 = min(b.x0 for b in boxes), min(b.y0 for b in boxes)
    x1, y1 = max(b.x1 for b in boxes), max(b.y1 for b in boxes)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return Box(x0=max(0.0, x0 - px), y0=max(0.0, y0 - py), x1=min(float(width), x1 + px),
               y1=min(float(height), y1 + py))


def segments(tracks: list[Track], hold: dict[EntityType, int], length: int, frames: int,
             width: int, height: int, pad: float = 0.08) -> list[Segment]:
    out = []
    for t in tracks:
        per_frame = boxes_per_frame(t, hold.get(t.entity, 2), frames)
        order = sorted(per_frame)
        best = max(t.sightings, key=lambda s: s.confidence)
        for i in range(0, len(order), length):
            chunk = order[i:i + length]
            # A chunk is contiguous by construction; split it anyway if a gap slipped in.
            runs, run = [], [chunk[0]]
            for f in chunk[1:]:
                if f == run[-1] + 1:
                    run.append(f)
                else:
                    runs.append(run)
                    run = [f]
            runs.append(run)
            for r in runs:
                out.append(Segment(t.entity, r[0], r[-1] + 1, _union([per_frame[f] for f in r], pad, width, height),
                                   best.confidence, best.detector, best.preview, best.secret))
    return out

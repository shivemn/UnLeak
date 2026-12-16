"""Versioned contracts shared by every adapter, detector and service.

Three objects carry a job through the pipeline:

* ``Detection`` - something sensitive found in a file (what, where, how sure).
* ``Plan`` - the deterministic list of edits to apply, built from detections.
* ``Finding`` - something Verify could still recover from an output.

They are plain data so they can be reviewed by a user, stored for the life of a
job, sent between processes and replayed exactly on retry.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1


class FileKind(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    PPTX = "pptx"
    TEXT = "text"
    CSV = "csv"
    EML = "eml"
    JPEG = "jpeg"
    PNG = "png"
    WEBP = "webp"
    TIFF = "tiff"
    HEIC = "heic"
    MP4 = "mp4"
    MOV = "mov"
    WEBM = "webm"
    MKV = "mkv"
    WAV = "wav"
    MP3 = "mp3"
    FLAC = "flac"
    OGG = "ogg"
    M4A = "m4a"
    UNKNOWN = "unknown"


class EntityType(str, Enum):
    AADHAAR = "aadhaar"
    AADHAAR_VID = "aadhaar_vid"
    PAN = "pan"
    IFSC = "ifsc"
    UPI = "upi"
    GSTIN = "gstin"
    VOTER_ID = "voter_id"
    PASSPORT = "passport"
    PHONE = "phone"
    VEHICLE = "vehicle"
    EMAIL = "email"
    CARD = "card"
    PERSON = "person"
    ADDRESS = "address"
    ORGANISATION = "organisation"
    OTP = "otp"
    NUMBER = "number"  # a long run of digits read out in speech: account, card or reference numbers
    # Visual entities, found by detectors rather than text recognisers.
    FACE = "face"
    PLATE = "plate"
    QR_CODE = "qr_code"
    AVATAR = "avatar"
    SIGNATURE = "signature"
    STATUS_BAR = "status_bar"
    CUSTOM = "custom"


IMAGE_KINDS = frozenset({"jpeg", "png", "webp", "tiff", "heic"})
VIDEO_KINDS = frozenset({"mp4", "mov", "webm", "mkv"})
AUDIO_KINDS = frozenset({"wav", "mp3", "flac", "ogg", "m4a"})


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Box(_Model):
    """Axis-aligned rectangle in the part's own units: PDF points, or pixels of the
    image as stored (before any EXIF rotation) for images."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def intersects(self, other: Box, tolerance: float = 0.0) -> bool:
        return not (
            self.x1 <= other.x0 + tolerance
            or other.x1 <= self.x0 + tolerance
            or self.y1 <= other.y0 + tolerance
            or other.y1 <= self.y0 + tolerance
        )

    def overlap_ratio(self, other: Box) -> float:
        """Share of *self* covered by *other*."""
        ix = max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))
        iy = max(0.0, min(self.y1, other.y1) - max(self.y0, other.y0))
        area = max(self.width * self.height, 1e-9)
        return (ix * iy) / area

    def expanded(self, pad: float) -> Box:
        return Box(x0=self.x0 - pad, y0=self.y0 - pad, x1=self.x1 + pad, y1=self.y1 + pad)


class Location(_Model):
    """Where something sits inside a file.

    ``part`` names the container: a page number for PDFs, an XML part name for
    Office files, a header or attachment path for emails. ``start``/``end`` are
    character offsets into that part's text; ``box`` is set for visual formats.
    """

    part: str
    start: int | None = None
    end: int | None = None
    box: Box | None = None


class Detection(_Model):
    entity: EntityType
    location: Location
    confidence: float = Field(ge=0.0, le=1.0)
    detector: str
    # Never the raw value: a masked preview safe to show in reports and logs.
    preview: str = ""


class EditAction(str, Enum):
    REDACT = "redact"  # delete content and draw a solid fill where it was
    MASK_PARTIAL = "mask_partial"  # keep some characters (Aadhaar last four)
    REMOVE_METADATA = "remove_metadata"
    REMOVE_OBJECT = "remove_object"  # annotations, attachments, scripts
    STAMP = "stamp"  # visible purpose stamp drawn over an area (ID copy mode)
    # Repairs of content nobody can see, which change nothing visible (PDF):
    REMOVE_TEXT = "remove_text"  # delete hidden text (invisible, white, off the page, under a box)
    CLEAR_UNDER = "clear_under"  # delete text and picture pixels under an opaque box, keep the box


class RedactStyle(str, Enum):
    # Solid fill is the default: blur and pixelation can be reversed by
    # neural networks (McPherson, Shokri and Shmatikov, 2016).
    FILL = "fill"
    BLUR = "blur"  # only offered for faces and backgrounds


class Edit(_Model):
    action: EditAction
    location: Location
    entity: EntityType | None = None
    replacement: str | None = None
    style: RedactStyle = RedactStyle.FILL
    reason: str = ""


class Plan(_Model):
    """The full set of edits for one file, in a stable order."""

    schema_version: int = SCHEMA_VERSION
    kind: FileKind
    edits: tuple[Edit, ...] = ()
    strip_metadata: bool = True

    def digest(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FindingType(str, Enum):
    TEXT_UNDER_OVERLAY = "text_under_overlay"
    IMAGE_UNDER_OVERLAY = "image_under_overlay"
    HIDDEN_TEXT = "hidden_text"
    PREVIOUS_REVISION = "previous_revision"
    METADATA = "metadata"
    ANNOTATION = "annotation"
    FORM_FIELD = "form_field"
    ATTACHMENT = "attachment"
    JAVASCRIPT = "javascript"
    HIDDEN_LAYER = "hidden_layer"
    LENGTH_LEAK = "length_leak"
    REMAINING_PII = "remaining_pii"
    TRACKED_CHANGE = "tracked_change"
    COMMENT = "comment"
    NOT_CHECKED = "not_checked"  # content Unleak cannot inspect yet (for example speech)


class Finding(_Model):
    type: FindingType
    severity: Severity
    location: Location
    detail: str
    # Masked, never the recovered text itself.
    preview: str = ""
    recovered_length: int | None = None


class VerifyReport(_Model):
    schema_version: int = SCHEMA_VERSION
    kind: FileKind
    findings: tuple[Finding, ...] = ()
    parser: str = ""

    @property
    def leak_count(self) -> int:
        return sum(1 for f in self.findings if f.severity not in (Severity.INFO, Severity.LOW))

    @property
    def clean(self) -> bool:
        return self.leak_count == 0


class QualityReport(_Model):
    untouched_identical: bool | None = None
    notes: tuple[str, ...] = ()


class JobMode(str, Enum):
    AUTO = "auto"
    REVIEW = "review"


class ImageMode(str, Enum):
    AUTO = "auto"  # decided per image from its content
    PHOTO = "photo"
    SCREENSHOT = "screenshot"
    ID_COPY = "id_copy"


class JobOptions(_Model):
    mode: JobMode = JobMode.AUTO
    entities: tuple[EntityType, ...] | None = None  # None = default policy
    use_ner: bool = False
    partial_aadhaar: bool = False
    image_mode: ImageMode = ImageMode.AUTO
    blur_faces: bool = False
    # ID copy mode: recipient and purpose stamped across the card, e.g. "HDFC Bank KYC".
    stamp: str | None = Field(default=None, max_length=80)
    # Trace: add an invisible mark for this recipient and return a signed receipt.
    trace_to: str | None = Field(default=None, max_length=120)
    trace_purpose: str | None = Field(default=None, max_length=200)
    # Shield: protect the output image against AI editing (applied before any Trace mark).
    shield: bool = False
    shield_strength: Literal["light", "standard", "strong"] = "standard"
    shield_faces_only: bool = False
    # Shield the image as it is, without detecting or removing anything (implies shield).
    shield_only: bool = False
    # Video: remove the audio track (it is otherwise copied unchanged).
    drop_audio: bool = False
    # PDFs: cover the whole line of every text redaction, so the box's width does not reveal
    # how long the hidden value was (the rest of that line goes too).
    hide_length: bool = False


class TaskMessage(_Model):
    """What the orchestrator sends a worker pool. References only, never bytes."""

    schema_version: int = SCHEMA_VERSION
    job_id: str
    stage: Literal["parse", "detect", "plan", "apply", "shield", "verify", "quick"]
    attempt: int = 1
    trace_id: str = ""


class StageResult(_Model):
    schema_version: int = SCHEMA_VERSION
    job_id: str
    stage: str
    attempt: int
    ok: bool
    error: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)


def mask(value: str, keep_last: int = 0) -> str:
    """Masked preview: never reveals more than the last ``keep_last`` characters."""
    value = value.strip()
    if not value:
        return ""
    keep = value[-keep_last:] if keep_last else ""
    return "•" * min(max(len(value) - len(keep), 3), 12) + keep

"""The interface every format adapter implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from unleak.core.contracts import Detection, Edit, FileKind, JobOptions, Plan, VerifyReport


@dataclass
class DetectResult:
    detections: list[Detection]
    # Raw sensitive values, kept only in memory for the life of one job so Verify
    # can prove they are gone. Never logged, stored or sent between processes.
    secrets: list[str] = field(default_factory=list)
    # Edits that come from the job's options rather than a detection (a purpose stamp).
    extra_edits: list[Edit] = field(default_factory=list)
    # Things the adapter deliberately leaves visible (an ID holder's photo), as
    # tokens Verify should not treat as leaks: masked previews or "box:x0,y0,x1,y1".
    kept: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Adapter(Protocol):
    kind: FileKind

    def detect(self, data: bytes, options: JobOptions) -> DetectResult: ...

    def apply(self, data: bytes, plan: Plan) -> bytes: ...

    def verify(self, data: bytes, secrets: list[str]) -> VerifyReport: ...


_REGISTRY: dict[FileKind, Adapter] = {}
_builtin_loaded = False


def register(adapter: Adapter) -> Adapter:
    _REGISTRY[adapter.kind] = adapter
    return adapter


def get_adapter(kind: FileKind) -> Adapter:
    global _builtin_loaded
    if not _builtin_loaded:
        # A flag, not "registry empty": importing one adapter directly must not
        # stop the others from loading.
        _load_builtin()
        _builtin_loaded = True
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise LookupError(f"no adapter for {kind.value} files yet") from None


def _load_builtin() -> None:
    # Imported lazily so the core stays importable without format libraries.
    from unleak.formats import email, text  # noqa: F401
    from unleak.formats.office import docx, pptx, xlsx  # noqa: F401
    from unleak.formats.pdf import adapter  # noqa: F401

    try:  # the image stack (OpenCV, ONNX Runtime, OCR) is an optional extra
        from unleak.formats.image import adapter as _image  # noqa: F401
    except ImportError:
        pass
    try:  # audio needs PyAV; speech recognition (the speech extra) is checked when used
        from unleak.formats.audio import adapter as _audio  # noqa: F401
    except ImportError:
        pass
    try:  # video needs the image stack and PyAV (the video extra)
        from unleak.formats.video import adapter as _video  # noqa: F401
    except ImportError:
        pass

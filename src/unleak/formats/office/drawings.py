"""Pictures in Office files that are not photos: EMF and WMF drawings, SVG, GIF.

* EMF and WMF (charts and diagrams from Windows programs) hold their text as records:
  EMR_EXTTEXTOUTW/A, EMF+ DrawString inside EMF comments, and WMF TEXTOUT/EXTTEXTOUT.
  Each text record is read, checked like any other text, and redacted in place: the
  characters are overwritten with X, so every record keeps its size and the file stays
  valid. Pictures embedded in a drawing are not read (reported).
* SVG: the text of text, tspan, textPath, title and desc elements, and pictures embedded
  as data URIs, which go through the image adapter.
* GIF: a single-frame GIF goes through the image adapter and is written back as a GIF in
  its own palette. An animated GIF is read frame by frame (repeated frames once) and
  written back as an animation with the same timing; up to 300 distinct frames.

Locations: ``<part>#<n>`` is text unit n of a drawing; ``<part>@<n>`` is embedded
picture n of an SVG; a GIF's edits use the part name itself, or ``<part>~<n>`` for frame n
of an animation.
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
import struct
from dataclasses import dataclass

from unleak.core.contracts import Detection, Edit, Finding, FindingType, JobOptions, Location, Plan, Severity
from unleak.core.pii.engine import detect_text

EMF, WMF, SVG, GIF = "emf", "wmf", "svg", "gif"


def kind_of(data: bytes) -> str | None:
    if data[:4] == b"\x01\x00\x00\x00" and data[40:44] == b" EMF":
        return EMF
    if data[:4] == b"\xd7\xcd\xc6\x9a" or (data[:2] in (b"\x01\x00", b"\x02\x00") and data[2:4] == b"\x09\x00"):
        return WMF
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return GIF
    head = data[:2048].lstrip(b"\xef\xbb\xbf \t\r\n")
    if (head.startswith(b"<?xml") or head.startswith(b"<svg") or head.startswith(b"<!--")) and b"<svg" in head:
        return SVG
    return None


# ---- EMF and WMF: text records ------------------------------------------------------------

@dataclass
class Run:
    """Characters of one text record: ``n`` characters at byte ``offset``, in ``encoding``."""
    offset: int
    n: int
    encoding: str  # "utf-16-le" or "cp1252"

    @property
    def width(self) -> int:
        return 2 if self.encoding == "utf-16-le" else 1

    def read(self, data: bytes) -> str:
        return data[self.offset:self.offset + self.n * self.width].decode(self.encoding, "replace")


def _emf_plus_runs(data: bytes, start: int, end: int, out: list[Run]) -> None:
    """EMF+ records inside one EMR_COMMENT (data from ``start``, after the EMF+ marker)."""
    pos = start
    while pos + 12 <= end:
        rtype, _flags, size, dsize = struct.unpack_from("<HHII", data, pos)
        if size < 12 or pos + size > end:
            return
        if rtype == 0x401C and dsize >= 28:  # EmfPlusDrawString: brush, format, length, rect, string
            length = struct.unpack_from("<I", data, pos + 12 + 8)[0]
            text_at = pos + 12 + 28
            if text_at + length * 2 <= pos + size:
                out.append(Run(text_at, length, "utf-16-le"))
        pos += size


def emf_runs(data: bytes) -> list[Run]:
    out: list[Run] = []
    pos = 0
    while pos + 8 <= len(data):
        rtype, size = struct.unpack_from("<II", data, pos)
        if size < 8 or pos + size > len(data):
            break
        if rtype in (83, 84) and size >= 76:  # EMR_EXTTEXTOUTA / W: the EMRTEXT after 36 bytes
            n, off = struct.unpack_from("<II", data, pos + 36 + 8)
            enc = "utf-16-le" if rtype == 84 else "cp1252"
            width = 2 if rtype == 84 else 1
            if n and pos + off + n * width <= pos + size:
                out.append(Run(pos + off, n, enc))
        elif rtype == 70 and size >= 16 and data[pos + 12:pos + 16] == b"EMF+":  # EMR_COMMENT with EMF+
            _emf_plus_runs(data, pos + 16, pos + size, out)
        elif rtype == 14:  # EMR_EOF
            break
        pos += size
    return out


_EMF_BITMAPS = {76, 77, 79, 80, 81, 114}  # BITBLT, STRETCHBLT, PLGBLT, SETDIBITSTODEVICE, STRETCHDIBITS, ALPHABLEND


def emf_has_bitmap(data: bytes) -> bool:
    pos = 0
    while pos + 8 <= len(data):
        rtype, size = struct.unpack_from("<II", data, pos)
        if size < 8 or pos + size > len(data) or rtype == 14:
            return False
        if rtype in _EMF_BITMAPS:
            return True
        pos += size
    return False


def wmf_runs(data: bytes) -> list[Run]:
    out: list[Run] = []
    pos = 22 if data[:4] == b"\xd7\xcd\xc6\x9a" else 0  # optional placeable header
    if pos + 18 > len(data):
        return out
    pos += struct.unpack_from("<H", data, pos + 2)[0] * 2  # header size, in 16-bit words
    while pos + 6 <= len(data):
        size, func = struct.unpack_from("<IH", data, pos)
        size *= 2
        if size < 6 or pos + size > len(data):
            break
        p = pos + 6
        if func == 0x0521 and size >= 8:  # META_TEXTOUT: length, string
            n = struct.unpack_from("<H", data, p)[0]
            if p + 2 + n <= pos + size:
                out.append(Run(p + 2, n, "cp1252"))
        elif func == 0x0A32 and size >= 14:  # META_EXTTEXTOUT: y, x, length, options, [rect], string
            n, opts = struct.unpack_from("<hH", data, p + 4)
            at = p + 8 + (8 if opts & 0x0006 else 0)
            if n > 0 and at + n <= pos + size:
                out.append(Run(at, n, "cp1252"))
        elif func == 0x0000:  # META_EOF
            break
        pos += size
    return out


def _runs(data: bytes, kind: str) -> list[Run]:
    return emf_runs(data) if kind == EMF else wmf_runs(data)


def _overwrite(data: bytearray, run: Run, start: int, end: int) -> None:
    filler = "X" * (end - start)
    at = run.offset + start * run.width
    data[at:at + len(filler) * run.width] = filler.encode(run.encoding)


# ---- SVG --------------------------------------------------------------------------------

_SVG_TEXT = {"text", "tspan", "textPath", "title", "desc"}
_DATA_URI = re.compile(r"data:image/(png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)")


def _svg(data: bytes):
    from lxml import etree

    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False, remove_comments=False)
    return etree.fromstring(data, parser)


def _svg_units(root) -> list:
    return [el for el in root.iter() if isinstance(el.tag, str) and el.tag.rsplit("}", 1)[-1] in _SVG_TEXT
            and el.text and el.text.strip()]


def _svg_images(root) -> list[tuple[object, str, str]]:
    """(element, attribute, data URI) for every picture embedded in the SVG."""
    out = []
    for el in root.iter():
        if not isinstance(el.tag, str) or el.tag.rsplit("}", 1)[-1] != "image":
            continue
        for attr, value in el.attrib.items():
            if attr.endswith("href") and _DATA_URI.match(value or ""):
                out.append((el, attr, value))
    return out


def _decode_uri(value: str) -> bytes:
    return base64.b64decode(re.sub(r"\s", "", _DATA_URI.match(value).group(2)))


# ---- GIF ----------------------------------------------------------------------------------

def _gif_frames(data: bytes) -> int:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return getattr(im, "n_frames", 1)


def _gif_png(data: bytes) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        buf = io.BytesIO()
        im.convert("RGBA" if "transparency" in im.info else "RGB").save(buf, "PNG")
        return buf.getvalue()


MAX_GIF_FRAMES = 300  # distinct frames read with OCR; a longer animation is reported, not read


@dataclass
class _Animation:
    frames: list  # each frame as shown (RGBA), earlier frames composited in
    durations: list[int]
    loop: int | None


def _animation(data: bytes) -> _Animation:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        frames, durations = [], []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            frames.append(im.convert("RGBA"))
            durations.append(int(im.info.get("duration", 100)))
        return _Animation(frames, durations, im.info.get("loop"))


def _distinct(frames: list) -> dict[int, int]:
    """Frame -> the first frame that looks the same: repeated frames are read once."""
    first: dict[bytes, int] = {}
    return {i: first.setdefault(hashlib.sha256(f.tobytes()).digest(), i) for i, f in enumerate(frames)}


def _frame_png(frame) -> bytes:
    buf = io.BytesIO()
    frame.save(buf, "PNG")
    return buf.getvalue()


def _save_animation(anim: _Animation) -> bytes:
    buf = io.BytesIO()
    kwargs = {"loop": anim.loop} if anim.loop is not None else {}
    anim.frames[0].save(buf, "GIF", save_all=True, append_images=anim.frames[1:], duration=anim.durations,
                        disposal=2, optimize=False, **kwargs)
    return buf.getvalue()


def _frame_of(part: str) -> int | None:
    tail = part.rsplit("~", 1)
    return int(tail[1]) if len(tail) == 2 and tail[1].isdigit() else None


def _png_gif(png: bytes, original: bytes) -> bytes:
    """Back to a GIF in the original's own palette (and transparency)."""
    from PIL import Image

    with Image.open(io.BytesIO(original)) as orig, Image.open(io.BytesIO(png)) as edited:
        rgb = edited.convert("RGB")
        pal = orig if orig.mode == "P" else orig.convert("P", palette=Image.Palette.ADAPTIVE)
        out_im = rgb.quantize(palette=pal, dither=Image.Dither.NONE)
        kwargs = {}
        if "transparency" in orig.info and edited.mode == "RGBA":
            alpha = edited.getchannel("A")
            index = orig.info["transparency"]
            out_im.paste(index, mask=alpha.point(lambda a: 255 if a == 0 else 0))
            kwargs["transparency"] = index
        buf = io.BytesIO()
        out_im.save(buf, "GIF", **kwargs)
        return buf.getvalue()


# ---- the three steps ----------------------------------------------------------------------

def _relabel(item, part: str):
    return item.model_copy(update={"location": item.location.model_copy(update={"part": part})})


def readable(name: str, data: bytes) -> bool:
    kind = kind_of(data)
    if kind == GIF:
        try:
            return _gif_frames(data) <= MAX_GIF_FRAMES or len(set(_distinct(_animation(data).frames).values())) \
                <= MAX_GIF_FRAMES
        except Exception:  # noqa: BLE001
            return False
    return kind is not None


def work(data: bytes) -> int:
    """Pictures this drawing reads with OCR: one, or an animation's distinct frames."""
    if kind_of(data) == GIF:
        try:
            if _gif_frames(data) > 1:
                return len(set(_distinct(_animation(data).frames).values()))
        except Exception:  # noqa: BLE001
            return 1
    return 1


def detect(name: str, data: bytes, options: JobOptions, image_adapter) -> tuple[list[Detection], list[str]]:
    kind = kind_of(data)
    detections: list[Detection] = []
    secrets: list[str] = []

    def text(value: str, part: str) -> None:
        for d in detect_text(value, part, options.entities, use_ner=options.use_ner):
            detections.append(d)
            secrets.append(value[d.location.start:d.location.end])

    if kind in (EMF, WMF):
        for i, run in enumerate(_runs(data, kind)):
            text(run.read(data), f"{name}#{i}")
    elif kind == SVG:
        root = _svg(data)
        for i, el in enumerate(_svg_units(root)):
            text(el.text, f"{name}#{i}")
        if image_adapter is not None:
            from unleak.core.sniff import sniff

            for j, (_el, _attr, value) in enumerate(_svg_images(root)):
                raw = _decode_uri(value)
                found = image_adapter(sniff(raw)).detect(raw, options)
                detections += [_relabel(d, f"{name}@{j}") for d in found.detections]
                secrets += found.secrets
    elif kind == GIF and image_adapter is not None:
        from unleak.core.contracts import FileKind

        if _gif_frames(data) == 1:
            found = image_adapter(FileKind.PNG).detect(_gif_png(data), options)
            detections += [_relabel(d, name) for d in found.detections]
            secrets += found.secrets
        else:  # an animation: every frame as shown, repeated frames read once
            anim = _animation(data)
            same = _distinct(anim.frames)
            seen: dict[int, object] = {}
            for i, frame in enumerate(anim.frames):
                if same[i] not in seen:
                    seen[same[i]] = image_adapter(FileKind.PNG).detect(_frame_png(frame), options)
                found = seen[same[i]]
                detections += [_relabel(d, f"{name}~{i}") for d in found.detections]
                secrets += found.secrets
    return detections, secrets


def apply(name: str, data: bytes, edits: list[Edit], strip_metadata: bool, image_adapter, image_part: str) -> bytes:
    from unleak.core.contracts import FileKind

    kind = kind_of(data)
    mine = [e for e in edits
            if e.location.part == name or e.location.part.startswith((name + "#", name + "@", name + "~"))]
    if not mine:
        return data
    if kind in (EMF, WMF):
        out = bytearray(data)
        runs = _runs(data, kind)
        for e in mine:
            i = int(e.location.part.rsplit("#", 1)[1]) if "#" in e.location.part else -1
            if 0 <= i < len(runs) and e.location.start is not None and e.location.end is not None:
                _overwrite(out, runs[i], e.location.start, min(e.location.end, runs[i].n))
        return bytes(out)
    if kind == SVG:
        from lxml import etree

        from unleak.core.sniff import sniff

        root = _svg(data)
        units, images = _svg_units(root), _svg_images(root)
        by_unit: dict[int, list[Edit]] = {}
        by_image: dict[int, list[Edit]] = {}
        for e in mine:
            part = e.location.part
            if "#" in part:
                by_unit.setdefault(int(part.rsplit("#", 1)[1]), []).append(e)
            elif "@" in part:
                by_image.setdefault(int(part.rsplit("@", 1)[1]), []).append(e)
        for i, items in by_unit.items():
            if i < len(units):
                value = units[i].text
                for e in sorted(items, key=lambda e: e.location.start or 0, reverse=True):
                    value = value[:e.location.start] + (e.replacement or "[redacted]") + value[e.location.end:]
                units[i].text = value
        for j, items in by_image.items():
            if j < len(images) and image_adapter is not None:
                el, attr, value = images[j]
                raw = _decode_uri(value)
                kind_in = sniff(raw)
                sub = Plan(kind=kind_in, edits=tuple(_relabel(e, image_part) for e in items),
                           strip_metadata=strip_metadata)
                new = image_adapter(kind_in).apply(raw, sub)
                mime = {"jpeg": "jpeg", "png": "png", "webp": "webp"}.get(sniff(new).value, "png")
                el.set(attr, f"data:image/{mime};base64," + base64.b64encode(new).decode())
        return etree.tostring(root, xml_declaration=data.lstrip().startswith(b"<?xml"), encoding="UTF-8")
    if kind == GIF and image_adapter is not None and _gif_frames(data) > 1:
        from PIL import Image

        anim = _animation(data)
        by_frame: dict[int, list[Edit]] = {}
        for e in mine:
            if (i := _frame_of(e.location.part)) is not None and i < len(anim.frames):
                by_frame.setdefault(i, []).append(e)
        for i, items in by_frame.items():
            sub = Plan(kind=FileKind.PNG, edits=tuple(_relabel(e, image_part) for e in items),
                       strip_metadata=strip_metadata)
            edited = image_adapter(FileKind.PNG).apply(_frame_png(anim.frames[i]), sub)
            with Image.open(io.BytesIO(edited)) as im:
                anim.frames[i] = im.convert("RGBA")
        return _save_animation(anim)
    if kind == GIF and image_adapter is not None:
        png = _gif_png(data)
        sub = Plan(kind=FileKind.PNG, edits=tuple(_relabel(e, image_part) for e in mine), strip_metadata=strip_metadata)
        return _png_gif(image_adapter(FileKind.PNG).apply(png, sub), data)
    return data


def findings(name: str, data: bytes, secrets: list[str], image_adapter) -> list[Finding]:
    from unleak.core.pii import wordmatch

    kind = kind_of(data)
    texts: list[tuple[str, str]] = []
    out: list[Finding] = []
    if kind in (EMF, WMF):
        texts = [(run.read(data), f"{name}#{i}") for i, run in enumerate(_runs(data, kind))]
    elif kind == SVG:
        root = _svg(data)
        texts = [(el.text, f"{name}#{i}") for i, el in enumerate(_svg_units(root))]
        if image_adapter is not None:
            from unleak.core.sniff import sniff

            for j, (_el, _attr, value) in enumerate(_svg_images(root)):
                raw = _decode_uri(value)
                out += [_relabel(f, f"{name}@{j}") for f in image_adapter(sniff(raw)).verify(raw, secrets).findings
                        if f.type is FindingType.REMAINING_PII]
    elif kind == GIF and image_adapter is not None:
        from unleak.core.contracts import FileKind

        if _gif_frames(data) == 1:
            out += [_relabel(f, name) for f in image_adapter(FileKind.PNG).verify(_gif_png(data), secrets).findings
                    if f.type is FindingType.REMAINING_PII]
        else:
            anim = _animation(data)
            same = _distinct(anim.frames)
            for i, frame in enumerate(anim.frames):
                if same[i] == i:  # a repeated frame was checked with its first showing
                    out += [_relabel(f, f"{name}~{i}")
                            for f in image_adapter(FileKind.PNG).verify(_frame_png(frame), secrets).findings
                            if f.type is FindingType.REMAINING_PII]
    for value, part in texts:
        for d in detect_text(value, part):
            out.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.MEDIUM, location=d.location,
                               detail=f"visible {d.entity.value} in a drawing", preview=d.preview))
    joined = " ".join(v for v, _ in texts)
    squashed = re.sub(r"[\s\-]", "", joined).lower()
    for value in secrets:
        if joined and wordmatch.still_there(value, joined, squashed, lambda s: re.sub(r"[\s\-]", "", s).lower()):
            out.append(Finding(type=FindingType.REMAINING_PII, severity=Severity.CRITICAL,
                               location=Location(part=name), detail="a redacted value is still in a drawing"))
    if kind == EMF and emf_has_bitmap(data):
        out.append(Finding(type=FindingType.NOT_CHECKED, severity=Severity.LOW, location=Location(part=name),
                           detail="a picture inside this drawing is not checked"))
    return out

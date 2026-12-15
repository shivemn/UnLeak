"""Multi-page TIFFs (fax and scanner output): each page is handled as an image of its own.

A page is split out losslessly as a single-page TIFF, goes through the image adapter
(detection, redaction, verification) as part ``page:N``, and the pages are joined back
into one file, losslessly, each keeping its colour profile and orientation; 1-bit pages
stay 1-bit. Other tags (scanner make, dates, software, descriptions) are dropped.
"""

from __future__ import annotations

import io

from unleak.core.contracts import FileKind
from unleak.core.sniff import UnsupportedFile
from unleak.formats.image.raster import check_size


def count(data: bytes) -> int:
    import tifffile

    try:
        with tifffile.TiffFile(io.BytesIO(data)) as tf:
            return len(tf.pages)
    except Exception:  # noqa: BLE001 - not a TIFF tifffile can read: the single-page path reports it
        return 1


def part(i: int) -> str:
    return f"page:{i + 1}"


def index(part_name: str) -> int | None:
    if part_name.startswith("page:") and part_name[5:].isdigit():
        return int(part_name[5:]) - 1
    return None


def split(data: bytes) -> list[bytes]:
    import tifffile

    from unleak.formats.image.raster import Raster, write_tiff_page

    check_size(data, FileKind.TIFF)  # every page, and all of them together, before decoding any
    pages = []
    with tifffile.TiffFile(io.BytesIO(data)) as tf:
        for page in tf.pages:
            try:
                arr = page.asarray()
            except ValueError as exc:
                raise UnsupportedFile(f"TIFF: {exc}") from exc
            tags = page.tags
            icc = tags[34675].value if 34675 in tags else None
            o = int(tags[274].value) if 274 in tags else 1
            bilevel = arr.dtype.kind == "b"
            if bilevel:
                arr = arr.astype("uint8") * 255
            r = Raster(FileKind.TIFF, arr, o if 1 <= o <= 8 else 1, bytes(icc) if icc is not None else None,
                       {"bilevel": bilevel})
            out = io.BytesIO()
            with tifffile.TiffWriter(out) as tw:
                write_tiff_page(tw, r, arr)
            pages.append(out.getvalue())
    return pages


def join(pages: list[bytes]) -> bytes:
    import tifffile

    from unleak.formats.image.raster import decode, write_tiff_page

    out = io.BytesIO()
    with tifffile.TiffWriter(out) as tw:
        for page in pages:
            r = decode(page, FileKind.TIFF)
            write_tiff_page(tw, r, r.pixels)
    return out.getvalue()

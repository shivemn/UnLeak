"""Document-level cleaning shared by Remove and Fix."""

from __future__ import annotations

from io import BytesIO

import pikepdf
import pymupdf


def strip_document(doc: pymupdf.Document) -> None:
    """Metadata, XMP and attachments, on an open PyMuPDF document."""
    doc.set_metadata({})
    doc.del_xml_metadata()
    for name in list(doc.embfile_names()):
        doc.embfile_del(name)


def save_clean(doc: pymupdf.Document) -> bytes:
    """Full rewrite: drops unused objects and every earlier revision."""
    return doc.tobytes(garbage=4, deflate=True, clean=True, no_new_id=False)


def strip_scripts(data: bytes) -> bytes:
    """Remove document JavaScript, open actions and page or annotation actions."""
    # Damaged files hold nulls and wrong types where dictionaries belong: skip those.
    with pikepdf.open(BytesIO(data)) as pdf:
        root = pdf.Root
        names = root.get("/Names")
        if isinstance(names, pikepdf.Dictionary) and "/JavaScript" in names:
            del names["/JavaScript"]
        if "/OpenAction" in root:
            del root["/OpenAction"]
        if "/AA" in root:
            del root["/AA"]
        for page in pdf.pages:
            if "/AA" in page.obj:
                del page.obj["/AA"]
            annots = page.obj.get("/Annots")
            for annot in annots if isinstance(annots, pikepdf.Array) else []:
                if not isinstance(annot, pikepdf.Dictionary):
                    continue
                for key in ("/AA", "/A"):
                    if key in annot and "/JS" in str(annot.get(key)):
                        del annot[key]
        out = BytesIO()
        pdf.save(out, compress_streams=True, object_stream_mode=pikepdf.ObjectStreamMode.generate)
        return out.getvalue()

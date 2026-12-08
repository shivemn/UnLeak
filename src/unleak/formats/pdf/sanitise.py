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
    with pikepdf.open(BytesIO(data)) as pdf:
        root = pdf.Root
        if "/Names" in root and "/JavaScript" in root.Names:
            del root.Names["/JavaScript"]
        if "/OpenAction" in root:
            del root["/OpenAction"]
        if "/AA" in root:
            del root["/AA"]
        for page in pdf.pages:
            if "/AA" in page.obj:
                del page.obj["/AA"]
            for annot in page.obj.get("/Annots", []):
                for key in ("/AA", "/A"):
                    if key in annot and "/JS" in str(annot.get(key)):
                        del annot[key]
        out = BytesIO()
        pdf.save(out, compress_streams=True, object_stream_mode=pikepdf.ObjectStreamMode.generate)
        return out.getvalue()

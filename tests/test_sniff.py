import io
import zipfile

import pytest

import corpus
from unleak.core.contracts import FileKind
from unleak.core.sniff import UnsupportedFile, sniff


@pytest.mark.parametrize("builder,kind", [
    (corpus.clean_pdf, FileKind.PDF), (corpus.docx_with_split_runs, FileKind.DOCX),
    (corpus.xlsx_sample, FileKind.XLSX), (corpus.pptx_sample, FileKind.PPTX),
    (corpus.text_sample, FileKind.TEXT), (corpus.csv_sample, FileKind.CSV),
    (corpus.eml_sample, FileKind.EML),
])
def test_kinds(builder, kind):
    assert sniff(builder().data) is kind


def test_rejects_pdf_header_not_at_start():
    with pytest.raises(UnsupportedFile):
        sniff(b"GIF89a" + corpus.clean_pdf().data)


def test_rejects_zip_hiding_a_pdf():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("x.bin", b"%PDF-1.7 hidden")
    with pytest.raises(UnsupportedFile):
        sniff(buf.getvalue())


def test_rejects_binary():
    with pytest.raises(UnsupportedFile):
        sniff(bytes(range(256)) * 4)

"""Trace for PDFs (a keyed page pattern and a file token) and Office files (marked
pictures and a file token)."""

import io

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("reedsolo")

import pikepdf  # noqa: E402
import pymupdf  # noqa: E402
from PIL import Image  # noqa: E402

import corpus  # noqa: E402
import corpus_embedded as ce  # noqa: E402
import corpus_scans as cs  # noqa: E402
from unleak import pipeline  # noqa: E402
from unleak.core.contracts import JobOptions  # noqa: E402
from unleak.formats.office.ooxml import Package  # noqa: E402
from unleak.trace import core, document, receipt  # noqa: E402
from unleak.trace.keys import Keyring, TraceKeys  # noqa: E402

RING = Keyring(TraceKeys(bytes(range(32))))
OTHER = Keyring(TraceKeys(bytes(range(1, 33))))


def _found(result, marked) -> bool:
    return result.found and result.authenticated and result.mark_id == f"{marked.mark_id:016x}"


def _jpeg(arr: np.ndarray, q: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return buf.getvalue()


@pytest.fixture(scope="module")
def typed():
    return core.mark(corpus.clean_pdf().data, RING, recipient="Asha Rao", purpose="rental agreement")


# ---- PDF ------------------------------------------------------------------------------

def test_a_marked_pdf_names_its_recipient(typed):
    result = core.read(typed.data, RING)
    assert _found(result, typed) and result.layers["file"]["found"] and result.layers["page"]["found"]
    assert typed.layers == ["page", "file"] and typed.receipt["signed"]["media_type"] == "application/pdf"
    rec, chk = core.match(result, [typed.receipt])
    assert chk.ok and rec["label"]["recipient"] == "Asha Rao"


def test_the_text_is_untouched_and_the_page_barely_changes(typed):
    src = corpus.clean_pdf().data
    with pymupdf.open(stream=src, filetype="pdf") as a, pymupdf.open(stream=typed.data, filetype="pdf") as b:
        assert [p.get_text() for p in a] == [p.get_text() for p in b]
    assert typed.psnr_db >= 40
    before, after = document.pdf_pages(src, 1, 640)[0], document.pdf_pages(typed.data, 1, 640)[0]
    assert before.mean() - after.mean() < 4  # under 2% darker on average
    assert len(typed.data) - len(src) < 30_000


@pytest.mark.parametrize("dpi,quality", [(150, 90), (96, 70), (72, 60)])
def test_a_screenshot_of_a_page_names_the_recipient(typed, dpi, quality):
    with pymupdf.open(stream=typed.data, filetype="pdf") as doc:
        pix = doc[0].get_pixmap(dpi=dpi)
        page = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
    assert _found(core.read(_jpeg(page, quality), RING), typed)


def test_a_cropped_photo_of_part_of_a_page(typed):
    page = document.pdf_pages(typed.data, 1, 1400)[0]
    h, w = page.shape[:2]
    part = page[h // 10: h * 6 // 10, w // 8: w * 7 // 8]
    assert _found(core.read(_jpeg(part, 80), RING), typed)


def test_printed_to_a_new_pdf_the_page_layer_remains(typed):
    """Rasterised into a fresh PDF (no trailer ID of ours): the pages still carry the mark."""
    out = pymupdf.open()
    for page in document.pdf_pages(typed.data, 3, 1100):
        p = out.new_page(width=595, height=842)
        p.insert_image(p.rect, stream=_jpeg(page, 85))
    result = core.read(out.tobytes(), RING)
    assert _found(result, typed) and not result.layers["file"]["found"]


def test_re_saving_keeps_both_layers(typed):
    with pymupdf.open(stream=typed.data, filetype="pdf") as doc:
        resaved = doc.tobytes(garbage=4, deflate=True)
    result = core.read(resaved, RING)
    assert _found(result, typed) and result.layers["file"]["found"]


def test_a_scanned_pdf_is_marked_in_the_scan_itself():
    marked = core.mark(cs.scanned_pdf().data, RING, recipient="Bank")
    assert marked.layers == ["scan", "page", "file"]
    result = core.read(marked.data, RING)
    assert _found(result, marked) and result.layers["page"]["found"]
    # The overlay deleted and the file token gone: only the scan's own pixels are left.
    with pymupdf.open(stream=marked.data, filetype="pdf") as doc:
        scan = doc.extract_image(max(doc[0].get_images(full=True), key=lambda im: im[2] * im[3])[0])["image"]
    bare = pymupdf.open()
    page = bare.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=scan)
    alone = core.read(bare.tobytes(), RING)
    assert _found(alone, marked) and not alone.layers["file"]["found"]


def test_a_fax_scan_keeps_the_page_layer():
    marked = core.mark(cs.ccitt_pdf().data, RING, recipient="Bank")
    assert marked.layers == ["page", "file"] and _found(core.read(marked.data, RING), marked)


def test_another_servers_key_finds_nothing(typed):
    result = core.read(typed.data, OTHER)
    assert not result.found


def test_unmarked_pdfs_show_no_mark():
    for data in (corpus.clean_pdf().data, cs.scanned_pdf().data):
        assert not core.read(data, RING).found


def test_a_forged_file_token_is_not_accepted():
    with pikepdf.open(io.BytesIO(corpus.clean_pdf().data)) as pdf:
        pdf.trailer.ID = pikepdf.Array([pikepdf.String(bytes(16)), pikepdf.String(bytes(16))])
        out = io.BytesIO()
        pdf.save(out, static_id=True)
    assert not core.read(out.getvalue(), RING).found


def test_redact_and_trace_a_pdf_in_one_go():
    result = pipeline.remove(corpus.clean_pdf().data)
    assert corpus.PAN.encode() not in result.output
    out, rec, note = pipeline.trace_output(result.output, JobOptions(trace_to="Asha"), RING)
    assert core.read(out, RING).mark_id == rec["signed"]["mark_id"] and "page" in note


# ---- Office ---------------------------------------------------------------------------

@pytest.mark.parametrize("make,opener", [
    (ce.docx_with_card, "docx"), (ce.pptx_with_card, "pptx"), (ce.xlsx_with_card, "openpyxl"),
])
def test_office_files_with_pictures(make, opener):
    mod = pytest.importorskip(opener)
    marked = core.mark(make().data, RING, recipient="Asha")
    assert marked.layers == ["pictures", "file"]
    {"docx": lambda b: mod.Document(b), "pptx": lambda b: mod.Presentation(b),
     "openpyxl": lambda b: mod.load_workbook(b)}[opener](io.BytesIO(marked.data))  # still opens
    assert _found(core.read(marked.data, RING), marked)

    pkg = Package.read(marked.data)  # the property removed: a picture still says whose copy it is
    pkg.parts.pop("docProps/custom.xml")
    result = core.read(pkg.write(), RING)
    assert _found(result, marked) and not result.layers["file"]["found"]


def test_an_office_file_without_pictures_carries_the_file_layer_only():
    marked = core.mark(corpus.docx_with_split_runs().data, RING, recipient="Asha")
    assert marked.layers == ["file"] and marked.psnr_db is None
    assert _found(core.read(marked.data, RING), marked)
    again = core.mark(marked.data, RING, recipient="Ravi")  # re-marked: one property, the new mark
    assert _found(core.read(again.data, RING), again)


def test_receipt_hashes_the_marked_document(typed):
    assert receipt.check(typed.receipt).ok and typed.receipt["signed"]["file_sha256"] == core.sha256(typed.data)


def test_cli_redacts_and_traces_a_pdf_then_reads_a_screenshot(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from unleak.cli import app

    monkeypatch.setenv("UNLEAK_TRACE_SECRET", bytes(range(32)).hex())
    src = tmp_path / "lease.pdf"
    src.write_bytes(corpus.clean_pdf().data)
    run = CliRunner()
    r = run.invoke(app, ["redact", str(src), "--trace-to", "SPECIMEN Landlord", "--trace-purpose", "lease"])
    assert r.exit_code == 0, r.output
    out = next(p for p in tmp_path.glob("lease*.pdf") if p != src)
    shot = tmp_path / "shot.jpg"
    shot.write_bytes(_jpeg(document.pdf_pages(out.read_bytes(), 1, 1000)[0], 75))
    r = run.invoke(app, ["trace", "read", str(shot), "--receipt", str(tmp_path)])
    assert r.exit_code == 0 and "SPECIMEN Landlord" in r.output and "valid" in r.output, r.output

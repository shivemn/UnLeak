"""Feed Unleak broken and hostile files and sort out what happens.

Each case is a seed file from the test corpus, changed by a mutator that knows a
little about its format (a zip is unpacked and one part changed, a PDF's numbers
are swapped for extreme ones, PNG checksums are fixed up so the decoder gets past
them). The case runs through ``pipeline.remove`` in a long-lived worker process
with a memory limit; the parent kills a worker that runs past the time limit and
notices one that dies (a crash in a native library).

Outcomes, worst first:

  crash     the worker process died: a native library crashed
  hang      it ran past the time limit
  memory    it ran out of memory (a bomb that got past the limits)
  bug       Unleak's own code raised something other than ValueError on bad input
  leak      Verify would not pass the output (LeakRemains): worth a look
  rejected  refused with a clear message: the goal for a broken file
  ok        processed

``scripts/fuzz.py`` runs it from the command line; ``tests/test_hardening.py`` runs
a short, fixed round of it.
"""

from __future__ import annotations

import hashlib
import io
import multiprocessing as mp
import random
import re
import struct
import sys
import time
import traceback
import warnings
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

BAD = ("crash", "hang", "memory", "bug")


# ---- seeds ---------------------------------------------------------------------------------

def _small_image(fmt: str, **kw) -> bytes:
    """A small picture with a card number on it: cheap to detect, still exercises OCR."""
    from PIL import Image, ImageDraw

    from corpus import PAN
    from corpus_images import _font

    img = Image.new("RGB", (480, 200), (245, 245, 240))
    d = ImageDraw.Draw(img)
    d.text((20, 40), "PAN", fill=(0, 0, 0), font=_font(28))
    d.text((20, 100), PAN, fill=(0, 0, 0), font=_font(36))
    out = io.BytesIO()
    img.save(out, fmt, **kw)
    return out.getvalue()


def _uncompressed_pdf() -> bytes:
    import pymupdf

    import corpus

    doc = pymupdf.open(stream=corpus.clean_pdf().data, filetype="pdf")
    return doc.tobytes(garbage=0, deflate=False, expand=255)


def _flac() -> bytes:
    return (Path(__file__).parent / "fixtures" / "speech_contact.flac").read_bytes()


def _wav() -> bytes:
    import numpy as np

    rate = 16000
    t = np.arange(rate // 2) / rate
    pcm = (np.sin(2 * np.pi * 440 * t) * 8000).astype("<i2").tobytes()
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm)


def _video() -> bytes:
    import av
    import numpy as np

    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=5)
        s.width, s.height, s.pix_fmt = 160, 96, "yuv420p"
        for i in range(5):
            frame = np.full((96, 160, 3), 40 * i, np.uint8)
            for p in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return out.getvalue()


def seed_makers() -> dict[str, Callable[[], bytes]]:
    import corpus as c
    import corpus_embedded as ce
    import corpus_scans as cs

    return {
        "pdf": _uncompressed_pdf,
        "pdf-annots": lambda: c.extras_pdf().data,
        "pdf-scan": lambda: cs.ccitt_pdf().data,
        "docx": lambda: c.docx_with_split_runs().data,
        "docx-drawings": lambda: ce.docx_with_drawings().data,
        "emf-bitmap": lambda: ce.emf_with_bitmap(ce.text_png("PAN ABCPE1234F", size=(300, 60)), 8),
        "xlsx": lambda: c.xlsx_sample().data,
        "pptx": lambda: c.pptx_sample().data,
        "text": lambda: c.text_sample().data,
        "csv": lambda: c.csv_sample().data,
        "eml": lambda: c.eml_sample().data,
        "jpeg": lambda: _small_image("JPEG", quality=85),
        "png": lambda: _small_image("PNG"),
        "webp": lambda: _small_image("WEBP", quality=80),
        "tiff": lambda: _small_image("TIFF"),
        "wav": _wav,
        "flac": _flac,
        "mp4": _video,
    }


# ---- mutators ------------------------------------------------------------------------------

_INTS = (0, 1, 2, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7FFFFFFF,
         0x80000000, 0xFFFFFFFE, 0xFFFFFFFF)
_NUMBERS = (b"0", b"-1", b"1", b"99999999999", b"2147483648", b"-2147483649", b"1e308", b"0.0000001",
            b"65536", b"4294967296", b"999999", b"-0", b"NaN")
_TEXTS = ("9" * 5000, "@" * 3000, "a@" * 2000, " " * 20000, "+91 " * 2000, "1234 " * 3000,
          "‮" * 500, "\x00" * 100, "�" * 1000, ".".join(["a"] * 3000))


def mutate_bytes(data: bytes, rng: random.Random, n: int | None = None) -> bytes:
    """Format-blind changes: flipped bits, extreme integers, cut, copied or deleted chunks."""
    b = bytearray(data)
    for _ in range(n or rng.choice((1, 1, 2, 3, 8))):
        if not b:
            b = bytearray(rng.randbytes(16))
        op = rng.randrange(7)
        i = rng.randrange(len(b))
        if op == 0:
            b[i] ^= 1 << rng.randrange(8)
        elif op == 1:
            b[i] = rng.choice((0, 0xFF, 0x7F, 0x80, rng.randrange(256)))
        elif op == 2 and len(b) >= 4:
            i = min(i, len(b) - 4)
            b[i:i + 4] = struct.pack(rng.choice("<>") + "I", rng.choice(_INTS))
        elif op == 3:
            del b[i:i + rng.randrange(1, 64)]
        elif op == 4:
            j = rng.randrange(len(b))
            b[i:i] = b[j:j + rng.randrange(1, 256)]
        elif op == 5:
            b = b[: max(1, i)]  # truncated
        else:
            b[i:i] = rng.randbytes(rng.randrange(1, 32))
    return bytes(b)


def _fix_png_crcs(data: bytes) -> bytes:
    out, pos = bytearray(data[:8]), 8
    while pos + 12 <= len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        end = pos + 12 + n
        if end > len(data):
            out += data[pos:]
            break
        body = data[pos + 4:pos + 8 + n]
        out += data[pos:pos + 8 + n] + struct.pack(">I", zlib.crc32(body))
        pos = end
    else:
        out += data[pos:]
    return bytes(out)


def _mutate_xml(part: bytes, rng: random.Random) -> bytes:
    op = rng.randrange(5)
    if op == 0:  # an element repeated many times
        tags = re.findall(rb"<[a-zA-Z:]+[^<>]*>[^<>]*</[a-zA-Z:]+>", part)
        if tags:
            t = rng.choice(tags)
            return part.replace(t, t * rng.choice((50, 2000)), 1)
    if op == 1:  # very deep nesting
        tags = re.findall(rb"<([a-zA-Z]+:[a-zA-Z]+)[ >]", part)
        if tags:
            t = rng.choice(tags)
            depth = rng.choice((200, 5000))
            nest = b"<" + t + b">"
            return part.replace(b"<" + t + b">", nest * depth, 1)
    if op == 2:  # odd text inside a text element
        m = list(re.finditer(rb">([^<>]{3,})<", part))
        if m:
            g = rng.choice(m)
            text = rng.choice(_TEXTS).encode("utf-8", "replace")
            return part[: g.start(1)] + text + part[g.end(1):]
    if op == 3:  # an entity declaration (must not be expanded)
        doctype = (b'<!DOCTYPE r [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">'
                   b'<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;"><!ENTITY x SYSTEM "file:///etc/passwd">]>')
        i = part.find(b"?>")
        return part[: i + 2] + doctype + part[i + 2:] if i >= 0 else doctype + part
    return mutate_bytes(part, rng)


def _mutate_emf_header(data: bytes, rng: random.Random) -> bytes:
    """Extreme values in the bitmap record's offsets and the bitmap header (width, height,
    bit depth, compression, palette size)."""
    b = bytearray(data)
    rec = 88  # the STRETCHDIBITS record follows the EMF header
    fields = [rec + 48, rec + 52, rec + 56, rec + 60, rec + 80 + 4, rec + 80 + 8, rec + 80 + 14, rec + 80 + 16,
              rec + 80 + 32]
    for at in rng.sample(fields, rng.choice((1, 2))):
        if at + 4 <= len(b):
            b[at:at + 4] = struct.pack("<I", rng.choice(_INTS))
    return bytes(b)


def mutate_zip(data: bytes, rng: random.Random) -> bytes:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            parts = [(i, zf.read(i.filename)) for i in zf.infolist()]
    except zipfile.BadZipFile:
        return mutate_bytes(data, rng)
    if rng.random() < 0.15:
        return mutate_bytes(data, rng)  # the zip structure itself
    k = rng.randrange(len(parts))
    info, body = parts[k]
    if info.filename.endswith((".xml", ".rels")) and rng.random() < 0.7:
        body = _mutate_xml(body, rng)
    elif rng.random() < 0.1:
        body = b""
    else:
        body = mutate_bytes(body, rng)
    parts[k] = (info, body)
    if rng.random() < 0.05:  # the same part twice
        parts.append(parts[k])
    out = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a duplicated part, on purpose
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, b in parts:
                zf.writestr(i, b)
    return out.getvalue()


_PDF_NUMBER = re.compile(rb"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")


def mutate_pdf(data: bytes, rng: random.Random) -> bytes:
    op = rng.randrange(4)
    if op <= 1:  # extreme numbers in the object syntax: lengths, counts, references, coordinates
        found = list(_PDF_NUMBER.finditer(data))
        if found:
            b = bytearray(data)
            for m in sorted(rng.sample(found, min(len(found), rng.choice((1, 2, 5)))),
                            key=lambda m: -m.start()):
                b[m.start():m.end()] = rng.choice(_NUMBERS)
            return bytes(b)
    if op == 2:  # a reference loop or a missing object
        refs = list(re.finditer(rb"(\d+) 0 R", data))
        if refs:
            m = rng.choice(refs)
            return data[: m.start(1)] + str(rng.choice((1, 2, 3, 9999))).encode() + data[m.end(1):]
    return mutate_bytes(data, rng)


def mutate_text(data: bytes, rng: random.Random) -> bytes:
    if rng.random() < 0.5:
        i = rng.randrange(len(data) + 1)
        return data[:i] + rng.choice(_TEXTS).encode("utf-8", "replace") + data[i:]
    return mutate_bytes(data, rng)


def mutate_eml(data: bytes, rng: random.Random) -> bytes:
    op = rng.randrange(4)
    if op == 0:  # deeply nested multiparts
        depth = rng.choice((50, 500))
        head = "".join(f'Content-Type: multipart/mixed; boundary="b{i}"\n\n--b{i}\n' for i in range(depth))
        return b"From: a@example.com\nTo: b@example.com\nMIME-Version: 1.0\n" + head.encode() + b"\nhello\n"
    if op == 1:  # a message inside a message inside ...
        msg = data
        for _ in range(rng.choice((20, 200))):
            msg = (b"From: a@example.com\nTo: b@example.com\nMIME-Version: 1.0\n"
                   b"Content-Type: message/rfc822\n\n" + msg)
        return msg
    if op == 2:
        return mutate_text(data, rng)
    return mutate_bytes(data, rng)


def _emf_in_docx(emf: bytes) -> bytes:
    import corpus

    data = corpus.docx_with_split_runs().data
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as zf, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in zf.infolist():
            dst.writestr(info, zf.read(info.filename))
        dst.writestr("word/media/chart.emf", emf)
    return out.getvalue()


def mutator_for(name: str) -> Callable[[bytes, random.Random], bytes]:
    if name == "emf-bitmap":  # the drawing is mutated, then packed into a Word file
        return lambda d, r: _emf_in_docx(mutate_bytes(d, r) if r.random() < 0.5 else _mutate_emf_header(d, r))
    if name.startswith(("docx", "xlsx", "pptx")):
        return mutate_zip
    if name.startswith("pdf"):
        return mutate_pdf
    if name == "png":
        return lambda d, r: _fix_png_crcs(mutate_bytes(d, r))
    if name in ("text", "csv"):
        return mutate_text
    if name == "eml":
        return mutate_eml
    return mutate_bytes


# ---- running -------------------------------------------------------------------------------

@dataclass
class Outcome:
    seed: str
    case: int
    status: str
    detail: str = ""
    where: str = ""  # the deepest frame in Unleak's code: groups the same failure
    seconds: float = 0.0
    sha: str = ""

    @property
    def signature(self) -> str:
        return f"{self.status} {self.detail.split(':')[0]} at {self.where}"


def _origin(exc: BaseException) -> tuple[str, bool]:
    """(deepest frame in Unleak's own code, whether the exception was raised there)."""
    frames = traceback.extract_tb(exc.__traceback__)
    ours = [f for f in frames if "/unleak/" in f.filename.replace("\\", "/") and "/tests/" not in f.filename]
    where = f"{Path(ours[-1].filename).name}:{ours[-1].lineno}" if ours else "?"
    raised_here = bool(frames) and bool(ours) and frames[-1] is ours[-1]
    return where, raised_here


def classify(exc: BaseException) -> tuple[str, str, str]:
    """(status, detail, where) for an exception from pipeline.remove."""
    from unleak.core.sniff import UnsupportedFile
    from unleak.pipeline import LeakRemains

    if isinstance(exc, LeakRemains):
        return "leak", str(exc), _origin(exc)[0]
    # A parser failure wrapped into a refusal is judged by the original exception.
    root = exc.__cause__ if isinstance(exc, UnsupportedFile) and exc.__cause__ is not None else exc
    where, raised_here = _origin(root)
    name = type(root).__name__
    if isinstance(root, MemoryError):
        return "memory", name, where
    if not isinstance(exc, ValueError):
        return "bug", f"{name} reached the caller: {str(root)[:100]}", where  # not a clean refusal
    if root is not exc and raised_here and not isinstance(root, ValueError):
        return "bug", f"{name} in Unleak's code: {str(root)[:100]}", where  # sloppy parsing
    return "rejected", (str(exc) if root is exc else name)[:120], where


def _worker(conn, memory_mb: int) -> None:
    import logging
    import warnings

    logging.disable(logging.WARNING)
    warnings.simplefilter("ignore")
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
    except (ImportError, ValueError, OSError):
        pass
    from unleak import pipeline
    from unleak.core.contracts import JobOptions

    while True:
        msg = conn.recv()
        if msg is None:
            return
        data = msg
        try:
            pipeline.remove(data, JobOptions())
            result = ("ok", "", "")
        except BaseException as exc:  # noqa: BLE001 - sorting every failure is the point
            result = classify(exc)
        conn.send(result)


MEDIA = ("wav", "flac", "mp4", "video")


def memory_for(name: str) -> int:
    """The address-space limit the service's sandbox gives a stage for this kind of file."""
    from unleak.service.settings import Settings

    s = Settings()
    return s.video_memory_mb if name.startswith(MEDIA) else s.sandbox_memory_mb


class Runner:
    """One worker process, restarted after a hang or a crash."""

    def __init__(self, memory_mb: int = 4096):
        self.memory_mb = memory_mb
        self.ctx = mp.get_context("spawn")
        self.proc = None
        self._start()

    def _start(self) -> None:
        import os

        from unleak.service.worker import CHILD_ENV

        # The environment a sandboxed stage starts with: one thread per library, two malloc arenas.
        os.environ.update(CHILD_ENV, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.conn, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_worker, args=(child, self.memory_mb), daemon=True)
        self.proc.start()

    def _restart(self) -> None:
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join()
        self._start()

    def run(self, data: bytes, timeout: float) -> tuple[str, str, str]:
        try:
            self.conn.send(data)
        except (BrokenPipeError, OSError):
            self._restart()
            self.conn.send(data)
        if not self.conn.poll(timeout):
            self._restart()
            return "hang", f"over {timeout:.0f} s", ""
        try:
            return self.conn.recv()
        except EOFError:
            code = self.proc.exitcode
            self.proc.join(5)
            code = self.proc.exitcode
            self._restart()
            return "crash", f"worker exited with {code}", ""

    def close(self) -> None:
        try:
            self.conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()


@dataclass
class Campaign:
    seeds: dict[str, bytes]
    cases: int
    seed: int = 0
    timeout: float = 60.0
    memory_mb: int | None = None  # None: the service's own limit for the format
    save_to: Path | None = None
    outcomes: list[Outcome] = field(default_factory=list)

    def inputs(self):
        """(seed name, case number, bytes): the same inputs for the same ``seed``."""
        for name, data in self.seeds.items():
            mutate = mutator_for(name)
            for case in range(self.cases):
                rng = random.Random(f"{self.seed}:{name}:{case}")  # noqa: S311 - reproducible mutations, not secrets
                yield name, case, mutate(data, rng)

    def run(self, on_outcome: Callable[[Outcome], None] | None = None) -> list[Outcome]:
        runner = None
        try:
            for name, case, data in self.inputs():
                memory = self.memory_mb or memory_for(name)
                if runner is None or runner.memory_mb != memory:
                    if runner is not None:
                        runner.close()
                    runner = Runner(memory)
                t0 = time.perf_counter()
                status, detail, where = runner.run(data, self.timeout)
                o = Outcome(name, case, status, detail, where, time.perf_counter() - t0,
                            hashlib.sha256(data).hexdigest()[:16])
                self.outcomes.append(o)
                if status in BAD and self.save_to is not None:
                    self.save_to.mkdir(parents=True, exist_ok=True)
                    (self.save_to / f"{status}-{name}-{o.sha}.bin").write_bytes(data)
                if on_outcome:
                    on_outcome(o)
        finally:
            if runner is not None:
                runner.close()
        return self.outcomes


# ---- crafted bombs -------------------------------------------------------------------------
# Small files that ask for a lot: each should be refused quickly with a clear message.

def _png(width: int, height: int, color_type: int = 0, depth: int = 8, rows: bytes | None = None) -> bytes:
    """A PNG whose pixels are all zero, compressed: tiny on disk, huge once decoded."""
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    row = b"\x00" + bytes(width * channels * depth // 8)
    z = zlib.compressobj(9)
    body = b"".join(z.compress(row) for _ in range(height)) + z.flush() if rows is None else zlib.compress(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", body) + chunk(b"IEND", b"")


def _jpeg_claiming(width: int, height: int) -> bytes:
    """A real small JPEG whose header claims other dimensions."""
    data = bytearray(_small_image("JPEG", quality=85))
    i = data.find(b"\xff\xc0")
    data[i + 5:i + 9] = struct.pack(">HH", height, width)
    return bytes(data)


def _tiff_pages(n: int, side: int) -> bytes:
    import numpy as np
    import tifffile

    out = io.BytesIO()
    page = np.zeros((side, side), np.uint8)
    with tifffile.TiffWriter(out) as tw:
        for _ in range(n):
            tw.write(page, compression="zlib")
    return out.getvalue()


def _zip_lying_size() -> bytes:
    """A Word file whose document part says it is 1 KB but inflates to 600 MB."""
    import corpus

    data = corpus.docx_with_split_runs().data
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        parts = [(i, zf.read(i.filename)) for i in zf.infolist()]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, b in parts:
            zf.writestr(i, b)
        zf.writestr("word/media/padding.bin", b"\x00" * (600 << 20))
    raw = bytearray(out.getvalue())
    # Lower the declared size in the central directory and the local header.
    name = b"word/media/padding.bin"
    for sig, at in ((b"PK\x01\x02", 24), (b"PK\x03\x04", 22)):
        pos = raw.find(sig)
        while pos >= 0:
            nlen = struct.unpack_from("<H", raw, pos + (28 if sig == b"PK\x01\x02" else 26))[0]
            start = pos + (46 if sig == b"PK\x01\x02" else 30)
            if raw[start:start + nlen] == name:
                struct.pack_into("<I", raw, pos + at, 1024)
            pos = raw.find(sig, pos + 4)
    return bytes(raw)


def _docx_with_part(name: str, body: bytes) -> bytes:
    import corpus

    data = corpus.docx_with_split_runs().data
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        parts = [(i.filename, zf.read(i.filename)) for i in zf.infolist()]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, b in parts:
            zf.writestr(n, body if n == name else b)
        if name not in dict(parts):
            zf.writestr(name, body)
    return out.getvalue()


def _billion_laughs_docx() -> bytes:
    import corpus

    data = corpus.docx_with_split_runs().data
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        doc = zf.read("word/document.xml")
    ents = "".join(f'<!ENTITY l{i} "{("&l" + str(i - 1) + ";") * 10}">' for i in range(1, 10))
    dtd = f'<!DOCTYPE w:document [<!ENTITY l0 "lol">{ents}]>'.encode()
    doc = doc.replace(b"?>", b"?>" + dtd, 1).replace(b"<w:t>", b"<w:t>&l9;", 1)
    return _docx_with_part("word/document.xml", doc)


def _deep_xml_docx() -> bytes:
    import corpus

    data = corpus.docx_with_split_runs().data
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        doc = zf.read("word/document.xml")
    nest = b"<w:p>" * 100_000
    return _docx_with_part("word/document.xml", doc.replace(b"<w:body>", b"<w:body>" + nest, 1))


def _pdf_many_pages(n: int) -> bytes:
    """n pages sharing one content stream: a small file, a lot of pages."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % (5 + i) for i in range(n)) +
            b"] /Count %d >>" % n,
            b"<< /Length 44 >>\nstream\nBT /F1 12 Tf 72 720 Td (ABCPE1234F) Tj ET\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    objs += [b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R "
             b"/Resources << /Font << /F1 4 0 R >> >> >>"] * n
    return _pdf(objs)


def _pdf(objs: list[bytes]) -> bytes:
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def _pdf_huge_image() -> bytes:
    """A page showing a 60000 x 60000 picture of compressed zeros."""
    side = 60000
    z = zlib.compressobj(9)
    row = bytes(side)
    pixels = b"".join(z.compress(row) for _ in range(side)) + z.flush()
    page = b"q 612 0 0 792 0 0 cm /Im1 Do Q"
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /XObject << /Im1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(page) + page + b"\nendstream",
            b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
            b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n" % (side, side, len(pixels)) +
            pixels + b"\nendstream"]
    return _pdf(objs)


def _pdf_page_tree_loop() -> bytes:
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [2 0 R 3 0 R] /Count 2 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>"]
    return _pdf(objs)


def _eml_nested(depth: int) -> bytes:
    head = b"From: a@example.com\nTo: b@example.com\nSubject: x\nMIME-Version: 1.0\n"
    body = b""
    for i in range(depth):
        body += b'Content-Type: multipart/mixed; boundary="b%d"\n\n--b%d\n' % (i, i)
    return head + body + b"Content-Type: text/plain\n\nPAN ABCPE1234F\n"


def _eml_big_attachment() -> bytes:
    import base64

    att = base64.encodebytes(bytes(80 << 20))
    return (b"From: a@example.com\nTo: b@example.com\nSubject: x\nMIME-Version: 1.0\n"
            b'Content-Type: multipart/mixed; boundary="b"\n\n--b\nContent-Type: text/plain\n\nhello\n'
            b"--b\nContent-Type: text/plain\nContent-Transfer-Encoding: base64\n\n" + att + b"\n--b--\n")


def _video_frame_size(width: int, height: int) -> bytes:
    import av
    import numpy as np

    out = io.BytesIO()
    with av.open(out, "w", format="matroska") as c:
        s = c.add_stream("ffv1", rate=1)
        s.width, s.height, s.pix_fmt = width, height, "gray"
        frame = av.VideoFrame.from_ndarray(np.zeros((height, width), np.uint8), format="gray")
        for p in s.encode(frame):
            c.mux(p)
        for p in s.encode():
            c.mux(p)
    return out.getvalue()


def bomb_makers() -> dict[str, Callable[[], bytes]]:
    return {
        "png-400M-pixels": lambda: _png(20000, 20000),
        "png-150M-pixels-rgba16": lambda: _png(12500, 12000, color_type=6, depth=16),
        "jpeg-claims-60000px": lambda: _jpeg_claiming(60000, 60000),
        "jpeg-claims-15000px": lambda: _jpeg_claiming(15000, 15000),
        "tiff-200-pages-100M-each": lambda: _tiff_pages(200, 10000),
        "docx-lying-zip-size": _zip_lying_size,
        "docx-billion-laughs": _billion_laughs_docx,
        "docx-deep-xml": _deep_xml_docx,
        "docx-image-bomb": lambda: _docx_with_part("word/media/image9.png", _png(20000, 20000)),
        "pdf-100k-pages": lambda: _pdf_many_pages(100_000),
        "pdf-huge-image": _pdf_huge_image,
        "pdf-page-tree-loop": _pdf_page_tree_loop,
        "eml-nested-2000": lambda: _eml_nested(2000),
        "eml-80MB-attachment": _eml_big_attachment,
        "text-50MB-digits": lambda: b"9" * (50 << 20),
        "text-one-long-email": lambda: b"a" * (5 << 20) + b"@" + b"b." * (1 << 20) + b"com",
        "video-8192x8192": lambda: _video_frame_size(8192, 8192),
    }

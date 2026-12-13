"""Speech to text with a time for every word, offline (sherpa-onnx).

Two recognisers, both published as archives on sherpa-onnx's GitHub releases and
pinned by SHA-256:

* ``parakeet`` (default): NVIDIA Parakeet TDT 0.6B v2, int8. Writes numbers as
  digits, each with its own timestamp; about 12x faster than real time on 2 cores.
* ``zipformer``: a Zipformer transducer trained on GigaSpeech. A quarter of the
  size and faster, less accurate on numbers; writes them as words, which
  ``normalise`` turns into digits.

Audio is fed in chunks of up to 20 s, cut at the quietest moment near each limit,
so no word is split and memory stays flat on long recordings.
"""

from __future__ import annotations

import os
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unleak.formats.image.models import ModelFile, ModelUnavailable, ensure, get, model_dir

RATE = 16000
CHUNK_S = 20.0


@dataclass(frozen=True)
class SpeechModel:
    archive: ModelFile
    folder: str  # top-level folder inside the archive
    files: dict[str, str]  # role -> file name in the folder
    model_type: str


_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
MODELS = {
    "parakeet": SpeechModel(
        ModelFile("speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
                  _RELEASES + "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
                  "6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714",
                  "CC BY 4.0 (NVIDIA Parakeet TDT 0.6B v2)"),
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        {"encoder": "encoder.int8.onnx", "decoder": "decoder.int8.onnx", "joiner": "joiner.int8.onnx",
         "tokens": "tokens.txt"},
        "nemo_transducer",
    ),
    "zipformer": SpeechModel(
        ModelFile("speech/sherpa-onnx-zipformer-gigaspeech-2023-12-12.tar.bz2",
                  _RELEASES + "sherpa-onnx-zipformer-gigaspeech-2023-12-12.tar.bz2",
                  "93e83ca93ceb17020be5a5e8f003fb6aef8c1addfa4679efa08c34d451154f85",
                  "Apache-2.0 (k2-fsa Zipformer, GigaSpeech)"),
        "sherpa-onnx-zipformer-gigaspeech-2023-12-12",
        {"encoder": "encoder-epoch-30-avg-1.int8.onnx", "decoder": "decoder-epoch-30-avg-1.int8.onnx",
         "joiner": "joiner-epoch-30-avg-1.int8.onnx", "tokens": "tokens.txt"},
        "",
    ),
}


def model_name() -> str:
    name = os.environ.get("UNLEAK_SPEECH_MODEL", "parakeet")
    if name not in MODELS:
        raise ValueError(f"UNLEAK_SPEECH_MODEL must be one of {', '.join(MODELS)}")
    return name


def available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        return False
    return True


def ready() -> bool:
    """Speech recognition can run now: the package is installed and the model is on disk,
    or may still be downloaded (not offline)."""
    if not available():
        return False
    spec = MODELS[model_name()]
    folder = model_dir() / "speech" / spec.folder
    on_disk = all((folder / f).exists() for f in spec.files.values())
    return on_disk or os.environ.get("UNLEAK_OFFLINE") != "1"


def _extract(archive: Path, dest: Path, folder: str, files: dict[str, str]) -> None:
    """Only the model files, from the expected folder: nothing else in the archive is
    written, and no path can escape ``dest``."""
    wanted = {f"{folder}/{name}" for name in files.values()}
    tmp = dest.with_name(dest.name + ".part")
    tmp.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            if member.name in wanted and member.isfile():
                src = tar.extractfile(member)
                assert src is not None
                with src, (tmp / Path(member.name).name).open("wb") as out:
                    while chunk := src.read(1 << 20):
                        out.write(chunk)
    missing = [n for n in files.values() if not (tmp / n).exists()]
    if missing:
        raise ModelUnavailable(f"speech model archive is missing {', '.join(missing)}")
    os.replace(tmp, dest)


def model_path(name: str | None = None, download: bool = True) -> Path:
    spec = MODELS[name or model_name()]
    dest = model_dir() / "speech" / spec.folder
    if all((dest / f).exists() for f in spec.files.values()):
        return dest
    archive = ensure(f"speech-{name}", download=download, spec=spec.archive)
    _extract(archive, dest, spec.folder, spec.files)
    archive.unlink(missing_ok=True)  # the extracted files are what is used; keep the pin file
    return dest


def _recogniser(name: str, threads: int):
    import sherpa_onnx

    spec = MODELS[name]
    d = model_path(name)
    kwargs = {k: str(d / v) for k, v in spec.files.items()}
    if spec.model_type:
        kwargs["model_type"] = spec.model_type
    return sherpa_onnx.OfflineRecognizer.from_transducer(num_threads=threads, **kwargs)


def recogniser():
    if not available():
        raise ModelUnavailable("speech recognition needs the speech extra: pip install 'unleak[speech]'")
    name = model_name()
    threads = int(os.environ.get("UNLEAK_SPEECH_THREADS", "2"))
    return get(f"speech-{name}", lambda: _recogniser(name, threads))


@dataclass
class Word:
    text: str
    start: float  # seconds
    end: float


def _cut_points(samples: np.ndarray) -> list[int]:
    """Chunk boundaries: every ``CHUNK_S`` at most, moved to the quietest 50 ms in the
    preceding 3 s so a word is not cut in half."""
    n, limit, look = len(samples), int(CHUNK_S * RATE), int(3 * RATE)
    win = int(0.05 * RATE)
    cuts, start = [0], 0
    while n - start > limit:
        lo, hi = start + limit - look, start + limit
        seg = samples[lo:hi] ** 2
        energy = np.convolve(seg, np.ones(win), "valid") if len(seg) > win else seg
        cut = lo + int(np.argmin(energy)) + win // 2
        cuts.append(cut)
        start = cut
    cuts.append(n)
    return cuts


def transcribe(samples: np.ndarray) -> list[Word]:
    """``samples``: mono float32 at 16 kHz. Returns every word with its start and end."""
    rec = recogniser()
    words: list[Word] = []
    cuts = _cut_points(samples)
    for a, b in zip(cuts, cuts[1:], strict=False):
        stream = rec.create_stream()
        stream.accept_waveform(RATE, samples[a:b])
        rec.decode_stream(stream)
        r = stream.result
        offset, chunk_end = a / RATE, b / RATE
        tokens, times = list(r.tokens), [float(t) + offset for t in r.timestamps]
        current: Word | None = None
        for i, (tok, t) in enumerate(zip(tokens, times, strict=False)):
            nxt = times[i + 1] if i + 1 < len(times) else min(chunk_end, t + 0.6)
            if tok.startswith(" ") or current is None:
                if current is not None and current.text.strip():
                    words.append(current)
                current = Word(tok.strip(), t, nxt)
            else:
                current.text += tok
                current.end = nxt
        if current is not None and current.text.strip():
            words.append(current)
    return [w for w in words if w.text]

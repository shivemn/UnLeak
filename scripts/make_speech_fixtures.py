"""Generate the synthetic speech used by the audio tests (tests/fixtures/speech_*.flac).

Every identifier is invented (the SPECIMEN values in tests/corpus.py). The voice
is Piper's en_US "lessac" (medium, CC BY 4.0 / MIT code), run directly with ONNX
Runtime on phonemes from espeak-ng, the same way Piper phonemises.

    apt install espeak-ng
    curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-lessac-medium.tar.bz2
    tar xjf vits-piper-en_US-lessac-medium.tar.bz2
    python scripts/make_speech_fixtures.py vits-piper-en_US-lessac-medium [name ...]

With names (e.g. speech_contact), only those fixtures are made: Piper's output varies
from run to run, so remaking the others would change files the tests rely on.

The files are committed, so tests need neither espeak-ng nor the voice.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

# (name, sentences). Numbers are spoken the way people read them out.
SCRIPTS = {
    "speech_kyc": [
        "Hello, this is a specimen recording for testing.",
        "My Aadhaar number is two three four five, six seven eight nine, zero one two four.",
        "You can call me on nine eight seven six five, four three two one zero.",
        "The one time password is four eight two nine one three.",
        "Thank you, the weather is lovely today.",
    ],
    "speech_contact": [
        "Hi, this is Rahul Sharma, calling about my order.",
        "You can email me at rahul dot sharma at the rate example dot com.",
        "Or pay me on U P I, rahul dot s at okaxis.",
        "My PAN is A B C P E one two three four F.",
        "Thanks a lot, bye.",
    ],
    "speech_clean": [
        "Hello, this is a specimen recording for testing.",
        "The meeting moved to the afternoon, and the report is nearly finished.",
        "Thank you, the weather is lovely today.",
    ],
}


def phonemes(text: str) -> str:
    out = subprocess.run(["espeak-ng", "-q", "--ipa=3", "-v", "en-us", text],  # noqa: S603, S607
                         capture_output=True, text=True, check=True).stdout
    return re.sub(r"[‍\n]+", " ", out).replace("  ", " ").strip()


def synthesise(voice: Path, sentences: list[str]) -> tuple[np.ndarray, int]:
    import onnxruntime as ort

    config = json.loads(next(voice.glob("*.onnx.json")).read_text())
    ids_of = config["phoneme_id_map"]
    session = ort.InferenceSession(str(next(voice.glob("*.onnx"))), providers=["CPUExecutionProvider"])
    rate = config["audio"]["sample_rate"]
    inf = config["inference"]
    pieces = []
    for sentence in sentences:
        ids = list(ids_of["^"])
        for ch in phonemes(sentence):
            if ch in ids_of:
                ids += ids_of[ch] + ids_of["_"]
        ids += ids_of["$"]
        audio = session.run(None, {
            "input": np.array([ids], np.int64),
            "input_lengths": np.array([len(ids)], np.int64),
            "scales": np.array([inf["noise_scale"], inf["length_scale"], inf["noise_w"]], np.float32),
        })[0].squeeze()
        pieces += [audio, np.zeros(int(rate * 0.6), np.float32)]  # a pause between sentences
    return np.concatenate(pieces).astype(np.float32), rate


def main() -> int:
    import av

    voice = Path(sys.argv[1])
    only = set(sys.argv[2:])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, sentences in SCRIPTS.items():
        if only and name not in only:
            continue
        audio, rate = synthesise(voice, sentences)
        pcm = (np.clip(audio / max(1e-6, np.abs(audio).max()) * 0.8, -1, 1) * 32767).astype(np.int16)
        path = OUT / f"{name}.flac"
        with av.open(str(path), "w") as out:
            stream = out.add_stream("flac", rate=16000)
            stream.layout = "mono"
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            frame = av.AudioFrame.from_ndarray(pcm[None, :], format="s16", layout="mono")
            frame.sample_rate = rate
            for f in resampler.resample(frame) + resampler.resample(None):
                for p in stream.encode(f):
                    out.mux(p)
            for p in stream.encode():
                out.mux(p)
        print(f"{path} {len(pcm) / rate:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

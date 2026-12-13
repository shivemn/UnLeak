"""The names-and-addresses model (GLiNER), pinned and read in overlapping pieces.

Every file of the default model is fetched from a fixed Hugging Face revision and
checked against its SHA-256 before use, then loaded from that folder with no network
(``unleak models --names``; the container image can bake it in). UNLEAK_NER_MODEL
names a model of the operator's own (a local folder or a Hugging Face id), which is
not pinned.

GLiNER reads at most a few hundred words at once and silently drops the rest, so a
page is read in overlapping windows and the spans are mapped back to the whole text.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from unleak.core.contracts import EntityType
from unleak.core.pii.recognisers import Match


@dataclass(frozen=True)
class NerModel:
    repo: str
    revision: str
    files: dict[str, str]  # path in the repository -> SHA-256
    licence: str
    onnx: str | None = None  # an ONNX export to run instead of PyTorch weights


MODELS: dict[str, NerModel] = {
    # Knowledgator's PII GLiNER (DeBERTa-v3 base), as its published 8-bit ONNX export: no
    # pickled weights, about 200 MB, and about 7x faster on a CPU than urchade/gliner_multi_pii-v1
    # with the same names found in our checks. The ONNX file's and spm.model's hashes match the
    # ones Hugging Face publishes for them.
    "pii-base": NerModel(
        "knowledgator/gliner-pii-base-v1.0", "61726e0ad791dcab3e29339bbec3ad42ded65641",
        {
            "gliner_config.json": "e33d3da38e0d369fa7574668d3798ca6c7d2b23cba7d628507112eeb426aaccb",
            "onnx/model_quint8.onnx": "0514c8fd86d0513ce5351a3267f132b57d5bcd8f99a90d43cde1228092881d19",
            "added_tokens.json": "c358eb74586ab438484d8acf4534f67283b33041bc5ffee6b20a4a075cdc3cd6",
            "special_tokens_map.json": "b2f1b2f15f29a6b6d9d6ea4eca1675d2c231a71477f151d48f79cc83a625ba21",
            "spm.model": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
            "tokenizer.json": "ee028763434d18611c1c36356ea1d050e90a9fa94ede57fac48b39f85f818ad1",
            "tokenizer_config.json": "3ec8a90d8758fbc56d50831990c3a3a65660f020c5b06534adf43b04091ffa9e",
        },
        "Apache-2.0 (Knowledgator)",
        onnx="onnx/model_quint8.onnx",
    ),
}
DEFAULT = "pii-base"

LABELS = {"person": EntityType.PERSON, "address": EntityType.ADDRESS, "organization": EntityType.ORGANISATION}
# The planner redacts from 0.5 up: a lower threshold would report names that are then left in.
THRESHOLD = 0.5

# GLiNER's own word splitter, so window sizes are in the units it truncates by.
_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
WINDOW = 192  # well under its 384-word limit, leaving room for sub-word pieces and the labels
STRIDE = 144  # 48 words of overlap: a name on a boundary is whole in one window
BATCH = 4  # windows per call: larger batches cost memory and gain no speed on a CPU


def folder(key: str) -> Path:
    from unleak.formats.image.models import model_dir

    return model_dir() / "ner" / key


def fetch(key: str | None = None, download: bool = True) -> Path:
    """The verified folder of a pinned model, downloading what is missing if allowed."""
    from unleak.formats.image import models

    key = key or DEFAULT
    spec = MODELS[key]
    for name, sha in spec.files.items():
        url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{name}"
        try:
            models.ensure("names", download, models.ModelFile(f"ner/{key}/{name}", url, sha, spec.licence))
        except models.ModelUnavailable as exc:
            raise models.ModelUnavailable(f"{exc} (the names model: `unleak models --names`)") from exc
    return folder(key)


def windows(text: str) -> list[tuple[int, int]]:
    """Character ranges of overlapping windows of at most WINDOW words."""
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    if len(words) <= WINDOW:
        return [(0, len(text))] if words else []
    out = []
    for i in range(0, len(words), STRIDE):
        j = min(i + WINDOW, len(words))
        out.append((words[i][0], words[j - 1][1]))
        if j == len(words):
            break
    return out


def everywhere(text: str, values: dict[str, tuple[EntityType, float]]) -> list[Match]:
    """Every occurrence, as a whole word, of values the model flagged somewhere. The model
    judges each place by its context and can flag a name in one sentence and not the
    same name in the next; once found, a name is removed wherever it appears."""
    from unleak.core.pii import wordmatch

    out = []
    for value, (entity, confidence) in values.items():
        if wordmatch.wordlike(value):  # the same rule Verify uses; others are left to the model
            out += [Match(entity, a, b, confidence, "gliner") for a, b in wordmatch.find(value, text)]
        else:
            out += [Match(entity, m.start(), m.end(), confidence, "gliner")
                    for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text)]
    return out


def values_of(text: str, found: list[Match]) -> dict[str, tuple[EntityType, float]]:
    return {text[m.start:m.end]: (m.entity, m.confidence) for m in found}


def merge(found: list[Match]) -> list[Match]:
    """One span per entity where windows overlap: the longest, then the most confident."""
    kept: list[Match] = []
    for m in sorted(found, key=lambda m: (-(m.end - m.start), -m.confidence)):
        if not any(k.entity is m.entity and m.start < k.end and k.start < m.end for k in kept):
            kept.append(m)
    return sorted(kept, key=lambda m: m.start)


class GlinerNames:
    name = "gliner"

    def __init__(self, model, threshold: float = THRESHOLD):
        self.model = model
        self.threshold = threshold

    def find(self, text: str) -> list[Match]:
        spans = windows(text)
        if not spans:
            return []
        pieces = [text[a:b] for a, b in spans]
        results = []
        for i in range(0, len(pieces), BATCH):
            batch = pieces[i:i + BATCH]
            if hasattr(self.model, "inference"):
                results += self.model.inference(batch, list(LABELS), threshold=self.threshold)
            else:
                results += [self.model.predict_entities(p, list(LABELS), threshold=self.threshold) for p in batch]
        found = []
        for (offset, _), ents in zip(spans, results, strict=True):
            for e in ents:
                found.append(Match(LABELS[e["label"]], offset + e["start"], offset + e["end"],
                                   float(e["score"]), "gliner"))
        found = merge(found)
        return merge(found + everywhere(text, values_of(text, found)))


def load(model: str | None = None, threshold: float = THRESHOLD) -> GlinerNames:
    """The pinned default model, or ``model`` / UNLEAK_NER_MODEL when given."""
    from gliner import GLiNER  # optional and heavy: the ``ner`` extra

    offline = os.environ.get("UNLEAK_OFFLINE") == "1"
    own = model or os.environ.get("UNLEAK_NER_MODEL")
    if own:
        return GlinerNames(GLiNER.from_pretrained(own, local_files_only=offline), threshold)
    path = fetch(download=not offline)
    spec = MODELS[DEFAULT]
    kwargs = {"load_onnx_model": True, "onnx_model_file": spec.onnx} if spec.onnx else {}
    return GlinerNames(GLiNER.from_pretrained(str(path), local_files_only=True, **kwargs), threshold)

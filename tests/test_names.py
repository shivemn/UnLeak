"""Names and addresses: the pinned GLiNER model, and reading long text in overlapping windows.

The first tests need no model. The rest use the real pinned model and are skipped
when it is not installed (``pip install unleak[ner]`` and ``unleak models --names``).
"""

import pytest

from unleak import pipeline
from unleak.core.contracts import EntityType, JobOptions
from unleak.core.pii import engine, names
from unleak.core.pii.recognisers import Match
from unleak.formats.image import models

FILLER = ("The committee reviewed the quarterly figures and agreed to revisit the budget at the next "
          "meeting, after the auditors have finished their work on the accounts. ")


class _Finder:
    """Stands in for GLiNER: finds the given names, but like GLiNER only within its window."""

    def __init__(self, wanted):
        self.wanted = wanted
        self.calls = []

    def inference(self, texts, labels, threshold):
        self.calls.append(len(texts))
        out = []
        for t in texts:
            assert len(names._WORD.findall(t)) <= names.WINDOW
            ents = []
            for w in self.wanted:
                i = t.find(w)
                if i >= 0:
                    ents.append({"label": "person", "start": i, "end": i + len(w), "score": 0.9})
            out.append(ents)
        return out


def test_short_text_is_one_window_and_empty_text_none():
    assert names.windows("Letter from Rahul Sharma.") == [(0, 25)]
    assert names.windows("   ") == []


def test_long_text_windows_overlap_and_cover_every_word():
    text = FILLER * 60
    spans = names.windows(text)
    assert len(spans) > 5
    assert spans[0][0] == 0 and spans[-1][1] == len(text.rstrip())
    for (a0, a1), (b0, _b1) in zip(spans, spans[1:], strict=False):
        assert b0 < a1  # consecutive windows overlap
        assert len(names._WORD.findall(text[a0:a1])) <= names.WINDOW


def test_names_anywhere_in_a_long_text_are_found_once_at_the_right_place():
    text = "From Ramesh Iyer. " + FILLER * 30 + "Copy to Sunita Deshpande. " + FILLER * 30 + "Signed, Arvind Menon."
    finder = _Finder(["Ramesh Iyer", "Sunita Deshpande", "Arvind Menon"])
    found = names.GlinerNames(finder).find(text)
    assert [text[m.start:m.end] for m in found] == ["Ramesh Iyer", "Sunita Deshpande", "Arvind Menon"]
    n = len(names.windows(text))
    assert sum(finder.calls) == n and max(finder.calls) <= names.BATCH


def test_overlapping_windows_give_one_span():
    found = names.merge([Match(EntityType.PERSON, 10, 22, 0.8, "gliner"), Match(EntityType.PERSON, 10, 22, 0.9, "gliner"),
                         Match(EntityType.PERSON, 14, 22, 0.95, "gliner"), Match(EntityType.ADDRESS, 10, 30, 0.7, "gliner")])
    assert {(m.entity, m.start, m.end) for m in found} == {(EntityType.PERSON, 10, 22), (EntityType.ADDRESS, 10, 30)}


def test_every_file_of_the_default_model_is_pinned():
    spec = names.MODELS[names.DEFAULT]
    assert len(spec.revision) == 40
    assert spec.onnx in spec.files and "gliner_config.json" in spec.files
    assert all(len(sha) == 64 for sha in spec.files.values())
    assert not any(f.endswith((".bin", ".pt", ".pth", ".pkl")) for f in spec.files)  # no pickled weights


def test_missing_model_offline_is_refused_with_how_to_fetch_it(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(tmp_path))
    with pytest.raises(models.ModelUnavailable, match="unleak models --names"):
        names.fetch(download=False)


def test_a_changed_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(tmp_path))
    spec = names.MODELS[names.DEFAULT]
    for name in spec.files:  # every file present, one of them not the pinned one
        path = tmp_path / "ner" / names.DEFAULT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not the model")
    with pytest.raises(models.ModelUnavailable):
        names.fetch(download=False)


# ---- the real model ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_names():
    pytest.importorskip("gliner")
    try:
        names.fetch()
    except models.ModelUnavailable as exc:
        pytest.skip(str(exc))
    return names.load()


@pytest.fixture
def with_names(real_names, monkeypatch):
    monkeypatch.setattr(engine, "_ner", real_names)
    monkeypatch.setattr(engine, "_ner_tried", True)
    return real_names


def test_real_model_finds_names_and_addresses(real_names):
    text = ("Dear Mrs. Sunita Deshpande, please send the cheque to Arvind Menon at 14, MG Road, "
            "Bengaluru 560001. Tata Motors reported higher sales this quarter.")
    found = {(m.entity, text[m.start:m.end]) for m in real_names.find(text)}
    people = {t for e, t in found if e is EntityType.PERSON}
    assert any("Sunita Deshpande" in t for t in people) and "Arvind Menon" in people
    assert any(e is EntityType.ADDRESS and "MG Road" in t for e, t in found)
    assert not any("Tata" in t for t in people)


def test_names_at_the_end_of_a_long_document_are_removed(with_names):
    text = ("Letter from Ramesh Kumar Iyer.\n" + FILLER * 40 + "\nCopy to Fatima Shaikh.\n" + FILLER * 40
            + "\nYours sincerely,\nAnanya Bhattacharya\n")
    result = pipeline.remove(text.encode(), JobOptions(use_ner=True))
    for name in (b"Ramesh Kumar Iyer", b"Fatima Shaikh", b"Ananya Bhattacharya"):
        assert name not in result.output
    assert b"quarterly figures" in result.output


def test_names_in_speech_with_the_real_model(with_names):
    from unleak.formats.audio import detect
    from unleak.formats.audio.speech import Word

    words = [Word(w, i * 0.4, i * 0.4 + 0.3) for i, w in enumerate(
        "hello this is priya nair calling from the bank about your account".split())]
    found, _ = detect.find_in_words(words, use_ner=True)
    assert any(s.entity is EntityType.PERSON for s in found)


def test_jobs_looking_for_names_get_room_for_the_model():
    from unleak.service.settings import Settings
    from unleak.service.worker import limits

    s = Settings(token_key="k", rate_salt="s")
    assert limits("detect", s, "pdf")[0] == s.sandbox_memory_mb
    assert limits("detect", s, "pdf", names=True)[0] == max(s.sandbox_memory_mb, s.names_memory_mb)
    assert limits("detect", s, "mp3", names=True)[0] >= s.video_memory_mb
    assert limits("shield", s, "jpeg", names=True)[0] == s.shield_memory_mb


class _Fickle:
    """Flags a name only where a cue word is in the same text, as a model judging by context can."""

    name = "fickle"

    def __init__(self, value, cue):
        self.value, self.cue, self.reads = value, cue, []

    def find(self, text):
        self.reads.append(text)
        i = text.find(self.value)
        if self.cue not in text or i < 0:
            return []
        return [Match(EntityType.PERSON, i, i + len(self.value), 0.6, "gliner")]


def test_a_name_flagged_once_in_a_text_is_removed_everywhere_in_it():
    text = "Ravi Shankar called. " + FILLER * 3 + "Later Ravi Shankar wrote again; Ravi Shankarappa did not."
    finder = _Finder(["Ravi Shankar"])
    finder.inference = lambda texts, labels, threshold: [  # flags only the first occurrence
        [{"label": "person", "start": 0, "end": 12, "score": 0.9}] if t.startswith("Ravi") else [] for t in texts]
    found = names.GlinerNames(finder).find(text)
    assert [text[m.start:m.end] for m in found] == ["Ravi Shankar"] * 2  # not inside "Ravi Shankarappa"
    assert found[1].start == text.index("Later Ravi") + 6


def test_a_name_noticed_on_a_later_page_is_removed_from_earlier_ones(monkeypatch):
    import pymupdf

    fickle = _Fickle("Ravi Shankar", "Contact")
    monkeypatch.setattr(engine, "_ner", fickle)
    monkeypatch.setattr(engine, "_ner_tried", True)
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "The lease was signed by Ravi Shankar in March.", fontsize=11)
    doc.new_page().insert_text((72, 72), "Contact Ravi Shankar about the deposit.", fontsize=11)
    result = pipeline.remove(doc.tobytes(), JobOptions(use_ner=True))
    with pymupdf.open(stream=result.output, filetype="pdf") as out:
        text = " ".join(page.get_text() for page in out)
    assert "Ravi" not in text and "lease" in text and "deposit" in text
    assert len(fickle.reads) == len(set(fickle.reads))  # each text went to the model once


def test_no_second_pass_when_nothing_was_found_late(monkeypatch):
    calls = []
    real = pipeline.get_adapter

    def counting(kind):
        adapter = real(kind)
        detect = adapter.detect

        class Wrapped:
            def __getattr__(self, name):
                return getattr(adapter, name)

            def detect(self, data, options):
                calls.append(1)
                return detect(data, options)
        return Wrapped()

    monkeypatch.setattr(pipeline, "get_adapter", counting)
    monkeypatch.setattr(engine, "_ner", _Fickle("Ravi Shankar", "Contact"))
    monkeypatch.setattr(engine, "_ner_tried", True)
    pipeline.detect(b"Contact Ravi Shankar today. Ravi Shankar is away.\n", JobOptions(use_ner=True))
    assert calls == [1]


def test_word_values_match_as_whole_words_in_any_case_and_spacing():
    from unleak.core.pii import wordmatch

    assert wordmatch.wordlike("Ravi Shankar") and wordmatch.wordlike("Joseph D'Souza") and wordmatch.wordlike("S. Rao")
    assert not wordmatch.wordlike("ABCPE1234F") and not wordmatch.wordlike("a@b.com") and not wordmatch.wordlike("")
    text = "RAVI  SHANKAR met Ravindra; ravi shankar left. Ravi\nShankar too."
    assert len(wordmatch.find("Ravi Shankar", text)) == 3
    assert not wordmatch.present("Ravi", "Ravindra and Shravika")
    assert wordmatch.still_there("ABCPE1234F", "pan abcpe 1234f", "pan abcpe1234f".replace(" ", ""),
                                 lambda s: s.replace(" ", "").lower())


def test_a_flagged_phrase_goes_in_every_case_and_a_name_inside_a_longer_word_stays(monkeypatch):
    class Flags:
        name = "flags"

        def find(self, text):
            out = []
            for value, entity in (("The committee", EntityType.ORGANISATION), ("Ravi", EntityType.PERSON)):
                i = text.find(value)
                if i >= 0:  # only the first occurrence, in exactly this case
                    out.append(Match(entity, i, i + len(value), 0.6, "gliner"))
            return out

    monkeypatch.setattr(engine, "_ner", Flags())
    monkeypatch.setattr(engine, "_ner_tried", True)
    text = b"The committee met Ravi. Later the committee and THE COMMITTEE wrote to Ravindra and Ravi.\n"
    result = pipeline.remove(text, JobOptions(use_ner=True))
    out = result.output.decode()
    assert "committee" not in out.lower() and " Ravi." not in out and "Ravi " not in out
    assert "Ravindra" in out


def test_hits_below_the_planners_minimum_are_not_reported(real_names, monkeypatch):
    """A low model threshold must not report names the planner then leaves in (Verify would fail)."""
    low = names.GlinerNames(real_names.model, threshold=0.1)
    monkeypatch.setattr(engine, "_ner", low)
    monkeypatch.setattr(engine, "_ner_tried", True)
    text = "Letter from Ramesh Kumar Iyer.\n" + FILLER * 20 + "\nYours sincerely,\nAnanya Bhattacharya\n"
    result = pipeline.remove(text.encode(), JobOptions(use_ner=True))
    assert b"Ramesh Kumar Iyer" not in result.output


def test_a_failed_download_is_tried_again(tmp_path, monkeypatch):
    import hashlib
    import io

    monkeypatch.setenv("UNLEAK_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(models.time, "sleep", lambda s: None)
    body = b"model bytes"
    attempts = []

    def flaky(url, timeout):
        attempts.append(url)
        if len(attempts) < 3:
            raise OSError("[Errno -5] No address associated with hostname")
        return io.BytesIO(body)

    monkeypatch.setattr(models.urllib.request, "urlopen", flaky)
    spec = models.ModelFile("x.onnx", "https://example.invalid/x.onnx", hashlib.sha256(body).hexdigest(), "test")
    assert models.ensure("x", spec=spec).read_bytes() == body
    assert len(attempts) == 3

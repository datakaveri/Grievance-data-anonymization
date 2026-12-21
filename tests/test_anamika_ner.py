"""anamika_ner without any real model: a fake engine, fake Blob downloader, synthetic text only."""

import hashlib
import json
import logging
import os
from pathlib import Path

import pytest

import anamika_ner
from anamika_ner import NerError, Policy, Span
from anamika_ner import modelstore
from anamika_ner.actor import NerActor
from anamika_ner.engine import union_spans


class FakeEngine:
    """Finds every 'Alice' and 'Bob' (PERSON). Records batch sizes, never the text."""

    def __init__(self, model_dir=None):
        self.model_dir = model_dir
        self.batches = []

    def detect(self, texts, min_confidence=0.0):
        self.batches.append(len(texts))
        out = []
        for t in texts:
            found = []
            for name in ("Alice", "Bob"):
                i = t.find(name)
                while i >= 0:
                    found.append(Span(i, i + len(name), "PERSON", "fake", 0.9))
                    i = t.find(name, i + 1)
            out.append(sorted(found, key=lambda s: s.start))
        return out


def make_models(root: Path) -> tuple:
    d = root / "models"
    (d / "IndicNER").mkdir(parents=True)
    (d / "IndicNER" / "config.json").write_text('{"synthetic": true}')
    (d / "IndicNER" / "weights.bin").write_bytes(b"\x00\x01synthetic")
    raw = modelstore.build_manifest(d)
    return d, hashlib.sha256(raw).hexdigest()


def test_load_verifies_and_spans(tmp_path):
    d, pin = make_models(tmp_path)
    eng = anamika_ner.load(str(d), pin, engine_factory=FakeEngine)
    assert anamika_ner.spans(["hi Alice and Bob", "", "none"]) == [
        [Span(3, 8, "PERSON", "fake", 0.9), Span(13, 16, "PERSON", "fake", 0.9)], [], []]
    assert eng.model_dir == d


def test_load_rejects_tamper_extra_missing_symlink_wrongpin(tmp_path):
    d, pin = make_models(tmp_path)
    with pytest.raises(NerError, match="pinned"):
        anamika_ner.load(str(d), "0" * 64, engine_factory=FakeEngine)
    (d / "IndicNER" / "weights.bin").write_bytes(b"tampered")
    with pytest.raises(NerError, match="hash mismatch"):
        anamika_ner.load(str(d), pin, engine_factory=FakeEngine)
    d2, pin2 = make_models(tmp_path / "b")
    (d2 / "evil.py").write_text("x")
    with pytest.raises(NerError, match="unlisted"):
        anamika_ner.load(str(d2), pin2, engine_factory=FakeEngine)
    d3, pin3 = make_models(tmp_path / "c")
    (d3 / "IndicNER" / "config.json").unlink()
    with pytest.raises(NerError, match="missing"):
        anamika_ner.load(str(d3), pin3, engine_factory=FakeEngine)
    d4, pin4 = make_models(tmp_path / "d")
    (d4 / "IndicNER" / "link").symlink_to(d4 / "IndicNER" / "config.json")
    with pytest.raises(NerError, match="symlink"):
        anamika_ner.load(str(d4), pin4, engine_factory=FakeEngine)
    with pytest.raises(NerError, match="required"):
        anamika_ner.load(str(d), "", engine_factory=FakeEngine)


def fake_blob(src: Path, log: list):
    def download(url, dest):
        log.append(url)
        rel = url.split("/models/", 1)[1]
        dest.write_bytes((src / rel).read_bytes())
    return download


def test_fetch_from_blob_caches_and_verifies(tmp_path):
    d, pin = make_models(tmp_path / "pub")
    log = []
    cache = tmp_path / "cache"
    url = "https://acct.blob.core.windows.net/c/models"
    p = modelstore.fetch_model(url, cache, pin, fake_blob(d, log))
    assert (p / "IndicNER" / "config.json").exists() and len(log) == 3
    modelstore.fetch_model(url, cache, pin, fake_blob(d, log))  # cache hit: no download
    assert len(log) == 3
    # a damaged cache is discarded and refetched
    (p / "IndicNER" / "weights.bin").write_bytes(b"bad")
    modelstore.fetch_model(url, cache, pin, fake_blob(d, log))
    assert len(log) == 6
    assert not [x for x in cache.iterdir() if x.name.startswith(".fetch-")]


def test_actors_sharing_a_cache_download_the_models_once(tmp_path):
    """Four NER actors of one VM start together: one downloads, the others wait and use its copy."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    d, pin = make_models(tmp_path / "pub")
    log, lock = [], threading.Lock()
    inner = fake_blob(d, log)

    def slow(url, dest):
        time.sleep(0.05)
        with lock:
            inner(url, dest)

    url = "https://acct.blob.core.windows.net/c/models"
    with ThreadPoolExecutor(max_workers=4) as pool:
        roots = list(pool.map(lambda _: modelstore.fetch_model(url, tmp_path / "cache", pin, slow), range(4)))
    assert len(set(roots)) == 1 and len(log) == 3   # manifest + 2 files, once
    assert not [x for x in (tmp_path / "cache").iterdir() if x.name.startswith(".fetch-")]


def test_fetch_wrong_manifest_stops_before_downloading_files(tmp_path):
    d, pin = make_models(tmp_path / "pub")
    log = []
    with pytest.raises(NerError, match="pinned"):
        modelstore.fetch_model("https://a.blob.core.windows.net/c/models", tmp_path / "cache", "f" * 64, fake_blob(d, log))
    assert len(log) == 1  # only the manifest
    assert not [x for x in (tmp_path / "cache").iterdir() if not x.name.endswith(".lock")]   # the empty lock file stays


def test_load_from_blob_ref(tmp_path):
    d, pin = make_models(tmp_path / "pub")
    log = []
    anamika_ner.load("https://a.blob.core.windows.net/c/models", pin, cache_dir=tmp_path / "cache",
                     download=fake_blob(d, log), engine_factory=FakeEngine)
    assert anamika_ner.spans(["Bob"])[0][0].label == "PERSON"


def test_redact_policy_and_overlap():
    eng = FakeEngine()
    assert anamika_ner.redact(["Alice met Bob"], Policy(), engine=eng) == ["[PERSON] met [PERSON]"]
    assert anamika_ner.redact(["Alice met Bob"], Policy(replacement="***"), engine=eng) == ["*** met ***"]
    assert anamika_ner.redact(["Alice"], Policy(labels=frozenset({"LOCATION"})), engine=eng) == ["Alice"]
    assert anamika_ner.redact(["Alice"], Policy(min_confidence=0.95), engine=eng) == ["Alice"]
    merged = anamika_ner.apply_policy("abcdefgh", [Span(1, 4, "A", "", 1), Span(3, 6, "B", "", 1)], Policy(replacement="#"))
    assert merged == "a#gh"


def test_spans_requires_engine_and_strings():
    anamika_ner.api._default = None
    with pytest.raises(NerError, match="no engine"):
        anamika_ner.spans(["x"])
    with pytest.raises(NerError, match="strings"):
        anamika_ner.spans([1], engine=FakeEngine())


def test_wrong_result_count_is_an_error():
    class Bad:
        def detect(self, texts, min_confidence=0.0):
            return []
    with pytest.raises(NerError, match="wrong number"):
        anamika_ner.spans(["a"], engine=Bad())


def test_union_spans_most_confident_label_wins():
    audit = [
        {"start_offset": 0, "end_offset": 5, "label": "A", "confidence": 0.5, "source": "x"},
        {"start_offset": 0, "end_offset": 5, "label": "B", "confidence": 0.9, "source": "y"},
        {"start_offset": 7, "end_offset": 9, "label": "C", "confidence": 1.0},
    ]
    assert union_spans(audit) == [Span(0, 5, "B", "y", 0.9), Span(7, 9, "C", "", 1.0)]


def test_actor_roundtrip(tmp_path):
    d, pin = make_models(tmp_path)
    a = NerActor(str(d), pin, engine_factory=FakeEngine)
    assert a.ready()
    assert a.spans(["Alice"])[0][0] == {"start": 0, "end": 5, "label": "PERSON", "source": "fake", "confidence": 0.9}
    assert a.redact(["Hi Bob"]) == ["Hi [PERSON]"]


def test_arrow_batch_function(tmp_path):
    pa = pytest.importorskip("pyarrow")
    from anamika_ner import spark

    d, pin = make_models(tmp_path)
    batch = pa.RecordBatch.from_pydict({"id": [1, 2, 3], "text": ["Alice here", None, "nobody"]})
    fn = spark.ner_map_in_arrow(str(d), pin, "text", policy=Policy(), engine_factory=FakeEngine)
    out = list(fn(iter([batch])))[0].to_pydict()
    assert out["id"] == [1, 2, 3]
    assert out["redacted_text"] == ["[PERSON] here", None, "nobody"]
    assert out["ner_spans"][0][0]["label"] == "PERSON" and out["ner_spans"][1] == []


def test_batching_and_no_text_in_logs(caplog, capsys):
    class Counting(FakeEngine):
        pass
    eng = Counting()
    secret = "Alice Q. Synthetic-9981"
    with caplog.at_level(logging.DEBUG):
        anamika_ner.spans([secret] * 5, engine=eng)
        anamika_ner.redact([secret], engine=eng)
    seen = caplog.text + capsys.readouterr().out + capsys.readouterr().err
    assert "Synthetic-9981" not in seen and "Alice" not in seen


def test_rules_only_engine_real_rules():
    """The real rule set (no models): synthetic phone and e-mail."""
    eng = anamika_ner.RulesOnlyEngine()
    text = "write to someone@example.org or call 9876543210 today"
    found = anamika_ner.spans([text, ""], engine=eng)
    assert [text[s.start:s.end] for s in found[0]] == ["someone@example.org", "9876543210"]
    assert found[1] == []
    assert anamika_ner.redact([text], Policy(replacement="#"), engine=eng) == ["write to # or call # today"]


def test_engine_error_fails_closed(monkeypatch):
    from anonymizer import pipeline
    from anonymizer.ner import models

    eng = anamika_ner.SkaldEngine.__new__(anamika_ner.SkaldEngine)
    import threading
    eng._batch, eng._lock = 8, threading.Lock()
    monkeypatch.setattr(pipeline, "anonymize", lambda values, settings: {("text", "x"): pipeline.Result("x", "x", error="ValueError")})
    with pytest.raises(NerError, match="text #0"):
        eng.detect(["x"])


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("ANAMIKA_NER_REAL_MODEL_DIR"), reason="set ANAMIKA_NER_REAL_MODEL_DIR and ANAMIKA_NER_REAL_SHA256")
def test_real_models():
    """Optional: real IndicNER/XLM-R in a verified directory (not cached on the dev laptop)."""
    anamika_ner.load(os.environ["ANAMIKA_NER_REAL_MODEL_DIR"], os.environ["ANAMIKA_NER_REAL_SHA256"])
    out = anamika_ner.spans(["Ramesh Kumar lives in Model Town, phone 9876543210."])
    assert any(s.label == "PERSON" for s in out[0])


def test_fetch_keeps_the_sas_query_on_every_file_url(tmp_path):
    d, pin = make_models(tmp_path / "pub")
    seen = []

    def download(url, dest):
        seen.append(url)
        rel = url.split("/models/", 1)[1].split("?", 1)[0]
        dest.write_bytes((d / rel).read_bytes())

    modelstore.fetch_model("https://acct.blob.core.windows.net/c/models/?sv=1&sig=abc", tmp_path / "cache", pin, download)
    assert seen and all(u.endswith("?sv=1&sig=abc") and "/models/" in u and "/?" not in u for u in seen)


def test_actor_module_imports_without_torch_or_transformers():
    """The Ray head names NerActor but must run without torch (contracts/fhir-ner.md section 2)."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('torch', 'transformers'):\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import anamika_ner, anamika_ner.actor\n"
        "assert not {'torch', 'transformers'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

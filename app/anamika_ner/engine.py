"""Engines: the thing that turns texts into spans.

`Engine` is the interface everything else (actor, Spark function, tests) uses.
`SkaldEngine` is the production implementation: the `anonymizer` package, the
same rules, models, thresholds and allow lists the SKALD batch jobs run. Its
behaviour is copied from the NER-TEE adapter (P3DX-SE-manager lib/ner_service.py):
source-text normalisation off so offsets index the caller's text, and results
reduced to the union spans the engine itself redacts.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, Iterable, List, Protocol, Sequence

from .types import NerError, Span

DEFAULT_BATCH = 256


class Engine(Protocol):
    def detect(self, texts: Sequence[str], min_confidence: float = 0.0) -> List[List[Span]]:
        """One list of spans per text, same order. Empty text -> []. Raise NerError on failure."""


def union_spans(audit: Iterable[dict]) -> List[Span]:
    """One span per replaced region, as redact_text grouped them.

    Overlapping detections arrive as several audit entries with the same
    (start, end) union; keep the most confident one's label.
    """
    regions: Dict[tuple, dict] = {}
    for entry in audit:
        key = (int(entry["start_offset"]), int(entry["end_offset"]))
        best = regions.get(key)
        if best is None or float(entry.get("confidence") or 0) > float(best.get("confidence") or 0):
            regions[key] = entry
    return [
        Span(start, end, entry["label"], entry.get("source", ""), float(entry.get("confidence") or 0))
        for (start, end), entry in sorted(regions.items())
    ]


class SkaldEngine:
    """The production engine. `model_dir` must already be hash-verified (see load())."""

    def __init__(self, model_dir, batch_size: int = DEFAULT_BATCH):
        # Offline by construction: inference must never reach the network.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from anonymizer.ner import models  # imported late: it sets CUDA/HF env on import

        if not models.TRANSFORMERS_AVAILABLE:
            raise NerError("transformers/torch are not installed")
        models.use_local_model_dir(str(model_dir))
        self._batch = batch_size
        # The models are not re-entrant: one batch at a time per engine.
        self._lock = threading.Lock()

    def detect(self, texts: Sequence[str], min_confidence: float = 0.0) -> List[List[Span]]:
        from anonymizer.config import DetectionSettings
        from anonymizer.pipeline import anonymize

        settings = DetectionSettings(minimum_confidence=min_confidence, normalize_source_text=False)
        out: List[List[Span]] = []
        for i in range(0, len(texts), self._batch):
            chunk = list(texts[i : i + self._batch])
            # "text" is only the hash-salt name; callers get spans, not replacements.
            with self._lock:
                found = anonymize((("text", t) for t in chunk if t), settings)
            for j, t in enumerate(chunk):
                res = found.get(("text", t)) if t else None
                if res is None:
                    out.append([])
                elif res.error:
                    # Fail closed: a text that could not be scanned must not pass as clean.
                    raise NerError(f"engine failed on text #{i + j}: {res.error}")
                else:
                    out.append(union_spans(res.audit))
        return out


class RulesOnlyEngine(SkaldEngine):
    """The engine without model weights: regex rules (phones, e-mail, Aadhaar, ...) only.

    For tests and for jobs that do not need names. Not a privacy substitute for
    the models, so load() never returns it: it must be constructed explicitly.
    """

    def __init__(self, batch_size: int = DEFAULT_BATCH):
        self._batch = batch_size
        self._lock = threading.Lock()

    def detect(self, texts: Sequence[str], min_confidence: float = 0.0) -> List[List[Span]]:
        # Scan + redact directly (no model index), so it works, and never
        # touches the Hub, even where transformers happens to be installed.
        from anonymizer.redaction import redact_text
        from anonymizer.rules import ScanOptions
        from anonymizer.scanner import scan_cell

        out: List[List[Span]] = []
        for t in texts:
            if not t:
                out.append([])
                continue
            _, audit = redact_text(t, scan_cell(t, ScanOptions()), [], "text", {}, minimum_confidence=min_confidence)
            out.append(union_spans(audit))
        return out

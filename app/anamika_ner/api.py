"""The public functions: load, spans, redact."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from . import livepolicy, modelstore
from .engine import Engine, SkaldEngine
from .types import LIVE, NerError, Policy, Span

_default: Optional[Engine] = None
_default_lock = threading.Lock()


def load(
    model_dir_or_blob_ref: str,
    expected_sha256: str,
    *,
    cache_dir=None,
    download: Optional[modelstore.Downloader] = None,
    engine_factory: Optional[Callable[[Path], Engine]] = None,
) -> Engine:
    """Verify the models against `expected_sha256` and return a ready engine.

    A local directory is verified in place. An https:// reference is a Blob
    folder: it is fetched into `cache_dir` (default ~/.cache/anamika-ner) and
    verified. Either way nothing is loaded unless every byte matches the pin.
    The result also becomes the default engine of the module-level spans() and
    redact(). `engine_factory` swaps the engine (tests use a fake).
    """
    global _default
    if not expected_sha256:
        raise NerError("expected_sha256 is required: models are always pinned")
    ref = str(model_dir_or_blob_ref)
    if ref.startswith(("https://", "http://")):
        cache = cache_dir or Path.home() / ".cache" / "anamika-ner"
        directory = modelstore.fetch_model(ref, cache, expected_sha256, download)
    else:
        directory = modelstore.verify_model_dir(ref, expected_sha256)
    engine = (engine_factory or SkaldEngine)(directory)
    with _default_lock:
        _default = engine
    return engine


def _engine(engine: Optional[Engine]) -> Engine:
    eng = engine or _default
    if eng is None:
        raise NerError("no engine loaded: call anamika_ner.load() first")
    return eng


def spans(texts: Sequence[str], *, min_confidence: float = 0.0, engine: Optional[Engine] = None) -> List[List[Span]]:
    """Spans for each text (batched inside the engine); order matches `texts`."""
    texts = list(texts)
    if not all(isinstance(t, str) for t in texts):
        raise NerError("texts must be strings")
    result = _engine(engine).detect(texts, min_confidence)
    if len(result) != len(texts):
        raise NerError("engine returned the wrong number of results")
    return result


def apply_policy(text: str, found: Sequence[Span], policy: Policy) -> str:
    """Replace the spans selected by `policy` in `text`; overlaps are merged first."""
    chosen = sorted(
        (s for s in found if s.confidence >= policy.min_confidence and (policy.labels is None or s.label in policy.labels)),
        key=lambda s: (s.start, s.end),
    )
    if policy.replacement == LIVE:
        return _apply_live(text, chosen, policy)
    merged: List[list] = []
    for s in chosen:
        if merged and s.start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], s.end)
        else:
            merged.append([s.start, s.end, s.label])
    out = text
    for start, end, label in reversed(merged):  # right to left keeps earlier offsets valid
        out = out[:start] + policy.replacement.replace("{label}", label) + out[end:]
    return out


def _apply_live(text: str, chosen: Sequence[Span], policy: Policy) -> str:
    """Live-app policy: overlapping/touching spans become one; a span covering the
    whole union lends its label (as skald-fta does), else the union is suppressed."""
    groups: List[list] = []  # [start, end, [spans]]
    for s in chosen:
        if groups and s.start <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], s.end)
            groups[-1][2].append(s)
        else:
            groups.append([s.start, s.end, [s]])
    out = text
    for start, end, members in reversed(groups):
        mixed = len({m.label for m in members}) > 1
        covering = [
            m for m in members
            if m.start <= start and m.end >= end and not (m.label in livepolicy.RETAINED_LABELS and mixed)
        ]
        if covering:
            rep = livepolicy.replacement_for(covering[0].label, text[start:end], policy.salt)
        else:
            rep = livepolicy.REDACTED
        out = out[:start] + rep + out[end:]
    return out


def redact(texts: Sequence[str], policy: Optional[Policy] = None, *, engine: Optional[Engine] = None) -> List[str]:
    """The texts with personal data replaced according to `policy`."""
    policy = policy or Policy()
    texts = list(texts)
    found = spans(texts, min_confidence=policy.min_confidence, engine=engine)
    return [apply_policy(t, f, policy) for t, f in zip(texts, found)]

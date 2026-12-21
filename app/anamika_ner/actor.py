"""Ray adapter: an actor that holds one engine and answers span/redact requests.

Not decorated with @ray.remote here so the module imports without Ray and the
class can be unit-tested directly. Start it with:

    Actor = ray.remote(NerActor)
    pool = [Actor.options(num_cpus=4).remote(model_dir, sha256) for _ in range(n)]
    ray.get(pool[0].spans.remote(texts))

Why an actor: the models cost seconds and hundreds of MB to load and are not
re-entrant, so each actor loads them once and serves batches one at a time.
Texts travel through Ray's object store inside the same job's pods (Ray TLS on)
and are never logged here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from . import api
from .types import Policy, Span


def span_to_dict(s: Span) -> Dict[str, Any]:
    return {"start": s.start, "end": s.end, "label": s.label, "source": s.source, "confidence": s.confidence}


class NerActor:
    def __init__(self, model_dir_or_blob_ref: str, expected_sha256: str, cache_dir: Optional[str] = None, engine_factory=None):
        self._engine = api.load(model_dir_or_blob_ref, expected_sha256, cache_dir=cache_dir, engine_factory=engine_factory)

    def ready(self) -> bool:
        """Lets the pipeline wait for model load before sending work."""
        return True

    def spans(self, texts: Sequence[str], min_confidence: float = 0.0) -> List[List[Dict[str, Any]]]:
        found = api.spans(texts, min_confidence=min_confidence, engine=self._engine)
        return [[span_to_dict(s) for s in per_text] for per_text in found]

    def redact(self, texts: Sequence[str], labels: Optional[Sequence[str]] = None,
               min_confidence: float = 0.0, replacement: str = "[{label}]",
               salt: Optional[bytes] = None) -> List[str]:
        policy = Policy(frozenset(labels) if labels is not None else None, min_confidence, replacement, salt)
        return api.redact(texts, policy, engine=self._engine)

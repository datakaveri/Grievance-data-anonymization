"""anamika_ner: the SKALD NER engine as a library for Spark and Ray workers.

    import anamika_ner
    anamika_ner.load("/models/ner", expected_sha256="...")   # verifies every file
    anamika_ner.spans(["Ramesh Kumar, 9876543210"])           # -> [[Span, Span]]
    anamika_ner.redact(texts, anamika_ner.Policy())

Inference makes no network calls and the library never logs input text.
Adapters: anamika_ner.actor.NerActor (Ray), anamika_ner.spark.ner_map_in_arrow.
"""

from . import bundlecontext
from .api import apply_policy, load, redact, spans
from .engine import Engine, RulesOnlyEngine, SkaldEngine
from .modelstore import build_manifest, fetch_model, verify_model_dir
from .types import LIVE, NerError, Policy, Span

__all__ = [
    "load", "spans", "redact", "apply_policy", "LIVE", "Span", "Policy", "NerError", "Engine",
    "SkaldEngine", "bundlecontext", "RulesOnlyEngine", "fetch_model", "verify_model_dir", "build_manifest",
]
__version__ = "0.1.0"

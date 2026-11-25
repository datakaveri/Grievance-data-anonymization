"""Spark adapter: a function for DataFrame.mapInArrow.

    fn = anamika_ner.spark.ner_map_in_arrow(model_dir, sha256, text_column="text",
                                            schema=df.schema)
    df.mapInArrow(fn, fn.output_schema)

Each executor process loads the engine once (module-level cache) and then
processes record batches. The output keeps every input column and adds
`ner_spans` (array of {start,end,label,source,confidence}) and, when a policy is
given, `redacted_<text_column>`. Pure pyarrow, so it is also usable on its own.
"""

from __future__ import annotations

from typing import Callable, Iterator, Optional

from . import api
from .types import Policy

_ENGINES: dict = {}


def _span_type():
    import pyarrow as pa

    return pa.list_(pa.struct([
        ("start", pa.int32()), ("end", pa.int32()), ("label", pa.string()),
        ("source", pa.string()), ("confidence", pa.float32()),
    ]))


def process_batch(batch, engine, text_column: str, policy: Optional[Policy] = None):
    """RecordBatch in, RecordBatch out with ner_spans (+ redacted text) appended. Nulls stay null/empty."""
    import pyarrow as pa

    texts = batch.column(text_column).to_pylist()
    clean = [t if isinstance(t, str) else "" for t in texts]
    found = api.spans(clean, min_confidence=policy.min_confidence if policy else 0.0, engine=engine)
    span_rows = [[{"start": s.start, "end": s.end, "label": s.label, "source": s.source,
                   "confidence": s.confidence} for s in per] for per in found]
    columns = list(batch.columns) + [pa.array(span_rows, type=_span_type())]
    names = list(batch.schema.names) + ["ner_spans"]
    if policy is not None:
        redacted = [None if not isinstance(t, str) else api.apply_policy(t, f, policy) for t, f in zip(texts, found)]
        columns.append(pa.array(redacted, type=pa.string()))
        names.append(f"redacted_{text_column}")
    return pa.RecordBatch.from_arrays(columns, names=names)


def ner_map_in_arrow(model_dir_or_blob_ref: str, expected_sha256: str, text_column: str,
                     policy: Optional[Policy] = None, engine_factory=None, cache_dir=None) -> Callable:
    def fn(batches: Iterator) -> Iterator:
        key = (model_dir_or_blob_ref, expected_sha256)
        if key not in _ENGINES:  # once per executor python worker
            _ENGINES[key] = api.load(model_dir_or_blob_ref, expected_sha256, cache_dir=cache_dir, engine_factory=engine_factory)
        engine = _ENGINES[key]
        for batch in batches:
            yield process_batch(batch, engine, text_column, policy)

    return fn

"""Plain data types shared by every part of the library."""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Optional


@dataclass(frozen=True)
class Span:
    """One region of an input text that holds personal data.

    start/end are character offsets into the text exactly as it was passed in
    (no normalisation happens first), so a caller can map a span straight back
    onto an OCR box, a DICOM tag value or a JSON string. Deliberately carries no
    copy of the text: a Span is safe to log, the text is not.
    """

    start: int
    end: int
    label: str
    source: str = ""
    confidence: float = 0.0


@dataclass(frozen=True)
class Policy:
    """What redact() does with the spans.

    labels          only these labels are redacted; None means every label
    min_confidence  detections below this are ignored
    replacement     what replaces a span; "{label}" is filled in, so the default
                    gives "[PERSON]". Use "" to delete, or "***" for a flat mask.
                    The sentinel LIVE ("live") instead applies the live app's
                    per-label policy (livepolicy.py) to each span's own text.
    salt            32-byte HMAC key for hashed labels in live mode; None
                    suppresses those labels to "*".
    """

    labels: Optional[FrozenSet[str]] = None
    min_confidence: float = 0.0
    replacement: str = "[{label}]"
    salt: Optional[bytes] = None


# Policy.replacement value selecting the live single app's per-label policy.
LIVE = "live"


class NerError(RuntimeError):
    """The engine or the model files failed. Never quotes input text."""

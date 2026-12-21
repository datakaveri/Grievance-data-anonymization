"""The live single app's per-label replacement policy, for the Ray path.

Ported from skald-fta-release/app/anonymizer/redaction.py (repo
~/Downloads/anamika-compute/skald-fta-release, skald-fta 1.5.0, commit ac8db2b):
POLICY_BY_LABEL, its mask helpers and the salted-hash branch of replacement_for.
The two MUST change together: tests/test_livepolicy.py compares them when the
skald-fta checkout is present.

One deliberate difference: the NER actors hold no salt. A label that skald-fta
hashes (anything not in POLICY_BY_LABEL) is therefore suppressed to "*" when no
salt is given. That is strictly safer than hashing with an invented salt, whose
tokens could not match the job's SKALD-hashed columns anyway. With a salt (32
bytes) the hash is exactly skald-fta's.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata
from typing import Callable, Dict, Optional, Tuple

REDACTED = "*"
# Labels whose policy keeps the text: never applied to a span that holds another type.
RETAINED_LABELS = frozenset({"Age"})


def _digits(value: str) -> str:
    return "".join(ch for ch in value if ch.isdigit())


def _mask_aadhaar(value: str) -> Tuple[str, str]:
    digits = _digits(value)
    return (f"XXXX XXXX {digits[-4:]}" if len(digits) == 12 else REDACTED, "partial_mask")


def _mask_pan(value: str) -> Tuple[str, str]:
    compact = value.strip().replace(" ", "")
    return (f"{compact[:5]}****{compact[-1]}" if len(compact) == 10 else REDACTED, "partial_mask")


def _mask_email(value: str) -> Tuple[str, str]:
    value = value.strip()
    if "@" not in value:
        return REDACTED, "suppress"
    local, domain = value.split("@", 1)
    masked = local[:2] + "*" * max(1, len(local) - 2) if len(local) > 2 else local[:1] + "*"
    return f"{masked}@{domain}", "domain_preserving_mask"


def _mask_account(value: str) -> Tuple[str, str]:
    digits = _digits(value)
    return ("*" * max(0, len(digits) - 4) + digits[-4:] if len(digits) >= 4 else REDACTED, "partial_mask")


def _tokenize_card(value: str) -> Tuple[str, str]:
    digits = _digits(value)
    return (f"XXXX-XXXX-XXXX-{digits[-4:]}" if len(digits) >= 16 else REDACTED, "tokenization")


def _generalize_date(value: str) -> Tuple[str, str]:
    year = next(iter(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", value)), "")
    return (f"XX-XX-{year}" if year else "XX-XX", "date_generalization")


def _mask_pincode(value: str) -> Tuple[str, str]:
    digits = _digits(value)
    return (digits[:3] + "XXX" if len(digits) >= 6 else REDACTED, "partial_mask")


def _suppress(value: str) -> Tuple[str, str]:
    return REDACTED, "suppress"


POLICY_BY_LABEL: Dict[str, Callable[[str], Tuple[str, str]]] = {
    "Age": lambda value: (value, "retained"),
    "Aadhaar": _mask_aadhaar,
    "PAN": _mask_pan,
    "Phone_Number": _suppress,
    "Police_Number": _suppress,
    "Email": _mask_email,
    "Bank_Account": _mask_account,
    "Credit_Card": _tokenize_card,
    "Date": _generalize_date,
    "Pincode": _mask_pincode,
    "PERSON": _suppress,
    "LOCATION": _suppress,
    "ORGANIZATION": _suppress,
}


def replacement_for(label: str, value: str, salt: Optional[bytes] = None) -> str:
    """The replacement text for one detected value under the live policy."""
    policy = POLICY_BY_LABEL.get(label)
    if policy is not None:
        return policy(value)[0]
    if salt is None:
        return REDACTED  # hash label, no salt held: suppress rather than hash unkeyed
    if label == "Complaint_ID":
        value = re.sub(r"\s+", "", value).upper()
    value = unicodedata.normalize("NFC", value.strip())
    return hmac.new(salt, value.encode(), hashlib.sha256).hexdigest()

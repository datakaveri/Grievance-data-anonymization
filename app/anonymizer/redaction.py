"""Step 4 — redaction: replace every detected value in a cell according to its type.

    redact_text(text, rule_hits, model_hits, column, salts, ...) -> (redacted text, audit entries)
    replacement_for(label, value, column, salts) -> (replacement, technique)

This module only applies policy; it detects nothing. The detections come from
scanner.scan_cell (step 2) and ner/index.py (step 3), wired up in pipeline.py.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import os
import re
import secrets
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Tuple

from .text import detect_language

# What a suppressed value becomes.
REDACTED = "*"

# Environment variables naming the hash salts. Never put a salt in a config or in
# the code: the repository is public, and with the salt a short value such as a
# complaint number can be re-hashed and matched.
#   ANON_HASH_SALTS_FILE  a SKALD key file: tabular_hash_salts.json (one salt per
#                         column; see SALT_OF_LABEL), nested_json_salt.json
#                         ({"hash_salt": ...}, one salt for the dataset) or
#                         fhir_bundle_salts.json ({"<FHIR path>": salt, ...}; see
#                         ColumnSalts — recognised by that file name)
#   ANON_HASH_SALT        one salt (64 hex characters) for every label and column
SALTS_FILE_ENV = "ANON_HASH_SALTS_FILE"
SALT_ENV = "ANON_HASH_SALT"

# The SKALD column salt each label hashes under, so a complaint number in a remark
# gets the same token as that complaint's regno column. Every other label shares
# the "free_text" salt, which the tabular salts file must hold.
SALT_OF_LABEL = {"Complaint_ID": "regno", "PPP_ID": "pppid", "Phone_Number": "mobile"}
FREE_TEXT_SALT = "free_text"
NESTED_SALT = "hash_salt"
# SKALD's FHIR key file: one salt per hashed column, the column being a FHIR path.
FHIR_SALTS_FILE_NAME = "fhir_bundle_salts.json"


class ColumnSalts(dict):
    """A salts file that maps columns (FHIR paths) to salts: SKALD's fhir_bundle_salts.json.

    A value is hashed under the salt of the column it came from, so an
    identifier quoted in a note gets the same token as the structured field
    SKALD hashed ("Patient.identifier[].value"). A key matches the column
    exactly (ignoring case) or as a SKALD path pattern ("**.identifier[].value").
    A column the file does not name uses its "free_text" salt if it has one;
    otherwise lookup() returns None and the caller falls back to
    ANON_HASH_SALT or a per-run random salt (_hash_key).
    """

    def lookup(self, column: str) -> Optional[str]:
        from .fhir.paths import pattern_matches  # local import: fhir/ is optional for the table job

        folded = column.casefold()
        for key, salt in self.items():
            if key.casefold() == folded:
                return salt
        for key, salt in self.items():
            if key != FREE_TEXT_SALT and pattern_matches(key, column):
                return salt
        return self.get(FREE_TEXT_SALT)


def replacement_for(label: str, value: str, column: str, salts: Dict[str, str]) -> Tuple[str, str]:
    """Return (replacement text, technique name) for one detected value.

    The label decides the policy (POLICY_BY_LABEL, exact label names):

      Age                    kept as is ("retained") — an age alone identifies no one
      Aadhaar                "XXXX XXXX 0124" (last 4 kept)            partial_mask
      PAN                    "ABCDE****F"                               partial_mask
      Phone_Number           "*"                                        suppress
      Police_Number          "*"                                        suppress
      Email                  "ra****@gmail.com" (domain kept)           domain_preserving_mask
      Bank_Account           "******0000" (last 4 kept)                 partial_mask
      Credit_Card            "XXXX-XXXX-XXXX-1111"                      tokenization
      Date                   "XX-XX-2025" (4-digit year kept), else      date_generalization
                             "XX-XX" ("25.03.26", "7-5-16")
      Pincode                "132XXX" (district digits kept)            partial_mask
      PERSON / LOCATION /
      ORGANIZATION           "*"                                        suppress
      any other label        HMAC-SHA256(salt, value), hex              salted_hash
                             (Voter ID, passport, DL, vehicle, IFSC, PPP ID,
                             reference and ID numbers, IP, UPI, GSTIN, ABHA...)

    Labels are matched exactly, not by substring: an earlier version tested
    substrings ("AGE", "PAN", "CARD", "ORG"...), so a new label such as
    "Company_ID" (contains PAN) or "Ration_Card" would silently have taken a
    partial mask meant for another type. A new label now falls to the hash,
    which reveals nothing, until it is given a policy here on purpose.

    The salted hash is SKALD 4's hashing_with_salt: HMAC-SHA256 keyed by the
    salt's 32 decoded bytes, over the value trimmed and in Unicode NFC, hex
    (datakaveri/k-anonymisation, SKALD/src/pipeline/preprocess/crypto.rs). The
    salt comes from, in order: ANON_HASH_SALTS_FILE (SKALD's own salt file, so a
    value hashes exactly as in SKALD's hashed column — see SALT_OF_LABEL);
    ANON_HASH_SALT (one salt for every column, table and run); else one random
    salt per column, generated once per run (stored in `salts`). A Complaint_ID
    is hashed in its standard form ("CMOFF/J/2025 /000111" as
    "CMOFF/J/2025/000111"), as written in the regno column.
    A value too short for its mask (e.g. an "Aadhaar" that is not 12 digits) is
    suppressed instead.
    """
    policy = POLICY_BY_LABEL.get(label)
    if policy is not None:
        return policy(value)
    if label == "Complaint_ID":
        value = re.sub(r"\s+", "", value).upper()
    key = _hash_key(label, column, salts)
    value = unicodedata.normalize("NFC", value.strip())
    return hmac.new(key, value.encode(), hashlib.sha256).hexdigest(), "salted_hash"


def _hash_key(label: str, column: str, salts: Dict[str, str]) -> bytes:
    shared = check_salts_file()
    if isinstance(shared, ColumnSalts):
        salt = shared.lookup(column) or os.environ.get(SALT_ENV, "").strip() or salts.setdefault(column, secrets.token_hex(32))
    elif shared is None:
        salt = os.environ.get(SALT_ENV, "").strip() or salts.setdefault(column, secrets.token_hex(32))
    elif NESTED_SALT in shared:
        salt = shared[NESTED_SALT]
    else:
        salt = shared[SALT_OF_LABEL.get(label, FREE_TEXT_SALT)]
    if not re.fullmatch(r"[0-9a-fA-F]{64}", salt):
        raise ValueError("a hash salt must be 64 hex characters (32 bytes), as SKALD writes them")
    return bytes.fromhex(salt)


def check_salts_file() -> Optional[Dict[str, str]]:
    """The salts in ANON_HASH_SALTS_FILE, or None when it is not set.

    Raises ValueError when the file cannot serve every label, so a job can stop
    before redacting anything (a cell that fails keeps its original text).
    """
    return _load_salts_file(os.environ.get(SALTS_FILE_ENV, "").strip())


@functools.lru_cache(maxsize=4)
def _load_salts_file(path: str) -> Optional[Dict[str, str]]:
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{SALTS_FILE_ENV}: cannot read the salts file ({exc.__class__.__name__})") from None
    salts = {k: v for k, v in data.items() if isinstance(v, str)} if isinstance(data, dict) else {}
    if os.path.basename(path) == FHIR_SALTS_FILE_NAME:
        # One salt per FHIR path; none is required, any present must be well formed.
        bad = [k for k, v in salts.items() if not re.fullmatch(r"[0-9a-fA-F]{64}", v)]
        if bad or not isinstance(data, dict) or len(salts) != len(data):
            raise ValueError(f"{SALTS_FILE_ENV}: {FHIR_SALTS_FILE_NAME} must map each FHIR path to 64 hex characters")
        return ColumnSalts(salts)
    needed = {NESTED_SALT} if NESTED_SALT in salts else {FREE_TEXT_SALT}
    if not needed <= set(salts):
        raise ValueError(f"{SALTS_FILE_ENV}: the salts file has no {sorted(needed - set(salts))[0]!r} salt")
    bad = [k for k, v in salts.items() if not re.fullmatch(r"[0-9a-fA-F]{64}", v)]
    if bad:
        raise ValueError(f"{SALTS_FILE_ENV}: salts must be 64 hex characters; not so for {sorted(bad)}")
    return salts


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


# Policy per detection label (rule labels from anonymizer/rules/, model labels
# from ner/inference.py). Labels not listed are hashed.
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
# Labels whose policy keeps the text: never applied to a span that holds another type.
RETAINED_LABELS = frozenset({"Age"})


def redact_text(
    text: str,
    rule_hits: List[Dict[str, Any]],
    model_hits: List[Dict[str, Any]],
    column: str,
    salts: Dict[str, str],
    minimum_confidence: float = 0.0,
    include_values: bool = False,
    spans_out: Optional[List[Tuple[int, int, str]]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Redact one cell. Returns (redacted text, audit entries in text order).

    `rule_hits` (scanner.scan_cell) and `model_hits` (ner/index.py) are
    detection dicts {start, end, label, source, confidence, value} with
    zero-based cell offsets. `column` picks the hash salt in `salts`.

    a. Both lists are pooled; anything below `minimum_confidence` is dropped
       (rule hits are always 1.0).
    b. Detections are sorted by position. Overlapping or touching ones become ONE
       replacement covering their union; _policy_hit() picks whose policy it uses.
    c. Replacements are applied right to left so earlier offsets stay valid.

    Each audit entry records label, source, language, technique, confidence and
    the replaced span; `models` when present; and, with include_values (debug
    only), the unredacted text — which is personal data.

    A detection may carry "salt_column": its value is then hashed under that
    column's salt instead of `column`'s (an identifier the FHIR job found in a
    bundle's structured fields hashes as that field does). `spans_out`, when
    given, receives (start, end, replacement) of every replaced span, in text
    order, for callers that map the replacements back into markup (FHIR XHTML).
    """
    if not isinstance(text, str) or not text:
        return text, []

    language = detect_language(text)
    # Priority = list position: rule hits in scanner order (specific rules before
    # broad ones, see rules/__init__.py), then model hits, most confident first.
    detections = [d for d in rule_hits if d["confidence"] >= minimum_confidence]
    detections.extend(
        sorted((hit for hit in model_hits if hit["confidence"] >= minimum_confidence), key=lambda h: -h["confidence"])
    )
    ranked = sorted(enumerate(detections), key=lambda item: (item[1]["start"], item[1]["end"]))
    if not ranked:
        return text, []

    # Group overlapping/touching detections into one span each.
    spans: List[Tuple[int, int, List[Tuple[int, Dict[str, Any]]]]] = []
    for rank, hit in ranked:
        start, end = hit["start"], hit["end"]
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end), spans[-1][2] + [(rank, hit)])
        else:
            spans.append((start, end, [(rank, hit)]))

    output = text
    audit: List[Dict[str, Any]] = []
    for start, end, span_hits in reversed(spans):
        winner = _policy_hit(span_hits, start, end)
        if winner is None:
            replacement, technique = REDACTED, "suppress"
        else:
            replacement, technique = replacement_for(
                winner["label"], text[start:end], winner.get("salt_column", column), salts
            )
        output = output[:start] + replacement + output[end:]
        if spans_out is not None:
            spans_out.insert(0, (start, end, replacement))
        for _, hit in span_hits:
            entry = {
                "label": hit["label"],
                "source": hit["source"],
                "language": language,
                "technique": technique,
                "confidence": hit["confidence"],
                "start_offset": start,
                "end_offset": end,
            }
            if "models" in hit:
                entry["models"] = hit["models"]
            if include_values:
                entry["detected_text"] = text[start:end]
            audit.append(entry)
    return output, list(reversed(audit))


def _policy_hit(
    span_hits: List[Tuple[int, Dict[str, Any]]], start: int, end: int
) -> Optional[Dict[str, Any]]:
    """The detection whose policy replaces the merged span [start, end), or None.

    Only a detection covering the WHOLE span may lend its policy, because a
    policy is applied to the whole span's text: a partial mask or a kept age
    would otherwise reveal what the other detections found. Among those, the
    highest priority (lowest rank) wins — so a reference number keeps its hash
    when the model also tags "CMOFF" inside "CMOFF/J/2026/001234", and an
    Aadhaar keeps its partial mask when the catch-all ID rule claims it too.
    "Retained" labels (Age) never win when another type is in the span.
    None means no detection covers the span (partial overlaps): suppress it all.
    """
    labels = {hit["label"] for _, hit in span_hits}
    covering = [
        (rank, hit)
        for rank, hit in span_hits
        if hit["start"] <= start and hit["end"] >= end
        and not (hit["label"] in RETAINED_LABELS and len(labels) > 1)
    ]
    return min(covering, key=lambda item: item[0])[1] if covering else None

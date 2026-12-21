"""Per-bundle context: personal data the bundle itself states, found again in its free text.

    context = collect(bundle)      the bundle's names, identifiers, phones, e-mails, addresses
    context.hits(text)             detections of those values in one free-text value

A bundle names its patient in Patient.name, their Aadhaar in
Patient.identifier[].value, their phone in telecom. When a note repeats them
("Ramesh Kumar called from 98765 43210"), they are personal data whether or not
the models or the regex rules see them — a name the models score below the
cutoff, a local identifier no rule knows. So the values are collected from the
structured fields and searched for in that bundle's free text only.

Same evidence gate as the review-fix rules (rules/haryana.py): only EXACT and
NORMALISED matches of a value the bundle actually holds, never a fuzzy guess.
  names          the whole name (HumanName.text, "given family", "family given")
                 and each given / family part of 3+ letters that is not a title
                 or a generic word ("Smt", "Kumari", "Patient", "Hospital" — the
                 list SKALD's propagation sweep uses); any case, any spacing,
                 whole words only ("Ram" is not found inside "Ramesh")
  identifiers    the value with or without its spaces, hyphens, dots and slashes
                 ("2345 6789 0124" = "234567890124" = "2345  6789  0124"),
                 4+ letters/digits, not glued to other letters/digits
  phones         the last 10 digits, with or without +91 / 0 and separators
  e-mails        exact, any case
  addresses      Address.text and each Address.line, as names; postalCode
  organisations  Organization.name and alias, as names (the whole name only)

Fields read (any resource of these types in the bundle, contained ones too):
  Patient, RelatedPerson, Practitioner, Person: name, identifier, telecom, address
  Patient.contact[]: name, telecom, address
  Organization: name, alias, identifier, telecom, address
"""

# Ported from skald-fta 1.5.0 commit ac8db2b (app/anonymizer/fhir/context.py, with `_NOT_A_NAME` from
# rules/haryana.py, `is_word_char` from text.py and `resources` from fhir/paths.py). The two must change
# together: a rule added there is needed here, or the Ray path leaks what the live app masks.
# Pure Python, no torch: the Ray head image imports this.

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

from .types import LIVE, Policy, Span

# rules/haryana.py: words that end a name (stop words, titles, address words), Latin and Devanagari.
_HINDI_FUNCTION_WORDS = frozenset({"हेतु", "हेतू", "बारे", "बाबत", "संबंध", "सम्बन्ध", "द्वारा"})
_NOT_A_NAME = frozenset(
    """to tak se ke ki ka ko ne me mein par aur va and the of in at on by for from with near no no.
    house ghar makan gher village vill vpo gaon gram gali ward street road rd sector colony nagar
    resident r/o district distt tehsil block city town po ps police station post office main
    sh shri sh. smt mr mrs ms late dr ex sahib saheb ji sir madam
    के की का को से ने में पर तक और व एवं तथा जी श्री श्रीमती स्वर्गीय निवासी गांव ग्राम गाँव मकान घर
    गली वार्ड जिला तहसील खंड पंचायत सड़क रोड पूर्व सरपंच पंच पटवारी साहब""".split()
) | _HINDI_FUNCTION_WORDS


def is_word_char(ch: str) -> bool:
    """text.py: a character inside a word in any script (letters, digits, Indic combining marks, ZWNJ/ZWJ)."""
    return ch.isalnum() or ch in "\u200c\u200d" or unicodedata.category(ch) in ("Mn", "Mc")


def resources(node: Any) -> Iterator[dict]:
    """fhir/paths.py: every resource object under `node` (the bundle itself, entries, contained resources)."""
    if isinstance(node, dict):
        if isinstance(node.get("resourceType"), str):
            yield node
        for value in node.values():
            yield from resources(value)
    elif isinstance(node, list):
        for item in node:
            yield from resources(item)

SOURCE = "Bundle context"

PEOPLE = ("Patient", "RelatedPerson", "Practitioner", "Person")

# Words that are never matched alone, even when they are part of a stated name.
# SKALD's fhir_bundle propagation sweep skips the same ones.
GENERIC_WORDS = frozenset(
    """smt kumari master unknown illegible patient hospital hospitals medical college centre center private
    limited government india general institute institution multispeciality multispecialty speciality specialty
    super heart clinic health nursing trust state nagar village block science authority scheme diagnostic
    diagnostics laboratory pathology eye kidney cancer mother child women womens and the""".split()
) | _NOT_A_NAME

MIN_PART_LENGTH = 3      # a single name part shorter than this is never matched alone
MIN_ID_LENGTH = 4        # identifiers shorter than this (letters + digits) are ignored
MIN_PHONE_DIGITS = 6

# Identifier systems / types that say what the identifier is, so it gets that
# label's policy (Aadhaar keeps its last 4 digits) instead of a hash.
_ID_LABELS = (
    (re.compile(r"aadhaar|aadhar|uidai", re.I), "Aadhaar"),
    (re.compile(r"abha|healthid|health-id|ndhm|abdm", re.I), "ABHA"),
    (re.compile(r"\bpan\b|incometax|income-tax", re.I), "PAN"),
)
ID_LABEL = "Bundle_Identifier"


@dataclass(frozen=True)
class Needle:
    """One value to look for: what it is, where it came from, how to find it."""

    label: str
    source_path: str              # e.g. "Patient.identifier[].value" — also its hash salt column
    pattern: "re.Pattern[str]"
    words: bool = True            # whole words only (names); identifiers use their own boundary


@dataclass
class BundleContext:
    needles: List[Needle] = field(default_factory=list)

    def hits(self, text: str) -> List[Dict[str, Any]]:
        """Rule-style detections of the bundle's own values in `text` (zero-based offsets)."""
        found: List[Dict[str, Any]] = []
        for needle in self.needles:
            for m in needle.pattern.finditer(text):
                start, end = m.span()
                if start == end:
                    continue
                if needle.words and (
                    (start > 0 and is_word_char(text[start - 1])) or (end < len(text) and is_word_char(text[end]))
                ):
                    continue
                found.append(
                    {
                        "start": start,
                        "end": end,
                        "label": needle.label,
                        "source": SOURCE,
                        "confidence": 1.0,
                        "value": text[start:end],
                        "salt_column": needle.source_path,
                    }
                )
        # A full name and its parts find the same words: keep the widest hit of a span.
        found.sort(key=lambda h: (h["start"], -h["end"]))
        kept: List[Dict[str, Any]] = []
        for hit in found:
            if kept and hit["end"] <= max(k["end"] for k in kept) and any(
                k["start"] <= hit["start"] and hit["end"] <= k["end"] for k in kept
            ):
                continue
            kept.append(hit)
        return kept

    def __len__(self) -> int:
        return len(self.needles)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _phrase_pattern(phrase: str) -> Optional["re.Pattern[str]"]:
    words = _norm(phrase).split()
    if not words:
        return None
    return re.compile(r"[\s.,]+".join(re.escape(w) for w in words), re.I)


def _strings(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str) and v.strip()]
    return []


class _Collector:
    def __init__(self) -> None:
        self.needles: List[Needle] = []
        self._seen: set = set()

    def add(self, label: str, source_path: str, key: str, pattern: Optional["re.Pattern[str]"], words: bool = True):
        if pattern is None or (label, key) in self._seen:
            return
        self._seen.add((label, key))
        self.needles.append(Needle(label, source_path, pattern, words))

    # ── names ─────────────────────────────────────────────────────────────
    def phrase(self, label: str, source_path: str, text: str) -> None:
        normal = _norm(text)
        if len(normal.replace(" ", "")) < MIN_PART_LENGTH:
            return
        self.add(label, source_path, normal.casefold(), _phrase_pattern(normal))

    def part(self, label: str, source_path: str, text: str) -> None:
        for word in _norm(text).replace(".", " ").split():
            if len(word) >= MIN_PART_LENGTH and word.casefold() not in GENERIC_WORDS:
                self.add(label, source_path, word.casefold(), _phrase_pattern(word))

    def human_name(self, label: str, base: str, name: Any) -> None:
        if not isinstance(name, dict):
            return
        given = _strings(name.get("given"))
        family = _strings(name.get("family"))
        for text in _strings(name.get("text")):
            self.phrase(label, f"{base}.text", text)
            self.part(label, f"{base}.text", text)
        if given or family:
            self.phrase(label, f"{base}.given[]", " ".join(given + family))
            self.phrase(label, f"{base}.family", " ".join(family + given))
        for text in given:
            self.phrase(label, f"{base}.given[]", text)
            self.part(label, f"{base}.given[]", text)
        for text in family:
            self.phrase(label, f"{base}.family", text)
            self.part(label, f"{base}.family", text)

    # ── identifiers, phones, e-mails, addresses ──────────────────────────
    def identifier(self, base: str, identifier: Any) -> None:
        if not isinstance(identifier, dict) or not isinstance(identifier.get("value"), str):
            return
        value = identifier["value"]
        compact = re.sub(r"[^0-9A-Za-z]", "", value)
        if len(compact) < MIN_ID_LENGTH:
            return
        label = next((lab for rx, lab in _ID_LABELS if rx.search(_identifier_hint(identifier))), ID_LABEL)
        # Each letter/digit of the compact form, with up to 3 separators between any two.
        body = r"[\s\-./]{0,3}".join(re.escape(ch) for ch in compact)
        pattern = re.compile(rf"(?<![0-9A-Za-z]){body}(?![0-9A-Za-z])", re.I)
        self.add(label, f"{base}.identifier[].value", compact.casefold(), pattern, words=False)

    def telecom(self, base: str, contact: Any) -> None:
        if not isinstance(contact, dict) or not isinstance(contact.get("value"), str):
            return
        value = contact["value"].strip()
        system = str(contact.get("system", "")).lower()
        if system == "email" or ("@" in value and system in ("", "other")):
            self.add("Email", f"{base}.telecom[].value", value.casefold(), re.compile(re.escape(value), re.I), words=False)
            return
        if system and system not in ("phone", "sms", "fax", "pager", "other"):
            return
        digits = re.sub(r"\D", "", value)
        if len(digits) < MIN_PHONE_DIGITS:
            return
        core = digits[-10:]
        body = r"[\s\-.()]{0,3}".join(core)
        prefix = r"(?:(?:\+\s?)?91[\s\-.()]{0,3}|0[\s\-]{0,2})?" if len(core) == 10 else ""
        pattern = re.compile(rf"(?<![0-9+]){prefix}{body}(?!\d)")
        self.add("Phone_Number", f"{base}.telecom[].value", core, pattern, words=False)

    def address(self, base: str, address: Any) -> None:
        if not isinstance(address, dict):
            return
        for text in _strings(address.get("text")):
            self.phrase("LOCATION", f"{base}.address[].text", text)
        for text in _strings(address.get("line")):
            self.phrase("LOCATION", f"{base}.address[].line[]", text)
        postal = address.get("postalCode")
        if isinstance(postal, str):
            digits = re.sub(r"\D", "", postal)
            if len(digits) == 6:
                pattern = re.compile(rf"(?<!\d){digits[:3]}\s?{digits[3:]}(?!\d)")
                self.add("Pincode", f"{base}.address[].postalCode", digits, pattern, words=False)


def collect(bundle: Any) -> BundleContext:
    """The personal data stated in the structured fields of `bundle`, as needles to search for."""
    c = _Collector()
    for resource in resources(bundle):
        rtype = resource.get("resourceType")
        if rtype in PEOPLE:
            for name in _as_list(resource.get("name")):
                c.human_name("PERSON", f"{rtype}.name[]", name)
            for contact in _as_list(resource.get("contact")):
                if isinstance(contact, dict):
                    c.human_name("PERSON", f"{rtype}.contact[].name", contact.get("name"))
                    for t in _as_list(contact.get("telecom")):
                        c.telecom(f"{rtype}.contact[]", t)
                    c.address(f"{rtype}.contact[]", contact.get("address"))
        elif rtype == "Organization":
            for text in _strings(resource.get("name")) + _strings(resource.get("alias")):
                c.phrase("ORGANIZATION", f"{rtype}.name", text)
        else:
            continue
        for identifier in _as_list(resource.get("identifier")):
            c.identifier(rtype, identifier)
        for t in _as_list(resource.get("telecom")):
            c.telecom(rtype, t)
        for a in _as_list(resource.get("address")):
            c.address(rtype, a)
    # Longer needles first: a full name wins over its parts in the audit order.
    c.needles.sort(key=lambda n: -len(n.pattern.pattern))
    return BundleContext(c.needles)


def _identifier_hint(identifier: Dict[str, Any]) -> str:
    """system, type.text and type.coding of an Identifier as one string, to guess what it is."""
    parts = [identifier.get("system")]
    kind = identifier.get("type")
    if isinstance(kind, dict):
        parts.append(kind.get("text"))
        for coding in kind.get("coding") or []:
            if isinstance(coding, dict):
                parts.extend((coding.get("system"), coding.get("code"), coding.get("display")))
    return " ".join(p for p in parts if isinstance(p, str))


def _as_list(value: Any) -> Iterable[Any]:
    if isinstance(value, list):
        return value
    return [] if value is None else [value]


def describe(context: BundleContext) -> Dict[str, int]:
    """How many needles of each label (for the log; never the values)."""
    counts: Dict[str, int] = {}
    for needle in context.needles:
        counts[needle.label] = counts.get(needle.label, 0) + 1
    return counts


def mask(texts: Sequence[str], context: Optional[BundleContext], salt: Optional[bytes] = None) -> List[str]:
    """`texts` with the bundle's own values replaced under the live per-label policy.

    Meant to run AFTER the NER pass, on the cleaned strings: what NER already replaced no longer
    matches, what it missed is found here. Hash labels (Bundle_Identifier) use `salt`, or are
    suppressed to "*" when it is None, exactly as the NER live mode does.
    """
    if not context:
        return list(texts)
    from .api import apply_policy  # lazy: api pulls the engine module

    policy = Policy(replacement=LIVE, salt=salt)
    out: List[str] = []
    for text in texts:
        hits = context.hits(text) if text else []
        if hits:
            spans = [Span(h["start"], h["end"], h["label"], h["source"], h["confidence"]) for h in hits]
            text = apply_policy(text, spans, policy)
        out.append(text)
    return out


__all__ = ["mask", "BundleContext", "Needle", "collect", "describe", "SOURCE", "ID_LABEL", "GENERIC_WORDS"]

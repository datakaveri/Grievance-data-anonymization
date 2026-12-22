"""Haryana-specific fixes, all in one place.

Everything here came from reviewing the anonymized output of the Haryana CM
Window / Jan Samvaad grievance export (config/grievance/, reviewer sheet
data/ner_issues/ner_issues.xlsx; "#NN" = issue number in that sheet). Rules that
help any Indian dataset were moved to rules/india.py; what remains here only
makes sense for Haryana data:

  1. PPP_ID                     — the Parivar Pehchan Patra (family ID) rule.
  2. REFERENCE_KEYWORDS         — record words used in Haryana land/plot records.
  3. NER_ALLOW_TERMS            — words the models mistake for names in this export,
                                  exempted by name (hardcoded, temporary).
  4. COMPLAINT_ID               — the Jan Samvaad / CM Window complaint number.
  5. NAME_CONTEXT_RULES         — SPECIFIC FIXES from the review of the 2026-11-02
                                  output: names the models miss, found by the
                                  words around them (S/o, posts, "Ke House").

Related Haryana settings that live in the dataset configs, not in code
(config/grievance/*.json):
  * ner_allow_terms — local terms that are never personal: ATR, Jan Samvaad, CM
    Window, Head Office, ZP, हरियाणा सरकार, Haryana Government, हरियाणा पुलिस.
  * ner_deny_terms  — names a reviewer confirmed the models miss. Real names, so
    they stay in config next to the data and out of the code.

Fixes prompted by this export but general enough to live elsewhere:
  * HTML-escaped text ("&#039;", #35) and legacy-font Hindi ("शिक्ष़्ाा", #33):
    anonymizer/cleanup.py.
  * Other slash-separated references ("DEV/2026-2027/101"): rules/india.py
    SLASH_REFERENCE.
"""

from __future__ import annotations

import re
from typing import Iterator, List, Optional, Tuple

from .base import NO_ALNUM_AFTER, NO_ALNUM_BEFORE, RegexRule
from .india import HINDI_FUNCTION_WORDS, NUM_MARKER

# ─────────────────────────────────────────────────────────────────────────────
# 1. Parivar Pehchan Patra (PPP) — Haryana's family ID
# ─────────────────────────────────────────────────────────────────────────────
# Every Haryana family has an 8-character PPP / Family ID ("6ABC1234",
# "GHIJ3456"). This rule finds it after its label, in English, Hindi and the
# misspellings seen in the data:
#   "PPP ID", "Family ID", "FAIMILY ID" (#36), "Parivar Pehchan Patra",
#   "परिवार पहचान पत्र" (#27), "फैमिली/फॅमिली/फेमिली आई.डी./आईडी" (#27, #37, #49).
# The value is 6-12 letters/digits and MUST contain a digit: the original rule
# was fully case-insensitive, so its value class matched any word and
# "This ppp id belongs to ..." hashed the word "belongs" (#32; "PPP detail" in
# #34 the same). With a digit required, any case is safe ("ppp id 6abc1234").
# Unlabelled PPP IDs are still hashed, as ID_Number, by india.CATCH_ALL_ID.
#   catches:  "परिवार पहचान पत्र 6ABC1234", "फॅमिली आई.डी. 2DEF2345",
#             "फॅमिली आई डी नंबर GHIJ3456", "FAIMILY ID 5KLM4567",
#             "फैमिली आई डी.न0 5NP56789", "Family ID (7QRS5678)"
#   ignores:  "PPP id belongs to", "PPP detail verification"
PPP_ID = RegexRule(
    "PPP_ID",
    re.compile(
        r"(?i:PPP(?:\s*ID)?|Fa(?:i|mi)?mily\s*I\.?\s?D|Parivar\s*Pehchan\s*Patra"
        r"|परिवार\s*पहचान\s*पत्र|(?:फैमिली|फॅमिली|फेमिली|फ़ैमिली)\s*(?:आई\.?\s*डी|आईडी))"
        rf"\.?(?:\s*{NUM_MARKER})?[\s:\-.()#]*"
        rf"((?=[A-Za-z0-9]*\d)[A-Za-z0-9]{{6,12}}){NO_ALNUM_AFTER}"
    ),
    group=1,
    source="Contextual Regex",
)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Haryana record words for the reference-number rule
# ─────────────────────────────────────────────────────────────────────────────
# Added to india.REFERENCE_KEYWORDS (weak labels: a "No." marker must follow).
#   "killa" / "किला" — killa number, the Haryana/Punjab land-parcel unit
#                      ("किला नं. 14"). As a plain Hindi word किला means "fort",
#                      which is harmless here because a marker must follow.
#   "DSS"            — HSVP plot category: "DSS No. 134, Sector 25, Panipat"
#                      (#39 — plot numbers identify a property, so they are hidden).
REFERENCE_KEYWORDS: Tuple[str, ...] = (r"killa", r"किला", r"DSS")
STRONG_REFERENCE_KEYWORDS: Tuple[str, ...] = ()

# ─────────────────────────────────────────────────────────────────────────────
# 3. Hardcoded NER exemptions (temporary)
# ─────────────────────────────────────────────────────────────────────────────
# Everyday words the models tag as names in this export that the general
# false-positive rules (ner/filters.py) deliberately do NOT clear, exempted by
# name until a general rule covers them. Matched like ner_allow_terms: the whole
# entity, ignoring case/spacing/spelling variants, in every dataset.
#   "Milk"            — LOCATION in "the said Milk Booth" (#4). The vocabulary
#                       rule never clears a LOCATION, because localities are often
#                       plain English ("Model Town", "Civil Lines").
#   "Mark"            — PERSON for the verb in "Complaint is Mark to CIA-3" (#17).
#                       The vocabulary rule never clears a capitalised PERSON,
#                       because Indian names are often English words ("Lucky").
#   "kindly undetake" — PERSON (#14); "undetake" is a typo no dictionary knows.
# Cost: a person or place called just "Mark" or "Milk" is no longer redacted.
# Remove an entry once a general rule handles it.
#   "mercy appeal"    — ORGANIZATION in "in connection with mercy appeal preferred
#                       by the applicant" (2026-12-11 sample): a service-appeal
#                       term in police complaints, never an organisation.
NER_ALLOW_TERMS: Tuple[str, ...] = ("Milk", "Mark", "kindly undetake", "mercy appeal")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Complaint number
# ─────────────────────────────────────────────────────────────────────────────
# The complaint's own registration number, the `regno` column of every table:
# "CMOFF/J/2026/001234", other series in the text ("CMOFF/N/2026/000222": the
# regno columns only hold /J/, an earlier version of this rule did too, and the
# /N/ numbers stayed visible). Remarks cite other complaints by it ("duplicate of
# CMOFF/J/2026/001234"). Hashed under its own label, Complaint_ID, which the
# grievance configs keep hashing while the general number rules are switched off
# (keep_rule_labels). The text is written loosely, so spaces around the slashes
# and a missing year are allowed; redaction hashes the standard form (no spaces,
# capitals), so "CMOFF/J/2025 /000111" hashes like the regno value
# "CMOFF/J/2025/000111". Before this rule the reference-number rule stopped at
# the space and hashed only "CMOFF/J/2025", leaving the number visible.
#   catches:  "CMOFF/J/2026/001234", "CMOFF/N/2026/000222", "CMOFF/J/2025 /000111",
#             "cmoff/j/000111"
COMPLAINT_ID = RegexRule(
    "Complaint_ID",
    re.compile(rf"{NO_ALNUM_BEFORE}(?i:CMOFF\s*/\s*[A-Z]{{1,2}}\s*/\s*(?:(?:19|20)\d{{2}}\s*/\s*)?\d{{3,7}}){NO_ALNUM_AFTER}"),
)

# ─────────────────────────────────────────────────────────────────────────────
# 5. SPECIFIC FIXES — names found by the words around them
# ─────────────────────────────────────────────────────────────────────────────
# Why: the review of the 2026-11-02 output (persons-only NER, "sheet line" =
# line in the output CSV, header = line 1) found names the models do not tag,
# almost always in a few fixed Hinglish / Hindi phrasings of this export:
#   review case     "Harpal Dev Singh S/o Jagat Singh"   -> "Jagat Singh" visible
#   review case     "Amarjeet Singh S/o Karam Singh"      -> "Karam Singh" visible
#   review case     "se Balwant S/o Daljit Singh"        -> "Balwant" visible
#                        "To Mohinder Foji Ke House"           -> "Mohinder Foji" visible
#   review case     "To Rampal House Tak"              -> "Rampal" visible
#   review case     "Case of Ex SI Kartar No. 12/HAP"      -> "Kartar" visible
#   review case     "ex-sarpanch हरिराम के मकान तक"        -> "हरिराम" visible
# They are specific fixes, not general NER: each looks for name-like words
# (capitalised Latin or Devanagari, not in _NOT_A_NAME) on one side of a fixed
# trigger and tags them PERSON. Cost: a capitalised non-name word in that slot is
# redacted too ("Inspector Wildlife" hides "Wildlife") — over-redaction, never
# a leak. Remove or narrow a rule if review shows it hides too much.

# Words that end a name: Hinglish and Hindi function words, address words, titles.
_NOT_A_NAME = frozenset(
    """to tak se ke ki ka ko ne me mein par aur va and the of in at on by for from with near no no.
    house ghar makan gher village vill vpo gaon gram gali ward street road rd sector colony nagar
    resident r/o district distt tehsil block city town po ps police station post office main
    sh shri sh. smt mr mrs ms late dr ex sahib saheb ji sir madam
    के की का को से ने में पर तक और व एवं तथा जी श्री श्रीमती स्वर्गीय निवासी गांव ग्राम गाँव मकान घर
    गली वार्ड जिला तहसील खंड पंचायत सड़क रोड पूर्व सरपंच पंच पटवारी साहब""".split()
) | HINDI_FUNCTION_WORDS

# Titles that may stand between a trigger and the name: "S/o Late Sh. Ram Lal".
_SKIP_BEFORE_NAME = frozenset("sh shri sh. smt mr mrs late dr श्री श्रीमती स्वर्गीय".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z.]*|[ऀ-ॿ]+")


def _name_like(word: str, capitalised: bool) -> bool:
    """A word that can be part of a name here: not a stop word; capitalised if asked."""
    if word.lower().rstrip(".") in _NOT_A_NAME or word.lower() in _NOT_A_NAME:
        return False
    if word[0].isascii():
        return word[0].isupper() or not capitalised
    return True  # Devanagari has no case


class NameNextToTriggerRule:
    """Tag up to `max_words` name-like words right after / before a trigger as PERSON.

    trigger      regex for the fixed phrase ("S/o", "Ex SI", "Ke House")
    side         "after" or "before" the trigger
    capitalised  Latin name words must start with a capital ("Rampal", not "road")
    """

    label = "PERSON"
    source = "Context rule"

    def __init__(self, trigger: "re.Pattern[str]", side: str, max_words: int, capitalised: bool):
        self.trigger, self.side, self.max_words, self.capitalised = trigger, side, max_words, capitalised

    def find(self, line: str) -> Iterator[Tuple[int, int]]:
        for m in self.trigger.finditer(line):
            span = self._after(line, m.end()) if self.side == "after" else self._before(line, m.start())
            if span:
                yield span

    def _after(self, line: str, pos: int) -> Optional[Tuple[int, int]]:
        words: List[re.Match] = []
        for w in _WORD.finditer(line, pos):
            if line[pos:w.start()].strip(" :-,."):  # punctuation or digits in between: stop
                break
            pos = w.end()
            if line[w.end():w.end() + 1] == "/":  # "r/o", "h/o": the next marker, not a name
                break
            if not words and w.group().lower() in _SKIP_BEFORE_NAME:
                continue
            if not _name_like(w.group(), self.capitalised) or len(words) == self.max_words:
                break
            words.append(w)
        return (words[0].start(), words[-1].end()) if words else None

    def _before(self, line: str, pos: int) -> Optional[Tuple[int, int]]:
        words: List[re.Match] = []
        for w in reversed(list(_WORD.finditer(line, 0, pos))):
            if line[w.end():pos].strip(" "):  # punctuation or digits in between: stop
                break
            pos = w.start()
            if not _name_like(w.group(), self.capitalised) or len(words) == self.max_words:
                break
            words.append(w)
        return (words[-1].start(), words[0].end()) if words else None


# Police belt number: the number a police employee is known by, written
# "<number>/<district>" — "512/Ambala", "108/AMB", "1043/hsr", "101 /पलवल",
# "12/HAP" (Haryana Armed Police). It identifies one officer as surely as a
# name, so it is blanked like a phone number ("*"), not hashed.
# The district part is a full Haryana district or police-district name (English
# or Hindi) or one of the short forms seen in the data (hardcoded: AMB, HSR,
# HAP, SPT; add others as review finds them). Any case; a space around "/" allowed.
#   catches:  "No. 512/Ambala", "(old No. 108/AMB)", "Si Rajbir 1043/hsr",
#             "न. 101 /पलवल", "Kartar No. 12/HAP.", "Raj Kumar No. 180/SPT"
#   ignores:  "page 12/30", "Ambala/Karnal", "Sector 12 Ambala", "12/Ambalavi"
_HARYANA_DISTRICTS_EN = (
    "Ambala|Bhiwani|Charkhi\\s?Dadri|Dadri|Faridabad|Fatehabad|Gurugram|Gurgaon|Hisar|Hissar"
    "|Jhajjar|Jind|Kaithal|Karnal|Kurukshetra|Mahendragarh|Narnaul|Nuh|Mewat|Palwal|Panchkula"
    "|Panipat|Rewari|Rohtak|Sirsa|Sonipat|Sonepat|Yamunanagar|Hansi|Dabwali"
)
_HARYANA_DISTRICTS_HI = (
    "अंबाला|अम्बाला|भिवानी|चरखी\\s?दादरी|दादरी|फरीदाबाद|फतेहाबाद|गुरुग्राम|गुड़गांव|गुडगांव|हिसार"
    "|झज्जर|जींद|जीन्द|कैथल|करनाल|कुरुक्षेत्र|महेंद्रगढ़|महेन्द्रगढ़|नारनौल|नूंह|मेवात|पलवल|पंचकूला"
    "|पानीपत|रेवाड़ी|रोहतक|सिरसा|सोनीपत|यमुनानगर|हांसी|डबवाली"
)
_POLICE_SHORT_FORMS = "AMB|HSR|HAP|SPT"
POLICE_NUMBER = RegexRule(
    "Police_Number",
    re.compile(
        r"(?<![\w/])\d{1,5}\s?/\s?"
        rf"(?:(?i:{_HARYANA_DISTRICTS_EN}|{_POLICE_SHORT_FORMS})(?![A-Za-z0-9])"
        rf"|(?:{_HARYANA_DISTRICTS_HI})(?![\u0900-\u097F]))"
    ),
)

# Belt number written after the word "belt" instead of as "<number>/<district>":
# "belt no. HC 4821", "Belt No: 512", "belt number 1043", "बेल्ट नंबर 101" (SDE FHIR
# work, 2026-12-22: both NER engines left these in released remarks of the
# synthetic FHIR set). A rank between the keyword and the number is skipped. Only
# the number is the value, so the sentence still reads "belt no. HC *".
# Suppressed like POLICE_NUMBER.
#   catches:  "belt no. HC 4821", "Belt No: 512", "belt number 1043", "buckle no 77",
#             "बेल्ट नंबर 101", "Belt No. ASI 2210"
#   ignores:  "seat belt", "belt 2 times daily", "conveyor belt no damage"
POLICE_BELT_KEYWORD = RegexRule(
    "Police_Number",
    re.compile(
        r"(?:(?<![A-Za-z])(?i:belt|buckle)\s*(?i:no\.?|number|num\.?|#)"
        r"|(?<![\u0900-\u097F])बेल्ट\s*(?:नं\.?|नंबर|संख्या))"
        r"\s*[:.\-]?\s*"
        r"(?:(?:E\.?A\.?S\.?I\.?|A\.?S\.?I\.?|E\.?H\.?C\.?|H\.?C\.?|S\.?I\.?|C\.?|(?i:const\.?|constable))\s*)?"
        r"(?P<num>\d{1,6})(?![\d/])"
    ),
    group="num",
    source="Contextual Regex",
)


# Relation markers: S/o, D/o, W/o, H/o, C/o (any case, "S.O.", "S /o"), "son of",
# Hindi पुत्र / पुत्री / पत्नी / पति. A name follows (up to 3 words, any case:
# after S/o a lowercase word is still a name) and usually precedes one (up to 3
# capitalised words: "Village Rampura Harpal Dev Singh S/o" -> "Surinder Pal
# Singh"). H/o is also used for "house of" ("h/o Kartar Singh") — a name either way.
_RELATION = re.compile(
    r"(?<![A-Za-z])(?:[SDWHCsdwhc]\s?[/.]\s?[Oo]\.?|(?i:son|daughter|wife|husband|care)\s+of)(?![A-Za-z])"
    r"|(?<![ऀ-ॿ])(?:पुत्र|पुत्री|सुपुत्र|सुपुत्री|पत्नी|पति)(?![ऀ-ॿ])"
)
NAME_AFTER_RELATION = NameNextToTriggerRule(_RELATION, "after", 3, capitalised=False)
NAME_BEFORE_RELATION = NameNextToTriggerRule(_RELATION, "before", 3, capitalised=True)

# Posts usually written before a person's name: police ranks (SI, "Si", ASI, HC, EHC,
# and the exempted rank EASI: "EASI Harpreet No. ...", 2026-12-11 sample. Not ESI:
# in this data it is mostly Employees' State Insurance ("ESI विभाग", "ESI hospital");
# with or without dots: "H.C. संदीप कुमार", archive_grievances line 7; Const., Inspector), village offices (Sarpanch, Panch, Patwari, Numberdar,
# Gram Sachiv) and their Hindi forms, optionally "Ex"/"पूर्व". Up to 2 words.
# Posts written with a PLACE ("SHO PS Sadar", "BDPO Morni") are not here; the
# configs' official_post_terms cover those.
_POST_BEFORE_NAME = re.compile(
    r"(?<![A-Za-z])(?:(?i:ex)[-\s]?)?(?:E\.?A\.?S\.?I\.?|S\.?I\.?|Si\.?|A\.?S\.?I\.?|H\.?C\.?|E\.?H\.?C\.?|(?i:const\.?|constable|inspector|insp\.|sarpanch|panch|"
    r"patwari|numberdar|lambardar|gram\s+sachiv))(?![A-Za-z])"
    r"|(?<![ऀ-ॿ])(?:पूर्व\s+)?(?:सरपंच|पंच|पटवारी|ग्राम\s+सचिव|हवलदार|सिपाही|मुख्य\s+सिपाही|"
    r"उप\s+निरीक्षक|सहायक\s+उप\s+निरीक्षक|निरीक्षक|नंबरदार|नम्बरदार|लंबरदार)(?![ऀ-ॿ])"
)
NAME_AFTER_POST = NameNextToTriggerRule(_POST_BEFORE_NAME, "after", 2, capitalised=True)

# "<name> Ke House / Ke Ghar / House" and Hindi "<name> के घर / के मकान": road
# and drain works are described house to house ("Mohan Singh Ke House To
# Rampal House Tak"). Up to 2 capitalised words before the phrase.
_HOUSE_OF = re.compile(
    r"\s+(?:(?i:ke|ki)\s+)?(?i:house|ghar|makan|gher)(?![A-Za-z])"
    r"|\s+के\s+(?:घर|मकान)(?![ऀ-ॿ])"
)
NAME_BEFORE_HOUSE = NameNextToTriggerRule(_HOUSE_OF, "before", 2, capitalised=True)

NAME_CONTEXT_RULES = (NAME_AFTER_RELATION, NAME_BEFORE_RELATION, NAME_AFTER_POST, NAME_BEFORE_HOUSE)

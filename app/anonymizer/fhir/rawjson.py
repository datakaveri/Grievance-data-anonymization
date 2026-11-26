"""Edit string values of a JSON document in place, leaving every other byte as it was.

    string_spans(text) -> {location: (start, end)}   where each string literal sits
    replace_strings(text, {location: new value}) -> new text

Re-serialising a bundle with json.dumps would change what the FHIR job never
touched: indentation, key spacing, "\\u00e9" escapes, and decimals — FHIR
decimals keep their precision ("1.50" is not "1.5"), which Python's float
round trip loses. So the job rewrites only the literals of the leaves it
changed; coded fields and paths not configured stay byte-identical.
"""

from __future__ import annotations

import json
from json.decoder import scanstring
from typing import Dict, Tuple

from .paths import Location

_WS = " \t\n\r"
_scan_once = json.scanner.make_scanner(json.JSONDecoder())


def string_spans(text: str) -> Dict[Location, Tuple[int, int]]:
    """(start, end) of the literal (quotes included) of every string VALUE, by location.

    `text` must be valid JSON (parse it with json.loads first). Object keys are
    not values and are not listed.
    """
    spans: Dict[Location, Tuple[int, int]] = {}
    end = _value(text, _skip(text, 0), (), spans)
    if text[_skip(text, end):].strip():
        raise ValueError("trailing data after the JSON document")
    return spans


def _skip(text: str, i: int) -> int:
    while i < len(text) and text[i] in _WS:
        i += 1
    return i


def _expect(text: str, i: int, char: str) -> None:
    if i >= len(text) or text[i] != char:
        raise ValueError(f"expected {char!r} at offset {i}")


def _value(text: str, i: int, location: Location, spans: Dict[Location, Tuple[int, int]]) -> int:
    ch = text[i]
    if ch == '"':
        _, end = scanstring(text, i + 1)
        spans[location] = (i, end)
        return end
    if ch == "{":
        i = _skip(text, i + 1)
        if text[i] == "}":
            return i + 1
        while True:
            key, i = scanstring(text, i + 1)
            i = _skip(text, i)
            _expect(text, i, ":")
            i = _value(text, _skip(text, i + 1), location + (key,), spans)
            i = _skip(text, i)
            if text[i] == "}":
                return i + 1
            _expect(text, i, ",")
            i = _skip(text, i + 1)
    if ch == "[":
        i = _skip(text, i + 1)
        if text[i] == "]":
            return i + 1
        index = 0
        while True:
            i = _value(text, i, location + (index,), spans)
            i = _skip(text, i)
            if text[i] == "]":
                return i + 1
            _expect(text, i, ",")
            i = _skip(text, i + 1)
            index += 1
    _, end = _scan_once(text, i)  # number, true, false, null
    return end


def replace_strings(text: str, new_values: Dict[Location, str]) -> str:
    """`text` with the string literal at each location replaced by its new value.

    A literal that was written with \\u escapes only (pure ASCII) keeps that
    style; otherwise characters are written as they are.
    """
    if not new_values:
        return text
    spans = string_spans(text)
    missing = [loc for loc in new_values if loc not in spans]
    if missing:
        raise KeyError(f"no string value at {missing[0]!r}")
    out = text
    for location in sorted(new_values, key=lambda loc: spans[loc][0], reverse=True):
        start, end = spans[location]
        original = text[start:end]
        value = new_values[location]
        ascii_only = original.isascii() and "\\u" in original
        out = out[:start] + json.dumps(value, ensure_ascii=ascii_only) + out[end:]
    return out

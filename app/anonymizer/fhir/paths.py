"""FHIR path patterns, matched the way SKALD's fhir_bundle flow matches them.

    pattern_matches("Condition.note[].text", "Condition.note[].text") -> True
    iter_string_leaves(bundle) -> Leaf per string value, with its resource-relative path

A leaf's path starts at the resourceType of the resource holding it and
restarts at every nested resource (Bundle.entry[].resource, contained[]), so
the note of a Condition inside a Bundle is "Condition.note[].text", never
"Bundle.entry[].resource.note[].text". In a pattern:

  Name     one field, case-insensitive ("condition.NOTE.text" works too)
  []       marks an array ("note[]"); optional when matching — "note" matches the
           array "note[]" as well, so a pattern cannot miss a leaf over a bracket
  *        exactly one field, any name
  **       any number of fields, including none ("**.text.div": every narrative)

Examples: "Condition.note[].text", "DiagnosticReport.conclusion",
"Composition.section[].text.div", "**.text.div", "Observation.note[].text".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterator, List, Sequence, Tuple, Union

# A location inside the parsed JSON: the keys and list indices from the root.
Location = Tuple[Union[str, int], ...]

_SEGMENT = re.compile(r"\*\*|\*|[A-Za-z_][A-Za-z0-9_\-]*(?:\[\])?")


class PathPatternError(ValueError):
    """A pattern that is not a dotted list of field names, *, ** and []."""


@lru_cache(maxsize=1024)
def compile_pattern(pattern: str) -> Tuple[str, ...]:
    """Split a pattern into lower-case segments without brackets; PathPatternError if malformed."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise PathPatternError("a FHIR path pattern must be a non-empty string")
    segments = pattern.strip().split(".")
    for segment in segments:
        if not _SEGMENT.fullmatch(segment):
            raise PathPatternError(
                f"FHIR path pattern {pattern!r}: {segment!r} is not a field name, '*', '**' or 'name[]'"
            )
    return tuple(_bare(segment) for segment in segments)


def _bare(segment: str) -> str:
    return segment[:-2].lower() if segment.endswith("[]") else segment.lower()


def _match(pattern: Sequence[str], path: Sequence[str]) -> bool:
    """Glob match of segments: ** = any run of segments (also none), * = one segment."""
    # Iterative two-pointer match with backtracking to the last ** (like fnmatch's *).
    p = s = 0
    star_p, star_s = -1, 0
    while s < len(path):
        if p < len(pattern) and pattern[p] == "**":
            star_p, star_s = p, s
            p += 1
        elif p < len(pattern) and (pattern[p] == "*" or pattern[p] == path[s]):
            p += 1
            s += 1
        elif star_p >= 0:
            star_s += 1
            s = star_s
            p = star_p + 1
        else:
            return False
    while p < len(pattern) and pattern[p] == "**":
        p += 1
    return p == len(pattern)


def pattern_matches(pattern: str, path: str) -> bool:
    """True when the resource-relative `path` ("Condition.note[].text") matches `pattern`.

    A malformed pattern matches nothing (validate patterns with compile_pattern).
    """
    try:
        compiled = compile_pattern(pattern)
    except PathPatternError:
        return False
    return _match(compiled, tuple(_bare(segment) for segment in path.split(".")))


@dataclass(frozen=True)
class Leaf:
    """One string value of a bundle.

    location        keys / indices from the bundle root, e.g. ("entry", 3, "resource", "note", 0, "text")
    path            resource-relative path with array markers: "Condition.note[].text"
    indexed_path    the same with indices, for the audit: "Condition.note[0].text"
    resource_type   "Condition"
    resource_id     the resource's id, when it has one
    value           the string
    """

    location: Location
    path: str
    indexed_path: str
    resource_type: str
    resource_id: str
    value: str

    @property
    def json_path(self) -> str:
        """The location as a JSONPath from the bundle root: "$.entry[3].resource.note[0].text"."""
        out = "$"
        for step in self.location:
            out += f"[{step}]" if isinstance(step, int) else f".{step}"
        return out

    @property
    def segments(self) -> Tuple[str, ...]:
        return tuple(_bare(segment) for segment in self.path.split("."))


def iter_string_leaves(node: Any) -> Iterator[Leaf]:
    """Every string value under `node` (normally a Bundle), with its FHIR path.

    Anything that is not a resource at the top is walked as if it were one of
    unknown type ("?"), so a pattern starting with ** still applies.
    """
    yield from _walk(node, (), "?", "", ["?"], ["?"])


def _walk(node: Any, location: Location, rtype: str, rid: str, path: List[str], indexed: List[str]) -> Iterator[Leaf]:
    if isinstance(node, dict):
        if isinstance(node.get("resourceType"), str) and node["resourceType"]:
            rtype = node["resourceType"]
            rid = node["id"] if isinstance(node.get("id"), str) else ""
            path, indexed = [rtype], [rtype]
        for key, value in node.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, list):
                for i, item in enumerate(value):
                    yield from _walk_value(item, location + (key, i), rtype, rid, path + [f"{key}[]"], indexed + [f"{key}[{i}]"])
            else:
                yield from _walk_value(value, location + (key,), rtype, rid, path + [key], indexed + [key])


def _walk_value(value: Any, location: Location, rtype: str, rid: str, path: List[str], indexed: List[str]) -> Iterator[Leaf]:
    if isinstance(value, str):
        yield Leaf(location, ".".join(path), ".".join(indexed), rtype, rid, value)
    elif isinstance(value, dict):
        yield from _walk(value, location, rtype, rid, path, indexed)
    elif isinstance(value, list):  # a list inside a list: not FHIR, but walk it rather than skip it
        for i, item in enumerate(value):
            yield from _walk_value(item, location + (i,), rtype, rid, path[:-1] + [path[-1] + "[]"], indexed + [f"[{i}]"])


def resources(node: Any) -> Iterator[dict]:
    """Every resource object under `node` (the bundle itself, entries, contained resources)."""
    if isinstance(node, dict):
        if isinstance(node.get("resourceType"), str):
            yield node
        for value in node.values():
            yield from resources(value)
    elif isinstance(node, list):
        for item in node:
            yield from resources(item)

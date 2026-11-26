"""FHIR narrative (Narrative.div, XHTML): redact the text, never the markup.

    narrative = parse(div)                 None when the div is not well-formed XML
    narrative.text                         the text nodes joined, for detection
    rewrite(narrative, spans) -> div       the same markup, redacted text nodes
    is_valid_div(div)                      well-formed XML with a <div> root
    PLACEHOLDER_DIV                        what an unusable narrative becomes

Detection runs over `narrative.text`: the text nodes in document order, with a
newline wherever a block element (p, td, li, br, ...) separates two of them and
nothing between inline ones, so "<b>Ram</b>esh" reads as "Ramesh" and a name
split across inline tags is still found. The replacements (start, end,
replacement) on that text are mapped back onto the text nodes: the first node a
span touches gets the replacement, the rest of the span is removed from the
others. Only the bytes of changed text nodes are rewritten (escaped), so tags,
attributes and the xmlns declaration stay exactly as they were.

Comments are removed from every narrative processed: their text is not
displayed, but it is released, and the models never see it. Attribute values
(title, alt) are left as they are: only text nodes are scanned.

A FHIR validator and SKALD both reject a malformed div, so whatever comes out
is re-parsed (is_valid_div). A narrative that cannot be parsed at all, even
after HTML entities such as &nbsp; are turned into character references, is
replaced by PLACEHOLDER_DIV rather than passed through unscanned.
"""

from __future__ import annotations

import html.entities
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from xml.parsers import expat

XHTML_NS = "http://www.w3.org/1999/xhtml"
PLACEHOLDER_DIV = f'<div xmlns="{XHTML_NS}"><p>[narrative withheld]</p></div>'

# Elements that break the text flow: a newline goes between text on either side.
_BLOCK = frozenset(
    "address article aside blockquote br caption dd div dl dt figcaption figure footer h1 h2 h3 h4 h5 h6 "
    "header hr li ol p pre section table tbody td tfoot th thead tr ul img".split()
)

_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9]*);")
_XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}


@dataclass
class _Run:
    """One text node: its UTF-8 byte range in the div and its decoded text."""

    start: int
    end: int = -1
    text: str = ""
    break_before: bool = False  # a block element separates it from the previous node
    offset: int = 0             # where the text starts in Narrative.text


@dataclass
class Narrative:
    source: str                     # the div as parsed (HTML entities already turned into references)
    text: str                       # text nodes joined, for detection
    runs: List[_Run] = field(default_factory=list)
    comments: List[Tuple[int, int]] = field(default_factory=list)  # byte ranges


def _to_char_refs(div: str) -> str:
    """Replace HTML-only named entities (&nbsp;) by numeric references XML understands."""

    def ref(m: "re.Match[str]") -> str:
        name = m.group(1)
        if name in _XML_ENTITIES or name not in html.entities.name2codepoint:
            return m.group(0)
        return f"&#{html.entities.name2codepoint[name]};"

    return _ENTITY.sub(ref, div)


def parse(div: str) -> Optional[Narrative]:
    """Parse a narrative div; None when it is not well-formed (even after entity repair)."""
    narrative = _parse(div)
    if narrative is None:
        repaired = _to_char_refs(div)
        if repaired != div:
            narrative = _parse(repaired)
    return narrative


def _local(name: str) -> str:
    return name.rsplit(" ", 1)[-1].lower()


def _parse(source: str) -> Optional[Narrative]:
    """Text nodes and comments of `source` with byte ranges; None unless well-formed with a div root.

    Every expat event reports where it starts (CurrentByteIndex), and events
    are contiguous, so a text node runs from its first character event to the
    next event of any other kind, and a comment likewise.
    """
    data = source.encode("utf-8")
    parser = expat.ParserCreate(namespace_separator=" ")
    runs: List[_Run] = []
    comments: List[Tuple[int, int]] = []
    open_run: List[_Run] = []          # the text node being read (0 or 1 item)
    open_comment: List[int] = []       # start of the comment just read (0 or 1 item)
    in_cdata = [False]
    pending_break = [False]
    root: List[str] = []

    def close_open(at: int) -> None:
        if open_comment:
            comments.append((open_comment.pop(), at))
        if open_run and not in_cdata[0]:
            run = open_run.pop()
            run.end = at
            runs.append(run)

    def new_run(at: int) -> None:
        open_run.append(_Run(at, break_before=pending_break[0]))
        pending_break[0] = False

    def start(name, _attrs):
        close_open(parser.CurrentByteIndex)
        if not root:
            root.append(name)
        if _local(name) in _BLOCK:
            pending_break[0] = True

    def end(name):
        close_open(parser.CurrentByteIndex)
        if _local(name) in _BLOCK:
            pending_break[0] = True

    def chars(text):
        if not open_run:
            close_open(parser.CurrentByteIndex)
            new_run(parser.CurrentByteIndex)
        open_run[0].text += text

    def comment(_text):
        close_open(parser.CurrentByteIndex)
        open_comment.append(parser.CurrentByteIndex)

    def start_cdata():
        close_open(parser.CurrentByteIndex)
        new_run(parser.CurrentByteIndex)
        in_cdata[0] = True

    def end_cdata():
        # A CDATA section is rewritten whole, markers included, as escaped text.
        in_cdata[0] = False
        close_open(parser.CurrentByteIndex + len("]]>"))

    def other(*_args):
        close_open(parser.CurrentByteIndex)

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = chars
    parser.CommentHandler = comment
    parser.StartCdataSectionHandler = start_cdata
    parser.EndCdataSectionHandler = end_cdata
    parser.ProcessingInstructionHandler = other
    try:
        parser.Parse(data, True)
    except expat.ExpatError:
        return None
    close_open(len(data))
    if not root or _local(root[0]) != "div":
        return None

    # Join the text nodes; a newline where a block element came between two.
    text = ""
    for run in runs:
        if run.break_before and text:
            text += "\n"
        run.offset = len(text)
        text += run.text
    return Narrative(source, text, runs, comments)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rewrite(narrative: Narrative, spans: List[Tuple[int, int, str]]) -> str:
    """The div with each (start, end, replacement) of narrative.text applied to its text nodes.

    The first text node a span overlaps gets the replacement; the span's part
    of any later node is removed. Comments are dropped. Returns the source
    unchanged when there is nothing to do.
    """
    if not spans and not narrative.comments:
        return narrative.source
    pieces: dict = {}
    for start, end, replacement in spans:
        placed = False
        for index, run in enumerate(narrative.runs):
            lo = max(start, run.offset)
            hi = min(end, run.offset + len(run.text))
            if lo < hi:
                pieces.setdefault(index, []).append((lo - run.offset, hi - run.offset, "" if placed else replacement))
                placed = True
    data = narrative.source.encode("utf-8")
    edits: List[Tuple[int, int, bytes]] = [(start, end, b"") for start, end in narrative.comments]
    for index, run_pieces in pieces.items():
        run = narrative.runs[index]
        new = run.text
        for lo, hi, piece in sorted(run_pieces, reverse=True):
            new = new[:lo] + piece + new[hi:]
        edits.append((run.start, run.end, _escape(new).encode("utf-8")))
    for start, end, payload in sorted(edits, reverse=True):
        data = data[:start] + payload + data[end:]
    return data.decode("utf-8")


def is_valid_div(div: str) -> bool:
    """Well-formed XML whose root is a div with some non-whitespace text or an image (FHIR txt-2)."""
    narrative = _parse(div)
    if narrative is None:
        return False
    return bool(narrative.text.strip()) or "<img" in div

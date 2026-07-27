"""Extract statute metadata (act name, section markers) from raw bare-act text.

Used during ingest so that each Chunk row carries act_name + section_number,
enabling deterministic section lookups by the agent (bypassing vector search).

All extraction is best-effort: if patterns don't match, the chunk just stays
unlabeled and falls back to vector retrieval.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ── Act-name inference ────────────────────────────────────────────────────────

# Matches headers like:
#   "THE INDIAN CONTRACT ACT, 1872"
#   "THE NEGOTIABLE INSTRUMENTS ACT, 1881"
#   "THE BHARATIYA NYAYA SANHITA, 2023"
#   "THE INDIAN PENAL CODE, 1860"
_ACT_HEADER_PATTERN = re.compile(
    r"\bTHE\s+([A-Z][A-Z'\s,&\-]{3,120}?\s+(?:ACT|CODE|SANHITA|SAMHITA|ADHINIYAM))"
    r"(?:,?\s*(\d{4}))?",
    re.IGNORECASE,
)

# A few well-known short titles people use in queries — we map filename hints
# to a canonical act name when the header scan fails.
_FILENAME_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"indian[_\s\-]+contract", re.I), "Indian Contract Act, 1872"),
    (re.compile(r"negotiable[_\s\-]+instrument", re.I), "Negotiable Instruments Act, 1881"),
    (re.compile(r"indian[_\s\-]+penal[_\s\-]+code|\bipc\b", re.I), "Indian Penal Code, 1860"),
    (re.compile(r"crpc|criminal[_\s\-]+procedure", re.I), "Code of Criminal Procedure, 1973"),
    (re.compile(r"evidence[_\s\-]+act", re.I), "Indian Evidence Act, 1872"),
    (re.compile(r"bharatiya[_\s\-]+nyaya[_\s\-]+sanhita|\bbns\b", re.I), "Bharatiya Nyaya Sanhita, 2023"),
    (re.compile(r"bharatiya[_\s\-]+nagarik[_\s\-]+suraksha|\bbnss\b", re.I), "Bharatiya Nagarik Suraksha Sanhita, 2023"),
    (re.compile(r"bharatiya[_\s\-]+sakshya|\bbsa\b", re.I), "Bharatiya Sakshya Adhiniyam, 2023"),
    (re.compile(r"specific[_\s\-]+relief", re.I), "Specific Relief Act, 1963"),
    (re.compile(r"transfer[_\s\-]+of[_\s\-]+property", re.I), "Transfer of Property Act, 1882"),
    (re.compile(r"companies[_\s\-]+act", re.I), "Companies Act, 2013"),
    (re.compile(r"consumer[_\s\-]+protection", re.I), "Consumer Protection Act, 2019"),
    (re.compile(r"information[_\s\-]+technology|\bit[_\s\-]+act", re.I), "Information Technology Act, 2000"),
]


def _titlecase_act(raw: str, year: str | None) -> str:
    """'INDIAN CONTRACT ACT' + '1872' → 'Indian Contract Act, 1872'."""
    parts = []
    for word in raw.split():
        if word.upper() in {"OF", "AND", "THE", "FOR"}:
            parts.append(word.lower())
        else:
            parts.append(word.capitalize())
    cleaned = " ".join(parts).strip(" ,")
    if parts:
        parts[0] = parts[0].capitalize()
        cleaned = " ".join(parts).strip(" ,")
    if year:
        return f"{cleaned}, {year}"
    return cleaned


def infer_act_name(document_title: str, first_pages_text: str) -> str | None:
    """Best-effort guess at the canonical act name for a document.

    Strategy:
      1. Scan the first few pages of text for a 'THE ... ACT/CODE/SANHITA, YYYY' header.
      2. Fall back to filename-based hints (Indian Contract Act, NI Act, IPC, BNS, ...).
      3. Return None if nothing matches — caller leaves act_name NULL on chunks.
    """
    for m in _ACT_HEADER_PATTERN.finditer(first_pages_text[:8000]):
        name = m.group(1).strip()
        year = m.group(2)
        # Filter out spurious matches like phrases that mention 'an Act' lowercase.
        if name.isupper() or sum(1 for c in name if c.isupper()) / max(len(name), 1) > 0.6:
            inferred = _titlecase_act(name, year)
            logger.info("infer_act_name: header match → '%s'", inferred)
            return inferred

    for pattern, canonical in _FILENAME_HINTS:
        if pattern.search(document_title):
            logger.info("infer_act_name: filename hint → '%s'", canonical)
            return canonical

    logger.info("infer_act_name: no match for title='%s'", document_title[:80])
    return None


# ── Section extraction ────────────────────────────────────────────────────────

# Indian bare-act sections are typically formatted as a line beginning with:
#   <number>[A-Z]?. <Title>.—<body>           (em-dash variant, most common)
#   <number>[A-Z]?. <Title>.                  (period only)
# Examples that should match:
#   "138. Dishonour of cheque for insufficiency, etc., of funds in the account.—"
#   "73A. Special provision for ..."
#   "2. Definitions.—In this Act, unless ..."
# Examples that should NOT match (filter step below handles these):
#   "1972"            (year on its own line)
#   "5. it is ..."    (lowercase start)
_SECTION_PATTERN = re.compile(
    r"(?m)^[ \t]*"                         # line start (allow indent)
    r"(?P<num>\d{1,4}[A-Z]{0,3})"          # section number, optional letter suffix (e.g. 138A, 376AB)
    r"\.\s+"                               # dot + whitespace
    r"(?P<title>[A-Z][^\n]{2,300}?)"       # title starts with capital
    r"(?=\s*[—\-–]|\.\s*[—\-–]|\.\s*$|\.\s+[A-Z])"  # ends at em-dash or period+stop
)

_MIN_SECTION_NUM = 1
_MAX_SECTION_NUM = 9999


@dataclass
class SectionMarker:
    """A located section header within the full document text."""

    number: str            # "138", "138A"
    title: str             # "Dishonour of cheque for insufficiency..."
    char_offset: int       # character offset where the header starts


def extract_sections(full_text: str) -> list[SectionMarker]:
    """Find all section headers in a bare-act document.

    Returns markers in document order. Filters out spurious matches that
    look like section headers but aren't (e.g. years on their own line,
    lowercase content, jumps backwards in numbering).
    """
    markers: list[SectionMarker] = []
    last_numeric: int = 0

    for m in _SECTION_PATTERN.finditer(full_text):
        raw_num = m.group("num")
        title = m.group("title").strip().rstrip(".")
        numeric_part = re.match(r"^(\d+)", raw_num)
        if not numeric_part:
            continue
        n = int(numeric_part.group(1))
        if n < _MIN_SECTION_NUM or n > _MAX_SECTION_NUM:
            continue
        # Title sanity: at least one space (avoid matching all-caps single tokens).
        if " " not in title.strip():
            continue
        # Numbers shouldn't jump backwards by more than a small window — protects
        # against random numbered text mid-document being mistaken for a section.
        # We allow forward jumps freely (acts can skip).
        if last_numeric and n < last_numeric - 2:
            continue
        markers.append(
            SectionMarker(number=raw_num, title=title[:400], char_offset=m.start())
        )
        last_numeric = n

    logger.info("extract_sections: found %d section header(s)", len(markers))
    return markers


# ── Chunk → section mapping ───────────────────────────────────────────────────


def assign_sections_to_chunks(
    chunks: list[dict],
    full_text: str,
    markers: list[SectionMarker],
) -> None:
    """Mutates chunks in-place, adding section_number + section_title.

    Strategy: locate each chunk's text within full_text (using a moving cursor
    so we handle the chunker's overlapping windows correctly), then look up
    which section's char_offset is the latest one at or before the chunk start.

    Chunks whose text can't be located (rare — possible with token-decode
    whitespace quirks) inherit the previous chunk's section.
    """
    if not markers:
        for c in chunks:
            c["section_number"] = None
            c["section_title"] = None
        return

    offsets = [mk.char_offset for mk in markers]

    import bisect

    search_from = 0
    last_section_idx: int | None = None

    for chunk in chunks:
        text = chunk["text"]
        # Use a longish prefix to avoid spurious matches in overlap regions.
        probe = text[:200].strip()
        if not probe:
            chunk["section_number"] = None
            chunk["section_title"] = None
            continue

        pos = full_text.find(probe, search_from)
        if pos < 0:
            # Try a shorter probe — token-decoded text may have minor whitespace diffs.
            short = text[:60].strip()
            pos = full_text.find(short, search_from) if short else -1

        if pos >= 0:
            search_from = pos
            # Find the section whose char_offset is the greatest one <= pos.
            idx = bisect.bisect_right(offsets, pos) - 1
            last_section_idx = idx if idx >= 0 else last_section_idx

        if last_section_idx is None:
            chunk["section_number"] = None
            chunk["section_title"] = None
        else:
            mk = markers[last_section_idx]
            chunk["section_number"] = mk.number
            chunk["section_title"] = mk.title

    n_assigned = sum(1 for c in chunks if c.get("section_number"))
    logger.info(
        "assign_sections_to_chunks: %d/%d chunk(s) tagged with a section",
        n_assigned, len(chunks),
    )

"""Document chunking.

Earlier this code chunked each page independently, which split sections that
spanned page boundaries into two unrelated half-chunks.

The new implementation:
  1. Concatenates all pages, recording the cumulative token offset of each
     page boundary.
  2. Chunks the full doc with overlapping token windows.
  3. Maps each chunk's [start, end) token range back to page_start / page_end.
"""
from __future__ import annotations

import bisect

import tiktoken

from app.config import Settings


def _encoder():
    return tiktoken.get_encoding("cl100k_base")


def chunk_pages(
    pages: list[tuple[int, str]],
    settings: Settings,
) -> list[dict]:
    """Token-window chunking across the whole document.

    pages: list of (page_number, raw_text), in order, 1-indexed page numbers.
    Returns list of dicts: chunk_index, page_start, page_end, text.
    """
    enc = _encoder()
    target = settings.chunk_target_tokens
    overlap = settings.chunk_overlap_tokens

    if target <= 0:
        raise ValueError("chunk_target_tokens must be > 0")
    if overlap >= target:
        raise ValueError("chunk_overlap_tokens must be less than chunk_target_tokens")

    all_tokens: list[int] = []
    page_starts: list[int] = []     # cumulative token offset where each page begins
    page_numbers: list[int] = []    # parallel: which page number that offset belongs to

    join_tokens = enc.encode("\n\n")

    for page_num, page_text in pages:
        text = page_text.strip()
        if not text:
            continue
        page_starts.append(len(all_tokens))
        page_numbers.append(page_num)
        all_tokens.extend(enc.encode(text))
        all_tokens.extend(join_tokens)

    total = len(all_tokens)
    if total == 0:
        return []

    chunks: list[dict] = []
    chunk_index = 0
    start = 0

    while start < total:
        end = min(start + target, total)
        window = all_tokens[start:end]

        page_start = _page_for_offset(start, page_starts, page_numbers)
        page_end = _page_for_offset(end - 1, page_starts, page_numbers)

        text = enc.decode(window).strip()
        if text:
            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "page_start": page_start,
                    "page_end": page_end,
                    "text": text,
                }
            )
            chunk_index += 1

        if end >= total:
            break
        start = end - overlap

    return chunks


def _page_for_offset(token_offset: int, page_starts: list[int], page_numbers: list[int]) -> int:
    """Binary-search the page number whose token range contains token_offset."""
    if not page_starts:
        return 0
    idx = bisect.bisect_right(page_starts, token_offset) - 1
    if idx < 0:
        idx = 0
    return page_numbers[idx]

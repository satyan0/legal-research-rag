# Output Contract — Faithful Notice Transcription

This file is the **single source of truth** for what "good output" means. The
Phase-2 VLM prompt and the Phase-4 validator BOTH reference this document. If you
change the expected shape, change it here first, then update the prompt and the
validator to match.

The success metric is **faithfulness**, not typography. The Word file must read
as the *same document*: correct top-to-bottom order, intact table and numbered
list, accurate Hindi + English, and nothing invented (no transcribed
signatures, no guessed cells, no summarised paragraphs).

---

## 1. The markdown output

The VLM emits **GitHub-Flavored Markdown only** — no code fences, no preamble
("Here is the transcription…"), no trailing commentary. The first character of
the response is the first character of the document.

### 1.1 Reading order
Transcribe strictly top-to-bottom, left-to-right as a human reads the page.
Never reorder. A date in the footer stays in the footer; a marginal note stays
where it sits in the flow.

### 1.2 Bilingual text — transcribe, never translate
- Reproduce **both scripts exactly as printed**. Hindi stays Hindi, English
  stays English.
- Never translate, transliterate, summarise, expand, or "correct" the source.
- When a line is bilingual (Hindi and English on the same line), keep them on
  the same line in print order.

### 1.3 Headings
- Use `#` for the single top title of the notice (if one is visually dominant).
- Use `##` for genuine section headers (e.g. a subject line, "Copy to:").
- Everything else is a plain paragraph. Do **not** invent a heading hierarchy
  that isn't visually present — when in doubt, use a paragraph.

### 1.4 Paragraphs
Blank-line separated. Preserve hard line breaks inside an address block or
letterhead by keeping them as separate lines within the same paragraph.

### 1.5 Tables — GFM pipe tables
- Emit every visible table as a Markdown pipe table.
- One Markdown row per source row; one column per source column.
- The first row is the header row, followed by the `| --- |` separator.
- **An empty cell is empty.** Never fill a blank cell with a guess.
- Preserve the cell's exact text (both scripts). Do not merge or split cells; if
  the source visually spans a cell, repeat the value or leave blank to keep the
  grid rectangular — never drop a column.

### 1.6 Numbered / bulleted lists
- A printed numbered block (e.g. a "Copy to:" distribution list `1.`–`15.`) is
  emitted as a Markdown ordered list using the **source's own numbers**:
  `1.`, `2.`, … `15.`. Do not renumber, do not skip, do not collapse.
- Bullets become `-` items.

### 1.7 Placeholders — never hallucinate marks
Replace non-text marks with **exactly** these bracket tokens, each on its own,
in the position where the mark appears in reading order:

| Mark in source                              | Emit             |
| ------------------------------------------- | ---------------- |
| Handwritten signature / initials / scrawl   | `[signature]`    |
| Crest, emblem, logo, letterhead graphic     | `[logo]`         |
| Rubber stamp / seal (round or rectangular)  | `[stamp]`        |
| Photo / passport-size image                 | `[photo]`        |

Rules:
- **Never** transcribe a handwritten signature as text. If you cannot read it
  cleanly as printed type, it is a `[signature]`, not a word.
- A typed name printed *under* a signature line is real text — transcribe it.
  Only the handwritten mark itself becomes `[signature]`.
- If a stamp contains legible printed text you may transcribe it, but the stamp
  graphic itself is still marked `[stamp]`.

---

## 2. The JSON sidecar (high-value fields)

Alongside the markdown, Phase 2 emits a small JSON object of the
machine-checkable fields. This is what Phase-4 field-level validation runs
against. It is produced by a **second call** over the finished markdown (text
only) so transcription quality is not diluted by structured-output pressure.

```json
{
  "reference_no": "F. No. ...",        // the file/reference number, verbatim, or null
  "date": "DD-MM-YYYY or as printed",  // primary document date, verbatim, or null
  "entries": [                          // one object per data row in the main table
    {
      "number": "1",                   // the row's serial number as printed
      "id": "2024CSB1097",             // strict-format ID (see regex below), or null
      "name": "...",                   // person/entity name, verbatim
      "position": "..."                // role / position / designation, verbatim, or null
    }
  ]
}
```

### 2.1 Field-format checks (Phase 4)
- Every `id` must match the strict entry-ID format. Default pattern (tune per
  notice family in the eval set):
  `^\d{4}[A-Z]{2,4}\d{3,5}$`  e.g. `2024CSB1097`.
- `entries` length must equal the table's data-row count (e.g. **5 rows**).
- Cross-check: every `id` and `number` in the JSON must appear verbatim in the
  markdown. A field that is not a substring of the transcription is a flag.

> A format check catches a *malformed* ID. It does **not** catch a
> well-formed-but-wrong one (`2024CSB1037` instead of `…1097`). Digit-level
> correctness is defended in Phase 4 by redundancy (a second independent read of
> the ID column, and — when the PDF carries any digital text layer — a byte-exact
> cross-check against it). Treat any disagreement as a hard fail → human review.

---

## 3. What this contract deliberately does NOT promise

- Pixel-identical layout, fonts, colours, exact spacing, or cell merges.
- Preservation of text boxes / absolute positioning.

The deliverable is **structurally faithful and fully editable**, not a frozen
image. That trade-off is intentional: faithful content + clean structure over a
photographic copy.

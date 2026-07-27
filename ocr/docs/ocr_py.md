# `ocr.py` — Technical Design & Flow

General **PDF → Word** converter that preserves *any* table structure and never
drops or silently corrupts data. No document-specific rules, no label
dictionaries — everything is geometry- and confidence-driven.

> One-sentence model: **two readers (pdfplumber for geometry, PyMuPDF for
> pixels) decide, per region, whether the digital text layer can be trusted;
> numbers come from digital, OCR is used only for broken Hindi or true scans, and
> a final check asserts no digit-run disappeared.**

---

## 1. Why it exists (the problem)

Bilingual government / GeM PDFs break ordinary converters two ways:

1. **Broken Hindi encoding** — Devanagari is stored in CID fonts with no
   ToUnicode map. Every text extractor returns garbage Hindi (`लाभाथc` for
   `लाभार्थी`). Pure OCR fixes the Hindi but *corrupts the numbers*, which is
   fatal for a legal/financial document.
2. **Dropped content** — `pdf2docx` and friends silently lose table cells,
   reference numbers, addresses.

`ocr.py` solves both by **trusting different sources for different content** and
by **proving** at the end that nothing numeric was lost.

---

## 2. The three layers (design contract)

The module docstring frames the system as three independent, swappable layers:

| Layer | Responsibility | Key functions |
|-------|----------------|---------------|
| **STRUCTURE** | Detect tables + their cell grid from the page | `detect_blocks`, `detect_columns`, `detect_image_tables` |
| **OCR** | Pluggable recognition engine | `OCRBackend`, `TesseractBackend` |
| **INTEGRITY** | "Don't miss / don't corrupt" guarantee | `recover_text`, `digital_ascii`, digit-run assertion |

Swapping the OCR engine (PaddleOCR, Google Vision, Azure) means implementing one
method; the rest of the pipeline is untouched.

---

## 3. Top-level flow (`convert`, line ~693)

```
convert(pdf_path, out_path, langs="eng", dpi=300, backend=None)
│
├─ open the SAME pdf twice:
│     pdfplumber  → geometry: words, lines, tables, fonts, hyperlinks
│     pymupdf/fitz → pixels:   render any bbox region to a PIL image for OCR
│
├─ for each page:
│   1. digital_full = fitz page.get_text("text")        # whole-page digital text
│   2. words  = page.extract_words(extra_attrs=["fontname"])   # for BOLD
│      links  = page.hyperlinks                                 # for LINKS
│   3. blocks = detect_blocks(page)        # ordered [('table'|'line', payload)]
│   4a. if blocks empty → SCANNED PATH  (rebuild structure from pixels)
│   4b. else            → DIGITAL PATH  (walk blocks, recover each region)
│   5. write tables/paragraphs into the .docx (Doc class)
│   6. append per-page stats to report
│
├─ INTEGRITY CHECK: every \d{3,} run in the source text must appear in the
│                   output docx, else logged to report["missing_digit_runs"]
│
└─ save .docx  +  write <name>.report.json
```

Two libraries, each for what it's best at:
- **pdfplumber** knows *where* things are (coordinates, font names, ruled lines).
- **PyMuPDF** turns a rectangle into pixels (`crop_image`) so OCR can read it.

---

## 4. STRUCTURE layer — where are the tables?

### 4.1 Digital pages — `detect_blocks` (line ~301)
1. `page.find_tables()` → ruled tables (pdfplumber detects them from the drawn
   lines). Their bounding boxes become "no-go" zones.
2. `page.extract_text_lines()` → every text line **not** inside a table box.
3. Tables and lines are merged into one list and **sorted by vertical position**
   so reading order (top → bottom) is preserved:
   ```
   [('line', hdr), ('table', t1), ('line', note), ('table', t2), ...]
   ```
4. If `find_tables()` finds nothing *and* there is no text → `blocks` is empty →
   that is the signal the page is **scanned** (Section 6).

### 4.2 Scanned pages, borderless tables — `detect_columns` (line ~359)
The clever part. Columns are found by **vertical whitespace gutters**, not by
start-x gaps:
- Bin the page width into `nbins` (120) columns.
- For each text line, mark which bins its words cover.
- A bin covered by almost no line (`< 10%`) is a **gutter**; runs of covered bins
  are **content bands** (= columns).
- Genuine tables have full-height gutters between columns; wrapped prose /
  receipts cover the whole width → a single band → rendered as paragraphs.

`looks_tabular` (line ~405) guards against false positives: needs ≥2 bands **and**
a real majority (≥60%) of lines spanning ≥2 of them, so prose isn't shredded into
a fake grid. `build_grid` then drops each line's words into their band.

### 4.3 Scanned pages, ruled tables — `detect_image_tables` (line ~466)
A scanned bordered table has no PDF line layer, so we recover the grid from
pixels with **OpenCV morphology**:
- Binarize (Otsu), then isolate **long horizontal strokes** and **long vertical
  strokes** with thin/long morphological kernels.
- Bounding boxes of the combined stroke mask = table regions.
- Project the strokes onto each axis (`_line_separators`) to read off the row and
  column separator pixel positions.

`grid_from_image_table` (line ~507) then **crops each cell and OCRs it
individually** — page-level OCR routinely skips text inside ruled cells. Small
number-cells are **upscaled + given a white quiet-zone border**, and a stubborn
empty cell is retried single-line, Latin-only (`--psm 7`) so the Hindi model
can't hallucinate junk into a number column.

---

## 5. INTEGRITY layer — the data-correctness core

### 5.1 The 3-case decision — `recover_text` (line ~180)
For any cell or line, choose the source per content type:

| Case | Condition | Strategy |
|------|-----------|----------|
| **A** | digital text is clean (no Devanagari / no `(cid:)`) | **Trust digital verbatim** — numbers are byte-exact, OCR never runs |
| **B** | digital text exists but Hindi is broken | **Merge**: ASCII/numbers from digital + Hindi from OCR |
| **C** | no digital text (scanned) | **Full OCR**; flag if confidence < 60 |

### 5.2 The bilingual merge (Case B) — how Hindi + English combine
Same cell, two readings, each correct where the other fails:

| Source | Good at | Bad at |
|--------|---------|--------|
| digital layer | English + **numbers (exact)** | Hindi (garbled) |
| OCR (`eng+hin`) | **Hindi** | numbers (may misread) |

Two surgical extractors split on the Devanagari Unicode block `U+0900–U+097F`:

- **`digital_ascii(s)`** (line ~163) — deletes `(cid:NN)` markers and *all*
  Devanagari, leaving byte-exact ASCII + digits from the **digital** layer.
- **`devanagari_only(s)`** (line ~175) — keeps only Devanagari runs (plus danda
  `।॥` + spaces) from the **OCR** text, discarding OCR's untrusted Latin/numbers.

Then stitched with `/` to mirror the printed `हिंदी/English` label:
```python
return hindi_part + "/" + ascii_part        #  "लाभार्थी" + "/" + "Beneficiary"
```

**Guarantee:** a digit can only come from `digital_ascii`; `devanagari_only`
cannot emit a digit (digits aren't in the Devanagari block). So however badly
OCR misreads a number, that misreading is filtered out before the stitch.

### 5.3 Which case fires — the gates
- `has_broken_script(s)` (line ~159) = "contains Devanagari **or** `(cid:)`".
  If false → Case A (trust digital, no OCR).
- The cell image is rendered **only when needed** (`convert`, ~line 842):
  ```python
  img = crop_image(c) if has_broken_script(dig) or not dig.strip() else None
  ```
  `crop_image` rasterizes *just that cell's rectangle* via fitz at the configured
  DPI, so OCR sees an isolated, high-resolution image — not the whole page.

### 5.4 The end-to-end proof (line ~864)
After writing the docx, every run of **3+ digits** in the source PDF text is
checked for presence in the output; misses are recorded in
`report["missing_digit_runs"]`. Low-confidence OCR cells (`conf < 60` with
letters/digits present) are logged to `report["low_conf_cells"]`. The
`<name>.report.json` next to the docx is the tool's honesty surface — it says
exactly where it was unsure.

---

## 6. The scanned-page path (assembled, `convert` ~line 745)

When `blocks` is empty:
```
full = crop_image(whole page)                    # rasterize page
wb   = backend.ocr_words(full, langs)            # positioned word boxes
│
├─ detect_image_tables(full)                     # ruled tables from pixels?
│     yes → interleave ruled tables with surrounding text lines,
│           grid_from_image_table() per table (cell-by-cell OCR)
│
├─ else ocr_page_blocks(wb, page_w):             # borderless?
│     group_lines → detect_columns → looks_tabular
│     "table" → build_grid + column widths
│     "lines" → plain paragraphs
│
└─ backend without word boxes → flat OCR, split into lines
```

`group_lines` (line ~338) regroups OCR word boxes into reading-order lines using
the engine's own block/paragraph/line indices, then sorts left→right.

---

## 7. RICH TEXT — bold & links, purely geometric

PDFs have no "bold" flag, so it's inferred:
- **Bold** — `_is_bold_word` (line ~217) matches the **font name** against
  `bold|black|heavy|semibold|extrab|ultrab`.
- **Links** — `word_link` (line ~221) says a word is a hyperlink if the word's
  **centre falls inside a link rectangle** from the PDF link layer.
- `region_runs` (line ~243) merges adjacent words sharing the same `(bold, uri)`
  state into runs: `[(text, bold, uri), ...]`.

`recover_rich` (line ~279) wraps `recover_text` to carry these runs — but only on
the **clean-digital path**, because bold/link metadata exists only in the digital
layer (OCR output has no font info). OCR/merged text becomes a single plain run,
optionally wrapped in a whole-region link if one overlaps.

---

## 8. DOCX output

| Piece | Role |
|-------|------|
| `Doc` (line ~640) | Document wrapper: A4 page, 0.55" margins, **Nirmala UI** font (renders Devanagari + Latin) |
| `_emit_run` (line ~591) | One run; a **real hyperlink** (blue + underline, wired via a document relationship) when a URI is present |
| `_fill_para` / `_set` | Render a plain string or a list of runs into a paragraph / table cell; honour `\n` as line breaks |
| `_border` (line ~578) | Draw single black cell borders |
| `_patch_zoom` (line ~677) | Post-edit the saved `.docx` zip to force 100% view zoom |

Column widths come from cell geometry, scaled to the page text width (10800
twips) so the table fits the page.

---

## 9. OCR backend abstraction

```python
class OCRBackend:
    def ocr(self, pil_image, langs, config="") -> (text, mean_conf_0_100)
    def ocr_words(self, pil_image, langs) -> [ {text, conf, x0, top, x1, bottom,
                                                block, par, line}, ... ] | None
```

`TesseractBackend` (line ~78) ships and runs offline via `image_to_data`. Drop-in
adapters for **PaddleOCR / Google Vision / Azure** are sketched in comments — for
Azure Document Intelligence you'd bypass the STRUCTURE layer entirely, since it
returns the cell grid *and* text.

`ocr_words` returning `None` is the signal to fall back to plain line-split text
(no table reconstruction) on scanned pages.

---

## 10. Function index (quick navigation)

| Function | Line | Purpose |
|----------|------|---------|
| `convert` | 693 | Pipeline entry point |
| `detect_blocks` | 301 | Ordered tables + text lines (digital) |
| `recover_text` | 180 | 3-case integrity decision |
| `recover_rich` | 279 | As above + bold/link runs |
| `digital_ascii` | 163 | Exact ASCII/digits from digital layer |
| `devanagari_only` | 175 | Hindi-only from OCR text |
| `has_broken_script` | 159 | Devanagari / cid detector → triggers OCR |
| `detect_columns` | 359 | Borderless columns via whitespace gutters |
| `looks_tabular` | 405 | Guard: real table vs. prose |
| `build_grid` | 415 | Place words into column bands |
| `detect_image_tables` | 466 | Ruled tables from pixels (OpenCV) |
| `grid_from_image_table` | 507 | Per-cell OCR of a detected ruled table |
| `group_lines` | 338 | OCR word boxes → reading-order lines |
| `_is_bold_word` / `word_link` | 217 / 221 | Geometric bold / link inference |
| `Doc` / `_emit_run` | 640 / 591 | DOCX writer + hyperlink runs |

---

## 11. Strengths & limits (be honest)

**Strengths**
- Numbers are provably preserved (digit-run assertion + digital-only source).
- Works on arbitrary layouts (no per-document rules).
- Honest uncertainty reporting (JSON report).
- Engine-swappable.

**Limits**
- Heuristic-heavy (gutter thresholds, stroke kernel sizes) — needs tuning per
  corpus.
- Reading order is vertical-position based; complex multi-column magazine
  layouts can interleave wrongly.
- Cell **merges / spans** aren't modeled (grid is rectangular).
- Layout is *faithful, not pixel-identical*; the `.docx` is editable, not a photo.

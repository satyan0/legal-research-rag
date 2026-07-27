# Docling Solution — Technical Design & Flow

Covers the **ML-based** PDF → Word path and the **router UI** that combines it
with `ocr.py`:

- `docling_to_word.py` — convert a PDF to `.docx` using IBM Docling's layout +
  table-structure + OCR models.
- `docling_ui.py` — a Streamlit app that **auto-routes** each PDF to the right
  engine: fully-digital → `ocr.py`, scanned → Docling.

> One-sentence model: **`ocr.py` reconstructs structure by hand (pdfplumber +
> OpenCV + Tesseract); Docling instead runs trained ML models that already
> understand layout, reading order and tables — we just walk its structured
> output and emit a `.docx`.**

---

## 1. Why a second engine

`ocr.py` is exact and air-gapped but heuristic-heavy: gutter thresholds, stroke
kernels, font-name bold guesses. Those heuristics struggle on:

- complex / multi-column reading order,
- borderless tables that don't have clean whitespace gutters,
- spanned / merged cells,
- noisy modern scans.

Docling replaces the hand-rolled STRUCTURE layer with ML:

| Concern | `ocr.py` | Docling |
|---------|----------|---------|
| Reading order | vertical-position sort | layout model |
| Table structure | pdfplumber lines / OpenCV / gutter clustering | **TableFormer** model |
| OCR | Tesseract only | pluggable: Apple Vision, EasyOCR, Tesseract, RapidOCR |
| Numbers | byte-exact from digital layer | whatever the model reads (no integrity proof) |
| Deps | light | heavy (PyTorch + HF model downloads) |

Trade-off: Docling usually wins on **layout/table fidelity**; `ocr.py` wins on
**guaranteed digit correctness**. The UI router (Section 4) picks per document.

---

## 2. `docling_to_word.py` — flow

```
build_converter(ocr_engine, langs)        # configure Docling pipeline (once)
        │
        ▼
convert(pdf_path, out_path, converter)
        │
        ├─ result = converter.convert(pdf_path)      # ML: layout + tables + OCR
        ├─ dl     = result.document                  # a structured DoclingDocument
        │
        ├─ (optional) dl.export_to_markdown() → <name>.md   # quick eyeballing
        │
        ├─ for item, level in dl.iterate_items():    # walk the document tree
        │     TableItem          → _table_to_grid → DocxWriter.table()
        │     SectionHeaderItem  → DocxWriter.heading()
        │     TextItem           → heading() or para()   (by item.label)
        │
        └─ DocxWriter.save(out_path)
```

### 2.1 `build_converter` (line ~46)
Creates a `DocumentConverter` with a `PdfPipelineOptions`:
```python
opts.do_ocr = True
opts.do_table_structure = True
opts.table_structure_options.do_cell_matching = True
```
Then selects the **OCR engine** (`--ocr`): `ocrmac` (Apple Vision, default on
macOS — fast, no download), `rapidocr`, `easyocr`, or `tesseract`. Any engine not
installed **falls back to the Tesseract CLI**. Language codes are mapped per
engine — e.g. `_macos_langs` maps tesseract-style `eng+hin` → BCP-47
`en-US`, `hi-IN` for Apple Vision.

> **TableFormer** (the table-structure model) is downloaded once from Hugging
> Face on first conversion — that's why the first run is slow.

### 2.2 `convert` (line ~236) — walking the DoclingDocument
Docling returns a typed tree. `dl.iterate_items()` yields items in reading order;
we dispatch on type:
- `TableItem` → `_table_to_grid` → a real Word table.
- `SectionHeaderItem` / `TextItem` with label `title`/`section_header` → heading.
- other `TextItem` → paragraph.

It also writes a sidecar `.md` via `export_to_markdown()` for quick inspection.

### 2.3 `_table_to_grid` (line ~202) — two strategies
1. **Preferred:** `item.export_to_dataframe()` — a pandas DataFrame that already
   resolves the header row and spans cleanly. First grid row = column names, then
   one row per record.
2. **Fallback:** raw cell grid from `item.data.table_cells`, placing each cell by
   its `start_row_offset_idx` / `start_col_offset_idx`.

`_clean` normalizes values (drops `"nan"`, strips whitespace).

### 2.4 `DocxWriter` (line ~145) — output styling
Mirrors `ocr.py`'s output conventions so the two engines produce visually
consistent files:
- **Nirmala UI** font (Devanagari + Latin), A4 page, 0.6" margins.
- `heading()` / `para()` for text; `table()` builds a bordered table with a
  shaded header row (`_set_cell`, `_border`, `_shade`).

Note: unlike `ocr.py`, this writer does **not** carry hyperlinks or
geometric-bold runs — Docling's text items are emitted as plain styled text.

---

## 3. CLI usage

```bash
python3 docling_to_word.py samples/input.pdf
python3 docling_to_word.py samples/ -o output/docling
python3 docling_to_word.py samples/input.pdf --ocr tesseract --langs eng+hin
```
Returns per file: `{seconds, tables, paragraphs, pages}` and writes
`<name>.docling.docx` (+ a `.md`).

---

## 4. `docling_ui.py` — the router (Streamlit)

The UI is the *product*: upload PDFs, it auto-picks the engine per file and gives
back `.docx` downloads.

### 4.1 Routing rule
```
is_fully_digital(pdf)  →  every page has a real text layer ?
        ├─ yes →  ocr.py          (exact text + numbers from the digital layer)
        └─ no  →  Docling         (ML layout + OCR for the scanned page(s))
```

### 4.2 `is_fully_digital` (line ~28)
```python
with pymupdf.open(pdf_path) as doc:
    for page in doc:
        if len((page.get_text("text") or "").strip()) < min_chars_per_page:  # 10
            return False
    return True
```
A PDF is "digital" only if **every** page yields ≥10 chars of extractable text. A
single image-only page sends the whole document to Docling. GeM bids with broken
Hindi CID encoding still return characters here, so they correctly route to
`ocr.py` (which exists precisely to repair that case).

Observed routing on the sample set:

| → `ocr.py` (digital) | → Docling (scanned) |
|---|---|
| GeM-Bidding, Tele MANAS RFP, Tendernotice, output.pdf | CCF_000095, scanned_receipt |

### 4.3 Per-file processing — `process_pdf` (line ~70)
```
save upload to temp dir
digital = is_fully_digital(pdf)
if digital:
    report = ocr_convert(pdf, docx, langs=langs)         # ocr.py
    info   = { engine: "ocr.py · digital text layer",
               summary: "<cells> cells · <low_conf> low-conf · <missing> missing digit-runs" }
else:
    converter = get_docling_converter(ocr_engine, langs) # built LAZILY
    info      = docling_convert(pdf, docx, converter)    # docling_to_word.convert
    info.engine = "docling · ML layout + OCR"
read docx bytes → return for download
```

### 4.4 Lazy Docling build — `get_docling_converter` (line ~59)
The heavy converter (PyTorch + TableFormer download) is built **only when a
scanned PDF actually appears**, and cached in `st.session_state` keyed by
`(ocr_engine, langs)`. A fully-digital batch therefore never downloads the ML
models — this is what makes a digital-only run fast and dependency-light.

### 4.5 What the UI surfaces
Per result row: ✅/❌, **which engine ran**, a one-line summary (ocr.py →
cells / low-conf / missing-digit-runs; Docling → tables / paragraphs), elapsed
seconds, and a **Download** button. Multiple successes get a **Download All as
ZIP**.

---

## 5. Environment note (important for running)

There are two Python environments on this machine:

| Interpreter | torch / transformers | streamlit | Docling | Status |
|-------------|----------------------|-----------|---------|--------|
| Xcode `python3` **3.9.6** | torch **dev-nightly** ✗ vs transformers 4.57 | yes | yes | **broken** — throws `TransformGetItemToIndex` when Docling loads TableFormer |
| `python3` **3.12.8** | torch 2.12 + transformers 5.8.1 (matched) | installed | yes | **working** |

`run_ui.sh` calls bare `streamlit`, which resolves to the **broken 3.9**. Launch
the UI on 3.12 instead:

```bash
python3 -m streamlit run docling_ui.py
# → http://localhost:8501
```

Both engines' deps resolve under 3.12 (`pdfplumber`, `pymupdf`, `pytesseract`,
`python-docx`, `docling`), and the `tesseract` binary is on PATH.

---

## 6. How the two engines compare (cheat sheet)

| Dimension | `ocr.py` | Docling |
|-----------|----------|---------|
| Approach | hand-built heuristics | trained ML models |
| Best on | fully-digital, bilingual, numeric-critical | scanned, complex layout/tables |
| Number safety | **provable** (digit-run assertion) | best-effort |
| Reading order | vertical sort | layout model |
| Tables | pdfplumber / OpenCV / gutters | TableFormer |
| Bold + hyperlinks | yes (geometric) | no |
| Dependencies | light, offline | heavy, model downloads |
| Output report | `<name>.report.json` (low-conf, missing digits) | timing/counts only |

The router gives you the best of both **without the caller choosing**: integrity
where the digital layer exists, ML where it doesn't.

---

## 7. Function index (quick navigation)

**`docling_to_word.py`**

| Function | Line | Purpose |
|----------|------|---------|
| `build_converter` | 46 | Configure Docling pipeline + OCR engine |
| `convert` | 236 | Walk DoclingDocument → `.docx` |
| `_table_to_grid` | 202 | TableItem → grid (DataFrame, else raw cells) |
| `DocxWriter` | 145 | Styled `.docx` writer (heading/para/table) |
| `_macos_langs` / `_easyocr_langs` | 87 / 96 | Language-code mapping per engine |

**`docling_ui.py`**

| Function | Line | Purpose |
|----------|------|---------|
| `is_fully_digital` | 28 | Routing test (text layer on every page) |
| `get_docling_converter` | 59 | Lazy, cached Docling build |
| `process_pdf` | 70 | Route one PDF, return docx + info |

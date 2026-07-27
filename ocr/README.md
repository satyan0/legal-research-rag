# PDF to Word Converter


A toolkit for converting PDFs (digital or scanned) to editable `.docx` files.
It automatically routes each file to the right engine:

- **Digital PDFs** → `ocr.py` — text layer extracted byte-exact (no OCR needed).
- **Scanned / image PDFs** → Docling — ML layout model + TableFormer table detection + OCR.
- **Annexures only** → `annexure_to_word.py` — extracts just the annexure sections.
- **GeM bid PDFs** → `gem_to_word.py` — restores broken Hindi/English bilingual labels.

---

## Project layout

```
ocr/
├── ocr.py                # General PDF → Word (digital + scanned)
├── docling_to_word.py    # Docling ML pipeline converter
├── annexure_to_word.py   # Extracts annexures from any PDF
├── gem_to_word.py        # GeM Government bid PDF converter
├── docling_ui.py         # Streamlit web UI (auto-routes both engines)
├── run_ui.sh             # One-click UI launcher
├── requirements.txt      # Python dependencies
├── samples/              # Input PDFs
└── output/               # Generated .docx files (gitignored)
    ├── ocr/
    ├── docling/
    ├── annexures/
    └── gem/
```

---

## Prerequisites

### 1. Python 3.10+

```bash
python3 --version
```

### 2. Tesseract OCR (system binary)

```bash
# macOS
brew install tesseract tesseract-lang

# Ubuntu / Debian
sudo apt-get install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin

# Verify
tesseract --version
tesseract --list-langs   # should include eng, hin
```

### 3. Python packages

```bash
pip install -r requirements.txt
```

> **Note:** `docling` pulls PyTorch (~1 GB). The ML models (layout + TableFormer)
> are downloaded automatically from Hugging Face on first run.

---

## Running the web UI (recommended)

### Quick start — one command

```bash
bash run_ui.sh
```

Then open **http://localhost:8501** in your browser.

### Manual start

```bash
python3 -m streamlit run docling_ui.py
```

### UI workflow

1. Upload one or more PDF files.
2. (Optional) Open **Settings** to choose OCR engine and languages.
3. Click **Convert to Word**.
4. Download individual `.docx` files or **Download All as ZIP**.

The app shows which engine was used and how long each conversion took.

#### Settings

| Setting | Default | Notes |
|---|---|---|
| OCR Engine | `tesseract` | `tesseract` works everywhere. `ocrmac` (macOS only) is faster. |
| Languages | `eng` | Tesseract-style codes. Use `eng+hin` for English + Hindi. |

#### Pre-warm Docling

Click **Pre-warm Docling** before uploading files if you know you have scanned PDFs.
This loads the ML models into memory upfront (~5–15 s on CPU) so the first
conversion doesn't feel slow. It's optional — skipping it just delays the load
until the first scanned file is processed.

---

## Running from the command line

### General OCR converter (`ocr.py`)

Handles both digital and scanned PDFs. Outputs a `.docx` + `.report.json`.

```bash
# Single file (output → output/ocr/)
python3 ocr.py samples/CCF_000095.pdf --langs eng+hin

# Batch a folder
python3 ocr.py samples/ --langs eng

# Custom output directory
python3 ocr.py samples/scanned_receipt.pdf -o output/ocr --langs eng

# Options
python3 ocr.py --help
#   --langs   Tesseract language codes, e.g. eng+hin  (default: eng)
#   --dpi     Render DPI for scanned pages            (default: 300)
```

The `.report.json` next to each `.docx` records per-page cell counts,
low-confidence OCR cells, and any digit runs that didn't survive conversion.

### Docling converter (`docling_to_word.py`)

Uses ML layout + TableFormer. Better table reconstruction for scanned documents.
Also writes a `.md` file for quick visual inspection.

```bash
python3 docling_to_word.py samples/CCF_000095.pdf --langs eng+hin

# Choose OCR engine
python3 docling_to_word.py samples/CCF_000095.pdf --ocr tesseract --langs eng+hin
python3 docling_to_word.py samples/CCF_000095.pdf --ocr rapidocr

# Batch
python3 docling_to_word.py samples/ -o output/docling

# Options
python3 docling_to_word.py --help
#   --ocr     tesseract | ocrmac | rapidocr | easyocr  (default: tesseract)
#   --langs   language codes                           (default: eng)
```

### Annexure extractor (`annexure_to_word.py`)

Finds and extracts only the Annexure / Appendix / Schedule sections from a PDF.
Preserves tables (multi-page tables are stitched back into one) and text.

```bash
python3 annexure_to_word.py samples/Tendernotice_1.pdf

# Custom output path
python3 annexure_to_word.py samples/Tendernotice_1.pdf -o output/annexures/out.docx

# Batch
python3 annexure_to_word.py samples/
```

### GeM bid converter (`gem_to_word.py`)

Specialized for Government e-Marketplace (GeM) bid PDFs.
Restores broken Hindi (Devanagari CID encoding) from a standard label dictionary.

```bash
python3 gem_to_word.py samples/GeM-Bidding-9192819.pdf

# Batch
python3 gem_to_word.py samples/ -o output/gem

# Debug: skip Hindi restoration and keep raw garbled text
python3 gem_to_word.py samples/GeM-Bidding-9192819.pdf --keep-garbled
```

---

## Engine comparison

| | `ocr.py` | `docling_to_word.py` |
|---|---|---|
| Digital PDFs | Fast, byte-exact numbers | Works, slower |
| Scanned PDFs | OpenCV ruled-line + Tesseract | ML layout + TableFormer |
| Table detection | Ruled borders (OpenCV) | Any table (ML model) |
| Scanned table quality | Good | Better (complete cell grid) |
| Hindi / bilingual | Needs `hin` tessdata | Needs `hin` tessdata |
| Speed (scanned) | ~5–10 s/page | ~30–60 s/page (CPU) |
| Extra output | `.report.json` | `.md` markdown preview |

---

## Troubleshooting

**`Error opening data file .../hin.traineddata`**
Hindi tessdata is missing. Install it:
```bash
brew install tesseract-lang          # macOS
sudo apt-get install tesseract-ocr-hin  # Linux
```

**Scanned PDF produces blank output with `ocr.py`**
The scanned fallback needs `pytesseract` and `opencv-python`:
```bash
pip install pytesseract opencv-python
```

**Docling is slow on first run**
Normal — it downloads and caches the layout + TableFormer model weights from
Hugging Face (~400 MB). Subsequent runs use the local cache.

**`ModuleNotFoundError: No module named 'docling'`**
Make sure you installed into the right Python interpreter:
```bash
python3 -m pip install docling
```

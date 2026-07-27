#!/usr/bin/env python3
"""
pdf_to_word.py — Convert PDFs (born-digital OR scanned) to Word .docx consistently.

Pipeline
--------
1. Inspect each page: does it already have a real text layer, or is it a scan (image only)?
2. If a PDF contains scanned pages, run OCR (ocrmypdf) to add an invisible text layer.
   --skip-text means born-digital pages are left untouched, so mixed PDFs work too.
3. Convert the (now text-bearing) PDF to .docx with pdf2docx, which preserves
   tables, layout, images and numbers far better than naive text dumps.

Install
-------
    pip install pdf2docx pymupdf ocrmypdf

    # ocrmypdf needs two system tools as well (only required if you have scans):
    #   Ubuntu/Debian : sudo apt install tesseract-ocr ghostscript
    #   macOS (brew)  : brew install tesseract ghostscript
    #   Windows       : install Tesseract + Ghostscript, then add both to PATH
    #
    # For non-English scans add the language pack, e.g. tesseract-ocr-deu,
    # and pass --lang deu (or eng+deu for mixed).

Usage
-----
    python pdf_to_word.py input.pdf
    python pdf_to_word.py file1.pdf file2.pdf -o out_dir
    python pdf_to_word.py ./folder_of_pdfs -o converted --lang eng+deu
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import fitz  # PyMuPDF
from pdf2docx import Converter


# ---------------------------------------------------------------------------
# Detection: is a page a scan (image with no usable text) or born-digital?
# ---------------------------------------------------------------------------
def analyze_pdf(pdf_path: Path, text_threshold: int = 50):
    """Return (total_pages, scanned_pages). A page counts as scanned if it has
    almost no extractable text but does contain an image."""
    doc = fitz.open(pdf_path)
    scanned = 0
    for page in doc:
        text = page.get_text("text").strip()
        has_image = bool(page.get_images(full=True))
        if len(text) < text_threshold and has_image:
            scanned += 1
    total = doc.page_count
    doc.close()
    return total, scanned


# ---------------------------------------------------------------------------
# OCR: add a searchable text layer to scanned pages only
# ---------------------------------------------------------------------------
def ocr_pdf(src_pdf: Path, dst_pdf: Path, language: str = "eng"):
    if shutil.which("ocrmypdf") is None:
        raise RuntimeError(
            "ocrmypdf not found on PATH. Install it (and Tesseract + Ghostscript) "
            "to handle scanned PDFs."
        )
    cmd = [
        "ocrmypdf",
        "--skip-text",        # don't re-OCR pages that already have text
        "--rotate-pages",     # auto-fix sideways/upside-down scans
        "--deskew",           # straighten slightly tilted scans -> better tables
        "--language", language,
        "--output-type", "pdf",
        str(src_pdf),
        str(dst_pdf),
    ]
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Conversion: PDF -> DOCX (tables, images, layout, numbers preserved)
# ---------------------------------------------------------------------------
def convert_to_docx(pdf_path: Path, docx_path: Path):
    cv = Converter(str(pdf_path))
    try:
        cv.convert(str(docx_path))  # all pages
    finally:
        cv.close()


# ---------------------------------------------------------------------------
# Orchestration for a single file
# ---------------------------------------------------------------------------
def process_one(pdf_path: Path, out_dir: Path, language: str = "eng") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    docx_path = out_dir / (pdf_path.stem + ".docx")

    total, scanned = analyze_pdf(pdf_path)
    print(f"[{pdf_path.name}] pages={total} scanned_pages={scanned}")

    source = pdf_path
    tmp_ocr = None
    if scanned > 0:
        tmp_ocr = out_dir / (pdf_path.stem + "_ocr.pdf")
        print(f"  -> OCR'ing {scanned} scanned page(s) (lang={language})")
        ocr_pdf(pdf_path, tmp_ocr, language=language)
        source = tmp_ocr

    print(f"  -> writing {docx_path.name}")
    convert_to_docx(source, docx_path)

    if tmp_ocr and tmp_ocr.exists():
        tmp_ocr.unlink()  # remove the intermediate OCR'd PDF

    return docx_path


# ---------------------------------------------------------------------------
# Collect inputs (files and/or directories) and run the batch
# ---------------------------------------------------------------------------
def gather_pdfs(inputs) -> list[Path]:
    pdfs: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            pdfs.extend(sorted(p.glob("*.pdf")))
        elif p.suffix.lower() == ".pdf":
            pdfs.append(p)
        else:
            print(f"  skipping (not a pdf): {p}")
    return pdfs


def main():
    ap = argparse.ArgumentParser(description="Convert PDFs (scanned or digital) to .docx")
    ap.add_argument("inputs", nargs="+", help="PDF file(s) or folder(s)")
    ap.add_argument("-o", "--out", default="converted", help="output directory")
    ap.add_argument("--lang", default="eng",
                    help="Tesseract language(s) for scans, e.g. eng or eng+deu")
    args = ap.parse_args()

    pdfs = gather_pdfs(args.inputs)
    if not pdfs:
        print("No PDFs found.")
        sys.exit(1)

    out_dir = Path(args.out)
    ok, failed = 0, 0
    for pdf in pdfs:
        try:
            process_one(pdf, out_dir, language=args.lang)
            ok += 1
        except Exception as e:
            failed += 1
            print(f"  !! FAILED on {pdf.name}: {e}")

    print(f"\nDone. {ok} succeeded, {failed} failed. Output in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pdf_bilingual_to_word.py — General bilingual (Hindi/English) PDF -> Word.

Goal: TABLES stay intact, DATA/NUMBERS stay byte-exact, TEXT is correct —
without hardcoding any one document's layout.

How the three guarantees are met
--------------------------------
* TABLES   : reconstructed from pdfplumber's detected cell GRID (any shape,
             horizontal merges preserved). No assumptions about column meaning.
* DATA     : every cell's English + numbers come from the digital text layer
             (the Latin font extracts perfectly), so digits/dates/codes are
             byte-exact. OCR is NEVER allowed to touch them.
* HINDI    : the source uses Mangal/Identity-H, whose glyph order != Unicode
             order (Indic shaping), so no extractor decodes it. We recover the
             Hindi in layers, best first:
               1) dictionary snap  -> perfect for standard GeM labels
               2) OCR (hin+eng)    -> general fallback for any other Hindi
                                      (we keep only the Devanagari it returns;
                                       Latin/digits still come from digital)
               3) cleaned English  -> if OCR is off/unavailable

Swap Tesseract for Google Vision / Azure Read to raise Hindi accuracy; the
rest of the pipeline is unchanged.

Usage
-----
    pip install pdfplumber python-docx pytesseract pillow   # + tesseract-ocr, tesseract-ocr-hin
    python3 pdf_bilingual_to_word.py input.pdf                  # dictionary + OCR
    python3 pdf_bilingual_to_word.py ./folder -o out --no-ocr  # batch, dictionary only
"""

import argparse
import os
import re
import sys

import pdfplumber

# Reuse the building blocks + label dictionary from the GeM converter.
from gem_to_word import (
    LABELS, SECTIONS, HEADINGS, clean_en, clean_value, has_garble,
    match_label, restore_label, label_anchor, DocBuilder,
    _cell, _border, Twips, Pt, WD_ALIGN_PARAGRAPH, WD_TABLE_ALIGNMENT,
)

_DEV = re.compile(r"[\u0900-\u097F]")

# Optional OCR
try:
    import pytesseract
    from PIL import Image  # noqa: F401
    _OCR_OK = True
except Exception:
    _OCR_OK = False


# ===========================================================================
#  CELL TEXT RECOVERY  (the core of the three guarantees)
# ===========================================================================
def recover_cell(page, bbox, ocr=False, dpi=300):
    """Return the correct text for one table cell.
    English/numbers come from the digital layer (exact); Hindi is recovered."""
    if not bbox:
        return ""
    x0, top, x1, bottom = bbox
    try:
        sub = page.crop((x0, top, x1, bottom))
        digital = sub.extract_text() or ""
    except Exception:
        digital = ""

    # Pure English / numeric cell -> trust the digital layer verbatim (EXACT).
    if not has_garble(digital):
        return clean_value(digital)

    # Cell carries (broken) Hindi.
    english = clean_en(digital)                      # Latin + digits, exact

    # Layer 1: dictionary snap (perfect for standard labels)
    anchor, _full, _ = match_label(digital)
    if anchor:
        return restore_label(digital)

    # Layer 2: OCR fallback for non-standard Hindi (keep only Devanagari)
    hindi = ""
    if ocr and _OCR_OK:
        try:
            img = sub.to_image(resolution=dpi).original
            otext = pytesseract.image_to_string(img, lang="hin+eng")
            runs = re.findall(r"[\u0900-\u097F][\u0900-\u097F\u0964\u0965 ]*", otext)
            hindi = " ".join(r.strip() for r in runs if r.strip()).strip()
        except Exception:
            hindi = ""

    # Reassemble in the usual bilingual order: "Hindi/English"
    if hindi and english:
        return hindi + "/" + english
    return hindi or english


def recover_line(page, line, ocr=False, dpi=300):
    """Recover a standalone (non-table) text line, same layered strategy."""
    raw = line.get("text", "")
    if not has_garble(raw):
        return clean_value(raw)
    anchor, _full, _ = match_label(raw)
    if anchor:
        return restore_label(raw)
    english = clean_en(raw)
    hindi = ""
    if ocr and _OCR_OK:
        try:
            x0, top, x1, bottom = line["x0"], line["top"], line["x1"], line["bottom"]
            img = page.crop((x0, top, x1, bottom)).to_image(resolution=dpi).original
            otext = pytesseract.image_to_string(img, lang="hin+eng")
            runs = re.findall(r"[\u0900-\u097F][\u0900-\u097F\u0964\u0965 ]*", otext)
            hindi = " ".join(r.strip() for r in runs if r.strip()).strip()
        except Exception:
            hindi = ""
    if hindi and english:
        return hindi + "/" + english
    return hindi or english


# ===========================================================================
#  GENERAL GRID TABLE RENDERER (preserves any structure + horizontal merges)
# ===========================================================================
def render_table(b, page, tbl, ocr, dpi):
    rows = tbl.rows
    if not rows:
        return
    ncols = max(len(r.cells) for r in rows)
    if ncols == 0:
        return

    # column widths proportional to detected geometry
    x0t, _, x1t, _ = tbl.bbox
    total_w = max(x1t - x0t, 1)
    col_w = [0.0] * ncols
    for r in rows:
        for j, c in enumerate(r.cells):
            if c and j < ncols:
                col_w[j] = max(col_w[j], c[2] - c[0])
    if sum(col_w) <= 0:
        col_w = [1.0] * ncols
    scale = 10700.0 / sum(col_w)
    widths = [max(int(w * scale), 400) for w in col_w]

    table = b.doc.add_table(rows=len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.allow_autofit = False

    for i, r in enumerate(rows):
        merge_runs = []          # (start_col, end_col) groups to merge horizontally
        j = 0
        cells = r.cells
        # detect header-ish row (first row of the table) for light shading
        is_header = (i == 0)
        while j < ncols:
            bbox = cells[j] if j < len(cells) else None
            # a None bbox right after a real cell = horizontal span continuation
            span_end = j
            k = j + 1
            while k < ncols and (k >= len(cells) or cells[k] is None):
                span_end = k
                k += 1
            text = recover_cell(page, bbox, ocr=ocr, dpi=dpi) if bbox else ""
            wcell = table.rows[i].cells[j]
            anchor = label_anchor(text) if has_garble(text) else None
            fill = "D9D9D9" if (anchor in SECTIONS) else ("EFEFEF" if is_header else None)
            bold = is_header or (anchor in SECTIONS) or _looks_label(text)
            _cell(wcell, text, bold=bold, size=8.5, fill=fill)
            if span_end > j:
                merge_runs.append((j, span_end))
            j = span_end + 1
        # apply horizontal merges
        for (a, z) in merge_runs:
            try:
                table.rows[i].cells[a].merge(table.rows[i].cells[z])
            except Exception:
                pass
        # set widths
        for j in range(ncols):
            try:
                table.rows[i].cells[j].width = Twips(widths[j])
            except Exception:
                pass


def _looks_label(text):
    """Heuristic: a bilingual 'Hindi/English' label cell -> bold it."""
    return bool(_DEV.search(text)) and "/" in text and len(text) < 160


# ===========================================================================
#  PAGE WALK (interleave tables + text by vertical position)
# ===========================================================================
def _table_bboxes(page):
    try:
        return [(t.bbox, t) for t in page.find_tables()]
    except Exception:
        return []


def _inside(y, bboxes):
    return any(top - 1 <= y <= bottom + 1 for (x0, top, x1, bottom), _ in bboxes)


def convert(pdf_path, out_path, ocr=True, dpi=300, verbose=True):
    b = DocBuilder()
    with pdfplumber.open(pdf_path) as pdf:
        for pi, page in enumerate(pdf.pages):
            bboxes = _table_bboxes(page)
            try:
                lines = page.extract_text_lines()
            except Exception:
                lines = []
            items = []
            for ln in lines:
                cy = (ln["top"] + ln["bottom"]) / 2.0
                if _inside(cy, bboxes):
                    continue
                if ln.get("text", "").strip():
                    items.append((ln["top"], "line", ln))
            for (x0, top, x1, bottom), tbl in bboxes:
                items.append((top, "table", tbl))
            items.sort(key=lambda x: x[0])

            for idx, (top, kind, payload) in enumerate(items):
                if kind == "table":
                    render_table(b, page, payload, ocr, dpi)
                    continue
                text = recover_line(page, payload, ocr=ocr, dpi=dpi)
                if not text.strip():
                    continue
                if re.fullmatch(r"\d+\s*/\s*\d+", text):      # page number
                    continue
                anchor = label_anchor(text) if has_garble(text) else None
                if anchor in SECTIONS:
                    b.band(text)
                elif anchor in HEADINGS:
                    b.heading(text)
                elif anchor == "Thank You":
                    b.para(text, size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
                else:
                    # product-heading heuristic: clean English line above a Tech-Spec line
                    nxt = None
                    for t2, k2, p2 in items[idx + 1:]:
                        if k2 == "line":
                            nxt = p2.get("text", "")
                            break
                    nxt_anchor = label_anchor(nxt) if (nxt and has_garble(nxt)) else None
                    if (anchor is None and not _DEV.search(text)
                            and nxt_anchor == "Technical Specifications" and len(text) < 90):
                        b.heading(text, size=11)
                    else:
                        b.para(text, size=8.5, bold=_looks_label(text))
            if verbose:
                print("  page %d/%d" % (pi + 1, len(pdf.pages)))
    b.save(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser(description="General bilingual PDF -> Word.")
    ap.add_argument("input", help="PDF file or folder")
    ap.add_argument("-o", "--output", help="output dir")
    ap.add_argument("--no-ocr", action="store_true", help="disable OCR (dictionary only)")
    ap.add_argument("--dpi", type=int, default=300, help="OCR rasterization DPI")
    args = ap.parse_args()

    ocr = not args.no_ocr
    if ocr and not _OCR_OK:
        print("[warn] pytesseract/PIL not available -> running dictionary-only.")
        ocr = False

    if os.path.isdir(args.input):
        pdfs = [os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
                if f.lower().endswith(".pdf")]
    else:
        pdfs = [args.input]
    if not pdfs:
        print("No PDFs found."); sys.exit(1)

    outdir = args.output or (args.input if os.path.isdir(args.input)
                             else os.path.dirname(os.path.abspath(args.input)))
    os.makedirs(outdir, exist_ok=True)

    for pdf in pdfs:
        base = os.path.splitext(os.path.basename(pdf))[0]
        out = os.path.join(outdir, base + ".docx")
        print("Converting %s (ocr=%s) ..." % (os.path.basename(pdf), ocr))
        try:
            convert(pdf, out, ocr=ocr, dpi=args.dpi)
            print("  -> %s" % out)
        except Exception as e:
            import traceback; traceback.print_exc()
            print("  FAILED: %s" % e)


if __name__ == "__main__":
    main()
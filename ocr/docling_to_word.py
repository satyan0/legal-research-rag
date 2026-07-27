#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
docling_to_word.py — PDF -> Word using IBM Docling for layout + table + OCR.

Why this alternative
--------------------
ocr.py reconstructs structure by hand (pdfplumber for ruled tables, OpenCV +
Tesseract for scanned ones). Docling instead runs ML layout models: a reading-
order/layout model plus the TableFormer table-structure model, and an OCR engine
for scanned pages. We let Docling do the parsing, then walk its structured
DoclingDocument and emit a faithful .docx (headings/paragraphs + real tables).

This is a drop-in comparison tool: same inputs as ocr.py, different engine.

OCR engine
----------
On macOS we default to Apple Vision (ocrmac) — fast, no model download, strong
on mixed scripts. Override with --ocr {ocrmac,easyocr,tesseract,rapidocr}.
Table structure uses Docling's TableFormer model (downloaded once from HF).

Usage
-----
    pip install docling python-docx
    python3 docling_to_word.py samples/input.pdf
    python3 docling_to_word.py samples/ -o output/docling
    python3 docling_to_word.py samples/input.pdf --ocr tesseract --langs eng+hin
A <name>.docling.md is also written for quick eyeballing.
"""

import argparse
import os
import sys
import time

from docx import Document
from docx.shared import Pt, Inches, Twips
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# ===========================================================================
#  DOCLING CONVERTER SETUP
# ===========================================================================
def build_converter(ocr_engine="tesseract", langs="eng"):
    """Create a Docling DocumentConverter with OCR + table structure enabled."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.do_table_structure = True
    opts.table_structure_options.do_cell_matching = True

    def _tesseract():
        from docling.datamodel.pipeline_options import TesseractCliOcrOptions
        return TesseractCliOcrOptions(lang=(langs or "eng").split("+"))

    # OCR engine selection (languages use each engine's own code scheme); any
    # engine that isn't installed falls back to the Tesseract CLI.
    eng = (ocr_engine or "tesseract").lower()
    try:
        if eng == "ocrmac":
            import ocrmac  # noqa: F401  (ensure the backend is present)
            from docling.datamodel.pipeline_options import OcrMacOptions
            opts.ocr_options = OcrMacOptions(lang=_macos_langs(langs))
        elif eng == "rapidocr":
            import rapidocr  # noqa: F401
            from docling.datamodel.pipeline_options import RapidOcrOptions
            opts.ocr_options = RapidOcrOptions()
        elif eng == "easyocr":
            import easyocr  # noqa: F401
            from docling.datamodel.pipeline_options import EasyOcrOptions
            opts.ocr_options = EasyOcrOptions(lang=_easyocr_langs(langs))
        else:
            opts.ocr_options = _tesseract()
    except Exception as e:
        print("  (OCR engine %r unavailable -> Tesseract CLI: %s)" % (eng, e))
        opts.ocr_options = _tesseract()

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def _macos_langs(langs):
    """Map tesseract-style codes (eng+hin) to macOS Vision BCP-47 codes."""
    m = {"eng": "en-US", "hin": "hi-IN", "fra": "fr-FR", "deu": "de-DE",
         "spa": "es-ES", "ita": "it-IT", "por": "pt-BR", "jpn": "ja-JP",
         "chi_sim": "zh-Hans", "chi_tra": "zh-Hant"}
    out = [m.get(p, p) for p in (langs or "eng").split("+")]
    return out or ["en-US"]


def _easyocr_langs(langs):
    m = {"eng": "en", "hin": "hi", "fra": "fr", "deu": "de", "spa": "es"}
    return [m.get(p, p) for p in (langs or "eng").split("+")]


# ===========================================================================
#  DOCX OUTPUT HELPERS
# ===========================================================================
def _border(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    bd = tcPr.find(qn("w:tcBorders"))
    if bd is None:
        bd = OxmlElement("w:tcBorders")
        tcPr.append(bd)
    for edge in ("top", "left", "bottom", "right"):
        e = bd.find(qn("w:%s" % edge))
        if e is None:
            e = OxmlElement("w:%s" % edge)
            bd.append(e)
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")


def _shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = tcPr.find(qn("w:shd"))
    if sh is None:
        sh = OxmlElement("w:shd")
        tcPr.append(sh)
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), fill)


def _set_cell(cell, text, bold=False, fill=None):
    if fill:
        _shade(cell, fill)
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(1)
    r = p.add_run("" if text is None else str(text))
    r.bold = bold
    r.font.size = Pt(9)
    _border(cell)


class DocxWriter:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Nirmala UI"   # renders Devanagari + Latin
        st.font.size = Pt(10)
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            rf.set(qn(a), "Nirmala UI")
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Twips(11906), Twips(16838)
        for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
            setattr(sec, m, Inches(0.6))

    def heading(self, text, size=13):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(size)

    def para(self, text, bold=False):
        if not text or not str(text).strip():
            return
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(str(text))
        r.bold = bold

    def table(self, grid, header=True):
        grid = [r for r in grid if r is not None]
        if not grid:
            return
        ncol = max(len(r) for r in grid)
        t = self.doc.add_table(rows=0, cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.allow_autofit = True
        for ri, row in enumerate(grid):
            cells = t.add_row().cells
            head = header and ri == 0
            for j in range(ncol):
                val = row[j] if j < len(row) else ""
                _set_cell(cells[j], val, bold=head,
                          fill="E7E6E6" if head else None)

    def save(self, path):
        self.doc.save(path)


# ===========================================================================
#  DOCLING DOCUMENT -> DOCX
# ===========================================================================
def _table_to_grid(item, doc):
    """Convert a Docling TableItem to a list-of-rows-of-strings grid."""
    # Preferred: pandas DataFrame (handles header + spans cleanly)
    try:
        df = item.export_to_dataframe()
        grid = [list(map(_clean, df.columns.tolist()))]
        for _, row in df.iterrows():
            grid.append([_clean(v) for v in row.tolist()])
        if len(grid) > 1 or any(c for c in grid[0]):
            return grid
    except Exception:
        pass
    # Fallback: raw cell grid from table data
    try:
        data = item.data
        nr, nc = data.num_rows, data.num_cols
        grid = [["" for _ in range(nc)] for _ in range(nr)]
        for cell in data.table_cells:
            r0 = cell.start_row_offset_idx
            c0 = cell.start_col_offset_idx
            if 0 <= r0 < nr and 0 <= c0 < nc:
                grid[r0][c0] = _clean(cell.text)
        return grid
    except Exception:
        return []


def _clean(v):
    if v is None:
        return ""
    s = str(v)
    return "" if s.lower() == "nan" else s.strip()


def convert(pdf_path, out_path, converter, write_md=True):
    from docling_core.types.doc import TableItem, TextItem
    from docling_core.types.doc.document import SectionHeaderItem

    t0 = time.time()
    result = converter.convert(pdf_path)
    dl = result.document
    secs = time.time() - t0

    if write_md:
        try:
            md = dl.export_to_markdown()
            with open(os.path.splitext(out_path)[0] + ".md", "w") as f:
                f.write(md)
        except Exception:
            pass

    w = DocxWriter()
    ntables = 0
    nparas = 0
    for item, _level in dl.iterate_items():
        if isinstance(item, TableItem):
            grid = _table_to_grid(item, dl)
            if grid:
                w.table(grid)
                ntables += 1
        elif isinstance(item, SectionHeaderItem):
            if item.text and item.text.strip():
                w.heading(item.text.strip())
                nparas += 1
        elif isinstance(item, TextItem):
            label = str(getattr(item, "label", "") or "").lower()
            txt = (item.text or "").strip()
            if not txt:
                continue
            if label in ("title", "section_header"):
                w.heading(txt, size=15 if label == "title" else 13)
            else:
                w.para(txt)
            nparas += 1

    w.save(out_path)
    return {"seconds": round(secs, 1), "tables": ntables, "paragraphs": nparas,
            "pages": getattr(dl, "num_pages", lambda: None)()
            if callable(getattr(dl, "num_pages", None)) else None}


# ===========================================================================
#  CLI
# ===========================================================================
def _default_out(subdir):
    root = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(root, "output", subdir)
    os.makedirs(d, exist_ok=True)
    return d


def main():
    ap = argparse.ArgumentParser(description="Docling PDF -> Word converter.")
    ap.add_argument("input", help="PDF file or folder")
    ap.add_argument("-o", "--output", help="output dir")
    ap.add_argument("--ocr", default="tesseract",
                    choices=["ocrmac", "easyocr", "tesseract", "rapidocr"],
                    help="OCR engine (default: tesseract; falls back to it if "
                         "the chosen engine isn't installed)")
    ap.add_argument("--langs", default="eng",
                    help="OCR languages, tesseract-style e.g. eng+hin")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        pdfs = [os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
                if f.lower().endswith(".pdf")]
    else:
        pdfs = [args.input]
    if not pdfs:
        print("No PDFs found.")
        sys.exit(1)

    outdir = args.output or _default_out("docling")
    os.makedirs(outdir, exist_ok=True)

    print("Building Docling converter (ocr=%s, langs=%s) ..." % (args.ocr, args.langs))
    converter = build_converter(args.ocr, args.langs)

    for pdf in pdfs:
        base = os.path.splitext(os.path.basename(pdf))[0]
        out = os.path.join(outdir, base + ".docling.docx")
        print("Converting %s ..." % os.path.basename(pdf))
        try:
            info = convert(pdf, out, converter)
            print("  -> %s  (%.1fs, tables=%d, paras=%d)"
                  % (out, info["seconds"], info["tables"], info["paragraphs"]))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("  FAILED: %s" % e)


if __name__ == "__main__":
    main()

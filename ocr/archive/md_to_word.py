#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
md_to_word.py — PDF -> Markdown -> Word (.docx) pipeline.

The idea
--------
Instead of writing a .docx directly (what ocr.py and docling_to_word.py do), this
tool produces a clean, human-readable Markdown intermediate first, then converts
that Markdown to .docx. The .md is easy to read, diff, edit, and feed to a RAG
pipeline; the .docx is the "looks like the original, still editable" deliverable.

What Markdown CAN preserve (and we do keep)
-------------------------------------------
  * reading order, paragraphs (blank-line separated)
  * headings            (inferred from font size on the plumber path)
  * **bold**            (inferred from font weight on the plumber path)
  * lists               (bullet / numbered lines)
  * links               ([text](uri))
  * TABLES              kept as GFM pipe tables (NOT flattened to prose), so
                        columns, rows and every cell value stay intact.

What Markdown CANNOT preserve (be honest about it)
--------------------------------------------------
  * exact pixel spacing / indentation, font sizes, colours, cell merges,
    text boxes, absolute positioning.
So the .docx is *structurally faithful and fully editable*, not pixel-identical.
That trade-off is deliberate: editability + clean structure over a frozen image.

Two ways to build the Markdown ( --source )
--------------------------------------------
  docling  (default) : reuse IBM Docling's ML layout/table models and its
                       export_to_markdown(). Best reading order + tables; handles
                       scanned pages via OCR. (pip install docling)
  plumber            : dependency-light. Read the page "line by line" by
                       clustering pdfplumber words on their y-coordinate, detect
                       ruled tables as grids, and hand-write the Markdown. This
                       is the literal "read lines -> write a markdown file" idea,
                       no ML. Digital-text PDFs only (no OCR).

Markdown -> .docx
-----------------
Uses pandoc when available (best fidelity: GFM tables, bold, headings, lists),
applying a generated reference.docx so fonts/margins match the other converters
(A4, Nirmala UI for Devanagari + Latin). Falls back to a small pure-python
python-docx renderer if pandoc isn't installed.

Usage
-----
    pip install pdfplumber python-docx      # plumber path
    pip install docling                     # docling path (default)
    # system (recommended): pandoc

    python3 md_to_word.py samples/Tendernotice_1.pdf
    python3 md_to_word.py samples/ -o output/md --source plumber
    python3 md_to_word.py samples/input.pdf --source docling --langs eng+hin

Both a <name>.md and a <name>.docx are written next to each other.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

DEV_FONT = "Nirmala UI"


# ===========================================================================
#  MARKDOWN SOURCE 1 — DOCLING (ML layout + tables + OCR)
# ===========================================================================
def markdown_from_docling(pdf_path, ocr_engine="tesseract", langs="eng"):
    """Run Docling and return its Markdown export (tables become GFM tables)."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions, TesseractCliOcrOptions)

    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.do_table_structure = True
    opts.table_structure_options.do_cell_matching = True
    opts.ocr_options = TesseractCliOcrOptions(lang=(langs or "eng").split("+"))

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    result = converter.convert(pdf_path)
    return result.document.export_to_markdown()


# ===========================================================================
#  MARKDOWN SOURCE 2 — PDFPLUMBER (read line by line, hand-write Markdown)
# ===========================================================================
_BOLD_RE = re.compile(r"bold|black|heavy|semibold|extrab|ultrab", re.I)
_BULLET_RE = re.compile(r"^\s*[\u2022\u25CF\u25E6\-\*o]\s+")
_NUM_LIST_RE = re.compile(r"^\s*(\d{1,2}|[a-zA-Z])[.)]\s+")


def _md_escape(text):
    """Escape Markdown control chars that would otherwise alter rendering."""
    return re.sub(r"([\\`*_{}\[\]()#+!|])", r"\\\1", text)


def _is_bold_word(w):
    return bool(_BOLD_RE.search(w.get("fontname") or ""))


def _line_runs_to_md(words):
    """Turn one line's words into inline Markdown, wrapping bold spans in **..**
    and preserving single spaces between words."""
    out = []
    bold_open = False
    for i, w in enumerate(words):
        bold = _is_bold_word(w)
        tok = _md_escape(w.get("text", ""))
        if bold and not bold_open:
            out.append("**")
            bold_open = True
        elif not bold and bold_open:
            out.append("**")
            bold_open = False
        out.append(tok)
        if i < len(words) - 1:
            out.append(" ")
    if bold_open:
        out.append("**")
    return "".join(out).strip()


def _grid_to_md_table(grid):
    """Render a ragged grid (list of rows of strings) as a GFM pipe table."""
    grid = [r for r in grid if any((c or "").strip() for c in r)]
    if not grid:
        return ""
    ncol = max(len(r) for r in grid)

    def cell(v):
        return _md_escape((v or "").replace("\n", " ").strip()) or " "

    def row(r):
        cells = [cell(r[j]) if j < len(r) else " " for j in range(ncol)]
        return "| " + " | ".join(cells) + " |"

    lines = [row(grid[0]), "| " + " | ".join(["---"] * ncol) + " |"]
    lines += [row(r) for r in grid[1:]]
    return "\n".join(lines)


def _table_grid(table):
    """Extract a pdfplumber table into a grid of strings."""
    try:
        rows = table.extract()
    except Exception:
        return []
    grid = []
    for r in rows or []:
        grid.append([(c or "").strip() for c in r])
    return grid


def markdown_from_plumber(pdf_path):
    """Read the PDF line by line with pdfplumber and emit Markdown.

    Per page: detect ruled tables (emitted as GFM tables) and interleave them by
    vertical position with text lines (paragraphs / headings / list items)."""
    import pdfplumber

    blocks = []  # list of markdown strings, page-ordered
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            try:
                words = page.extract_words(extra_attrs=["fontname", "size"])
            except Exception:
                words = []
            sizes = [float(w.get("size") or 0) for w in words if w.get("size")]
            median = sorted(sizes)[len(sizes) // 2] if sizes else 0.0

            try:
                tables = page.find_tables()
            except Exception:
                tables = []
            tboxes = [t.bbox for t in tables]

            def in_table(y):
                return any(b[1] - 1 <= y <= b[3] + 1 for b in tboxes)

            items = []  # (y, kind, payload)
            for t in tables:
                items.append((t.bbox[1], "table", t))
            try:
                for ln in page.extract_text_lines(extra_attrs=["fontname", "size"]):
                    cy = (ln["top"] + ln["bottom"]) / 2.0
                    if in_table(cy) or not ln.get("text", "").strip():
                        continue
                    lw = [w for w in words
                          if ln["top"] - 1 <= (w["top"] + w["bottom"]) / 2.0
                          <= ln["bottom"] + 1]
                    lw.sort(key=lambda w: w["x0"])
                    items.append((ln["top"], "line", (ln, lw, median)))
            except Exception:
                pass
            items.sort(key=lambda x: x[0])

            for _y, kind, payload in items:
                if kind == "table":
                    md = _grid_to_md_table(_table_grid(payload))
                    if md:
                        blocks.append(md)
                else:
                    ln, lw, med = payload
                    md = _line_runs_to_md(lw) if lw else _md_escape(ln["text"].strip())
                    if not md:
                        continue
                    raw = ln["text"].strip()
                    lsize = float(ln.get("size") or med or 0)
                    # heading heuristic: noticeably larger than body text, short line
                    if med and lsize >= med * 1.35 and len(raw) <= 90:
                        blocks.append("## " + md.replace("**", "").strip())
                    elif _BULLET_RE.match(raw):
                        blocks.append("- " + _BULLET_RE.sub("", md).strip())
                    elif _NUM_LIST_RE.match(raw):
                        blocks.append(md)
                    else:
                        blocks.append(md)
            blocks.append("")  # page break -> blank line

    md = "\n\n".join(b for b in blocks if b is not None)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md


# ===========================================================================
#  MARKDOWN -> DOCX
# ===========================================================================
def _reference_docx(path):
    """Generate a pandoc reference.docx setting A4 page + Nirmala UI font so the
    output matches the other converters' styling."""
    from docx import Document
    from docx.shared import Pt, Inches, Twips
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    d = Document()
    st = d.styles["Normal"]
    st.font.name = DEV_FONT
    st.font.size = Pt(10)
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), DEV_FONT)
    sec = d.sections[0]
    sec.page_width, sec.page_height = Twips(11906), Twips(16838)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(0.6))
    d.save(path)


def markdown_to_docx_pandoc(md_path, out_path):
    """Convert Markdown -> .docx with pandoc, using a generated reference.docx."""
    ref = os.path.splitext(out_path)[0] + ".reference.docx"
    _reference_docx(ref)
    cmd = ["pandoc", md_path, "-f", "gfm", "-o", out_path,
           "--reference-doc", ref]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        if os.path.exists(ref):
            os.remove(ref)


def markdown_to_docx_python(md_path, out_path):
    """Fallback Markdown -> .docx renderer using python-docx only. Supports
    headings (#), bold (**), bullet/numbered lists, and GFM pipe tables."""
    from docx import Document
    from docx.shared import Pt, Inches, Twips
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    d = Document()
    st = d.styles["Normal"]
    st.font.name = DEV_FONT
    st.font.size = Pt(10)
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), DEV_FONT)
    sec = d.sections[0]
    sec.page_width, sec.page_height = Twips(11906), Twips(16838)
    for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, m, Inches(0.6))

    def emit_inline(p, text):
        bold = False
        for seg in re.split(r"(\*\*)", text):
            if seg == "**":
                bold = not bold
                continue
            if seg:
                r = p.add_run(re.sub(r"\\([\\`*_{}\[\]()#+!|])", r"\1", seg))
                r.bold = bold

    def is_table_row(s):
        return s.strip().startswith("|") and s.strip().endswith("|")

    def split_row(s):
        return [c.strip() for c in s.strip().strip("|").split("|")]

    with open(md_path, encoding="utf-8") as f:
        lines = f.read().split("\n")

    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        # table block
        if is_table_row(s):
            block = []
            while i < len(lines) and is_table_row(lines[i].strip()):
                block.append(lines[i])
                i += 1
            rows = [split_row(b) for b in block]
            rows = [r for r in rows
                    if not all(re.fullmatch(r":?-{3,}:?", c or "") for c in r)]
            if rows:
                ncol = max(len(r) for r in rows)
                t = d.add_table(rows=0, cols=ncol)
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                for ri, r in enumerate(rows):
                    cells = t.add_row().cells
                    for j in range(ncol):
                        cells[j].text = ""
                        p = cells[j].paragraphs[0]
                        emit_inline(p, r[j] if j < len(r) else "")
                        if ri == 0:
                            for run in p.runs:
                                run.bold = True
            continue
        # heading
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            p = d.add_paragraph()
            r = p.add_run(re.sub(r"\\([\\`*_{}\[\]()#+!|])", r"\1",
                                 m.group(2).strip()))
            r.bold = True
            r.font.size = Pt(max(11, 18 - 2 * level))
            i += 1
            continue
        # list item
        lm = re.match(r"^\s*([-*]|\d+[.)])\s+(.*)$", line)
        if lm:
            style = "List Bullet" if lm.group(1) in ("-", "*") else "List Number"
            try:
                p = d.add_paragraph(style=style)
            except Exception:
                p = d.add_paragraph()
            emit_inline(p, lm.group(2))
            i += 1
            continue
        # paragraph
        p = d.add_paragraph()
        emit_inline(p, s)
        i += 1

    d.save(out_path)


def markdown_to_docx(md_path, out_path):
    if shutil.which("pandoc"):
        try:
            markdown_to_docx_pandoc(md_path, out_path)
            return "pandoc"
        except Exception as e:
            print("  (pandoc failed -> python-docx fallback: %s)" % e)
    markdown_to_docx_python(md_path, out_path)
    return "python-docx"


# ===========================================================================
#  PIPELINE
# ===========================================================================
def convert(pdf_path, outdir, source="docling", langs="eng", ocr_engine="tesseract"):
    base = os.path.splitext(os.path.basename(pdf_path))[0]
    md_path = os.path.join(outdir, base + ".md")
    docx_path = os.path.join(outdir, base + ".docx")

    if source == "plumber":
        md = markdown_from_plumber(pdf_path)
    else:
        md = markdown_from_docling(pdf_path, ocr_engine=ocr_engine, langs=langs)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    engine = markdown_to_docx(md_path, docx_path)
    return {"md": md_path, "docx": docx_path, "engine": engine,
            "chars": len(md)}


def _default_out():
    root = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(root, "output", "md")
    os.makedirs(d, exist_ok=True)
    return d


def main():
    ap = argparse.ArgumentParser(
        description="PDF -> Markdown -> Word (.docx) pipeline.")
    ap.add_argument("input", help="PDF file or folder")
    ap.add_argument("-o", "--output", help="output dir")
    ap.add_argument("--source", default="docling",
                    choices=["docling", "plumber"],
                    help="Markdown builder (default: docling)")
    ap.add_argument("--langs", default="eng",
                    help="OCR languages for docling, e.g. eng+hin")
    args = ap.parse_args()

    pdfs = ([os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
             if f.lower().endswith(".pdf")] if os.path.isdir(args.input)
            else [args.input])
    if not pdfs:
        print("No PDFs found.")
        sys.exit(1)

    outdir = args.output or _default_out()
    os.makedirs(outdir, exist_ok=True)

    for pdf in pdfs:
        print("Converting %s (source=%s) ..." % (os.path.basename(pdf), args.source))
        try:
            info = convert(pdf, outdir, source=args.source, langs=args.langs)
            print("  -> %s" % info["md"])
            print("  -> %s  (md=%d chars, via %s)"
                  % (info["docx"], info["chars"], info["engine"]))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("  FAILED: %s" % e)


if __name__ == "__main__":
    main()

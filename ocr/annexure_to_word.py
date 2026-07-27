#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
annexure_to_word.py — Generalized PDF -> Word annexure extractor.

Goal
----
Given ANY PDF, find the annexures (a.k.a. Annexure / Annex / Appendix / Schedule)
and copy ONLY those sections into a .docx, faithfully preserving:

  * tables  -> real Word tables (with borders), with multi-page tables stitched
              back into a single continuous table, and
  * text    -> ordinary paragraphs (headings kept bold).

Everything before the first annexure (the main tender / agreement body, the
cover page, the terms, etc.) is skipped — only the annexures are exported.

How "annexure" is detected
---------------------------
A line is treated as an annexure *heading* (a real section start) only when the
WHOLE line is essentially just the word, e.g. "Annexure I", "ANNEXURE - A",
"Appendix 2", "Schedule III - Preferred Makes". In-sentence mentions such as
"...as listed in Annexure I for approval..." are NOT headings, because the line
does not *start* with the keyword. Annexure content runs from the first such
heading to the end of the document (annexures conventionally come last); each
further heading simply starts a new sub-section in the output.

Usage
-----
    python3 annexure_to_word.py samples/input.pdf
    python3 annexure_to_word.py samples/input.pdf -o output/annexures/out.docx
    python3 annexure_to_word.py samples/

Requirements
------------
    pip install pdfplumber python-docx
"""

import argparse
import os
import re
import sys

import pdfplumber
from docx import Document
from docx.shared import Pt, Inches, Twips
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# ===========================================================================
#  ANNEXURE DETECTION
# ===========================================================================
# keyword at start of line, optional separator, optional numeral/letter, then
# an optional short title. The trailing ".*" is bounded later by a length check.
_ANNEX_KW = r"(?:annexure|annexures|annex|appendix|appendices|schedule|enclosure|exhibit)"
_ANNEX_RE = re.compile(
    r"^\s*%s\b[\s\.\-:\u2013\u2014]*"
    r"(?:[ivxlcdm]+|\d+|[a-z])?\b" % _ANNEX_KW,
    re.IGNORECASE,
)
# obvious in-sentence references that are NOT headings even if short
_REF_HINT = re.compile(r"\b(?:as|see|refer|per|vide|in|to|the|of|listed)\b", re.IGNORECASE)

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_PAGE_FOOTER = re.compile(r"^\s*(?:page\s*)?\d+\s*(?:of|/)\s*\d+\s*$", re.IGNORECASE)


def clean_text(s):
    """Whitespace/control-char normalize a string, keeping it on one line."""
    if not s:
        return ""
    s = _CTRL.sub(" ", s)
    s = s.replace("\n", " ")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def clean_cell(s):
    """Clean a table cell but preserve internal line breaks (wrapped values)."""
    if not s:
        return ""
    out = []
    for line in s.split("\n"):
        line = _CTRL.sub(" ", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        out.append(line)
    return "\n".join(l for l in out if l)


def is_page_noise(text):
    """True for running headers/footers we never want (page numbers etc.)."""
    t = clean_text(text)
    return not t or bool(_PAGE_FOOTER.match(t))


def is_annexure_heading(text):
    """True when the line is a standalone annexure heading (section start)."""
    t = clean_text(text)
    if not t or len(t) > 80:
        return False
    m = _ANNEX_RE.match(t)
    if not m:
        return False
    matched = m.group(0).strip()
    rest = t[m.end():].strip(" .:-\u2013\u2014")
    # "Annexure" / "Annexure I" / "Annexure - A" alone -> definitely a heading.
    if not rest:
        return True
    # "Annexure I : Preferred Makes" -> heading (short title, few words).
    if len(t.split()) <= 9 and len(t) <= 80:
        return True
    # Longer line that merely mentions the keyword mid-sentence -> not a heading.
    # (the keyword still starts it, but a long tail with connective words means prose)
    if _REF_HINT.search(rest):
        return False
    return len(rest) <= 50


# ===========================================================================
#  DOCX STYLING HELPERS
# ===========================================================================
def _border(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        e = borders.find(qn("w:%s" % edge))
        if e is None:
            e = OxmlElement("w:%s" % edge)
            borders.append(e)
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


def _fill_cell(cell, text, bold=False, size=9, align=None, fill=None):
    if fill:
        _shade(cell, fill)
    cell.text = ""
    p = cell.paragraphs[0]
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(1)
    for i, line in enumerate(str(text).split("\n")):
        if i:
            p.add_run().add_break()
        r = p.add_run(line)
        r.bold = bold
        r.font.size = Pt(size)
    _border(cell)


class DocBuilder:
    def __init__(self, content_twips=9600):
        self.content_twips = content_twips
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10)
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Twips(11906), Twips(16838)  # A4
        for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
            setattr(sec, m, Inches(0.7))

    def heading(self, text, size=14):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        r.bold = True
        r.font.size = Pt(size)

    def para(self, text, size=10, bold=False):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)

    def table(self, rows, widths=None, header=True):
        """rows: list[list[str]] (ragged ok). First row bold+shaded if header."""
        if not rows:
            return
        ncol = max(len(r) for r in rows)
        t = self.doc.add_table(rows=0, cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.allow_autofit = False
        if widths is None:
            widths = [self.content_twips // ncol] * ncol
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            is_head = header and ri == 0
            for j in range(ncol):
                cells[j].width = Twips(widths[j])
                val = row[j] if j < len(row) else ""
                align = (WD_ALIGN_PARAGRAPH.CENTER
                         if is_head or len(str(val).strip()) <= 4 else None)
                _fill_cell(cells[j], val, bold=is_head, size=9,
                           align=align, fill="E7E6E6" if is_head else None)

    def save(self, path):
        self.doc.save(path)
        _patch_zoom(path)


def _patch_zoom(path):
    """python-docx writes a <w:zoom/> missing the required percent attr; fix it."""
    import zipfile
    import shutil
    tmp = path + ".tmp"
    with zipfile.ZipFile(path, "r") as zin, \
         zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/settings.xml":
                s = data.decode("utf-8")
                s = re.sub(r"<w:zoom(?![^>]*w:percent)([^>/]*)/>",
                           r'<w:zoom w:percent="100"\1/>', s)
                data = s.encode("utf-8")
            zout.writestr(it, data)
    shutil.move(tmp, path)


# ===========================================================================
#  PAGE PARSING
# ===========================================================================
def _table_bboxes(page):
    try:
        return list(page.find_tables())
    except Exception:
        return []


def _inside_any(y, tables):
    for t in tables:
        x0, top, x1, bottom = t.bbox
        if top - 1 <= y <= bottom + 1:
            return True
    return False


def _col_widths(table_obj, content_twips):
    """Relative column widths (twips) derived from the table's geometry."""
    try:
        x0, top, x1, bottom = table_obj.bbox
        # use the first row's cell boundaries to find column edges
        cells = [c for c in table_obj.rows[0].cells if c is not None]
        edges = sorted(set([round(c[0]) for c in cells] + [round(c[2]) for c in cells]))
        if len(edges) < 2:
            raise ValueError
        spans = [edges[i + 1] - edges[i] for i in range(len(edges) - 1)]
        total = float(sum(spans)) or 1.0
        return [max(600, int(content_twips * s / total)) for s in spans]
    except Exception:
        return None


def collect_elements(pdf, start_page, start_top, content_twips):
    """Walk from (start_page, start_top) to the document end, producing an
    ordered list of elements:
        ("heading", title)
        ("table", rows, widths)
        ("para", text)
    Page footers / page numbers are dropped. Items above start_top on the first
    page are skipped (that's the pre-annexure body)."""
    elements = []
    for pi in range(start_page, len(pdf.pages)):
        page = pdf.pages[pi]
        tables = _table_bboxes(page)
        try:
            lines = page.extract_text_lines()
        except Exception:
            lines = []

        items = []  # (top, kind, payload)
        for ln in lines:
            cy = (ln["top"] + ln["bottom"]) / 2.0
            if _inside_any(cy, tables):
                continue
            if pi == start_page and ln["top"] < start_top - 1:
                continue
            txt = ln.get("text", "")
            if not txt or not txt.strip():
                continue
            if is_page_noise(txt):
                continue
            items.append((ln["top"], "text", txt))

        for t in tables:
            if pi == start_page and t.bbox[1] < start_top - 1:
                continue
            items.append((t.bbox[1], "table", t))

        items.sort(key=lambda x: x[0])

        for top, kind, payload in items:
            if kind == "table":
                try:
                    rows = payload.extract()
                except Exception:
                    continue
                rows = [[clean_cell(c or "") for c in r]
                        for r in rows if r is not None]
                rows = [r for r in rows if any(c for c in r)]
                if not rows:
                    continue
                elements.append(("table", rows, _col_widths(payload, content_twips)))
            else:
                if is_annexure_heading(payload):
                    elements.append(("heading", clean_text(payload)))
                else:
                    elements.append(("para", clean_text(payload)))
    return elements


def merge_tables(elements):
    """Stitch consecutive table elements that share a column count into one
    continuous table (multi-page tables split by pdfplumber). A continuation
    segment that repeats the header row has that row dropped."""
    merged = []
    for el in elements:
        if el[0] == "table" and merged and merged[-1][0] == "table":
            prev_rows, prev_widths = merged[-1][1], merged[-1][2]
            rows, widths = el[1], el[2]
            prev_ncol = max(len(r) for r in prev_rows)
            ncol = max(len(r) for r in rows)
            if ncol == prev_ncol:
                header = prev_rows[0]
                add = rows
                if rows and _rows_equal(rows[0], header):
                    add = rows[1:]
                merged[-1] = ("table", prev_rows + add, prev_widths or widths)
                continue
        merged.append(el)
    return merged


def _rows_equal(a, b):
    norm = lambda r: [re.sub(r"\s+", " ", (c or "")).strip().lower() for c in r]
    return norm(a) == norm(b)


def find_annexure_start(pdf):
    """Return (page_index, top_y, title) of the first annexure heading, or None."""
    for pi, page in enumerate(pdf.pages):
        try:
            lines = page.extract_text_lines()
        except Exception:
            lines = []
        for ln in lines:
            txt = ln.get("text", "")
            if is_annexure_heading(txt):
                return pi, ln["top"], clean_text(txt)
    return None


def convert(pdf_path, out_path, verbose=True):
    with pdfplumber.open(pdf_path) as pdf:
        start = find_annexure_start(pdf)
        if start is None:
            print("  No annexure found in %s — nothing to export." %
                  os.path.basename(pdf_path))
            return None
        start_page, start_top, title = start
        if verbose:
            print("  Annexure starts on page %d: %r" % (start_page + 1, title))

        b = DocBuilder()
        elements = collect_elements(pdf, start_page, start_top, b.content_twips)
        elements = merge_tables(elements)

        ntab = sum(1 for e in elements if e[0] == "table")
        for el in elements:
            if el[0] == "heading":
                b.heading(el[1])
            elif el[0] == "para":
                if el[1]:
                    b.para(el[1])
            elif el[0] == "table":
                b.table(el[1], widths=el[2], header=True)
        b.save(out_path)
        if verbose:
            print("  Exported %d element(s), %d table(s)." % (len(elements), ntab))
    return out_path


# ===========================================================================
#  CLI
# ===========================================================================
def _default_out(subdir):
    root = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(root, "output", subdir)
    os.makedirs(d, exist_ok=True)
    return d


def main():
    ap = argparse.ArgumentParser(
        description="Extract only the annexures from PDF(s) into Word .docx, "
                    "preserving tables and text.")
    ap.add_argument("input", help="PDF file or folder of PDFs")
    ap.add_argument("-o", "--output",
                    help="output .docx path (single file) or output dir (folder)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        pdfs = [os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
                if f.lower().endswith(".pdf")]
        outdir = args.output or _default_out("annexures")
        os.makedirs(outdir, exist_ok=True)
        jobs = [(p, os.path.join(outdir,
                 os.path.splitext(os.path.basename(p))[0] + ".annexures.docx"))
                for p in pdfs]
    else:
        pdfs = [args.input]
        if args.output and args.output.lower().endswith(".docx"):
            out = args.output
        else:
            base = os.path.splitext(os.path.basename(args.input))[0]
            outdir = args.output or _default_out("annexures")
            os.makedirs(outdir, exist_ok=True)
            out = os.path.join(outdir, base + ".annexures.docx")
        jobs = [(args.input, out)]

    if not pdfs:
        print("No PDFs found.")
        sys.exit(1)

    for pdf, out in jobs:
        print("Processing %s ..." % os.path.basename(pdf))
        try:
            res = convert(pdf, out)
            if res:
                print("  -> %s" % res)
        except Exception as e:
            print("  FAILED: %s" % e)


if __name__ == "__main__":
    main()

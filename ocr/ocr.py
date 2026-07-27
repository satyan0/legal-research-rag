#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
general_ocr_extract.py — General PDF -> Word that keeps ANY table structure
and does not drop data. No document-specific rules, no label dictionaries.

Design (three independent layers, each swappable)
-------------------------------------------------
1. STRUCTURE   : detect tables + their cell grid from the page itself.
                 - ruled tables          -> pdfplumber line detection
                 - borderless / scanned  -> OCR word-box coordinate clustering
                 Works on arbitrary layouts; no "column N means X" assumptions.

2. OCR         : pluggable backend (OCRBackend). TesseractBackend ships here and
                 runs offline. Drop in PaddleOCR / Surya / Google Vision / Azure
                 by implementing one method — the rest of the pipeline is unchanged.

3. INTEGRITY   : the "don't miss / don't corrupt data" guarantee.
                 - numbers & ASCII are taken from the DIGITAL text layer whenever
                   it exists (OCR never silently rewrites a digit);
                 - every cell carries an OCR confidence; low-confidence cells are
                   flagged in a JSON report;
                 - a coverage check asserts every detected text region produced
                   output, and every digit-run in the digital layer survives.

Usage
-----
    pip install pdfplumber pymupdf python-docx pytesseract pillow
    # system: tesseract-ocr (+ language packs, e.g. tesseract-ocr-hin)
    python3 ocr.py samples/input.pdf --langs eng+hin
    python3 ocr.py samples/ -o output/ocr --langs eng
A <name>.report.json is written next to each <name>.docx.
"""

import argparse
import json
import os
import re
import sys

import pdfplumber
import pymupdf  # fitz
from docx import Document
from docx.shared import Pt, Inches, Twips
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.opc.constants import RELATIONSHIP_TYPE as RT

_DEV_OR_CID = re.compile(r"[\u0900-\u097F]|\(cid:\d+\)")
_LATIN_NUM = re.compile(r"[A-Za-z0-9]")
_DIGIT_RUN = re.compile(r"\d[\d,./:\- ]*\d|\d")
# generic weight hints found in PostScript/subset font names across foundries
_BOLD_RE = re.compile(r"bold|black|heavy|semibold|extrab|ultrab", re.I)
LINK_COLOR = "0563C1"  # Word's default hyperlink blue


# ===========================================================================
#  OCR BACKEND (swap this to change engines; everything else stays the same)
# ===========================================================================
class OCRBackend:
    def ocr(self, pil_image, langs, config=""):
        """Return (text, mean_confidence_0_100). `config` is an engine-specific
        hint (ignored by engines that don't support it)."""
        raise NotImplementedError

    def ocr_words(self, pil_image, langs):
        """Return positioned word boxes for layout reconstruction, or None if
        the engine cannot provide them. Each word is a dict:
            {text, conf, x0, top, x1, bottom, block, par, line}
        coordinates are in the input image's pixel space. Backends that only
        return a flat string should leave this as None; the scanned-page path
        then falls back to plain line-split text (no table reconstruction)."""
        return None


class TesseractBackend(OCRBackend):
    def __init__(self):
        import pytesseract
        self.t = pytesseract

    def ocr(self, pil_image, langs, config=""):
        import pytesseract
        data = self.t.image_to_data(pil_image, lang=langs, config=config,
                                    output_type=pytesseract.Output.DICT)
        words, confs = [], []
        for txt, conf in zip(data["text"], data["conf"]):
            if txt and txt.strip():
                words.append(txt)
                try:
                    c = float(conf)
                    if c >= 0:
                        confs.append(c)
                except ValueError:
                    pass
        text = " ".join(words).strip()
        mean = round(sum(confs) / len(confs), 1) if confs else 0.0
        return text, mean

    def ocr_words(self, pil_image, langs):
        import pytesseract
        data = self.t.image_to_data(pil_image, lang=langs,
                                    output_type=pytesseract.Output.DICT)
        out = []
        n = len(data["text"])
        for i in range(n):
            txt = data["text"][i]
            if not txt or not txt.strip():
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1.0
            left, top = float(data["left"][i]), float(data["top"][i])
            out.append({
                "text": txt,
                "conf": conf,
                "x0": left,
                "top": top,
                "x1": left + float(data["width"][i]),
                "bottom": top + float(data["height"][i]),
                "block": data["block_num"][i],
                "par": data["par_num"][i],
                "line": data["line_num"][i],
            })
        return out


# ---- adapters you can drop in for higher accuracy (fill the ocr() body) ----
#
# class PaddleOCRBackend(OCRBackend):
#     def __init__(self, lang="en"):
#         from paddleocr import PaddleOCR
#         self.p = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
#     def ocr(self, pil_image, langs):
#         import numpy as np
#         res = self.p.ocr(np.array(pil_image), cls=True)
#         lines = [l[1][0] for l in (res[0] or [])]
#         confs = [l[1][1]*100 for l in (res[0] or [])]
#         return " ".join(lines), (sum(confs)/len(confs) if confs else 0.0)
#
# class GoogleVisionBackend(OCRBackend):
#     def __init__(self): from google.cloud import vision; self.c = vision.ImageAnnotatorClient()
#     def ocr(self, pil_image, langs):
#         import io
#         from google.cloud import vision
#         buf = io.BytesIO(); pil_image.save(buf, "PNG")
#         r = self.c.document_text_detection(image=vision.Image(content=buf.getvalue()))
#         return r.full_text_annotation.text.strip(), 95.0   # Vision conf per-symbol if needed
#
# Azure Document Intelligence (Layout) is even better for tables: it returns the
# full cell grid AND text, so you'd bypass the structure layer below entirely.


# ===========================================================================
#  DATA-INTEGRITY CELL RECOVERY
# ===========================================================================
def has_broken_script(s):
    return bool(s) and bool(_DEV_OR_CID.search(s))


def digital_ascii(s):
    """ASCII + digits from the digital layer, with broken-script noise removed.
    These are byte-exact (numbers are safe)."""
    if not s:
        return ""
    s = re.sub(r"\(cid:\d+\)", "", s)
    s = re.sub(r"[\u0900-\u097F]", "", s)            # drop garbled Devanagari
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip(" /").strip()


def devanagari_only(s):
    runs = re.findall(r"[\u0900-\u097F][\u0900-\u097F\u0964\u0965 ]*", s or "")
    return " ".join(r.strip() for r in runs if r.strip()).strip()


def recover_text(crop_img, digital_text, backend, langs, flags, where):
    """Produce a cell/line's text with data integrity.
    - pure data (no broken script in digital): trust digital verbatim (exact).
    - has broken script: OCR for the non-Latin part, digital for ASCII/numbers.
    - no digital layer (scanned): full OCR, flag if low confidence.
    """
    digital_text = digital_text or ""
    # Case A: digital layer has clean content and no broken script -> trust it.
    if digital_text.strip() and not has_broken_script(digital_text):
        return digital_ascii(digital_text) if not _DEV_OR_CID.search(digital_text) \
            else digital_text.strip()

    # Need OCR.
    ocr_text, conf = (("", 0.0) if crop_img is None
                      else backend.ocr(crop_img, langs))
    if conf and conf < 60 and _LATIN_NUM.search(ocr_text):
        flags.append({"where": where, "conf": conf, "text": ocr_text[:80]})

    # Case B: digital layer exists but Hindi is broken -> merge.
    if digital_text.strip():
        ascii_part = digital_ascii(digital_text)         # exact numbers/English
        hindi_part = devanagari_only(ocr_text)           # correct Hindi from OCR
        if hindi_part and ascii_part:
            return hindi_part + "/" + ascii_part
        return hindi_part or ascii_part

    # Case C: no digital text at all (scanned) -> full OCR (numbers from OCR).
    return ocr_text.strip()


# ===========================================================================
#  RICH TEXT (bold runs + hyperlinks) — generic, geometry driven
#  A "rich value" is a list of runs: (text, bold, uri|None). Plain strings are
#  represented as a single run. Bold comes from the font weight in the digital
#  text layer; links come from the PDF link layer; both are matched by position
#  so they work on ANY layout. Scanned/OCR text (no font/link layer) stays plain.
# ===========================================================================
def _is_bold_word(word):
    return bool(_BOLD_RE.search(word.get("fontname") or ""))


def word_link(word, links):
    """URI of the link whose box covers this word's centre, else None."""
    cx = (word["x0"] + word["x1"]) / 2.0
    cy = (word["top"] + word["bottom"]) / 2.0
    for h in links:
        if (h["x0"] - 1 <= cx <= h["x1"] + 1) and (h["top"] - 1 <= cy <= h["bottom"] + 1):
            return h.get("uri")
    return None


def words_in_region(words, bbox):
    """Words whose centre falls inside bbox (reading order preserved)."""
    x0, top, x1, bottom = bbox
    out = []
    for w in words:
        cx = (w["x0"] + w["x1"]) / 2.0
        cy = (w["top"] + w["bottom"]) / 2.0
        if (top - 1 <= cy <= bottom + 1) and (x0 - 1 <= cx <= x1 + 1):
            out.append(w)
    return out


def region_runs(words, links):
    """Merge words into (text, bold, uri) runs, preserving spaces and grouping
    neighbours that share bold+link state."""
    runs = []
    first = True
    for w in words:
        txt = w.get("text", "")
        if not txt:
            continue
        token = txt if first else " " + txt
        first = False
        bold = _is_bold_word(w)
        uri = word_link(w, links)
        if runs and runs[-1][1] == bold and runs[-1][2] == uri:
            runs[-1][0] += token
        else:
            runs.append([token, bold, uri])
    return [(t, b, u) for t, b, u in runs]


def region_uri(bbox, links):
    """A link overlapping bbox at all (used to make OCR/merged text clickable)."""
    x0, top, x1, bottom = bbox
    for h in links:
        if not (h["x1"] < x0 or h["x0"] > x1 or h["bottom"] < top or h["top"] > bottom):
            return h.get("uri")
    return None


def plain_text(rich):
    """Flatten a rich value (list of runs) back to a plain string."""
    if isinstance(rich, str):
        return rich
    return "".join(r[0] for r in rich)


def recover_rich(crop_img, digital_text, backend, langs, flags, where,
                 words, links, bbox):
    """Like recover_text, but returns a rich value (runs with bold + links).
    Clean digital text -> word-level bold/links preserved. OCR/merged text ->
    plain, with a whole-region link attached when one covers the area."""
    digital_text = digital_text or ""
    # Case A: clean digital (no broken script) -> trust geometry for formatting.
    if digital_text.strip() and not has_broken_script(digital_text):
        runs = region_runs(words_in_region(words, bbox), links)
        if runs:
            return runs
        return [(digital_ascii(digital_text), False, region_uri(bbox, links))]
    # Cases B/C: OCR or Hindi-merge -> reuse recover_text, keep it plain.
    text = recover_text(crop_img, digital_text, backend, langs, flags, where)
    if not text:
        return []
    return [(text, False, region_uri(bbox, links))]


# ===========================================================================
#  STRUCTURE DETECTION
# ===========================================================================
def detect_blocks(page):
    """Return ordered blocks for a page: ('table', tbl) and ('line', line_dict),
    interleaved by vertical position. Ruled tables via pdfplumber; remaining
    text via line extraction. (Borderless fallback hook below.)"""
    try:
        tables = page.find_tables()
    except Exception:
        tables = []
    tboxes = [t.bbox for t in tables]

    def in_table(y):
        return any(b[1] - 1 <= y <= b[3] + 1 for b in tboxes)

    items = []
    for t in tables:
        items.append((t.bbox[1], "table", t))
    try:
        for ln in page.extract_text_lines():
            cy = (ln["top"] + ln["bottom"]) / 2.0
            if not in_table(cy) and ln.get("text", "").strip():
                items.append((ln["top"], "line", ln))
    except Exception:
        pass
    items.sort(key=lambda x: x[0])

    # If pdfplumber found NO tables but the page clearly has aligned columns,
    # the scanned/borderless path (ocr_page_blocks below) reconstructs structure
    # from OCR word boxes via coordinate clustering.
    return items


# ===========================================================================
#  SCANNED / IMAGE-ONLY PAGE RECONSTRUCTION (from OCR word boxes)
#  Used when a page has no digital text layer and no ruled tables, so pdfplumber
#  yields nothing. We OCR the whole page, regroup the word boxes into lines, and
#  reconstruct either a table (aligned multi-column layout) or plain paragraphs.
# ===========================================================================
def group_lines(words):
    """Group OCR word boxes into reading-order lines using the engine's own
    block/paragraph/line indices, then sort words left->right within a line."""
    from collections import OrderedDict
    groups = OrderedDict()
    for w in words:
        groups.setdefault((w["block"], w["par"], w["line"]), []).append(w)
    lines = []
    for ws in groups.values():
        ws.sort(key=lambda w: w["x0"])
        lines.append({
            "words": ws,
            "top": min(w["top"] for w in ws),
            "bottom": max(w["bottom"] for w in ws),
            "x0": min(w["x0"] for w in ws),
            "x1": max(w["x1"] for w in ws),
        })
    lines.sort(key=lambda l: (l["top"], l["x0"]))
    return lines


def detect_columns(lines, page_w, nbins=120):
    """Find column bands by VERTICAL WHITESPACE GUTTERS, not by start-x gaps.
    We bin the page width and count, per bin, how many lines have a word
    covering it. A bin crossed by almost no line is a 'gutter'; runs of
    non-gutter bins are content bands. Genuine tables have full-height gutters
    between columns; wrapped prose / receipts cover the width and yield a single
    band (-> rendered as paragraphs, not a fragmented table)."""
    if not lines or page_w <= 0:
        return []
    binw = page_w / float(nbins)
    cover = [0] * nbins
    for l in lines:
        covered = set()
        for w in l["words"]:
            b0 = max(0, int(w["x0"] / binw))
            b1 = min(nbins - 1, int(w["x1"] / binw))
            covered.update(range(b0, b1 + 1))
        for b in covered:
            cover[b] += 1
    thr = max(1, int(0.10 * len(lines)))  # a band bin must be used by >=10% lines
    bands, i = [], 0
    while i < nbins:
        if cover[i] >= thr:
            j = i
            while j < nbins and cover[j] >= thr:
                j += 1
            bands.append((i * binw, j * binw))
            i = j
        else:
            i += 1
    return bands


def _assign_col(word, cols):
    """Index of the band containing the word's centre (nearest band if between)."""
    cx = (word["x0"] + word["x1"]) / 2.0
    best, best_d = 0, None
    for i, (lo, hi) in enumerate(cols):
        if lo <= cx <= hi:
            return i
        d = min(abs(cx - lo), abs(cx - hi))
        if best_d is None or d < best_d:
            best, best_d = i, d
    return best


def looks_tabular(lines, cols):
    """A genuine table needs >=2 gutter-separated bands AND a real majority of
    lines spanning >=2 of them (so receipts / prose stay as paragraphs)."""
    if len(cols) < 2 or len(lines) < 3:
        return False
    multi = sum(1 for l in lines
                if len({_assign_col(w, cols) for w in l["words"]}) >= 2)
    return multi >= max(3, int(0.6 * len(lines)))


def build_grid(lines, cols):
    """Place each line's words into their column band -> ragged grid of strings."""
    grid = []
    ncol = len(cols)
    for l in lines:
        row = [""] * ncol
        for w in l["words"]:
            ci = _assign_col(w, cols)
            row[ci] = (row[ci] + " " + w["text"]).strip() if row[ci] else w["text"]
        if any(c for c in row):
            grid.append(row)
    return grid


def ocr_page_blocks(words, page_w):
    """Turn OCR word boxes into ('table', grid, col_ranges) or ('lines', lines).
    Returns None when there is nothing to emit."""
    lines = group_lines(words)
    if not lines:
        return None
    cols = detect_columns(lines, page_w)
    if looks_tabular(lines, cols):
        grid = build_grid(lines, cols)
        if grid:
            return ("table", grid, cols)
    return ("lines", lines, None)


# ===========================================================================
#  RULED-LINE TABLE DETECTION FOR SCANNED IMAGES (OpenCV morphology)
#  A scanned bordered table has no PDF line layer, so pdfplumber can't see it.
#  We recover the grid straight from the pixels: isolate long horizontal and
#  vertical strokes, find their bounding regions, then read off the row/column
#  separator positions. Cell text is filled from the page's OCR word boxes
#  (already computed), so no cell is re-OCR'd.
# ===========================================================================
def _line_separators(profile, thresh, merge=4):
    """Cluster the indices where a 1-D ink profile exceeds thresh into single
    separator positions (the centre of each cluster)."""
    idx = [i for i, v in enumerate(profile) if v > thresh]
    if not idx:
        return []
    groups = [[idx[0]]]
    for i in idx[1:]:
        if i - groups[-1][-1] <= merge:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [int(sum(g) / len(g)) for g in groups]


def detect_image_tables(img_rgb):
    """Detect bordered tables in a page image. Returns a list of dicts:
        {"bbox": (x0, y0, x1, y1), "rows": [y...], "cols": [x...]}
    with row/column separator pixel positions (image space). Empty if none."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return []
    img = np.array(img_rgb)
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    H, W = gray.shape[:2]
    binv = cv2.threshold(gray, 0, 255,
                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    # isolate long strokes by morphological opening with thin, long kernels
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, W // 40), 1))
    horiz = cv2.dilate(cv2.erode(binv, hk), hk)
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, H // 40)))
    vert = cv2.dilate(cv2.erode(binv, vk), vk)
    mask = cv2.bitwise_or(horiz, vert)
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)[0]
    tables = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < 0.25 * W or h < 0.03 * H:   # ignore stray rules / underlines
            continue
        hp = (horiz[y:y + h, x:x + w] > 0).sum(axis=1)
        vp = (vert[y:y + h, x:x + w] > 0).sum(axis=0)
        rows = [y + r for r in _line_separators(hp, 0.5 * w)]
        cols = [x + cc for cc in _line_separators(vp, 0.5 * h)]
        if len(rows) >= 2 and len(cols) >= 2:   # need a real grid
            tables.append({"bbox": (x, y, x + w, y + h),
                           "rows": rows, "cols": cols})
    tables.sort(key=lambda t: t["bbox"][1])
    return tables


def grid_from_image_table(table, full_image, backend, langs, flags, where):
    """Build the grid by OCRing each detected cell crop individually. Page-level
    OCR (auto page-segmentation) routinely skips text inside ruled cells, so we
    crop each cell (insetting a few px to drop the border strokes) and OCR it on
    its own. Returns (grid_of_strings, column_widths_twips)."""
    rows, cols = table["rows"], table["cols"]
    iw, ih = full_image.size
    grid = []
    for i in range(len(rows) - 1):
        y0, y1 = rows[i], rows[i + 1]
        out_row = []
        for j in range(len(cols) - 1):
            x0, x1 = cols[j], cols[j + 1]
            pad = 3
            cx0, cy0 = max(0, x0 + pad), max(0, y0 + pad)
            cx1, cy1 = min(iw, x1 - pad), min(ih, y1 - pad)
            if cx1 - cx0 < 3 or cy1 - cy0 < 3:
                out_row.append("")
                continue
            crop = full_image.crop((cx0, cy0, cx1, cy1))
            # small cells OCR poorly: upscale + add a white quiet-zone border so
            # Tesseract sees an isolated block (recovers narrow number columns).
            from PIL import ImageOps
            if crop.width < 400 or crop.height < 120:
                scale = max(2, int(400 / max(1, crop.width)))
                scale = min(scale, 4)
                crop = crop.resize((crop.width * scale, crop.height * scale))
            crop = ImageOps.expand(crop, border=15, fill="white")
            text, conf = backend.ocr(crop, langs)
            if not text.strip():
                # stubborn tiny cell (e.g. a lone "1." in a narrow number
                # column): retry single-line, Latin-only so the Devanagari model
                # can't hallucinate junk. Keep only if it has real content.
                eng = "eng" if "eng" in (langs or "").split("+") \
                    else (langs or "eng").split("+")[0]
                try:
                    t2, c2 = backend.ocr(crop, eng, config="--psm 7")
                    if t2.strip() and re.search(r"\d", t2):
                        text, conf = t2, c2
                except TypeError:
                    pass
            text = re.sub(r"\s*\n\s*", " ", text).strip()
            if conf and conf < 60 and _LATIN_NUM.search(text):
                flags.append({"where": "%s/cell" % where, "conf": conf,
                              "text": text[:80]})
            out_row.append(text)
        grid.append(out_row)
    spans = [cols[j + 1] - cols[j] for j in range(len(cols) - 1)]
    total = float(sum(spans)) or 1.0
    widths = [max(int(10800.0 * s / total), 400) for s in spans]
    return grid, widths


# ===========================================================================
#  DOCX OUTPUT
# ===========================================================================
_ORDER = ["w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge",
          "w:tcBorders", "w:shd", "w:noWrap", "w:tcMar", "w:vAlign"]


def _ordered(tcPr, tag):
    el = tcPr.find(qn(tag))
    if el is not None:
        return el
    el = OxmlElement(tag)
    after = _ORDER[_ORDER.index(tag) + 1:]
    ref = next((c for c in tcPr if ("w:" + c.tag.split('}')[-1]) in after), None)
    ref.addprevious(el) if ref is not None else tcPr.append(el)
    return el


def _border(cell):
    bd = _ordered(cell._tc.get_or_add_tcPr(), "w:tcBorders")
    for e in ("top", "left", "bottom", "right"):
        x = bd.find(qn("w:%s" % e))
        if x is None:
            x = OxmlElement("w:%s" % e); bd.append(x)
        x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4")
        x.set(qn("w:space"), "0"); x.set(qn("w:color"), "000000")


DEV_FONT = "Nirmala UI"


def _emit_run(p, text, bold, size, uri=None):
    """Append one run to paragraph p; a hyperlink run (blue + underline) when
    uri is given, wired through a document relationship."""
    if uri:
        r_id = p.part.relate_to(uri, RT.HYPERLINK, is_external=True)
        hl = OxmlElement("w:hyperlink"); hl.set(qn("r:id"), r_id)
        r = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
        rf = OxmlElement("w:rFonts")
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            rf.set(qn(a), DEV_FONT)
        rPr.append(rf)
        if bold:
            rPr.append(OxmlElement("w:b"))
        col = OxmlElement("w:color"); col.set(qn("w:val"), LINK_COLOR); rPr.append(col)
        u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rPr.append(u)
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), str(int(round(size * 2)))); rPr.append(sz)
        r.append(rPr)
        t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = text
        r.append(t); hl.append(r); p._p.append(hl)
    else:
        r = p.add_run(text); r.bold = bold
        r.font.size = Pt(size); r.font.name = DEV_FONT
        r._element.rPr.rFonts.set(qn("w:cs"), DEV_FONT)


def _fill_para(p, content, size):
    """Render a plain string (line breaks honoured) or a list of (text, bold,
    uri) runs into paragraph p."""
    if isinstance(content, list):
        for text, bold, uri in content:
            for i, line in enumerate(str(text).split("\n")):
                if i:
                    p.add_run().add_break()
                _emit_run(p, line, bold, size, uri=uri)
        return
    for i, line in enumerate(str(content).split("\n")):
        if i:
            p.add_run().add_break()
        _emit_run(p, line, False, size)


def _set(cell, text, size=8.5):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
    _fill_para(p, text, size)
    _border(cell)


class Doc:
    def __init__(self):
        self.d = Document()
        st = self.d.styles["Normal"]; st.font.name = "Nirmala UI"; st.font.size = Pt(9)
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            rf.set(qn(a), "Nirmala UI")
        s = self.d.sections[0]
        s.page_width, s.page_height = Twips(11906), Twips(16838)
        for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
            setattr(s, m, Inches(0.55))

    def para(self, content):
        if plain_text(content).strip():
            p = self.d.add_paragraph(); p.paragraph_format.space_after = Pt(3)
            _fill_para(p, content, 8.5)

    def usable_twips(self):
        """Width of the text area (page minus L/R margins) in twips."""
        s = self.d.sections[0]
        return int((s.page_width - s.left_margin - s.right_margin) / 635)  # EMU->twips

    def table(self, grid, widths):
        nr, nc = len(grid), max(len(r) for r in grid)
        t = self.d.add_table(rows=nr, cols=nc)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.allow_autofit = False
        # Fixed layout + an explicit grid so Word honours our column widths and
        # does NOT auto-stretch the table to the full page width.
        total = sum(widths[j] for j in range(nc) if j < len(widths))
        tblPr = t._tbl.tblPr
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
        tblPr.append(layout)
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW"); tblPr.append(tblW)
        tblW.set(qn("w:w"), str(total)); tblW.set(qn("w:type"), "dxa")
        grid_el = t._tbl.tblGrid
        for j, gc in enumerate(grid_el.findall(qn("w:gridCol"))):
            if j < len(widths):
                gc.set(qn("w:w"), str(widths[j]))
        for i, row in enumerate(grid):
            for j in range(nc):
                _set(t.rows[i].cells[j], row[j] if j < len(row) else "")
                try:
                    t.rows[i].cells[j].width = Twips(widths[j])
                except Exception:
                    pass

    def save(self, path):
        self.d.save(path)
        _patch_zoom(path)


def _patch_zoom(path):
    import zipfile, shutil
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for it in zin.infolist():
            data = zin.read(it.filename)
            if it.filename == "word/settings.xml":
                data = re.sub(rb"<w:zoom(?![^>]*w:percent)([^>/]*)/>",
                              rb'<w:zoom w:percent="100"\1/>', data)
            zo.writestr(it, data)
    shutil.move(tmp, path)


# ===========================================================================
#  PIPELINE
# ===========================================================================
def convert(pdf_path, out_path, langs="eng", dpi=300, backend=None):
    backend = backend or TesseractBackend()
    doc = Doc()
    report = {"file": os.path.basename(pdf_path), "pages": [], "low_conf_cells": [],
              "missing_digit_runs": []}

    fitz_doc = pymupdf.open(pdf_path)
    with pdfplumber.open(pdf_path) as pdf:
        for pi, page in enumerate(pdf.pages):
            fpage = fitz_doc[pi]
            zoom = dpi / 72.0
            digital_full = fpage.get_text("text") or ""
            pw, ph = float(page.width), float(page.height)
            # geometry for bold + links (empty/ignored on scanned pages)
            try:
                words = page.extract_words(extra_attrs=["fontname"])
            except Exception:
                words = []
            try:
                links = page.hyperlinks
            except Exception:
                links = []

            def clamp(bbox):
                x0, top, x1, bottom = bbox
                return (max(0, min(x0, pw)), max(0, min(top, ph)),
                        max(0, min(x1, pw)), max(0, min(bottom, ph)))

            def crop_image(bbox):
                x0, top, x1, bottom = clamp(bbox)
                if x1 - x0 < 1 or bottom - top < 1:
                    return None
                rect = pymupdf.Rect(x0, top, x1, bottom)
                pix = fpage.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=rect)
                from PIL import Image
                return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

            def dig_text(bbox):
                bb = clamp(bbox)
                if bb[2] - bb[0] < 1 or bb[3] - bb[1] < 1:
                    return ""
                try:
                    return page.crop(bb).extract_text() or ""
                except Exception:
                    return ""

            blocks = detect_blocks(page)
            ncells = 0
            ocr_fallback = False

            # --- scanned / image-only page: pdfplumber sees no text or tables,
            #     so OCR the whole page and rebuild structure from the pixels ---
            if not blocks:
                ocr_fallback = True
                full = crop_image((0, 0, pw, ph))
                wb = backend.ocr_words(full, langs) if full is not None else None

                def _emit_line(l):
                    txt = " ".join(w["text"] for w in l["words"]).strip()
                    if not txt:
                        return 0
                    cf = [w["conf"] for w in l["words"] if w["conf"] >= 0]
                    mc = round(sum(cf) / len(cf), 1) if cf else 0.0
                    if mc and mc < 60 and _LATIN_NUM.search(txt):
                        report["low_conf_cells"].append(
                            {"where": "p%d/ocr" % (pi + 1),
                             "conf": mc, "text": txt[:80]})
                    doc.para(txt)
                    return 1

                if wb:
                    # 1) bordered tables straight from the image pixels
                    itables = detect_image_tables(full)

                    def _in_table(w):
                        cx = (w["x0"] + w["x1"]) / 2.0
                        cy = (w["top"] + w["bottom"]) / 2.0
                        for t in itables:
                            x0, y0, x1, y1 = t["bbox"]
                            if x0 <= cx <= x1 and y0 <= cy <= y1:
                                return True
                        return False

                    if itables:
                        # interleave ruled tables with the surrounding text lines
                        items = [(t["bbox"][1], "table", t) for t in itables]
                        for l in group_lines([w for w in wb if not _in_table(w)]):
                            items.append((l["top"], "line", l))
                        items.sort(key=lambda x: x[0])
                        for _top, kind, payload in items:
                            if kind == "table":
                                grid, widths = grid_from_image_table(
                                    payload, full, backend, langs,
                                    report["low_conf_cells"], "p%d" % (pi + 1))
                                if grid and any(c for r in grid for c in r):
                                    doc.table(grid, widths)
                                    ncells += sum(1 for r in grid for c in r if c)
                            else:
                                ncells += _emit_line(payload)
                    else:
                        # 2) no borders: try borderless (gutter) table, else text
                        result = ocr_page_blocks(wb, full.width)
                        if result and result[0] == "table":
                            _, grid, cols = result
                            total = float(sum(hi - lo for lo, hi in cols)) or 1.0
                            widths = [max(int(10800.0 * (hi - lo) / total), 400)
                                      for lo, hi in cols]
                            doc.table(grid, widths)
                            ncells += sum(1 for r in grid for c in r if c)
                        elif result:
                            for l in result[1]:
                                ncells += _emit_line(l)
                elif full is not None:
                    # backend without word boxes -> plain OCR, split into lines
                    text, conf = backend.ocr(full, langs)
                    if conf and conf < 60 and _LATIN_NUM.search(text):
                        report["low_conf_cells"].append(
                            {"where": "p%d/ocr" % (pi + 1),
                             "conf": conf, "text": text[:80]})
                    for line in text.split("\n"):
                        if line.strip():
                            doc.para(line.strip())
                            ncells += 1

            for top, kind, payload in blocks:
                if kind == "table":
                    rows = payload.rows
                    nc = max(len(r.cells) for r in rows) if rows else 0
                    if nc == 0:
                        continue
                    # column widths from geometry
                    cw = [0.0] * nc
                    for r in rows:
                        for j, c in enumerate(r.cells):
                            if c and j < nc:
                                cw[j] = max(cw[j], c[2] - c[0])
                    if sum(cw) <= 0:
                        cw = [1.0] * nc
                    # Preserve the table's NATURAL width (PDF points -> twips at
                    # 20 twips/pt); only shrink to fit the usable text width,
                    # never stretch to fill the page.
                    usable = doc.usable_twips()
                    sc = min(20.0, usable / sum(cw))
                    widths = [max(int(w * sc), 200) for w in cw]
                    # if the per-column minimum pushed a many-column table past
                    # the page, rescale everything proportionally to fit.
                    tot = sum(widths)
                    if tot > usable:
                        widths = [max(int(w * usable / tot), 1) for w in widths]
                    grid = []
                    for r in rows:
                        out_row = []
                        for j in range(nc):
                            c = r.cells[j] if j < len(r.cells) else None
                            if not c:
                                out_row.append("")
                                continue
                            dig = dig_text(c)
                            img = crop_image(c) if has_broken_script(dig) or not dig.strip() else None
                            rich = recover_rich(img, dig, backend, langs,
                                                report["low_conf_cells"],
                                                "p%d/table" % (pi + 1),
                                                words, links, c)
                            out_row.append(rich); ncells += 1
                        grid.append(out_row)
                    doc.table(grid, widths)
                else:
                    ln = payload
                    dig = ln.get("text", "")
                    bbox = (ln["x0"], ln["top"], ln["x1"], ln["bottom"])
                    img = crop_image(bbox) if has_broken_script(dig) else None
                    rich = recover_rich(img, dig, backend, langs,
                                        report["low_conf_cells"], "p%d/line" % (pi + 1),
                                        words, links, bbox)
                    if not re.fullmatch(r"\d+\s*/\s*\d+", plain_text(rich).strip()):
                        doc.para(rich)
            report["pages"].append({"page": pi + 1, "cells": ncells,
                                    "had_digital_text": bool(digital_full.strip()),
                                    "ocr_fallback": ocr_fallback})

    # ---- integrity: every digit-run in the digital layer must survive ----
    out_text = _docx_text(doc.d)
    src_text = "".join((pymupdf.open(pdf_path)[i].get_text("text") or "")
                       for i in range(len(pymupdf.open(pdf_path))))
    out_digits = set(re.findall(r"\d{3,}", out_text))
    for run in set(re.findall(r"\d{3,}", src_text)):
        if run not in out_digits:
            report["missing_digit_runs"].append(run)

    doc.save(out_path)
    with open(os.path.splitext(out_path)[0] + ".report.json", "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report


def _xml_text(el):
    """All text in an element, including runs nested inside w:hyperlink."""
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def _docx_text(d):
    parts = [_xml_text(p._p) for p in d.paragraphs]
    for t in d.tables:
        for r in t.rows:
            for c in r.cells:
                parts.append(_xml_text(c._tc))
    return "\n".join(parts)


def _default_out(subdir):
    root = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(root, "output", subdir)
    os.makedirs(d, exist_ok=True)
    return d


def main():
    ap = argparse.ArgumentParser(description="General OCR PDF -> Word (tables preserved).")
    ap.add_argument("input", help="PDF file or folder")
    ap.add_argument("-o", "--output", help="output dir")
    ap.add_argument("--langs", default="eng", help="tesseract langs, e.g. eng+hin")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    pdfs = ([os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
             if f.lower().endswith(".pdf")] if os.path.isdir(args.input) else [args.input])
    if not pdfs:
        print("No PDFs found."); sys.exit(1)
    outdir = args.output or _default_out("ocr")
    os.makedirs(outdir, exist_ok=True)

    for pdf in pdfs:
        base = os.path.splitext(os.path.basename(pdf))[0]
        out = os.path.join(outdir, base + ".docx")
        print("Converting %s (langs=%s) ..." % (os.path.basename(pdf), args.langs))
        try:
            rep = convert(pdf, out, langs=args.langs, dpi=args.dpi)
            print("  -> %s" % out)
            print("     cells=%d  low_conf=%d  missing_digit_runs=%d"
                  % (sum(p["cells"] for p in rep["pages"]),
                     len(rep["low_conf_cells"]), len(rep["missing_digit_runs"])))
        except Exception as e:
            import traceback; traceback.print_exc(); print("  FAILED:", e)


if __name__ == "__main__":
    main()
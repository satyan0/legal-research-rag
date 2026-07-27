#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gem_to_word.py — Faithful GeM bid PDF -> Word (.docx) converter.

Why this exists
---------------
GeM (Government e-Marketplace) bid PDFs have two defects that break ordinary
PDF->Word converters:

  1. The Devanagari (Hindi) is stored with a broken font encoding (CID with no
     ToUnicode map). EVERY text extractor returns garbage Hindi, e.g.
     "लाभाथc" instead of "लाभार्थी". OCR fixes Hindi but corrupts the critical
     numbers/dates, so it is unusable for a bid.
  2. pdf2docx (the usual converter) silently DROPS content — bid number,
     GeMARPTS search strings, consignee names/addresses, EMD bank details.

This converter sidesteps both:
  * The ENGLISH and all numbers extract perfectly with pdfplumber, including the
    table structure pdf2docx loses. We trust pdfplumber for content + layout.
  * GeM bid labels are a fixed, standardised set. Each garbled Hindi label sits
    next to its clean English equivalent, so we match on the English anchor and
    restore the correct Hindi from LABELS below. This dictionary generalises
    across all GeM bids — only the data (bid no., items, consignee) differs.

Result: all content preserved, correct bilingual labels, intact numbers/tables.
Layout is faithful (not pixel-identical); the .docx is fully editable.

Usage
-----
    python3 gem_to_word.py samples/GeM-Bidding-9192819.pdf
    python3 gem_to_word.py samples/ -o output/gem
    python3 gem_to_word.py samples/input.pdf --keep-garbled

Requirements
------------
    pip install pdfplumber python-docx
Use the font "Nirmala UI" (ships with Windows) to view the Devanagari.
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
from docx.opc.constants import RELATIONSHIP_TYPE as RT

LINK_COLOR = "0563C1"  # Word's default hyperlink blue

DEV_FONT = "Nirmala UI"

# ===========================================================================
#  STANDARD GeM HINDI LABEL DICTIONARY
#  key   = English anchor (matched as a normalised substring of the cell)
#  value = correct bilingual label to emit
#  This is the reusable correction layer — labels are identical across GeM bids.
# ===========================================================================
LABELS = {
    # --- header ---
    "Bid Number": "बिड संख्या/Bid Number",
    "Dated": "दिनांक /Dated",
    "Bid Document": "बिड दस्तावेज़ / Bid Document",
    # --- section bands ---
    "Bid Details": "बिड विवरण/Bid Details",
    "EMD Detail": "ईएमडी विवरण/EMD Detail",
    "ePBG Detail": "ईपीबीजी विवरण /ePBG Detail",
    "MII Purchase Preference": "एमआईआई खरीद वरीयता/MII Purchase Preference",
    "MSE Purchase Preference": "एमएसई खरीद वरीयता/MSE Purchase Preference",
    # --- bid details keys ---
    "Bid End Date/Time": "बिड बंद होने की तारीख/समय /Bid End Date/Time",
    "Bid Opening Date/Time": "बिड खुलने की तारीख/समय /Bid Opening Date/Time",
    "Bid Offer Validity": "बिड पेशकश वैधता (बंद होने की तारीख से)/Bid Offer Validity (From End Date)",
    "Ministry/State Name": "मंत्रालय/राज्य का नाम/Ministry/State Name",
    "Department Name": "विभाग का नाम/Department Name",
    "Organisation Name": "संगठन का नाम/Organisation Name",
    "Office Name": "कार्यालय का नाम/Office Name",
    "Total Quantity": "कुल मात्रा/Total Quantity",
    "Item Category": "वस्तु श्रेणी /Item Category",
    "Searched Strings used in GeMARPTS": "GeMARPTS में खोजी गई स्ट्रिंग्स / Searched Strings used in GeMARPTS",
    "Searched Result generated in GeMARPTS": "GeMARPTS में खोजा गया परिणाम / Searched Result generated in GeMARPTS",
    "Relevant Categories selected for notification": "अधिसूचना के लिए चयनित प्रासंगिक श्रेणियाँ/ Relevant Categories selected for notification",
    "BOQ Title": "बीओक्यू शीर्षक/BOQ Title",
    "Minimum Average Annual Turnover of the bidder": "बिडर का न्यूनतम औसत वार्षिक टर्नओवर (3 वर्ष का) /Minimum Average Annual Turnover of the bidder (For 3 Years)",
    "Years of Past Experience Required": "उन्हीं/समान सेवा के लिए अपेक्षित विगत अनुभव के वर्ष/Years of Past Experience Required for same/similar service",
    "MSE Relaxation for Years Of Experience": "वर्षों के अनुभव एवं टर्नओवर से एमएसई को छूट प्राप्त है/ MSE Relaxation for Years Of Experience and Turnover",
    "Startup Relaxation for Years Of Experience": "स्टार्टअप के लिए अनुभव के वर्षों और टर्नओवर से छूट प्रदान की गई है/ Startup Relaxation for Years Of Experience and Turnover",
    "Document required from seller": "विक्रेता से मांगे गए दस्तावेज़/Document required from seller",
    "Do you want to show": "क्या आप निविदाकारी द्वारा अपलोड किए गए दस्तावेज़ों को निविदा में भाग लेने वाले सभी निविदाकारों को दिखाना चाहते हैं? संदर्भ मेनू है/Do you want to show documents uploaded by bidders to all bidders participated in bid?",
    "Minimum number of bids required to disable automatic bid extension": "बिड लगाने की समय सीमा स्वतः न बढ़ाने के लिए आवश्यक बिड की संख्या। / Minimum number of bids required to disable automatic bid extension",
    "Number of days for which Bid would be auto-extended": "दिनों की संख्या, जिनके लिए बिड लगाने की समय-सीमा बढ़ाई जाएगी। / Number of days for which Bid would be auto-extended",
    "Number of Auto Extension count": "ऑटो एक्सटेंशन अधिकतम कितनी बार किया जाना है। / Number of Auto Extension count",
    "Past Performance": "विगत प्रदर्शन/Past Performance",
    "Bid to RA enabled": "बिड से रिवर्स नीलामी सक्रिय किया/Bid to RA enabled",
    "RA Qualification Rule": "रिवर्स नीलामी योग्यता नियम/RA Qualification Rule",
    "Type of Bid": "बिड का प्रकार/Type of Bid",
    "Primary product category": "प्राथमिक उत्पाद श्रेणी/Primary product category",
    "Time allowed for Technical Clarifications": "तकनीकी मूल्यांकन के दौरान तकनीकी स्पष्टीकरण हेतु अनुमत समय /Time allowed for Technical Clarifications during technical evaluation",
    "Inspection Required": "निरीक्षण आवश्यक (सूचीबद्ध निरीक्षण प्राधिकरण /जेम के साथ पूर्व पंजीकृत एजेंसियों द्वारा)/Inspection Required (By Empanelled Inspection Authority / Agencies pre-registered with GeM)",
    "Estimated Bid Value": "अनुमानित बिड मूल्य / Estimated Bid Value",
    "Evaluation Method": "मूल्यांकन पद्धति/Evaluation Method",
    "Financial Document Required": "वित्तीय दस्तावेज़ की आवश्यकता है/ Financial Document Required",
    "Arbitration Clause": "मध्यस्थता खंड/Arbitration Clause",
    "Mediation Clause": "सुलह खंड/Mediation Clause",
    # --- EMD / ePBG ---
    "Required": "आवश्यकता/Required",
    "Advisory Bank": "एडवाइजरी बैंक/Advisory Bank",
    "ePBG Percentage": "ईपीबीजी प्रतिशत (%)/ePBG Percentage(%)",
    "Duration of ePBG required": "ईपीबीजी की आवश्यक अवधि (माह) /Duration of ePBG required (Months).",
    "EMD & Performance security should be in favour of Beneficiary, wherever it is applicable": (
        "(a).ईएमडी और संपादन जमानत राशि, जहां यह लागू होती है, लाभार्थी के पक्ष में होनी चाहिए। / "
        "EMD & Performance security should be in favour of Beneficiary, wherever it is applicable."),
    "Beneficiary": "लाभार्थी /Beneficiary",
    "Bid splitting not applied": "बोली विभाजन लागू नहीं किया गया/ Bid splitting not applied.",
    # --- MII / MSE ---
    "Purchase Preference to MSE OEMs available upto": "सूक्ष्म और लघु उद्यम मूल उपकरण निर्माताओं को खरीद में प्राथमिकता, यदि उनका मूल्य L1+X% तक की सीमा में हो / Purchase Preference to MSE OEMs available upto price within L1+X%",
    "Maximum Percentage of Bid quantity for MSE purchase preference": "सूक्ष्म और लघु उद्यम को खरीद में प्राथमिकता के लिए बिड की मात्रा का अधिकतम प्रतिशत / Maximum Percentage of Bid quantity for MSE purchase preference",
    # --- product / consignee blocks ---
    "Technical Specifications": "तकनीकी विशिष्टियाँ /Technical Specifications",
    "Consignees/Reporting Officer and Quantity": "परेषिती/रिपोर्टिंग अधिकारी तथा मात्रा/Consignees/Reporting Officer and Quantity",
    "S.No.": "क्र.सं./S.No.",
    "Consignee Reporting/Officer": "परेषिती/रिपोर्टिंग अधिकारी\nConsignee Reporting/Officer",
    "Address": "पता/Address",
    "Quantity": "मात्रा /Quantity",
    "Delivery Days": "डिलीवरी के दिन/Delivery Days",
    # --- sections / closing ---
    "Buyer Added Bid Specific Terms and Conditions": "क्रेता द्वारा जोड़ी गई बिड की विशेष शर्तें/Buyer Added Bid Specific Terms and Conditions",
    "Disclaimer": "अस्वीकरण/Disclaimer",
    "This Bid is also governed by the General Terms and Conditions": "यह बिड सामान्य शर्तों के अंतर्गत भी शासित है /This Bid is also governed by the General Terms and Conditions",
    "In terms of GeM GTC clause 26": (
        "जेम की सामान्य शर्तों के खंड 26 के संदर्भ में भारत के साथ भूमि सीमा साझा करने वाले देश के बिडर से खरीद पर "
        "प्रतिबंध के संबंध में भारत के साथ भूमि सीमा साझा करने वाले देश का कोई भी बिडर इस निविदा में बिड देने के लिए "
        "तभी पात्र होगा जब वह बिड देने वाला सक्षम प्राधिकारी के पास पंजीकृत हो। बिड में भाग लेते समय बिडर को इसका "
        "अनुपालन करना होगा और कोई भी गलत घोषणा किए जाने व इसका अनुपालन न करने पर अनुबंध को तत्काल समाप्त करने और "
        "कानून के अनुसार आगे की कानूनी कार्रवाई का आधार होगा।/In terms of GeM GTC clause 26 regarding Restrictions "
        "on procurement from a bidder of a country which shares a land border with India, any bidder from a country "
        "which shares a land border with India will be eligible to bid in this tender only if the bidder is "
        "registered with the Competent Authority. While participating in bid, Bidder has to undertake compliance of "
        "this and any false declaration and non-compliance of this would be a ground for immediate termination of "
        "the contract and further legal action in accordance with the laws."
    ),
    "Thank You": "---धन्यवाद/Thank You---",
}

# English anchors that should render as full-width grey section bands
SECTIONS = {"Bid Details", "EMD Detail", "ePBG Detail",
            "MII Purchase Preference", "MSE Purchase Preference"}

# English anchors that should render as bold headings (not bands, not kv)
HEADINGS = {"Buyer Added Bid Specific Terms and Conditions", "Disclaimer"}

# normalized section titles, used to strip running-header bleed from value cells
_SECTION_NORMS = {re.sub(r"[^a-z0-9]", "", s.lower()) for s in SECTIONS}

# Build a length-sorted match list once (longest ANCHOR first so specific
# anchors win, e.g. "Financial Document Required" before "Required")
_norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
_MATCHES = sorted(((a, _norm(a), v) for a, v in LABELS.items()),
                  key=lambda x: -len(x[0]))

_CID = re.compile(r"\(cid:\d+\)")
_DEV = re.compile(r"[\u0900-\u097F]")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_en(s):
    """Strip garbled Devanagari + cid tokens + control chars -> clean English."""
    if not s:
        return ""
    s = _CID.sub("", s)
    s = _DEV.sub("", s)
    s = _CTRL.sub(" ", s)
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip(" /\t").strip()


def clean_value(s):
    """Clean a value/paragraph but preserve line breaks (for addresses, lists).
    Also drops running-header / page-number bleed that pdfplumber sometimes
    pulls into cells that span a page break."""
    if not s:
        return ""
    out = []
    for line in s.split("\n"):
        raw = line
        # running section-header bleed (garbled Hindi line that is just a band title)
        if has_garble(raw) and _norm(clean_en(raw)) in _SECTION_NORMS:
            continue
        line = _CID.sub("", raw)
        line = _DEV.sub("", line)          # values carry no legit Devanagari
        line = _CTRL.sub(" ", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if re.fullmatch(r"\d+\s*/\s*\d+", line):   # "2 / 16" page number
            continue
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


def has_garble(raw):
    """True if the cell carries (broken) Hindi — i.e. it is a label/bilingual
    line eligible for restoration. Pure-English clauses return False and are
    left untouched, so they never get mangled into labels."""
    return bool(raw) and bool(_DEV.search(raw) or _CID.search(raw))


def match_label(garbled):
    """Return (anchor, full, cleaned_english) for the best standard-label match."""
    cleaned = clean_en(garbled)
    n = _norm(cleaned)
    if n:
        for anchor, anchor_n, full in _MATCHES:
            if anchor_n and anchor_n in n:
                return anchor, full, cleaned
    return None, None, cleaned


def restore_label(garbled, keep_garbled=False):
    """Map a garbled bilingual label to the correct standard GeM label,
    preserving any trailing value (e.g. 'Bid Number: GEM/2026/...')."""
    if keep_garbled:
        return garbled or ""
    anchor, full, cleaned = match_label(garbled)
    if not anchor:
        return cleaned
    tail = ""
    m = re.search(re.escape(anchor), cleaned, re.IGNORECASE)
    if m:
        rest = cleaned[m.end():]
        # only a colon-separated remainder is a real value (e.g. "Bid Number: GEM/..");
        # otherwise the remainder is part of the label itself ("(From End Date)")
        if rest.lstrip().startswith(":") and re.search(r"[A-Za-z0-9]", rest):
            tail = rest
    return full + tail


def label_anchor(garbled):
    """Matched English anchor (for SECTIONS/HEADINGS classification)."""
    return match_label(garbled)[0]


# ===========================================================================
#  RICH TEXT (bold runs + hyperlinks) extracted from pdfplumber word geometry
#  A "rich value" is a list of runs: (text, bold, uri|None).
# ===========================================================================
def _is_bold(word):
    return "Bold" in (word.get("fontname") or "")


def word_link(word, links):
    """URI of the hyperlink covering this word's centre, or None."""
    cx = (word["x0"] + word["x1"]) / 2.0
    cy = (word["top"] + word["bottom"]) / 2.0
    for h in links:
        if (h["x0"] - 1 <= cx <= h["x1"] + 1) and (h["top"] - 1 <= cy <= h["bottom"] + 1):
            return h.get("uri")
    return None


def words_in_region(words, top, bottom, x0=None, x1=None):
    """pdfplumber words whose centre falls inside the given box (reading order)."""
    out = []
    for w in words:
        cy = (w["top"] + w["bottom"]) / 2.0
        if not (top - 1 <= cy <= bottom + 1):
            continue
        if x0 is not None:
            cx = (w["x0"] + w["x1"]) / 2.0
            if not (x0 - 1 <= cx <= x1 + 1):
                continue
        out.append(w)
    return out


def region_runs(words, links):
    """Turn a list of (English) words into merged (text, bold, uri) runs,
    preserving spaces, grouping adjacent words that share bold+link state.
    Garbled Hindi / unmapped (cid) words are skipped."""
    runs = []
    first = True
    for w in words:
        txt = w.get("text", "")
        if not txt or _DEV.search(txt) or "(cid:" in txt:
            continue
        token = txt if first else " " + txt
        first = False
        bold = _is_bold(w)
        uri = word_link(w, links)
        if runs and runs[-1][1] == bold and runs[-1][2] == uri:
            runs[-1][0] += token
        else:
            runs.append([token, bold, uri])
    return [(t, b, u) for t, b, u in runs]


def region_uri(words, links):
    """First hyperlink found in a region (used to make a whole line clickable)."""
    for w in words:
        u = word_link(w, links)
        if u:
            return u
    return None


# ===========================================================================
#  DOCX BUILDING HELPERS
# ===========================================================================
_TCPR_ORDER = ["w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge",
               "w:tcBorders", "w:shd", "w:noWrap", "w:tcMar", "w:textDirection",
               "w:tcFit", "w:vAlign", "w:hideMark"]


def _ordered_child(tcPr, tag):
    el = tcPr.find(qn(tag))
    if el is not None:
        return el
    el = OxmlElement(tag)
    after = _TCPR_ORDER[_TCPR_ORDER.index(tag) + 1:]
    ref = None
    for child in tcPr:
        if ("w:" + child.tag.split("}")[-1]) in after:
            ref = child
            break
    ref.addprevious(el) if ref is not None else tcPr.append(el)
    return el


def _border(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = _ordered_child(tcPr, "w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        e = borders.find(qn("w:%s" % edge))
        if e is None:
            e = OxmlElement("w:%s" % edge)
            borders.append(e)
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")


def _shade(cell, fill):
    sh = _ordered_child(cell._tc.get_or_add_tcPr(), "w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)


def _emit_run(p, text, bold, size, uri=None):
    """Append a single run to paragraph p; if uri is given, emit a hyperlink run
    (blue + underlined) wired through a document relationship."""
    if uri:
        r_id = p.part.relate_to(uri, RT.HYPERLINK, is_external=True)
        hl = OxmlElement("w:hyperlink")
        hl.set(qn("r:id"), r_id)
        r = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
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
        r.append(t)
        hl.append(r)
        p._p.append(hl)
    else:
        r = p.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = DEV_FONT
        r._element.rPr.rFonts.set(qn("w:cs"), DEV_FONT)


def _fill_para(p, content, size, base_bold=False, uri=None):
    """Render content into paragraph p. content is either a plain string
    (line breaks honoured) or a list of (text, bold, uri) runs."""
    if isinstance(content, list):
        for text, bold, run_uri in content:
            _emit_run(p, text, bold or base_bold, size, uri=run_uri or uri)
        return
    for i, line in enumerate(str(content).split("\n")):
        if i:
            p.add_run().add_break()
        _emit_run(p, line, base_bold, size, uri=uri)


def _cell(cell, text, bold=False, size=8.5, align=None, fill=None, uri=None):
    if fill:
        _shade(cell, fill)
    cell.text = ""
    p = cell.paragraphs[0]
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(1)
    _fill_para(p, text, size, base_bold=bold, uri=uri)
    _border(cell)


class DocBuilder:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = DEV_FONT
        st.font.size = Pt(9)
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            rf.set(qn(a), DEV_FONT)
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Twips(11906), Twips(16838)
        for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
            setattr(sec, m, Inches(0.6))

    def band(self, text):
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.rows[0].cells[0]; c.width = Twips(10700)
        _cell(c, text, bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER, fill="D9D9D9")

    def heading(self, text, size=11):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(text); r.bold = True; r.font.size = Pt(size)

    def para(self, text, size=8.5, bold=False, after=4, align=None, uri=None):
        p = self.doc.add_paragraph()
        if align:
            p.alignment = align
        p.paragraph_format.space_after = Pt(after)
        _fill_para(p, text, size, base_bold=bold, uri=uri)

    def kv_rows(self, rows, w_label=4400, w_val=6300):
        """rows: list of (label, value). label already restored."""
        t = self.doc.add_table(rows=0, cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.allow_autofit = False
        for label, val in rows:
            cells = t.add_row().cells
            cells[0].width = Twips(w_label); cells[1].width = Twips(w_val)
            _cell(cells[0], label, bold=True)
            _cell(cells[1], val)

    def grid(self, header, data_rows, widths, header_fill="EFEFEF"):
        ncol = len(header)
        t = self.doc.add_table(rows=1, cols=ncol)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            c = t.rows[0].cells[j]; c.width = Twips(widths[j])
            _cell(c, h, bold=True, size=8, align=WD_ALIGN_PARAGRAPH.CENTER, fill=header_fill)
        for row in data_rows:
            cells = t.add_row().cells
            for j in range(ncol):
                cells[j].width = Twips(widths[j])
                val = row[j] if j < len(row) else ""
                al = WD_ALIGN_PARAGRAPH.CENTER if (j == 0 or len(str(val)) <= 4) else None
                _cell(cells[j], val, size=8, align=al)

    def save(self, path):
        self.doc.save(path)
        _patch_zoom(path)


def _patch_zoom(path):
    """python-docx default settings.xml has a zoom element missing the required
    percent attr; add it so the file validates cleanly."""
    import zipfile, shutil, tempfile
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
#  PAGE PARSING (interleave tables + text by vertical position)
# ===========================================================================
def _table_bboxes(page):
    try:
        return [(t.bbox, t) for t in page.find_tables()]
    except Exception:
        return []


def _inside(y, bboxes):
    for (x0, top, x1, bottom), _ in bboxes:
        if top - 1 <= y <= bottom + 1:
            return True
    return False


def _value_cell_bbox(tbl_obj, row_idx, col_idx):
    """Bounding box (x0, top, x1, bottom) of a table cell, aligned with the
    rows returned by .extract(); None if unavailable (e.g. merged cells)."""
    try:
        row_objs = tbl_obj.rows
        if row_idx < len(row_objs):
            cells = row_objs[row_idx].cells
            if col_idx < len(cells) and cells[col_idx] is not None:
                return cells[col_idx]
    except Exception:
        pass
    return None


def classify_and_emit_table(b, tbl_obj, keep_garbled, words, links):
    """Render one extracted table into the doc via builder b."""
    try:
        rows = tbl_obj.extract()
    except Exception:
        return
    rows = [[(c or "") for c in r] for r in rows if r is not None]
    if not rows:
        return
    ncol = max(len(r) for r in rows)

    # 5-col consignee table
    if ncol >= 5:
        header = []
        for j in range(5):
            cell = rows[0][j] if j < len(rows[0]) else ""
            header.append(cell if keep_garbled else
                          (restore_label(cell) if has_garble(cell) else clean_en(cell)))
        data = []
        for r in rows[1:]:
            data.append([clean_value(r[j]) if j < len(r) else "" for j in range(5)])
        b.grid(header, data, widths=[900, 2600, 4400, 1300, 1500])
        return

    # 2-col: key/value, section bands, or spec/BOQ link rows
    kv = []
    for i, r in enumerate(rows):
        left = r[0] if len(r) > 0 else ""
        right = r[1] if len(r) > 1 else ""
        anchor = label_anchor(left) if has_garble(left) else None
        # section band row (no value)
        if anchor in SECTIONS and not clean_en(right):
            if kv:
                b.kv_rows(kv); kv = []
            b.band(restore_label(left, keep_garbled))
            continue
        if keep_garbled:
            label = left
        elif has_garble(left):
            label = restore_label(left)
        else:
            label = clean_en(left)
        value = clean_value(right)
        # preserve bold + hyperlinks living in the value cell (e.g. "View File")
        if not keep_garbled and value:
            bbox = _value_cell_bbox(tbl_obj, i, 1)
            if bbox:
                x0, top, x1, bottom = bbox
                cw = words_in_region(words, top, bottom, x0, x1)
                if any(word_link(w, links) or _is_bold(w) for w in cw):
                    runs = region_runs(cw, links)
                    if runs:
                        value = runs
        if not label and not value:
            continue
        kv.append((label, value))
    if kv:
        b.kv_rows(kv)


def emit_text_line(b, ln, next_raw, keep_garbled, words, links):
    """Emit a standalone (non-table) text line as band / heading / paragraph.
    Pure-English lines (no garble) are never label-substituted, so clauses
    containing words like 'Past Performance' stay intact. Bold runs and
    hyperlinks are recovered from the underlying word geometry."""
    raw = ln.get("text", "") if isinstance(ln, dict) else (ln or "")
    if keep_garbled:
        anchor, text = None, (raw or "")
    elif has_garble(raw):
        anchor = label_anchor(raw)
        text = restore_label(raw)
    else:
        anchor, text = None, clean_value(raw)
    if not text or not text.strip():
        return
    region = (words_in_region(words, ln["top"], ln["bottom"])
              if isinstance(ln, dict) else [])
    if anchor in SECTIONS:
        b.band(text)
    elif anchor in HEADINGS:
        b.heading(text)
    elif anchor == "Thank You":
        b.para(text, size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    else:
        # product-name heading heuristic: a clean English line immediately
        # followed by the (garbled) "Technical Specifications" line.
        nxt = label_anchor(next_raw) if (next_raw and has_garble(next_raw)) else None
        is_heading = (anchor is None and not has_garble(raw)
                      and nxt == "Technical Specifications" and 0 < len(text) < 90)
        if is_heading:
            b.heading(text, size=11)
            return
        # pure-English clauses: keep exact text but recover word-level bold/links
        if not keep_garbled and not has_garble(raw):
            runs = region_runs(region, links)
            if runs:
                b.para(runs, size=8.5)
                return
        # restored bilingual labels: bold per existing rules; if a link covers
        # the line, make the whole (short) label clickable.
        bold = anchor in ("Technical Specifications", "Beneficiary",
                          "Consignees/Reporting Officer and Quantity",
                          "This Bid is also governed by the General Terms and Conditions")
        uri = region_uri(region, links)
        b.para(text, size=8.5, bold=bold, uri=uri if (uri and len(text) < 160) else None)


def convert(pdf_path, out_path, keep_garbled=False, verbose=True):
    b = DocBuilder()
    with pdfplumber.open(pdf_path) as pdf:
        for pi, page in enumerate(pdf.pages):
            bboxes = _table_bboxes(page)
            # word geometry + hyperlinks drive bold/link recovery
            try:
                words = page.extract_words(extra_attrs=["fontname"])
            except Exception:
                words = []
            try:
                links = page.hyperlinks
            except Exception:
                links = []
            # text lines outside tables
            try:
                lines = page.extract_text_lines()
            except Exception:
                lines = []
            items = []  # (top, kind, payload) ; text payload is the line dict
            for ln in lines:
                cy = (ln["top"] + ln["bottom"]) / 2.0
                if _inside(cy, bboxes):
                    continue
                txt = ln.get("text", "")
                if txt and txt.strip():
                    items.append((ln["top"], "text", ln))
            for (x0, top, x1, bottom), tbl in bboxes:
                items.append((top, "table", tbl))
            items.sort(key=lambda x: x[0])

            # drop the running page footer label & "N / M" page numbers
            cleaned_items = []
            for top, kind, payload in items:
                if kind == "text":
                    ce = clean_en(payload.get("text", ""))
                    if re.fullmatch(r"\d+\s*/\s*\d+", ce):  # "1 / 16"
                        continue
                    if _norm(ce) in (_norm("Bid Details"),) and len(ce) < 14 and top > 700:
                        continue  # repeated footer band text near page bottom
                cleaned_items.append((top, kind, payload))

            # emit
            for idx, (top, kind, payload) in enumerate(cleaned_items):
                if kind == "table":
                    classify_and_emit_table(b, payload, keep_garbled, words, links)
                else:
                    nxt = None
                    for t2, k2, p2 in cleaned_items[idx + 1:]:
                        if k2 == "text":
                            nxt = p2.get("text", "")
                            break
                    emit_text_line(b, payload, nxt, keep_garbled, words, links)
            if verbose:
                print("  page %d/%d" % (pi + 1, len(pdf.pages)))
    b.save(out_path)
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
    ap = argparse.ArgumentParser(description="Convert GeM bid PDF(s) to Word.")
    ap.add_argument("input", help="PDF file or folder of PDFs")
    ap.add_argument("-o", "--output", help="output dir (default: alongside input)")
    ap.add_argument("--keep-garbled", action="store_true",
                    help="do NOT restore Hindi (debug raw extraction)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        pdfs = [os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
                if f.lower().endswith(".pdf")]
    else:
        pdfs = [args.input]
    if not pdfs:
        print("No PDFs found.")
        sys.exit(1)

    outdir = args.output or _default_out("gem")
    os.makedirs(outdir, exist_ok=True)

    for pdf in pdfs:
        base = os.path.splitext(os.path.basename(pdf))[0]
        out = os.path.join(outdir, base + ".docx")
        print("Converting %s ..." % os.path.basename(pdf))
        try:
            convert(pdf, out, keep_garbled=args.keep_garbled)
            print("  -> %s" % out)
        except Exception as e:
            print("  FAILED: %s" % e)


if __name__ == "__main__":
    main()
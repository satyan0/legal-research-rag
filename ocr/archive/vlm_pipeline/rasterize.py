#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rasterize.py — Phase 1: PDF -> page image(s).

One PNG per page at transcription DPI (300 by default). Multi-page PDFs are
handled here so the rest of the pipeline only ever deals with an ordered list of
single-page images; the markdown for each page is concatenated downstream in the
same order.

Backend
-------
Primary: PyMuPDF (fitz) — already in this repo's stack, no system dependency,
renders Devanagari cleanly. Optional: pdf2image/pdftoppm (set backend="pdf2image"),
which needs the poppler binaries installed on the system.

Usage
-----
    # library
    from vlm_pipeline.rasterize import rasterize_pdf, load_page_images
    pages = load_page_images("notice.pdf", dpi=300)          # in-memory PIL images
    paths = rasterize_pdf("notice.pdf", "out/", dpi=300)     # also written to disk

    # CLI
    python3 -m vlm_pipeline.rasterize samples/CCF_000095.pdf
    python3 -m vlm_pipeline.rasterize samples/ -o output/vlm/images --dpi 300
"""

import argparse
import os
import sys

from .config import DEFAULT_DPI, MIN_TRANSCRIBE_DPI, output_dir


def load_page_images(pdf_path, dpi=DEFAULT_DPI, backend="pymupdf"):
    """Render every page of a PDF to an in-memory list of PIL.Image (page order).

    No files are written — use this to pipe straight into the VLM. Pass
    `backend="pdf2image"` to use poppler instead of PyMuPDF.
    """
    if dpi < MIN_TRANSCRIBE_DPI:
        # not fatal — caller may be previewing — but warn loudly: low DPI is the
        # single most common cause of garbled Devanagari from the VLM.
        sys.stderr.write(
            "  WARNING: dpi=%d is below the %d transcription floor; "
            "Devanagari conjuncts may be misread.\n" % (dpi, MIN_TRANSCRIBE_DPI))
    if backend == "pdf2image":
        return _load_pdf2image(pdf_path, dpi)
    return _load_pymupdf(pdf_path, dpi)


def rasterize_pdf(pdf_path, out_dir=None, dpi=DEFAULT_DPI, backend="pymupdf"):
    """Render a PDF to one PNG per page on disk and return the ordered paths.

    Files are named ``<stem>.p001.png``, ``<stem>.p002.png``, … so lexical sort
    equals page order.
    """
    out_dir = out_dir or output_dir("images")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    images = load_page_images(pdf_path, dpi=dpi, backend=backend)
    paths = []
    for i, img in enumerate(images, start=1):
        p = os.path.join(out_dir, "%s.p%03d.png" % (stem, i))
        img.save(p, "PNG")
        paths.append(p)
    return paths


# ---- backend implementations -------------------------------------------
def _load_pymupdf(pdf_path, dpi):
    import pymupdf  # fitz
    from PIL import Image

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    out = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            out.append(img)
    return out


def _load_pdf2image(pdf_path, dpi):
    try:
        from pdf2image import convert_from_path
    except ImportError as e:
        raise RuntimeError("pdf2image not installed (pip install pdf2image)") from e
    # convert_from_path needs poppler (pdftoppm) on PATH.
    return convert_from_path(pdf_path, dpi=dpi, fmt="png")


# ===========================================================================
#  CLI
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(description="Phase 1: PDF -> page PNGs.")
    ap.add_argument("input", help="PDF file or folder")
    ap.add_argument("-o", "--output", help="output dir (default: output/vlm/images)")
    ap.add_argument("--dpi", type=int, default=DEFAULT_DPI,
                    help="render DPI (default %d; >=%d recommended)"
                         % (DEFAULT_DPI, MIN_TRANSCRIBE_DPI))
    ap.add_argument("--backend", default="pymupdf",
                    choices=["pymupdf", "pdf2image"],
                    help="rasterizer (default: pymupdf; pdf2image needs poppler)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        pdfs = [os.path.join(args.input, f) for f in sorted(os.listdir(args.input))
                if f.lower().endswith(".pdf")]
    else:
        pdfs = [args.input]
    if not pdfs:
        print("No PDFs found.")
        sys.exit(1)

    outdir = args.output or output_dir("images")
    for pdf in pdfs:
        try:
            paths = rasterize_pdf(pdf, outdir, dpi=args.dpi, backend=args.backend)
            print("%s -> %d page(s) @ %ddpi" % (os.path.basename(pdf), len(paths), args.dpi))
            for p in paths:
                print("   %s" % p)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("  FAILED %s: %s" % (os.path.basename(pdf), e))


if __name__ == "__main__":
    main()

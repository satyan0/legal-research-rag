#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config.py — shared constants and paths for the VLM notice pipeline.
"""

import os

# --- rasterization (Phase 1) ---------------------------------------------
# Devanagari conjuncts need real resolution or the VLM guesses. 250-300 DPI is
# the floor for reliable transcription; 110 DPI (preview quality) is NOT enough.
DEFAULT_DPI = 300
MIN_TRANSCRIBE_DPI = 250

# --- filesystem ----------------------------------------------------------
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
OCR_DIR = os.path.dirname(PKG_DIR)                      # .../ocr
SAMPLES_DIR = os.path.join(OCR_DIR, "samples")
OUTPUT_ROOT = os.path.join(OCR_DIR, "output", "vlm")   # pipeline artifacts land here


def output_dir(subdir=None):
    """Create and return an output directory under output/vlm/."""
    d = OUTPUT_ROOT if not subdir else os.path.join(OUTPUT_ROOT, subdir)
    os.makedirs(d, exist_ok=True)
    return d

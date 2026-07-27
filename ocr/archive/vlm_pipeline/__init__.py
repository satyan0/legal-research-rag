#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vlm_pipeline — faithful scanned-notice -> Word pipeline.

    PDF -> page image(s) -> VLM -> structured markdown -> docx -> validation

One extraction stage (a VLM), not three heuristic scripts. Success metric is
faithfulness (correct order, intact table + numbered list, accurate Hindi+English,
no invented marks), not typography. See CONTRACT.md for the exact output shape.

Phase status
------------
  Phase 0  Setup & contract ........ DONE  (CONTRACT.md, model.py, config.py)
  Phase 1  PDF -> images ........... DONE  (rasterize.py)
  Phase 2  VLM extraction .......... TODO  (extract.py — the new ocr.py)
  Phase 3  Markdown -> Word ........ TODO  (reuse hardened ../md_to_word.py)
  Phase 4  Validation loop ......... TODO  (validate.py)
"""

# Lazy attribute access (PEP 562): keeps `from vlm_pipeline import call_vlm`
# working without eagerly importing submodules — which would also avoid the
# runpy double-import warning when running `python -m vlm_pipeline.rasterize`.
_EXPORTS = {
    "DEFAULT_DPI": "config",
    "MIN_TRANSCRIBE_DPI": "config",
    "call_vlm": "model",
    "backend_name": "model",
    "model_name": "model",
    "load_page_images": "rasterize",
    "rasterize_pdf": "rasterize",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    import importlib
    return getattr(importlib.import_module("." + mod, __name__), name)


def __dir__():
    return sorted(__all__)

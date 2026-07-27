#!/usr/bin/env python3
"""
Streamlit UI for Docling PDF to Word Converter
Upload PDF files and download converted DOCX files
"""

import streamlit as st
import os
import time
import tempfile
import shutil
from pathlib import Path
import sys
import platform

import pymupdf  # fitz — used to detect whether a PDF carries a digital text layer

# Two engines, routed per file:
#   * fully-digital PDFs  -> ocr.py        (digits lifted byte-exact from the text layer)
#   * scanned / image PDFs -> docling       (ML layout + OCR)
from docling_to_word import build_converter, convert as docling_convert
from ocr import convert as ocr_convert


# ---------------------------------------------------------------------------
#  ROUTING: is this PDF "fully digital text"?
# ---------------------------------------------------------------------------
def is_fully_digital(pdf_path, min_chars_per_page=10):
    """True only if EVERY page has an extractable text layer (>= a few chars).

    Scanned/image pages return little or no text from get_text(), so a single
    image-only page makes the document 'not fully digital' -> Docling. Note: GeM
    bids with broken Hindi CID encoding still return characters here, so they
    correctly route to ocr.py (which is built to fix exactly that case)."""
    try:
        with pymupdf.open(pdf_path) as doc:
            if doc.page_count == 0:
                return False
            for page in doc:
                if len((page.get_text("text") or "").strip()) < min_chars_per_page:
                    return False
        return True
    except Exception:
        return False

# Page config
st.set_page_config(
    page_title="PDF to Word Converter",
    page_icon="📄",
    layout="centered"
)

# Initialize session state
if 'converter' not in st.session_state:
    st.session_state.converter = None
if 'converted_files' not in st.session_state:
    st.session_state.converted_files = {}

def get_docling_converter(ocr_engine, langs):
    """Lazily build (and cache) the Docling converter. Only called when a scanned
    PDF is encountered, so a fully-digital batch never downloads the ML models."""
    key = (ocr_engine, langs)
    if (st.session_state.get('converter') is None
            or st.session_state.get('converter_key') != key):
        with st.spinner(f"Initializing Docling ({ocr_engine}) for scanned PDF..."):
            st.session_state.converter = build_converter(ocr_engine, langs)
            st.session_state.converter_key = key
    return st.session_state.converter

def process_pdf(uploaded_file, ocr_engine, langs):
    """Route one PDF to ocr.py (digital) or Docling (scanned) and return the DOCX."""
    # Create temporary directory for this conversion
    with tempfile.TemporaryDirectory() as temp_dir:
        # Save uploaded PDF
        pdf_path = os.path.join(temp_dir, uploaded_file.name)
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Generate output path
        base_name = os.path.splitext(uploaded_file.name)[0]
        docx_path = os.path.join(temp_dir, f"{base_name}.docx")

        # Convert (routed by digital-vs-scanned detection)
        try:
            digital = is_fully_digital(pdf_path)
            t0 = time.time()
            if digital:
                report = ocr_convert(pdf_path, docx_path, langs=langs)
                secs = round(time.time() - t0, 1)
                pages = report.get('pages', [])
                ncells = sum(p.get('cells', 0) for p in pages)
                info = {
                    'seconds': secs,
                    'engine': 'ocr.py · digital text layer',
                    'pages': len(pages),
                    'summary': (f"{ncells} cells · "
                                f"{len(report.get('low_conf_cells', []))} low-conf · "
                                f"{len(report.get('missing_digit_runs', []))} missing digit-runs"),
                }
            else:
                converter = get_docling_converter(ocr_engine, langs)
                info = dict(docling_convert(pdf_path, docx_path, converter, write_md=False))
                info['engine'] = 'docling · ML layout + OCR'
                info.setdefault('summary',
                                f"{info.get('tables', '?')} tables · "
                                f"{info.get('paragraphs', '?')} paragraphs")

            # Read the converted file
            with open(docx_path, "rb") as f:
                docx_data = f.read()

            return {
                'success': True,
                'data': docx_data,
                'info': info,
                'filename': f"{base_name}.docx"
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'filename': uploaded_file.name
            }

# Main UI
st.title("📄 PDF to Word Converter")
st.markdown("Auto-routes each PDF: **fully-digital → `ocr.py`** (exact text/numbers), "
            "**scanned → Docling** (ML layout + OCR).")

# Settings section
with st.expander("⚙️ Settings", expanded=False):
    col1, col2 = st.columns(2)
    
    with col1:
        # OCR Engine selection
        default_ocr = "tesseract"
        ocr_engines = ["tesseract", "ocrmac", "easyocr", "rapidocr"]
        
        # Filter available engines based on platform
        if platform.system() != "Darwin" and "ocrmac" in ocr_engines:
            ocr_engines.remove("ocrmac")
        
        ocr_engine = st.selectbox(
            "OCR Engine",
            ocr_engines,
            index=ocr_engines.index(default_ocr) if default_ocr in ocr_engines else 0,
            help="Select OCR engine for text extraction"
        )
    
    with col2:
        # Language selection
        langs = st.text_input(
            "Languages",
            value="eng",
            help="Tesseract-style language codes (e.g., 'eng', 'eng+hin' for English+Hindi)"
        )
    
    # Pre-warm Docling (optional). Digital PDFs skip this and use ocr.py.
    if st.button("Pre-warm Docling (optional)", type="secondary"):
        try:
            get_docling_converter(ocr_engine, langs)
            st.success("Docling ready for scanned PDFs.")
        except Exception as e:
            st.error(f"Failed to initialize Docling: {e}")

# File upload section
st.markdown("---")
uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=['pdf'],
    accept_multiple_files=True,
    help="Select one or more PDF files to convert"
)

# Process files
if uploaded_files:
    # Convert button (converter is built lazily, only if a scanned PDF appears)
    if st.button("🔄 Convert to Word", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Clear previous conversions
        st.session_state.converted_files = {}

        # Process each file
        for i, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Converting {uploaded_file.name}...")
            progress_bar.progress((i + 1) / len(uploaded_files))

            result = process_pdf(uploaded_file, ocr_engine, langs)
            st.session_state.converted_files[uploaded_file.name] = result
        
        progress_bar.empty()
        status_text.empty()
        
        # Show results
        st.success(f"✅ Converted {len(uploaded_files)} file(s)")

# Display results and download buttons
if st.session_state.converted_files:
    st.markdown("---")
    st.markdown("### 📥 Download Converted Files")
    
    # Summary
    successful = sum(1 for r in st.session_state.converted_files.values() if r['success'])
    failed = len(st.session_state.converted_files) - successful
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Successful", successful)
    with col2:
        st.metric("Failed", failed)
    
    # Individual file downloads
    for original_name, result in st.session_state.converted_files.items():
        col1, col2, col3 = st.columns([3, 1, 1])
        
        with col1:
            if result['success']:
                info = result['info']
                st.text(f"✅ {original_name}")
                st.caption(f"{info.get('engine', '?')} — {info.get('summary', '')}")
            else:
                st.text(f"❌ {original_name}")
                if st.button(f"Show error", key=f"error_{original_name}"):
                    st.error(result['error'])

        with col2:
            if result['success']:
                info = result['info']
                st.text(f"{info['seconds']}s")
        
        with col3:
            if result['success']:
                st.download_button(
                    label="Download",
                    data=result['data'],
                    file_name=result['filename'],
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"download_{original_name}"
                )
    
    # Download all button (if multiple successful conversions)
    if successful > 1:
        st.markdown("---")
        # Create a zip file with all successful conversions
        import zipfile
        import io
        
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for original_name, result in st.session_state.converted_files.items():
                if result['success']:
                    zip_file.writestr(result['filename'], result['data'])
        
        st.download_button(
            label="📦 Download All as ZIP",
            data=zip_buffer.getvalue(),
            file_name="converted_documents.zip",
            mime="application/zip",
            type="primary"
        )

# Instructions
with st.sidebar:
    st.markdown("### 📖 How to use")
    st.markdown("""
    1. **Upload PDF files** using the file uploader
    2. **Configure settings** (optional):
       - Choose OCR engine
       - Set language codes
    3. **Click Convert** to process files
    4. **Download** your converted Word documents
    """)
    
    st.markdown("### 🔧 OCR Engines")
    st.markdown("""
    - **tesseract**: Universal, good accuracy
    - **ocrmac**: Fast, macOS only
    - **easyocr**: Good for multiple languages
    - **rapidocr**: Fast, lightweight
    """)
    
    st.markdown("### 🌐 Language Codes")
    st.markdown("""
    Common codes:
    - `eng` - English
    - `hin` - Hindi
    
    Multiple: `eng+hin`
    """)
#!/bin/bash

echo "🚀 Starting PDF to Word Converter UI..."
echo ""

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "❌ Streamlit not found. Installing..."
    pip install streamlit
fi

# Check if docling is installed
if ! python -c "import docling" &> /dev/null 2>&1; then
    echo "❌ Docling not found. Installing required packages..."
    pip install docling python-docx
    
    # Install OCR engines based on platform
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "📱 macOS detected. Installing ocrmac..."
        pip install ocrmac
    fi
fi

echo ""
echo "✅ All dependencies installed!"
echo ""
echo "🌐 Starting Streamlit app..."
echo "👉 Open your browser at http://localhost:8501"
echo ""

# Run the Streamlit app
streamlit run docling_ui.py
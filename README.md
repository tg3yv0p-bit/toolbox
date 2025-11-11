# Document Processing Toolbox

A comprehensive Python toolbox for document digitization and processing workflows.

## Features

- **OCR (Optical Character Recognition)**: Extract text from images and scanned documents
- **PDF Processing**: Split, merge, and extract content from PDFs
- **Image Processing**: Preprocess document images for better OCR results
- **Text Analysis**: Clean, normalize, and analyze extracted text
- **Document Classification**: Categorize documents based on content
- **Data Extraction**: Extract structured data from forms and invoices
- **Format Conversion**: Convert between different document formats

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from doc_toolbox import DocumentProcessor

# Initialize the processor
processor = DocumentProcessor()

# Extract text from an image
text = processor.extract_text_from_image("document.jpg")

# Process a PDF
pages = processor.process_pdf("document.pdf")

# Classify a document
category = processor.classify_document(text)
```

## Modules

- `ocr`: Optical character recognition capabilities
- `pdf`: PDF manipulation and processing
- `image`: Image preprocessing and enhancement
- `text`: Text cleaning and analysis
- `classification`: Document categorization
- `extraction`: Structured data extraction

## Requirements

See `requirements.txt` for a complete list of dependencies. Key dependencies include:
- pytesseract (OCR)
- pdf2image (PDF to image conversion)
- Pillow (image processing)
- opencv-python (advanced image processing)
- spacy (natural language processing)
- scikit-learn (machine learning for classification)

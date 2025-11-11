# Development Guide

This document provides information for developers working on the Document Processing Toolbox.

## Project Structure

```
doc-processing-toolbox/
├── doc_toolbox/           # Main package
│   ├── __init__.py       # Package initialization
│   ├── core.py           # Main DocumentProcessor class
│   ├── ocr.py            # OCR processing
│   ├── pdf.py            # PDF processing
│   ├── image.py          # Image preprocessing
│   ├── text.py           # Text processing and analysis
│   ├── classification.py # Document classification
│   ├── extraction.py     # Structured data extraction
│   └── cli.py            # Command-line interface
├── examples/             # Example scripts
│   ├── basic_usage.py
│   ├── batch_processing.py
│   └── training_example.py
├── tests/               # Unit tests
│   ├── __init__.py
│   ├── test_core.py
│   └── test_text.py
├── requirements.txt     # Dependencies
├── pyproject.toml       # Project configuration
├── config.toml         # Default configuration
└── README.md           # Project documentation
```

## Development Setup

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Install the package in development mode:
   ```bash
   pip install -e .
   ```

## Adding New Features

### Adding a New Processor

1. Create a new module in `doc_toolbox/` (e.g., `new_processor.py`)
2. Implement the processor class with appropriate methods
3. Add imports and initialization in `core.py`
4. Update `__init__.py` to expose the new processor
5. Add tests in `tests/`

### Adding New Classification Categories

1. Update the `predefined_categories` dictionary in `classification.py`
2. Add keywords for the new category
3. Update tests to include the new category

### Adding New Extraction Templates

1. Define the template in `extraction.py`
2. Add regex patterns for each field
3. Test with sample documents
4. Save templates to JSON files for sharing

## Testing

Run all tests:
```bash
python -m pytest tests/
```

Run specific test file:
```bash
python -m pytest tests/test_core.py
```

Run with coverage:
```bash
python -m pytest tests/ --cov=doc_toolbox
```

## Code Style

This project uses:
- Black for code formatting
- flake8 for linting
- Type hints where possible

Format code:
```bash
black doc_toolbox/ examples/
```

Lint code:
```bash
flake8 doc_toolbox/ examples/
```

## Dependencies

### Core Dependencies
- `pytesseract`: OCR functionality
- `pdf2image`: PDF to image conversion
- `Pillow`: Image processing
- `opencv-python`: Advanced image processing
- `PyPDF2`: PDF manipulation
- `pymupdf`: PDF text extraction

### Text Processing
- `spacy`: Natural language processing
- `nltk`: Text processing utilities
- `textstat`: Text statistics

### Machine Learning
- `scikit-learn`: Classification algorithms
- `numpy`: Numerical computing
- `pandas`: Data manipulation

### CLI
- `click`: Command-line interface

### Development
- `pytest`: Testing framework
- `black`: Code formatting
- `flake8`: Linting

## Configuration

The toolbox can be configured through:
1. Configuration dictionary passed to processors
2. `config.toml` file
3. Environment variables

## Performance Considerations

- Use batch processing for multiple documents
- Preprocess images for better OCR results
- Cache trained models for repeated use
- Consider memory usage when processing large documents

## External Dependencies

### Tesseract OCR
- Install Tesseract OCR on your system
- Download language packs as needed
- Ensure Tesseract is in your PATH or configure the path

### spaCy Models
- Download required spaCy models:
  ```bash
  python -m spacy download en_core_web_sm
  ```

### Poppler (for PDF processing)
- Install Poppler utilities for pdf2image
- On Ubuntu: `sudo apt-get install poppler-utils`
- On macOS: `brew install poppler`

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## Troubleshooting

### Common Issues

1. **Tesseract not found**: Install Tesseract and ensure it's in PATH
2. **spaCy model not found**: Download the required spaCy model
3. **PDF processing fails**: Install Poppler utilities
4. **Memory issues with large files**: Process files in chunks or reduce image resolution

### Debug Mode

Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

Or use the CLI with verbose flag:
```bash
doc-toolbox --verbose process document.pdf
```

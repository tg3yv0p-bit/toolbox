"""
Document Processing Toolbox

A comprehensive Python toolbox for document digitization and processing workflows.
"""

from .core import DocumentProcessor
from .ocr import OCRProcessor
from .pdf import PDFProcessor
from .image import ImageProcessor
from .text import TextProcessor
from .classification import DocumentClassifier
from .extraction import DataExtractor

__version__ = "0.1.0"
__author__ = "Document Processing Team"
__email__ = "team@example.com"

__all__ = [
    "DocumentProcessor",
    "OCRProcessor", 
    "PDFProcessor",
    "ImageProcessor",
    "TextProcessor",
    "DocumentClassifier",
    "DataExtractor",
]

"""
Core DocumentProcessor class that orchestrates all document processing capabilities.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union

from .ocr import OCRProcessor
from .pdf import PDFProcessor
from .image import ImageProcessor
from .text import TextProcessor
from .classification import DocumentClassifier
from .extraction import DataExtractor


class DocumentProcessor:
    """
    Main interface for document processing operations.
    
    This class provides a unified interface to all document processing capabilities
    including OCR, PDF processing, image preprocessing, text analysis, classification,
    and data extraction.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the DocumentProcessor with optional configuration.
        
        Args:
            config: Configuration dictionary for various processors
        """
        self.config = config or {}
        
        # Initialize all processors
        self.ocr = OCRProcessor(self.config.get('ocr', {}))
        self.pdf = PDFProcessor(self.config.get('pdf', {}))
        self.image = ImageProcessor(self.config.get('image', {}))
        self.text = TextProcessor(self.config.get('text', {}))
        self.classifier = DocumentClassifier(self.config.get('classification', {}))
        self.extractor = DataExtractor(self.config.get('extraction', {}))
    
    def extract_text_from_image(self, image_path: Union[str, Path]) -> str:
        """
        Extract text from an image file using OCR.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Extracted text as string
        """
        return self.ocr.extract_text(image_path)
    
    def process_pdf(self, pdf_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """
        Process a PDF file and extract content from all pages.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of dictionaries containing page content and metadata
        """
        return self.pdf.process_document(pdf_path)
    
    def preprocess_image(self, image_path: Union[str, Path], 
                        output_path: Optional[Union[str, Path]] = None) -> Union[str, Path]:
        """
        Preprocess an image for better OCR results.
        
        Args:
            image_path: Path to the input image
            output_path: Path to save the preprocessed image (optional)
            
        Returns:
            Path to the preprocessed image
        """
        return self.image.preprocess_for_ocr(image_path, output_path)
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        return self.text.clean(text)
    
    def classify_document(self, text: str) -> str:
        """
        Classify a document based on its content.
        
        Args:
            text: Document text content
            
        Returns:
            Document category
        """
        return self.classifier.classify(text)
    
    def extract_structured_data(self, text: str, template: str = 'invoice') -> Dict[str, Any]:
        """
        Extract structured data from document text.
        
        Args:
            text: Document text content
            template: Type of document template (invoice, receipt, form, etc.)
            
        Returns:
            Dictionary containing extracted structured data
        """
        return self.extractor.extract(text, template)
    
    def process_document(self, file_path: Union[str, Path], 
                        preprocess: bool = True,
                        extract_metadata: bool = True) -> Dict[str, Any]:
        """
        Complete document processing pipeline.
        
        Args:
            file_path: Path to the document file
            preprocess: Whether to preprocess images for better OCR
            extract_metadata: Whether to extract document metadata
            
        Returns:
            Dictionary containing all processed information
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        result = {
            'file_path': str(file_path),
            'file_type': file_path.suffix.lower(),
            'text': '',
            'pages': [],
            'classification': '',
            'structured_data': {},
            'metadata': {}
        }
        
        # Process based on file type
        if file_path.suffix.lower() == '.pdf':
            # Process PDF
            pages = self.pdf.process_document(file_path, preprocess=preprocess)
            result['pages'] = pages
            result['text'] = '\n'.join(page.get('text', '') for page in pages)
            
        elif file_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.tiff', '.bmp']:
            # Process single image
            if preprocess:
                processed_path = self.image.preprocess_for_ocr(file_path)
                result['text'] = self.ocr.extract_text(processed_path)
            else:
                result['text'] = self.ocr.extract_text(file_path)
                
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
        
        # Clean the extracted text
        result['text'] = self.text.clean(result['text'])
        
        # Classify the document
        result['classification'] = self.classifier.classify(result['text'])
        
        # Extract structured data
        result['structured_data'] = self.extractor.extract(result['text'])
        
        # Extract metadata if requested
        if extract_metadata:
            result['metadata'] = self.text.extract_metadata(result['text'])
        
        return result

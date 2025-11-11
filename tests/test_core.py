"""
Tests for the core DocumentProcessor class.
"""

import unittest
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add the parent directory to the path to import the toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

from doc_toolbox.core import DocumentProcessor


class TestDocumentProcessor(unittest.TestCase):
    """Test cases for DocumentProcessor class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = DocumentProcessor()
    
    def test_init(self):
        """Test processor initialization."""
        self.assertIsNotNone(self.processor.ocr)
        self.assertIsNotNone(self.processor.pdf)
        self.assertIsNotNone(self.processor.image)
        self.assertIsNotNone(self.processor.text)
        self.assertIsNotNone(self.processor.classifier)
        self.assertIsNotNone(self.processor.extractor)
    
    def test_init_with_config(self):
        """Test processor initialization with custom config."""
        config = {
            'ocr': {'language': 'eng+fra'},
            'pdf': {'dpi': 600},
            'image': {'contrast_factor': 2.0}
        }
        
        processor = DocumentProcessor(config)
        
        self.assertEqual(processor.ocr.language, 'eng+fra')
        self.assertEqual(processor.pdf.dpi, 600)
        self.assertEqual(processor.image.contrast_factor, 2.0)
    
    def test_clean_text(self):
        """Test text cleaning functionality."""
        dirty_text = "  This   is   a   test   with   extra   spaces  "
        cleaned = self.processor.clean_text(dirty_text)
        
        self.assertEqual(cleaned, "This is a test with extra spaces")
    
    def test_clean_text_with_special_chars(self):
        """Test text cleaning with special character removal."""
        dirty_text = "Hello @world! #test $100"
        cleaned = self.processor.clean_text(dirty_text, remove_special_chars=True)
        
        self.assertEqual(cleaned, "Hello world test 100")
    
    def test_classify_document(self):
        """Test document classification."""
        invoice_text = """
        INVOICE #12345
        Date: 01/15/2024
        Total: $1000.00
        Due Date: 02/15/2024
        """
        
        category = self.processor.classify_document(invoice_text)
        self.assertEqual(category, 'invoice')
    
    def test_classify_document_unknown(self):
        """Test classification of unknown document."""
        unknown_text = "This is just some random text with no clear document type."
        
        category = self.processor.classify_document(unknown_text)
        self.assertEqual(category, 'unknown')
    
    def test_extract_structured_data(self):
        """Test structured data extraction."""
        invoice_text = """
        INVOICE #12345
        Date: 01/15/2024
        Total: $1000.00
        Due Date: 02/15/2024
        From: ABC Company
        """
        
        data = self.processor.extract_structured_data(invoice_text, 'invoice')
        
        self.assertIsNotNone(data)
        # Check that some expected fields are present
        self.assertIn('invoice_number', data)
        self.assertIn('total_amount', data)
    
    @patch('doc_toolbox.ocr.OCRProcessor.extract_text')
    def test_extract_text_from_image(self, mock_ocr_extract):
        """Test text extraction from image."""
        mock_ocr_extract.return_value = "Sample extracted text"
        
        result = self.processor.extract_text_from_image("test.jpg")
        
        self.assertEqual(result, "Sample extracted text")
        mock_ocr_extract.assert_called_once()
    
    @patch('doc_toolbox.pdf.PDFProcessor.process_document')
    def test_process_pdf(self, mock_pdf_process):
        """Test PDF processing."""
        mock_pages = [
            {'page_number': 1, 'text': 'Page 1 text', 'method': 'direct'},
            {'page_number': 2, 'text': 'Page 2 text', 'method': 'direct'}
        ]
        mock_pdf_process.return_value = mock_pages
        
        result = self.processor.process_pdf("test.pdf")
        
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['page_number'], 1)
        mock_pdf_process.assert_called_once()
    
    @patch('doc_toolbox.image.ImageProcessor.preprocess_for_ocr')
    def test_preprocess_image(self, mock_preprocess):
        """Test image preprocessing."""
        mock_preprocess.return_value = "processed_image.jpg"
        
        result = self.processor.preprocess_image("test.jpg")
        
        self.assertEqual(result, "processed_image.jpg")
        mock_preprocess.assert_called_once()
    
    @patch('doc_toolbox.core.Path.exists')
    @patch('doc_toolbox.core.Path.suffix')
    def test_process_document_file_not_found(self, mock_suffix, mock_exists):
        """Test processing non-existent file."""
        mock_exists.return_value = False
        mock_suffix.return_value = '.jpg'
        
        with self.assertRaises(FileNotFoundError):
            self.processor.process_document("nonexistent.jpg")
    
    @patch('doc_toolbox.core.Path.exists')
    @patch('doc_toolbox.core.Path.suffix')
    def test_process_document_unsupported_type(self, mock_suffix, mock_exists):
        """Test processing unsupported file type."""
        mock_exists.return_value = True
        mock_suffix.return_value = '.txt'
        
        with self.assertRaises(ValueError):
            self.processor.process_document("test.txt")


if __name__ == '__main__':
    unittest.main()

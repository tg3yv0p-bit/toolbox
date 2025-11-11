"""
PDF processing module for document extraction and manipulation.
"""

import os
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import logging

try:
    from PyPDF2 import PdfReader, PdfWriter
    import fitz  # PyMuPDF
    PDF_AVAILABLE = True
except ImportError:
    PyPDF2 = None
    fitz = None
    PDF_AVAILABLE = False

try:
    import pdf2image
    from PIL import Image
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    pdf2image = None
    PDF2IMAGE_AVAILABLE = False

if not PDF_AVAILABLE:
    print("Warning: PDF dependencies not fully available. Install with: pip install PyPDF2 pdf2image pymupdf")


class PDFProcessor:
    """
    Handles PDF document processing including text extraction and conversion.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize PDF processor with configuration.
        
        Args:
            config: Configuration dictionary for PDF processing
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Check availability
        if not PDF_AVAILABLE:
            self.logger.warning("PDF processing dependencies not available")
        
        # Configuration for pdf2image
        self.dpi = self.config.get('dpi', 300)
        self.output_folder = self.config.get('output_folder', tempfile.gettempdir())
        
    def extract_text_from_pdf(self, pdf_path: Union[str, Path]) -> str:
        """
        Extract text directly from PDF using PyMuPDF.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as string
        """
        if not PDF_AVAILABLE:
            raise ImportError("PyMuPDF not available. Install with: pip install pymupdf")
            
        try:
            pdf_path = Path(pdf_path)
            
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            text = ""
            with fitz.open(pdf_path) as doc:
                for page_num in range(len(doc)):
                    page = doc.load_page(page_num)
                    text += page.get_text()
            
            self.logger.info(f"Successfully extracted text from {pdf_path}")
            return text.strip()
            
        except Exception as e:
            self.logger.error(f"Error extracting text from PDF {pdf_path}: {str(e)}")
            raise
    
    def pdf_to_images(self, pdf_path: Union[str, Path], 
                     output_folder: Optional[Union[str, Path]] = None) -> List[Path]:
        """
        Convert PDF pages to images.
        
        Args:
            pdf_path: Path to the PDF file
            output_folder: Folder to save images (optional)
            
        Returns:
            List of paths to generated image files
        """
        if not PDF2IMAGE_AVAILABLE:
            raise ImportError("pdf2image not available. Install with: pip install pdf2image")
            
        try:
            pdf_path = Path(pdf_path)
            
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            # Use provided folder or default
            output_dir = Path(output_folder) if output_folder else Path(self.output_folder)
            output_dir.mkdir(exist_ok=True)
            
            # Convert PDF to images
            images = pdf2image.convert_from_path(
                str(pdf_path), 
                dpi=self.dpi,
                output_folder=str(output_dir),
                fmt='jpg',
                thread_count=4
            )
            
            # Save images and collect paths
            image_paths = []
            for i, image in enumerate(images):
                image_path = output_dir / f"{pdf_path.stem}_page_{i+1}.jpg"
                image.save(image_path, 'JPEG')
                image_paths.append(image_path)
            
            self.logger.info(f"Successfully converted {pdf_path} to {len(image_paths)} images")
            return image_paths
            
        except Exception as e:
            self.logger.error(f"Error converting PDF to images {pdf_path}: {str(e)}")
            raise
    
    def process_document(self, pdf_path: Union[str, Path], 
                        preprocess: bool = True,
                        ocr_processor=None) -> List[Dict[str, Any]]:
        """
        Process PDF document and extract content from all pages.
        
        Args:
            pdf_path: Path to the PDF file
            preprocess: Whether to preprocess pages for better OCR
            ocr_processor: OCR processor instance for text extraction
            
        Returns:
            List of dictionaries containing page content and metadata
        """
        try:
            pdf_path = Path(pdf_path)
            
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            pages = []
            
            # First try direct text extraction
            try:
                direct_text = self.extract_text_from_pdf(pdf_path)
                if direct_text.strip():
                    # Split text by pages (approximate)
                    with fitz.open(pdf_path) as doc:
                        for page_num in range(len(doc)):
                            page = doc.load_page(page_num)
                            page_text = page.get_text()
                            pages.append({
                                'page_number': page_num + 1,
                                'text': page_text.strip(),
                                'method': 'direct',
                                'image_path': None
                            })
                    
                    self.logger.info(f"Extracted text directly from {pdf_path}")
                    return pages
            except Exception as e:
                self.logger.warning(f"Direct text extraction failed, falling back to OCR: {str(e)}")
            
            # Fall back to OCR if direct extraction fails or returns no text
            if preprocess or not ocr_processor:
                # Convert to images first
                image_paths = self.pdf_to_images(pdf_path)
                
                # Import OCR processor here to avoid circular imports
                if not ocr_processor:
                    from .ocr import OCRProcessor
                    ocr_processor = OCRProcessor()
                
                # Extract text from each image
                for i, image_path in enumerate(image_paths):
                    try:
                        if preprocess:
                            # Import image processor for preprocessing
                            from .image import ImageProcessor
                            img_processor = ImageProcessor()
                            processed_path = img_processor.preprocess_for_ocr(image_path)
                            text = ocr_processor.extract_text(processed_path)
                        else:
                            text = ocr_processor.extract_text(image_path)
                        
                        pages.append({
                            'page_number': i + 1,
                            'text': text,
                            'method': 'ocr',
                            'image_path': str(image_path)
                        })
                        
                    except Exception as e:
                        self.logger.error(f"Error processing page {i+1}: {str(e)}")
                        pages.append({
                            'page_number': i + 1,
                            'text': '',
                            'method': 'ocr',
                            'image_path': str(image_path),
                            'error': str(e)
                        })
            
            self.logger.info(f"Successfully processed {len(pages)} pages from {pdf_path}")
            return pages
            
        except Exception as e:
            self.logger.error(f"Error processing PDF document {pdf_path}: {str(e)}")
            raise
    
    def split_pdf(self, pdf_path: Union[str, Path], 
                  output_folder: Optional[Union[str, Path]] = None,
                  page_ranges: Optional[List[str]] = None) -> List[Path]:
        """
        Split PDF into multiple files.
        
        Args:
            pdf_path: Path to the PDF file
            output_folder: Folder to save split PDFs
            page_ranges: List of page ranges (e.g., ['1-5', '6-10'])
            
        Returns:
            List of paths to split PDF files
        """
        try:
            pdf_path = Path(pdf_path)
            
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            output_dir = Path(output_folder) if output_folder else pdf_path.parent
            output_dir.mkdir(exist_ok=True)
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PdfReader(file)
                total_pages = len(pdf_reader.pages)
                
                if not page_ranges:
                    # Split each page into separate file
                    page_ranges = [str(i) for i in range(1, total_pages + 1)]
                
                split_files = []
                
                for page_range in page_ranges:
                    pdf_writer = PdfWriter()
                    
                    # Parse page range
                    if '-' in page_range:
                        start, end = map(int, page_range.split('-'))
                    else:
                        start = end = int(page_range)
                    
                    # Add pages to writer
                    for page_num in range(start - 1, min(end, total_pages)):
                        pdf_writer.add_page(pdf_reader.pages[page_num])
                    
                    # Save split PDF
                    output_path = output_dir / f"{pdf_path.stem}_pages_{page_range}.pdf"
                    with open(output_path, 'wb') as output_file:
                        pdf_writer.write(output_file)
                    
                    split_files.append(output_path)
            
            self.logger.info(f"Successfully split {pdf_path} into {len(split_files)} files")
            return split_files
            
        except Exception as e:
            self.logger.error(f"Error splitting PDF {pdf_path}: {str(e)}")
            raise
    
    def merge_pdfs(self, pdf_paths: List[Union[str, Path]], 
                   output_path: Union[str, Path]) -> Path:
        """
        Merge multiple PDFs into a single file.
        
        Args:
            pdf_paths: List of paths to PDF files to merge
            output_path: Path for the merged PDF file
            
        Returns:
            Path to the merged PDF file
        """
        try:
            pdf_writer = PdfWriter()
            
            for pdf_path in pdf_paths:
                pdf_path = Path(pdf_path)
                
                if not pdf_path.exists():
                    raise FileNotFoundError(f"PDF file not found: {pdf_path}")
                
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PdfReader(file)
                    for page in pdf_reader.pages:
                        pdf_writer.add_page(page)
            
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'wb') as output_file:
                pdf_writer.write(output_file)
            
            self.logger.info(f"Successfully merged {len(pdf_paths)} PDFs into {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error merging PDFs: {str(e)}")
            raise
    
    def get_pdf_info(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get metadata and information about a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary containing PDF information
        """
        try:
            pdf_path = Path(pdf_path)
            
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            with fitz.open(pdf_path) as doc:
                metadata = doc.metadata
                page_count = len(doc)
                
                # Get page sizes
                page_sizes = []
                for page in doc:
                    rect = page.rect
                    page_sizes.append({
                        'width': rect.width,
                        'height': rect.height
                    })
                
                return {
                    'file_path': str(pdf_path),
                    'file_size': pdf_path.stat().st_size,
                    'page_count': page_count,
                    'metadata': metadata,
                    'page_sizes': page_sizes,
                    'is_encrypted': doc.is_encrypted,
                    'has_forms': len(doc.get_widgets()) > 0
                }
                
        except Exception as e:
            self.logger.error(f"Error getting PDF info {pdf_path}: {str(e)}")
            raise

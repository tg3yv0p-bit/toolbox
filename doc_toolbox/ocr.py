"""
OCR (Optical Character Recognition) processing module.
"""

import os
from pathlib import Path
from typing import Union, Dict, Any, Optional
import logging

try:
    import pytesseract
    from PIL import Image
except ImportError as e:
    raise ImportError("OCR dependencies not installed. Install with: pip install pytesseract Pillow")


class OCRProcessor:
    """
    Handles optical character recognition from images.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize OCR processor with configuration.
        
        Args:
            config: Configuration dictionary for OCR settings
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Set default language
        self.language = self.config.get('language', 'eng')
        
        # Configure Tesseract path if specified
        tesseract_path = self.config.get('tesseract_path')
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
    
    def extract_text(self, image_path: Union[str, Path], 
                    language: Optional[str] = None,
                    config: Optional[str] = None) -> str:
        """
        Extract text from an image using OCR.
        
        Args:
            image_path: Path to the image file
            language: Language code(s) for OCR (e.g., 'eng', 'eng+fra')
            config: Additional Tesseract configuration string
            
        Returns:
            Extracted text as string
        """
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Use provided language or default
            lang = language or self.language
            
            # Default Tesseract config for better OCR
            default_config = '--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,;:!?()[]{}"\'- '
            tess_config = config or default_config
            
            # Open image and extract text
            with Image.open(image_path) as img:
                text = pytesseract.image_to_string(img, lang=lang, config=tess_config)
            
            self.logger.info(f"Successfully extracted text from {image_path}")
            return text.strip()
            
        except Exception as e:
            self.logger.error(f"Error extracting text from {image_path}: {str(e)}")
            raise
    
    def extract_text_with_boxes(self, image_path: Union[str, Path],
                               language: Optional[str] = None) -> Dict[str, Any]:
        """
        Extract text along with bounding box information.
        
        Args:
            image_path: Path to the image file
            language: Language code(s) for OCR
            
        Returns:
            Dictionary containing text and bounding box information
        """
        try:
            image_path = Path(image_path)
            lang = language or self.language
            
            with Image.open(image_path) as img:
                # Get detailed OCR data including bounding boxes
                data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
            
            # Process the data
            words = []
            for i in range(len(data['text'])):
                if data['text'][i].strip():
                    word_info = {
                        'text': data['text'][i],
                        'confidence': int(data['conf'][i]),
                        'bbox': {
                            'x': data['left'][i],
                            'y': data['top'][i],
                            'width': data['width'][i],
                            'height': data['height'][i]
                        }
                    }
                    words.append(word_info)
            
            # Group words by line
            lines = {}
            for word in words:
                line_num = word.get('line_num', 0)
                if line_num not in lines:
                    lines[line_num] = []
                lines[line_num].append(word)
            
            result = {
                'text': ' '.join([word['text'] for word in words]),
                'words': words,
                'lines': lines,
                'confidence': sum([word['confidence'] for word in words]) / len(words) if words else 0
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error extracting text with boxes from {image_path}: {str(e)}")
            raise
    
    def get_available_languages(self) -> list:
        """
        Get list of available OCR languages.
        
        Returns:
            List of available language codes
        """
        try:
            return pytesseract.get_languages(config='')
        except Exception as e:
            self.logger.error(f"Error getting available languages: {str(e)}")
            return ['eng']  # Default fallback
    
    def is_tesseract_available(self) -> bool:
        """
        Check if Tesseract OCR is properly installed and accessible.
        
        Returns:
            True if Tesseract is available, False otherwise
        """
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

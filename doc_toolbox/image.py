"""
Image processing module for document preprocessing and enhancement.
"""

import os
from pathlib import Path
from typing import Union, Dict, Any, Optional, Tuple
import logging

try:
    import cv2
    import numpy as np
    OPENCV_AVAILABLE = True
except ImportError:
    cv2 = None
    np = None
    OPENCV_AVAILABLE = False

try:
    from PIL import Image, ImageEnhance, ImageFilter
    PIL_AVAILABLE = True
except ImportError:
    Image = None
    PIL_AVAILABLE = False

try:
    from skimage import filters, morphology, exposure
    SKIMAGE_AVAILABLE = True
except ImportError:
    filters = None
    morphology = None
    exposure = None
    SKIMAGE_AVAILABLE = False

if not (OPENCV_AVAILABLE and PIL_AVAILABLE):
    print("Warning: Image processing dependencies not fully available. Install with: pip install opencv-python scikit-image Pillow")


class ImageProcessor:
    """
    Handles image preprocessing and enhancement for better OCR results.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize image processor with configuration.
        
        Args:
            config: Configuration dictionary for image processing
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Default preprocessing parameters
        self.denoise_strength = self.config.get('denoise_strength', 10)
        self.contrast_factor = self.config.get('contrast_factor', 1.5)
        self.sharpen_factor = self.config.get('sharpen_factor', 1.2)
    
    def preprocess_for_ocr(self, image_path: Union[str, Path], 
                          output_path: Optional[Union[str, Path]] = None) -> Union[str, Path]:
        """
        Apply comprehensive preprocessing pipeline for OCR optimization.
        
        Args:
            image_path: Path to the input image
            output_path: Path to save the preprocessed image (optional)
            
        Returns:
            Path to the preprocessed image
        """
        if not OPENCV_AVAILABLE:
            raise ImportError("OpenCV not available. Install with: pip install opencv-python")
            
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Generate output path if not provided
            if not output_path:
                output_path = image_path.parent / f"{image_path.stem}_preprocessed{image_path.suffix}"
            else:
                output_path = Path(output_path)
            
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Apply preprocessing pipeline
            processed_image = self._apply_preprocessing_pipeline(image)
            
            # Save processed image
            cv2.imwrite(str(output_path), processed_image)
            
            self.logger.info(f"Successfully preprocessed image saved to {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error preprocessing image {image_path}: {str(e)}")
            raise
    
    def _apply_preprocessing_pipeline(self, image):
        """
        Apply the complete preprocessing pipeline to an image.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image as numpy array
        """
        if not OPENCV_AVAILABLE:
            raise ImportError("OpenCV not available. Install with: pip install opencv-python")
            
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Noise reduction
        denoised = cv2.fastNlMeansDenoising(gray, None, self.denoise_strength, 7, 21)
        
        # Contrast enhancement using CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Binarization using adaptive threshold
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    def enhance_image(self, image_path: Union[str, Path], 
                     output_path: Optional[Union[str, Path]] = None,
                     enhance_contrast: bool = True,
                     enhance_sharpness: bool = True,
                     denoise: bool = True) -> Union[str, Path]:
        """
        Apply general image enhancement operations.
        
        Args:
            image_path: Path to the input image
            output_path: Path to save the enhanced image (optional)
            enhance_contrast: Whether to enhance contrast
            enhance_sharpness: Whether to enhance sharpness
            denoise: Whether to apply denoising
            
        Returns:
            Path to the enhanced image
        """
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Generate output path if not provided
            if not output_path:
                output_path = image_path.parent / f"{image_path.stem}_enhanced{image_path.suffix}"
            else:
                output_path = Path(output_path)
            
            # Open image with PIL
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Apply enhancements
                if enhance_contrast:
                    enhancer = ImageEnhance.Contrast(img)
                    img = enhancer.enhance(self.contrast_factor)
                
                if enhance_sharpness:
                    enhancer = ImageEnhance.Sharpness(img)
                    img = enhancer.enhance(self.sharpen_factor)
                
                if denoise:
                    img = img.filter(ImageFilter.MedianFilter(size=3))
                
                # Save enhanced image
                img.save(output_path, 'JPEG', quality=95)
            
            self.logger.info(f"Successfully enhanced image saved to {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error enhancing image {image_path}: {str(e)}")
            raise
    
    def remove_background(self, image_path: Union[str, Path], 
                         output_path: Optional[Union[str, Path]] = None) -> Union[str, Path]:
        """
        Remove background from document images.
        
        Args:
            image_path: Path to the input image
            output_path: Path to save the background-removed image (optional)
            
        Returns:
            Path to the processed image
        """
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Generate output path if not provided
            if not output_path:
                output_path = image_path.parent / f"{image_path.stem}_no_bg{image_path.suffix}"
            else:
                output_path = Path(output_path)
            
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Threshold to get the mask
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Invert mask
            mask = cv2.bitwise_not(mask)
            
            # Apply mask to original image
            result = cv2.bitwise_and(image, image, mask=mask)
            
            # Save result
            cv2.imwrite(str(output_path), result)
            
            self.logger.info(f"Successfully removed background from image saved to {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error removing background from {image_path}: {str(e)}")
            raise
    
    def straighten_document(self, image_path: Union[str, Path], 
                           output_path: Optional[Union[str, Path]] = None) -> Union[str, Path]:
        """
        Detect and correct skew in document images.
        
        Args:
            image_path: Path to the input image
            output_path: Path to save the straightened image (optional)
            
        Returns:
            Path to the straightened image
        """
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Generate output path if not provided
            if not output_path:
                output_path = image_path.parent / f"{image_path.stem}_straightened{image_path.suffix}"
            else:
                output_path = Path(output_path)
            
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect edges
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            
            # Detect lines using Hough transform
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is not None:
                # Calculate average angle
                angles = []
                for rho, theta in lines[:, 0]:
                    angle = np.degrees(theta) - 90
                    if abs(angle) < 45:  # Filter extreme angles
                        angles.append(angle)
                
                if angles:
                    median_angle = np.median(angles)
                    
                    # Rotate image to correct skew
                    height, width = image.shape[:2]
                    center = (width // 2, height // 2)
                    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                    
                    # Calculate new bounding dimensions
                    cos_angle = abs(rotation_matrix[0, 0])
                    sin_angle = abs(rotation_matrix[0, 1])
                    new_width = int((height * sin_angle) + (width * cos_angle))
                    new_height = int((height * cos_angle) + (width * sin_angle))
                    
                    # Adjust rotation matrix for new dimensions
                    rotation_matrix[0, 2] += (new_width - width) // 2
                    rotation_matrix[1, 2] += (new_height - height) // 2
                    
                    # Apply rotation
                    rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height), 
                                           borderMode=cv2.BORDER_CONSTANT, borderColor=(255, 255, 255))
                    
                    # Save rotated image
                    cv2.imwrite(str(output_path), rotated)
                    
                    self.logger.info(f"Successfully straightened image saved to {output_path}")
                    return output_path
            
            # If no skew detected, save original
            cv2.imwrite(str(output_path), image)
            self.logger.info(f"No skew detected, original image saved to {output_path}")
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error straightening image {image_path}: {str(e)}")
            raise
    
    def get_image_quality_metrics(self, image_path: Union[str, Path]) -> Dict[str, float]:
        """
        Calculate quality metrics for an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing quality metrics
        """
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Calculate metrics
            metrics = {}
            
            # Sharpness (Laplacian variance)
            metrics['sharpness'] = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Contrast (standard deviation)
            metrics['contrast'] = np.std(gray)
            
            # Brightness (mean intensity)
            metrics['brightness'] = np.mean(gray)
            
            # Noise estimation (using median absolute deviation)
            median = np.median(gray)
            mad = np.median(np.abs(gray - median))
            metrics['noise'] = mad
            
            # Dynamic range
            metrics['dynamic_range'] = np.max(gray) - np.min(gray)
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error calculating quality metrics for {image_path}: {str(e)}")
            raise

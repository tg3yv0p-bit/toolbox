"""
Structured data extraction module for extracting specific information from documents.
"""

import re
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import logging

try:
    import spacy
    from spacy.matcher import Matcher
except ImportError as e:
    spacy = None


class DataExtractor:
    """
    Handles extraction of structured data from document text.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize data extractor with configuration.
        
        Args:
            config: Configuration dictionary for data extraction
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Initialize spaCy if available
        self.nlp = None
        if spacy:
            spacy_model = self.config.get('spacy_model', 'en_core_web_sm')
            try:
                self.nlp = spacy.load(spacy_model)
                self.matcher = Matcher(self.nlp.vocab)
            except OSError:
                self.logger.warning(f"spaCy model '{spacy_model}' not found. Using regex-based extraction only.")
        
        # Define extraction templates
        self.templates = {
            'invoice': {
                'invoice_number': [
                    r'(?i)invoice\s*(?:#|number|no\.?)\s*[:#]?\s*([A-Z0-9-]+)',
                    r'(?i)bill\s*(?:#|number|no\.?)\s*[:#]?\s*([A-Z0-9-]+)'
                ],
                'date': [
                    r'(?i)date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                    r'(?i)invoice\s+date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
                ],
                'due_date': [
                    r'(?i)due\s+date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                    r'(?i)payment\s+due\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
                ],
                'total_amount': [
                    r'(?i)total\s*[:$]?\s*\$?\s*([\d,]+\.?\d*)',
                    r'(?i)amount\s+due\s*[:$]?\s*\$?\s*([\d,]+\.?\d*)',
                    r'(?i)grand\s+total\s*[:$]?\s*\$?\s*([\d,]+\.?\d*)'
                ],
                'vendor': [
                    r'(?i)(?:from|vendor|company|seller)[:]\s*([^\n]+)',
                    r'(?i)^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+(?:Inc|LLC|Corp|Co|Ltd)))'
                ],
                'customer': [
                    r'(?i)(?:bill\s+to|customer|client)[:]\s*([^\n]+)',
                    r'(?i)(?:ship\s+to)[:]\s*([^\n]+)'
                ]
            },
            'receipt': {
                'receipt_number': [
                    r'(?i)receipt\s*(?:#|number|no\.?)\s*[:#]?\s*([A-Z0-9-]+)',
                    r'(?i)transaction\s*(?:#|id)\s*[:#]?\s*([A-Z0-9-]+)'
                ],
                'date': [
                    r'(?i)date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                    r'(?i)purchased\s+on\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
                ],
                'total_amount': [
                    r'(?i)total\s*[:$]?\s*\$?\s*([\d,]+\.?\d*)',
                    r'(?i)amount\s*[:$]?\s*\$?\s*([\d,]+\.?\d*)'
                ],
                'store': [
                    r'(?i)(?:store|shop|merchant)[:]\s*([^\n]+)',
                    r'^([A-Z][a-zA-Z\s&]+(?:\s+(?:Store|Shop|Market)))'
                ],
                'payment_method': [
                    r'(?i)(?:paid\s+by|payment\s+method)[:]\s*([^\n]+)',
                    r'(?i)(cash|credit|debit|visa|mastercard|amex)\s+card'
                ]
            },
            'form': {
                'name': [
                    r'(?i)name\s*[:]\s*([^\n]+)',
                    r'(?i)full\s+name\s*[:]\s*([^\n]+)'
                ],
                'email': [
                    r'(?i)email\s*[:]\s*([^\s@]+@[^\s@]+\.[^\s@]+)'
                ],
                'phone': [
                    r'(?i)phone\s*[:]\s*([\d\s().-]{10,})',
                    r'(?i)telephone\s*[:]\s*([\d\s().-]{10,})'
                ],
                'address': [
                    r'(?i)address\s*[:]\s*([^\n]+)',
                    r'(?i)(?:street|city|state|zip)\s*[:]\s*([^\n]+)'
                ],
                'date': [
                    r'(?i)date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
                ],
                'signature': [
                    r'(?i)signature\s*[:]\s*([^\n]+)'
                ]
            },
            'contract': {
                'contract_number': [
                    r'(?i)contract\s*(?:#|number|no\.?)\s*[:#]?\s*([A-Z0-9-]+)',
                    r'(?i)agreement\s*(?:#|id)\s*[:#]?\s*([A-Z0-9-]+)'
                ],
                'parties': [
                    r'(?i)between\s+([^.]+)\s+and\s+([^.]+)',
                    r'(?i)party\s+[Aa]\s*[:]\s*([^\n]+)',
                    r'(?i)party\s+[Bb]\s*[:]\s*([^\n]+)'
                ],
                'effective_date': [
                    r'(?i)effective\s+date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                    r'(?i)date\s+of\s+agreement\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
                ],
                'termination_date': [
                    r'(?i)termination\s+date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                    r'(?i)end\s+date\s*[:]\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
                ]
            }
        }
    
    def extract(self, text: str, template: str = 'invoice') -> Dict[str, Any]:
        """
        Extract structured data from text using a specific template.
        
        Args:
            text: Document text content
            template: Template type to use for extraction
            
        Returns:
            Dictionary containing extracted structured data
        """
        if not text:
            return {}
        
        if template not in self.templates:
            self.logger.warning(f"Unknown template '{template}', available: {list(self.templates.keys())}")
            return {}
        
        try:
            extracted_data = {}
            template_patterns = self.templates[template]
            
            # Extract using regex patterns
            for field_name, patterns in template_patterns.items():
                extracted_data[field_name] = self._extract_with_patterns(text, patterns)
            
            # Extract additional entities if spaCy is available
            if self.nlp:
                entities = self._extract_entities(text)
                extracted_data.update(entities)
            
            # Clean and post-process extracted data
            extracted_data = self._clean_extracted_data(extracted_data)
            
            return extracted_data
            
        except Exception as e:
            self.logger.error(f"Error extracting data with template '{template}': {str(e)}")
            return {}
    
    def _extract_with_patterns(self, text: str, patterns: List[str]) -> Optional[str]:
        """
        Extract data using a list of regex patterns.
        
        Args:
            text: Text to search in
            patterns: List of regex patterns to try
            
        Returns:
            First match found or None
        """
        for pattern in patterns:
            try:
                match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
                if match:
                    # Return the first capturing group or the full match
                    if match.groups():
                        return match.group(1).strip()
                    else:
                        return match.group(0).strip()
            except re.error as e:
                self.logger.warning(f"Invalid regex pattern '{pattern}': {str(e)}")
                continue
        
        return None
    
    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities using spaCy.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary containing extracted entities
        """
        if not self.nlp:
            return {}
        
        try:
            doc = self.nlp(text)
            entities = {}
            
            for ent in doc.ents:
                entity_type = ent.label_.lower()
                if entity_type not in entities:
                    entities[entity_type] = []
                entities[entity_type].append(ent.text.strip())
            
            # Remove duplicates and limit to reasonable number
            for entity_type in entities:
                entities[entity_type] = list(set(entities[entity_type]))[:10]
            
            return entities
            
        except Exception as e:
            self.logger.error(f"Error extracting entities: {str(e)}")
            return {}
    
    def _clean_extracted_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Clean and post-process extracted data.
        
        Args:
            data: Raw extracted data
            
        Returns:
            Cleaned data
        """
        cleaned_data = {}
        
        for key, value in data.items():
            if isinstance(value, str):
                # Clean string values
                value = value.strip()
                # Remove extra whitespace
                value = re.sub(r'\s+', ' ', value)
                # Remove common OCR artifacts
                value = re.sub(r'[^\w\s.,$@()-]', '', value)
                
                # Clean if it's an amount
                if 'amount' in key.lower() or 'total' in key.lower():
                    value = self._clean_amount(value)
                
                # Clean if it's a date
                if 'date' in key.lower():
                    value = self._clean_date(value)
                
                cleaned_data[key] = value if value else None
                
            elif isinstance(value, list):
                # Clean list values
                cleaned_list = [item.strip() for item in value if item and item.strip()]
                cleaned_data[key] = cleaned_list if cleaned_list else None
                
            else:
                cleaned_data[key] = value
        
        return cleaned_data
    
    def _clean_amount(self, amount_str: str) -> Optional[str]:
        """
        Clean and standardize amount strings.
        
        Args:
            amount_str: Raw amount string
            
        Returns:
            Cleaned amount string or None
        """
        if not amount_str:
            return None
        
        # Remove currency symbols and extra characters
        cleaned = re.sub(r'[^\d.]', '', amount_str)
        
        try:
            # Convert to float and back to string for standardization
            amount = float(cleaned)
            return f"{amount:.2f}"
        except ValueError:
            return None
    
    def _clean_date(self, date_str: str) -> Optional[str]:
        """
        Clean and standardize date strings.
        
        Args:
            date_str: Raw date string
            
        Returns:
            Cleaned date string or None
        """
        if not date_str:
            return None
        
        # Extract date patterns
        date_patterns = [
            r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(\d{4}[/-]\d{1,2}[/-]\d{1,2})',
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, date_str)
            if match:
                return match.group(1)
        
        return None
    
    def extract_custom_fields(self, text: str, field_patterns: Dict[str, List[str]]) -> Dict[str, Any]:
        """
        Extract custom fields using user-provided patterns.
        
        Args:
            text: Text to extract from
            field_patterns: Dictionary mapping field names to regex patterns
            
        Returns:
            Dictionary containing extracted custom fields
        """
        extracted_data = {}
        
        for field_name, patterns in field_patterns.items():
            extracted_data[field_name] = self._extract_with_patterns(text, patterns)
        
        return self._clean_extracted_data(extracted_data)
    
    def add_template(self, template_name: str, field_patterns: Dict[str, List[str]]):
        """
        Add a new extraction template.
        
        Args:
            template_name: Name of the new template
            field_patterns: Dictionary mapping field names to regex patterns
        """
        self.templates[template_name] = field_patterns
        self.logger.info(f"Added template '{template_name}' with {len(field_patterns)} fields")
    
    def get_available_templates(self) -> List[str]:
        """
        Get list of available extraction templates.
        
        Returns:
            List of template names
        """
        return list(self.templates.keys())
    
    def extract_tables(self, text: str) -> List[List[str]]:
        """
        Extract table-like structures from text.
        
        Args:
            text: Text containing table data
            
        Returns:
            List of rows, each row is a list of cells
        """
        # Simple table extraction based on line patterns
        lines = text.split('\n')
        table_data = []
        
        for line in lines:
            # Look for lines with multiple tab-separated or pipe-separated values
            if '\t' in line or '|' in line:
                # Split by tabs or pipes
                if '\t' in line:
                    cells = [cell.strip() for cell in line.split('\t') if cell.strip()]
                else:
                    cells = [cell.strip() for cell in line.split('|') if cell.strip()]
                
                if len(cells) > 1:
                    table_data.append(cells)
        
        return table_data
    
    def save_template(self, template_name: str, path: Union[str, Path]):
        """
        Save a template to a JSON file.
        
        Args:
            template_name: Name of the template to save
            path: Path to save the template
        """
        if template_name not in self.templates:
            raise ValueError(f"Template '{template_name}' not found")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w') as f:
            json.dump({template_name: self.templates[template_name]}, f, indent=2)
        
        self.logger.info(f"Template '{template_name}' saved to {path}")
    
    def load_template(self, path: Union[str, Path]):
        """
        Load a template from a JSON file.
        
        Args:
            path: Path to the template file
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Template file not found: {path}")
        
        with open(path, 'r') as f:
            template_data = json.load(f)
        
        self.templates.update(template_data)
        
        template_names = list(template_data.keys())
        self.logger.info(f"Loaded {len(template_names)} template(s) from {path}")

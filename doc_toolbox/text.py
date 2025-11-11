"""
Text processing module for cleaning, normalizing, and analyzing extracted text.
"""

import re
from typing import Dict, Any, List, Optional, Union
import logging

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    import spacy
    from textstat import flesch_reading_ease, flesch_kincaid_grade
except ImportError as e:
    raise ImportError("Text processing dependencies not installed. Install with: pip install nltk spacy textstat")


class TextProcessor:
    """
    Handles text cleaning, normalization, and analysis.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize text processor with configuration.
        
        Args:
            config: Configuration dictionary for text processing
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Download required NLTK data
        self._download_nltk_data()
        
        # Initialize NLTK components
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
        
        # Initialize spaCy model
        self.nlp_model = None
        spacy_model = self.config.get('spacy_model', 'en_core_web_sm')
        try:
            self.nlp_model = spacy.load(spacy_model)
        except OSError:
            self.logger.warning(f"spaCy model '{spacy_model}' not found. Some features will be limited.")
    
    def _download_nltk_data(self):
        """Download required NLTK data if not already present."""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
        
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)
    
    def clean(self, text: str, 
             remove_extra_whitespace: bool = True,
             remove_special_chars: bool = False,
             normalize_case: str = 'lower') -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw text to clean
            remove_extra_whitespace: Whether to remove extra whitespace
            remove_special_chars: Whether to remove special characters
            normalize_case: Case normalization ('lower', 'upper', 'title', None)
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        cleaned = text
        
        # Remove extra whitespace
        if remove_extra_whitespace:
            cleaned = re.sub(r'\s+', ' ', cleaned)
            cleaned = cleaned.strip()
        
        # Remove special characters but keep basic punctuation
        if remove_special_chars:
            cleaned = re.sub(r'[^\w\s.,!?;:()-]', '', cleaned)
        
        # Normalize case
        if normalize_case == 'lower':
            cleaned = cleaned.lower()
        elif normalize_case == 'upper':
            cleaned = cleaned.upper()
        elif normalize_case == 'title':
            cleaned = cleaned.title()
        
        return cleaned
    
    def remove_noise(self, text: str) -> str:
        """
        Remove common OCR noise and artifacts.
        
        Args:
            text: Text with potential noise
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Common OCR corrections
        corrections = {
            r'\b0\b': 'O',  # Zero to letter O
            r'\b1\b': 'I',  # One to letter I (in appropriate contexts)
            r'\b5\b': 'S',  # Five to letter S
            r'\b8\b': 'B',  # Eight to letter B
            r'|': 'I',      # Pipe to letter I
            r'\[\]': 'O',   # Square brackets to O
            r'\(\)': 'O',   # Parentheses to O
        }
        
        cleaned = text
        for pattern, replacement in corrections.items():
            cleaned = re.sub(pattern, replacement, cleaned)
        
        # Remove isolated characters that are likely noise
        cleaned = re.sub(r'\b[IOl]\b', '', cleaned)
        
        # Fix common spacing issues
        cleaned = re.sub(r'(\w)\s+([.,!?;:])', r'\1\2', cleaned)  # Remove space before punctuation
        cleaned = re.sub(r'([.,!?;:])\s+(\w)', r'\1 \2', cleaned)  # Ensure space after punctuation
        
        return cleaned.strip()
    
    def tokenize(self, text: str, 
                remove_stopwords: bool = False,
                stem_words: bool = False,
                lemmatize_words: bool = False) -> List[str]:
        """
        Tokenize text into words with optional processing.
        
        Args:
            text: Text to tokenize
            remove_stopwords: Whether to remove stopwords
            stem_words: Whether to apply stemming
            lemmatize_words: Whether to apply lemmatization
            
        Returns:
            List of processed tokens
        """
        if not text:
            return []
        
        # Tokenize
        tokens = word_tokenize(text.lower())
        
        # Remove punctuation and keep only alphabetic tokens
        tokens = [token for token in tokens if token.isalpha()]
        
        # Remove stopwords
        if remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        # Stem words
        if stem_words:
            tokens = [self.stemmer.stem(token) for token in tokens]
        
        # Lemmatize words
        if lemmatize_words:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return tokens
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract named entities from text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary containing entities by type
        """
        if not text or not self.nlp_model:
            return {}
        
        try:
            doc = self.nlp_model(text)
            entities = {}
            
            for ent in doc.ents:
                entity_type = ent.label_
                if entity_type not in entities:
                    entities[entity_type] = []
                entities[entity_type].append(ent.text)
            
            return entities
            
        except Exception as e:
            self.logger.error(f"Error extracting entities: {str(e)}")
            return {}
    
    def extract_keywords(self, text: str, 
                        top_n: int = 10,
                        method: str = 'frequency') -> List[str]:
        """
        Extract keywords from text.
        
        Args:
            text: Text to analyze
            top_n: Number of top keywords to return
            method: Method for keyword extraction ('frequency', 'tfidf')
            
        Returns:
            List of keywords
        """
        if not text:
            return []
        
        # Tokenize and clean
        tokens = self.tokenize(text, remove_stopwords=True)
        
        if method == 'frequency':
            # Simple frequency-based keyword extraction
            from collections import Counter
            word_freq = Counter(tokens)
            keywords = [word for word, freq in word_freq.most_common(top_n)]
            return keywords
        
        elif method == 'tfidf':
            # TF-IDF based extraction (simplified)
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
                
                # For TF-IDF, we need multiple documents, so we'll split by sentences
                sentences = sent_tokenize(text)
                if len(sentences) < 2:
                    return self.extract_keywords(text, top_n, 'frequency')
                
                vectorizer = TfidfVectorizer(max_features=top_n, stop_words='english')
                tfidf_matrix = vectorizer.fit_transform(sentences)
                feature_names = vectorizer.get_feature_names_out()
                
                # Get top features based on average TF-IDF score
                mean_scores = tfidf_matrix.mean(axis=0).A1
                top_indices = mean_scores.argsort()[-top_n:][::-1]
                
                return [feature_names[i] for i in top_indices]
                
            except ImportError:
                self.logger.warning("scikit-learn not available, falling back to frequency method")
                return self.extract_keywords(text, top_n, 'frequency')
        
        return []
    
    def extract_metadata(self, text: str) -> Dict[str, Any]:
        """
        Extract metadata from text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary containing metadata
        """
        if not text:
            return {}
        
        metadata = {}
        
        # Basic statistics
        metadata['character_count'] = len(text)
        metadata['word_count'] = len(text.split())
        metadata['sentence_count'] = len(sent_tokenize(text))
        metadata['paragraph_count'] = len([p for p in text.split('\n\n') if p.strip()])
        
        # Readability scores
        try:
            metadata['flesch_reading_ease'] = flesch_reading_ease(text)
            metadata['flesch_kincaid_grade'] = flesch_kincaid_grade(text)
        except:
            metadata['flesch_reading_ease'] = 0
            metadata['flesch_kincaid_grade'] = 0
        
        # Language detection (basic)
        metadata['detected_language'] = self._detect_language(text)
        
        # Extract potential dates
        metadata['dates'] = self._extract_dates(text)
        
        # Extract phone numbers
        metadata['phone_numbers'] = self._extract_phone_numbers(text)
        
        # Extract email addresses
        metadata['email_addresses'] = self._extract_emails(text)
        
        # Extract URLs
        metadata['urls'] = self._extract_urls(text)
        
        return metadata
    
    def _detect_language(self, text: str) -> str:
        """Simple language detection based on common words."""
        # This is a very basic implementation
        english_indicators = ['the', 'and', 'is', 'in', 'to', 'of', 'a', 'that', 'it', 'with']
        words = text.lower().split()
        
        english_word_count = sum(1 for word in words if word in english_indicators)
        
        if len(words) > 0 and english_word_count / len(words) > 0.1:
            return 'en'
        else:
            return 'unknown'
    
    def _extract_dates(self, text: str) -> List[str]:
        """Extract date patterns from text."""
        date_patterns = [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # MM/DD/YYYY or MM-DD-YYYY
            r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',    # YYYY/MM/DD or YYYY-MM-DD
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',  # Month DD, YYYY
        ]
        
        dates = []
        for pattern in date_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            dates.extend(matches)
        
        return list(set(dates))  # Remove duplicates
    
    def _extract_phone_numbers(self, text: str) -> List[str]:
        """Extract phone number patterns from text."""
        phone_patterns = [
            r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # XXX-XXX-XXXX
            r'\b\(\d{3}\)[-\s]?\d{3}[-.\s]?\d{4}\b',  # (XXX) XXX-XXXX
            r'\b\d{10}\b',  # XXXXXXXXXX
        ]
        
        phone_numbers = []
        for pattern in phone_patterns:
            matches = re.findall(pattern, text)
            phone_numbers.extend(matches)
        
        return list(set(phone_numbers))
    
    def _extract_emails(self, text: str) -> List[str]:
        """Extract email addresses from text."""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        return list(set(emails))
    
    def _extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text."""
        url_pattern = r'\b(?:https?://|www\.)[^\s<>"\'{}|\\^`\[\]]+\b'
        urls = re.findall(url_pattern, text, re.IGNORECASE)
        return list(set(urls))

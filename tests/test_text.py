"""
Tests for the text processing module.
"""

import unittest
from unittest.mock import patch
import sys
from pathlib import Path

# Add the parent directory to the path to import the toolbox
sys.path.insert(0, str(Path(__file__).parent.parent))

from doc_toolbox.text import TextProcessor


class TestTextProcessor(unittest.TestCase):
    """Test cases for TextProcessor class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = TextProcessor()
    
    def test_init(self):
        """Test processor initialization."""
        self.assertIsNotNone(self.processor.stemmer)
        self.assertIsNotNone(self.processor.lemmatizer)
        self.assertIsNotNone(self.processor.stop_words)
    
    def test_clean_basic(self):
        """Test basic text cleaning."""
        dirty_text = "  This   is   a   test   "
        cleaned = self.processor.clean(dirty_text)
        
        self.assertEqual(cleaned, "This is a test")
    
    def test_clean_case_normalization(self):
        """Test case normalization in cleaning."""
        text = "Hello World"
        
        # Test lowercase
        cleaned_lower = self.processor.clean(text, normalize_case='lower')
        self.assertEqual(cleaned_lower, "hello world")
        
        # Test uppercase
        cleaned_upper = self.processor.clean(text, normalize_case='upper')
        self.assertEqual(cleaned_upper, "HELLO WORLD")
        
        # Test title case
        cleaned_title = self.processor.clean(text, normalize_case='title')
        self.assertEqual(cleaned_title, "Hello World")
    
    def test_clean_special_chars(self):
        """Test special character removal."""
        text = "Hello @world! #test $100"
        cleaned = self.processor.clean(text, remove_special_chars=True)
        
        self.assertEqual(cleaned, "Hello world test 100")
    
    def test_remove_noise(self):
        """Test noise removal."""
        noisy_text = "This has 0 and 1 and | characters"
        cleaned = self.processor.remove_noise(noisy_text)
        
        # Should replace common OCR errors
        self.assertNotIn("0", cleaned)
        self.assertNotIn("|", cleaned)
    
    def test_tokenize_basic(self):
        """Test basic tokenization."""
        text = "Hello world! This is a test."
        tokens = self.processor.tokenize(text)
        
        expected = ['hello', 'world', 'this', 'is', 'a', 'test']
        self.assertEqual(tokens, expected)
    
    def test_tokenize_remove_stopwords(self):
        """Test tokenization with stopword removal."""
        text = "This is a test with some stopwords"
        tokens = self.processor.tokenize(text, remove_stopwords=True)
        
        # Should remove common stopwords
        self.assertNotIn('this', tokens)
        self.assertNotIn('is', tokens)
        self.assertNotIn('a', tokens)
        self.assertIn('test', tokens)
        self.assertIn('stopwords', tokens)
    
    def test_tokenize_stemming(self):
        """Test tokenization with stemming."""
        text = "running runner runs"
        tokens = self.processor.tokenize(text, stem_words=True)
        
        # All should be stemmed to 'run'
        self.assertTrue(all(token.startswith('run') for token in tokens))
    
    def test_tokenize_lemmatization(self):
        """Test tokenization with lemmatization."""
        text = "running runner runs"
        tokens = self.processor.tokenize(text, lemmatize_words=True)
        
        # All should be lemmatized to 'run'
        self.assertTrue(all(token == 'run' for token in tokens))
    
    def test_extract_keywords_frequency(self):
        """Test keyword extraction using frequency."""
        text = "machine learning machine learning artificial intelligence"
        keywords = self.processor.extract_keywords(text, top_n=3, method='frequency')
        
        # 'machine' and 'learning' should appear most frequently
        self.assertIn('machine', keywords)
        self.assertIn('learning', keywords)
        self.assertIn('artificial', keywords)
    
    def test_extract_metadata(self):
        """Test metadata extraction."""
        text = """
        This is a test document. It has multiple sentences.
        You can contact us at test@example.com or call 555-123-4567.
        Visit https://example.com for more information. Date: 01/15/2024.
        """
        
        metadata = self.processor.extract_metadata(text)
        
        self.assertIn('character_count', metadata)
        self.assertIn('word_count', metadata)
        self.assertIn('sentence_count', metadata)
        self.assertIn('email_addresses', metadata)
        self.assertIn('phone_numbers', metadata)
        self.assertIn('urls', metadata)
        self.assertIn('dates', metadata)
        
        # Check specific values
        self.assertGreater(metadata['character_count'], 0)
        self.assertGreater(metadata['word_count'], 0)
        self.assertGreater(metadata['sentence_count'], 0)
        self.assertEqual(metadata['email_addresses'], ['test@example.com'])
        self.assertEqual(metadata['phone_numbers'], ['555-123-4567'])
        self.assertEqual(metadata['urls'], ['https://example.com'])
    
    def test_extract_dates(self):
        """Test date extraction."""
        text = "The dates are 01/15/2024, 02-20-2024, and 2024/03/25."
        dates = self.processor._extract_dates(text)
        
        self.assertIn('01/15/2024', dates)
        self.assertIn('02-20-2024', dates)
        self.assertIn('2024/03/25', dates)
    
    def test_extract_phone_numbers(self):
        """Test phone number extraction."""
        text = "Call 555-123-4567 or (555) 987-6543 or 5555555555."
        phones = self.processor._extract_phone_numbers(text)
        
        self.assertIn('555-123-4567', phones)
        self.assertIn('(555) 987-6543', phones)
        self.assertIn('5555555555', phones)
    
    def test_extract_emails(self):
        """Test email extraction."""
        text = "Contact test@example.com or user@domain.org."
        emails = self.processor._extract_emails(text)
        
        self.assertIn('test@example.com', emails)
        self.assertIn('user@domain.org', emails)
    
    def test_extract_urls(self):
        """Test URL extraction."""
        text = "Visit https://example.com or www.test.org for info."
        urls = self.processor._extract_urls(text)
        
        self.assertIn('https://example.com', urls)
        self.assertIn('www.test.org', urls)
    
    def test_detect_language(self):
        """Test basic language detection."""
        english_text = "This is an English document with common words."
        language = self.processor._detect_language(english_text)
        
        self.assertEqual(language, 'en')
    
    def test_extract_entities_no_spacy(self):
        """Test entity extraction when spaCy is not available."""
        # Mock spaCy as None
        processor = TextProcessor()
        processor.nlp = None
        
        entities = processor.extract_entities("Some test text")
        
        self.assertEqual(entities, {})
    
    @patch('doc_toolbox.text.spacy.load')
    def test_extract_entities_with_spacy(self, mock_spacy_load):
        """Test entity extraction with spaCy available."""
        # Mock spaCy functionality
        mock_doc = Mock()
        mock_ent1 = Mock()
        mock_ent1.label_ = 'PERSON'
        mock_ent1.text = 'John Doe'
        mock_ent2 = Mock()
        mock_ent2.label_ = 'ORG'
        mock_ent2.text = 'ACME Corp'
        
        mock_doc.ents = [mock_ent1, mock_ent2]
        mock_nlp = Mock()
        mock_nlp.return_value.ents = mock_doc.ents
        mock_spacy_load.return_value = mock_nlp
        
        processor = TextProcessor()
        entities = processor.extract_entities("John Doe works at ACME Corp")
        
        self.assertIn('PERSON', entities)
        self.assertIn('ORG', entities)
        self.assertEqual(entities['PERSON'], ['John Doe'])
        self.assertEqual(entities['ORG'], ['ACME Corp'])


if __name__ == '__main__':
    unittest.main()

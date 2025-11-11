"""
Document classification module for categorizing documents based on content.
"""

import pickle
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import logging

try:
    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
except ImportError as e:
    raise ImportError("Classification dependencies not installed. Install with: pip install scikit-learn numpy pandas")


class DocumentClassifier:
    """
    Handles document classification using machine learning.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize document classifier with configuration.
        
        Args:
            config: Configuration dictionary for classification
        """
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Default configuration
        self.model_type = self.config.get('model_type', 'naive_bayes')
        self.max_features = self.config.get('max_features', 5000)
        self.ngram_range = self.config.get('ngram_range', (1, 2))
        
        # Initialize model
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.classes_ = None
        
        # Predefined categories and keywords
        self.predefined_categories = {
            'invoice': ['invoice', 'bill', 'amount', 'due', 'payment', 'total', 'tax', 'invoice number'],
            'receipt': ['receipt', 'purchase', 'transaction', 'cash', 'credit', 'debit', 'store'],
            'contract': ['contract', 'agreement', 'terms', 'conditions', 'party', 'signature', 'legal'],
            'letter': ['dear', 'sincerely', 'regards', 'yours', 'thank you', 'please'],
            'resume': ['experience', 'education', 'skills', 'employment', 'career', 'objective'],
            'report': ['report', 'analysis', 'findings', 'conclusion', 'summary', 'recommendation'],
            'form': ['form', 'application', 'please complete', 'signature', 'date', 'name'],
            'certificate': ['certificate', 'certify', 'awarded', 'completion', 'achievement'],
            'manual': ['manual', 'instructions', 'guide', 'steps', 'procedure', 'how to'],
            'financial': ['financial', 'statement', 'balance', 'income', 'expense', 'profit', 'loss']
        }
    
    def classify(self, text: str, method: str = 'keyword') -> str:
        """
        Classify a document based on its content.
        
        Args:
            text: Document text content
            method: Classification method ('keyword', 'ml', 'hybrid')
            
        Returns:
            Document category
        """
        if not text:
            return 'unknown'
        
        if method == 'keyword':
            return self._classify_by_keywords(text)
        elif method == 'ml':
            return self._classify_by_ml(text)
        elif method == 'hybrid':
            return self._classify_hybrid(text)
        else:
            raise ValueError(f"Unknown classification method: {method}")
    
    def _classify_by_keywords(self, text: str) -> str:
        """
        Classify document using keyword matching.
        
        Args:
            text: Document text content
            
        Returns:
            Document category
        """
        text_lower = text.lower()
        scores = {}
        
        for category, keywords in self.predefined_categories.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    # Count occurrences of keyword
                    score += text_lower.count(keyword)
            scores[category] = score
        
        # Return category with highest score, or 'unknown' if no matches
        if max(scores.values()) == 0:
            return 'unknown'
        
        return max(scores, key=scores.get)
    
    def _classify_by_ml(self, text: str) -> str:
        """
        Classify document using trained machine learning model.
        
        Args:
            text: Document text content
            
        Returns:
            Document category
        """
        if self.model is None:
            self.logger.warning("No trained model available, falling back to keyword classification")
            return self._classify_by_keywords(text)
        
        try:
            # Transform text using the fitted vectorizer
            text_vector = self.vectorizer.transform([text])
            
            # Predict category
            prediction = self.model.predict(text_vector)[0]
            
            return prediction
            
        except Exception as e:
            self.logger.error(f"Error in ML classification: {str(e)}")
            return self._classify_by_keywords(text)
    
    def _classify_hybrid(self, text: str) -> str:
        """
        Classify document using a hybrid approach (keyword + ML).
        
        Args:
            text: Document text content
            
        Returns:
            Document category
        """
        # Get keyword classification
        keyword_result = self._classify_by_keywords(text)
        
        # Get ML classification if model is available
        if self.model is not None:
            ml_result = self._classify_by_ml(text)
            
            # If both methods agree, return that result
            if keyword_result == ml_result and keyword_result != 'unknown':
                return keyword_result
            
            # If keyword method is confident (high score), prefer it
            keyword_scores = {}
            text_lower = text.lower()
            for category, keywords in self.predefined_categories.items():
                score = sum(text_lower.count(keyword) for keyword in keywords)
                keyword_scores[category] = score
            
            max_keyword_score = max(keyword_scores.values())
            if max_keyword_score > 3:  # Threshold for keyword confidence
                return keyword_result
            
            # Otherwise, prefer ML result
            return ml_result
        
        # Fallback to keyword-only
        return keyword_result
    
    def train(self, texts: List[str], labels: List[str], 
              test_size: float = 0.2, save_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        """
        Train a classification model.
        
        Args:
            texts: List of document texts
            labels: List of corresponding labels
            test_size: Proportion of data to use for testing
            save_path: Path to save the trained model (optional)
            
        Returns:
            Dictionary containing training results
        """
        if len(texts) != len(labels):
            raise ValueError("Number of texts and labels must match")
        
        if len(texts) == 0:
            raise ValueError("No training data provided")
        
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                texts, labels, test_size=test_size, random_state=42, stratify=labels
            )
            
            # Create pipeline
            if self.model_type == 'naive_bayes':
                classifier = MultinomialNB()
            elif self.model_type == 'random_forest':
                classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            elif self.model_type == 'logistic_regression':
                classifier = LogisticRegression(random_state=42, max_iter=1000)
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
            
            # Create pipeline with vectorizer and classifier
            self.model = Pipeline([
                ('vectorizer', TfidfVectorizer(
                    max_features=self.max_features,
                    ngram_range=self.ngram_range,
                    stop_words='english',
                    lowercase=True
                )),
                ('classifier', classifier)
            ])
            
            # Train model
            self.model.fit(X_train, y_train)
            
            # Extract vectorizer and classifier for separate use
            self.vectorizer = self.model.named_steps['vectorizer']
            self.classifier = self.model.named_steps['classifier']
            self.classes_ = self.classifier.classes_
            
            # Evaluate model
            y_pred = self.model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            
            results = {
                'accuracy': accuracy,
                'classification_report': report,
                'training_samples': len(X_train),
                'test_samples': len(X_test),
                'classes': list(self.classes_)
            }
            
            # Save model if path provided
            if save_path:
                self.save_model(save_path)
            
            self.logger.info(f"Model trained with accuracy: {accuracy:.3f}")
            return results
            
        except Exception as e:
            self.logger.error(f"Error training model: {str(e)}")
            raise
    
    def save_model(self, path: Union[str, Path]):
        """
        Save the trained model to disk.
        
        Args:
            path: Path to save the model
        """
        if self.model is None:
            raise ValueError("No trained model to save")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'vectorizer': self.vectorizer,
            'classifier': self.classifier,
            'classes_': self.classes_,
            'config': self.config
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        self.logger.info(f"Model saved to {path}")
    
    def load_model(self, path: Union[str, Path]):
        """
        Load a trained model from disk.
        
        Args:
            path: Path to the saved model
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        try:
            with open(path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.classifier = model_data['classifier']
            self.classes_ = model_data['classes_']
            
            # Update config if available
            if 'config' in model_data:
                self.config.update(model_data['config'])
            
            self.logger.info(f"Model loaded from {path}")
            
        except Exception as e:
            self.logger.error(f"Error loading model: {str(e)}")
            raise
    
    def get_category_keywords(self, category: str) -> List[str]:
        """
        Get keywords for a specific category.
        
        Args:
            category: Category name
            
        Returns:
            List of keywords for the category
        """
        return self.predefined_categories.get(category, [])
    
    def add_category(self, category: str, keywords: List[str]):
        """
        Add a new category with associated keywords.
        
        Args:
            category: Category name
            keywords: List of keywords for the category
        """
        self.predefined_categories[category] = keywords
        self.logger.info(f"Added category '{category}' with {len(keywords)} keywords")
    
    def get_all_categories(self) -> List[str]:
        """
        Get list of all available categories.
        
        Returns:
            List of category names
        """
        return list(self.predefined_categories.keys())
    
    def predict_proba(self, text: str) -> Dict[str, float]:
        """
        Get probability predictions for all categories (ML only).
        
        Args:
            text: Document text content
            
        Returns:
            Dictionary mapping categories to probabilities
        """
        if self.model is None or not hasattr(self.classifier, 'predict_proba'):
            return {}
        
        try:
            text_vector = self.vectorizer.transform([text])
            probabilities = self.classifier.predict_proba(text_vector)[0]
            
            return dict(zip(self.classes_, probabilities))
            
        except Exception as e:
            self.logger.error(f"Error getting probabilities: {str(e)}")
            return {}

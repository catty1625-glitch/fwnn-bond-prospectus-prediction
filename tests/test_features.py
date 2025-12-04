"""
Tests for feature extraction.
"""

import pytest
import numpy as np
from src.features.bond_features import BondFeatureExtractor


class TestBondFeatures:
    """Test bond feature extractor."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = {
            'features': {
                'max_tfidf_features': 100,
                'svd_components': 20,
                'use_finbert': False
            },
            'model': {
                'wavelet_type': 'db4',
                'wavelet_levels': 3
            }
        }
        self.extractor = BondFeatureExtractor(self.config)
    
    def test_text_features(self):
        """Test text feature extraction."""
        text = "This is a test document with financial information. Strong credit rating and stable cash flows."
        
        features = self.extractor.extract_text_features(text)
        
        assert 'tfidf_features' in features
        assert 'overall_sentiment' in features
        assert 'competitive_advantage_score' in features
    
    def test_table_features_empty(self):
        """Test table feature extraction with empty directory."""
        features = self.extractor.extract_table_features("/nonexistent/path")
        
        assert 'financial_health_score' in features
        assert features['financial_health_score'] == 50.0  # Default
    
    def test_wavelet_features(self):
        """Test wavelet feature extraction."""
        numeric_vector = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.4, 0.3])
        
        features = self.extractor.extract_wavelet_features(numeric_vector)
        
        assert len(features) > 0
        assert isinstance(features, np.ndarray)


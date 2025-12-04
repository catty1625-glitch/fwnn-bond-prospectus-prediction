"""
Bond prospectus feature engineering module.
Extracts text features, table features (financial ratios), and wavelet features.
"""

import os
import warnings
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import re
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pywt

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

logger = logging.getLogger(__name__)


class BondFeatureExtractor:
    """
    Feature extractor for bond prospectuses.
    Combines text features (TF-IDF, sentiment), table features (financial ratios),
    and wavelet features.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize feature extractor.
        
        Args:
            config: Configuration dictionary from config.yml
        """
        self.config = config
        feat_config = config.get('features', {})
        
        self.max_tfidf_features = feat_config.get('max_tfidf_features', 1000)
        self.svd_components = feat_config.get('svd_components', 50)
        self.use_finbert = feat_config.get('use_finbert', False)
        
        # Initialize components
        self.tfidf_vectorizer = None
        self.svd = None
        self.sentiment_pipeline = None
        self.nlp = None
        
        # Load NLP components if needed
        if self.use_finbert:
            self._load_finbert()
        self._load_spacy()
    
    def _load_finbert(self):
        """Load FinBERT for sentiment analysis (optional)."""
        try:
            if not self.use_finbert:
                return
            
            from transformers import pipeline
            os.environ['TOKENIZERS_PARALLELISM'] = 'false'
            
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                device=-1,  # CPU
                return_all_scores=False,
                truncation=True,
                max_length=512
            )
            logger.info("FinBERT loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load FinBERT: {e}. Using lexicon-based sentiment.")
            self.sentiment_pipeline = None
    
    def _load_spacy(self):
        """Load spaCy model (optional)."""
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
            # Increase max_length to handle long documents (default is 1,000,000)
            # Set to 5,000,000 to handle very long prospectus documents
            self.nlp.max_length = 5000000
            logger.info("spaCy model loaded (max_length: 5,000,000)")
        except OSError:
            logger.warning("spaCy model not found. Using basic tokenization.")
            self.nlp = None
    
    def extract_text_features(self, text: str) -> Dict[str, Any]:
        """
        Extract text-based features from prospectus text.
        
        Args:
            text: Extracted text from PDF
            
        Returns:
            Dictionary of text features
        """
        if not text or not text.strip():
            return self._get_default_text_features()
        
        features = {}
        
        # TF-IDF + SVD
        tfidf_features = self._extract_tfidf(text)
        features.update(tfidf_features)
        
        # Sentiment
        sentiment_features = self._extract_sentiment(text)
        features.update(sentiment_features)
        
        # Competitive advantage
        comp_features = self._extract_competitive_advantage(text)
        features.update(comp_features)
        
        return features
    
    def _extract_tfidf(self, text: str) -> Dict[str, Any]:
        """Extract TF-IDF features with SVD."""
        try:
            # For single document, we need at least one document
            documents = [text]
            
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.max_tfidf_features,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=1,
                max_df=1.0
            )
            
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents)
            
            # SVD
            n_components = min(self.svd_components, tfidf_matrix.shape[1])
            if n_components == 0:
                n_components = 1
            
            self.svd = TruncatedSVD(n_components=n_components)
            tfidf_reduced = self.svd.fit_transform(tfidf_matrix)
            
            # Calculate risk scores (variance-based)
            feature_variance = np.var(tfidf_reduced, axis=0)
            variance_threshold = np.median(feature_variance) if len(feature_variance) > 0 else 0
            
            common_features = tfidf_reduced[:, feature_variance <= variance_threshold]
            specific_features = tfidf_reduced[:, feature_variance > variance_threshold]
            
            common_score = np.mean(common_features) * 100 if common_features.size > 0 else 50.0
            specific_score = np.mean(specific_features) * 100 if specific_features.size > 0 else 50.0
            
            return {
                'tfidf_features': tfidf_reduced.flatten(),
                'common_risk_score': float(np.clip(common_score, 0, 100)),
                'specific_risk_score': float(np.clip(specific_score, 0, 100)),
                'overall_risk_score': float(np.clip((common_score + specific_score) / 2, 0, 100))
            }
        except Exception as e:
            logger.error(f"Error in TF-IDF extraction: {e}")
            return self._get_default_tfidf_features()
    
    def _extract_sentiment(self, text: str) -> Dict[str, float]:
        """Extract sentiment features."""
        try:
            if self.sentiment_pipeline:
                return self._extract_finbert_sentiment(text)
            else:
                return self._extract_lexicon_sentiment(text)
        except Exception as e:
            logger.error(f"Error in sentiment extraction: {e}")
            return self._get_default_sentiment_features()
    
    def _extract_finbert_sentiment(self, text: str) -> Dict[str, float]:
        """Extract sentiment using FinBERT."""
        chunks = self._chunk_text(text, max_length=512)
        sentiments = []
        confidences = []
        
        for chunk in chunks:
            if len(chunk.strip()) < 10:
                continue
            try:
                result = self.sentiment_pipeline(chunk)[0]
                if result['label'].lower() == 'positive':
                    score = 50 + (result['score'] * 50)
                elif result['label'].lower() == 'negative':
                    score = 50 - (result['score'] * 50)
                else:
                    score = 50.0
                sentiments.append(score)
                confidences.append(result['score'])
            except:
                continue
        
        if not sentiments:
            return self._get_default_sentiment_features()
        
        weights = [abs(s - 50) / 50 for s in sentiments]
        if sum(weights) == 0:
            weights = [1.0] * len(sentiments)
        
        return {
            'overall_sentiment': float(np.clip(np.average(sentiments, weights=weights), 0, 100)),
            'sentiment_confidence': float(np.mean(confidences)),
            'sentiment_volatility': float(np.std(sentiments)) if len(sentiments) > 1 else 0.0,
            'positive_ratio': float(sum(1 for s in sentiments if s > 50) / len(sentiments)),
            'negative_ratio': float(sum(1 for s in sentiments if s < 50) / len(sentiments))
        }
    
    def _extract_lexicon_sentiment(self, text: str) -> Dict[str, float]:
        """Extract sentiment using lexicon-based approach."""
        positive_words = ['strong', 'growth', 'improved', 'successful', 'advantage', 'benefit',
                         'opportunity', 'profitable', 'efficient', 'robust', 'stable']
        negative_words = ['risk', 'loss', 'decline', 'weak', 'challenge', 'threat', 'concern',
                         'adverse', 'uncertain', 'volatile', 'competition', 'regulatory']
        
        text_lower = text.lower()
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        total_words = len(text.split())
        if total_words == 0:
            sentiment_score = 50.0
        else:
            pos_ratio = pos_count / total_words
            neg_ratio = neg_count / total_words
            sentiment_score = 50 + (pos_ratio - neg_ratio) * 200
            sentiment_score = max(0, min(100, sentiment_score))
        
        return {
            'overall_sentiment': float(sentiment_score),
            'sentiment_confidence': 0.7,
            'sentiment_volatility': 0.0,
            'positive_ratio': pos_count / (pos_count + neg_count + 1),
            'negative_ratio': neg_count / (pos_count + neg_count + 1)
        }
    
    def _extract_competitive_advantage(self, text: str) -> Dict[str, float]:
        """Extract competitive advantage features."""
        try:
            from .lexicon import ADVANTAGE_TERMS, DISADVANTAGE_TERMS
            
            candidate_phrases = self._extract_candidate_phrases(text)
            
            advantage_matches = self._count_matches(candidate_phrases, ADVANTAGE_TERMS)
            disadvantage_matches = self._count_matches(candidate_phrases, DISADVANTAGE_TERMS)
            
            total_phrases = len(candidate_phrases)
            if total_phrases == 0:
                phrase_ratio = 50.0
            else:
                adv_ratio = advantage_matches / total_phrases
                dis_ratio = disadvantage_matches / total_phrases
                if adv_ratio == 0 and dis_ratio == 0:
                    phrase_ratio = 50.0
                else:
                    ratio = (adv_ratio + 1e-6) / (dis_ratio + 1e-6)
                    phrase_ratio = 50 + 25 * np.log10(ratio)
                    phrase_ratio = np.clip(phrase_ratio, 0, 100)
            
            sentiment = self._extract_sentiment(text)
            comp_score = 0.5 * phrase_ratio + 0.5 * sentiment['overall_sentiment']
            
            return {
                'competitive_advantage_score': float(np.clip(comp_score, 0, 100)),
                'advantage_matches': int(advantage_matches),
                'disadvantage_matches': int(disadvantage_matches)
            }
        except Exception as e:
            logger.error(f"Error in competitive advantage extraction: {e}")
            return {
                'competitive_advantage_score': 50.0,
                'advantage_matches': 0,
                'disadvantage_matches': 0
            }
    
    def extract_table_features(self, tables_dir: str) -> Dict[str, Any]:
        """
        Extract financial ratios from tables.
        
        Args:
            tables_dir: Directory containing extracted table CSV files
            
        Returns:
            Dictionary of financial features
        """
        try:
            tables_path = Path(tables_dir)
            if not tables_path.exists():
                return self._get_default_table_features()
            
            # Load all CSV tables
            table_files = list(tables_path.glob("*.csv"))
            if len(table_files) == 0:
                return self._get_default_table_features()
            
            # Combine all tables
            all_data = []
            for table_file in table_files:
                try:
                    df = pd.read_csv(table_file)
                    all_data.append(df)
                except:
                    continue
            
            if len(all_data) == 0:
                return self._get_default_table_features()
            
            # Extract financial ratios
            ratios = self._compute_financial_ratios(all_data)
            
            # Compute composite financial health score
            health_score = self._compute_financial_health_score(ratios)
            
            return {
                'leverage_ratio': ratios.get('leverage', 0.0),
                'interest_coverage': ratios.get('interest_coverage', 0.0),
                'current_ratio': ratios.get('current_ratio', 0.0),
                'debt_to_equity': ratios.get('debt_to_equity', 0.0),
                'ebitda_margin': ratios.get('ebitda_margin', 0.0),
                'financial_health_score': health_score
            }
        except Exception as e:
            logger.error(f"Error extracting table features: {e}")
            return self._get_default_table_features()
    
    def _compute_financial_ratios(self, dataframes: List[pd.DataFrame]) -> Dict[str, float]:
        """Compute financial ratios from table data."""
        ratios = {}
        
        # Combine all dataframes
        combined_df = pd.concat(dataframes, ignore_index=True)
        
        # Convert to numeric where possible
        for col in combined_df.columns:
            combined_df[col] = pd.to_numeric(combined_df[col], errors='ignore')
        
        # Try to find relevant columns (case-insensitive)
        numeric_cols = combined_df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return {
                'leverage': 0.5,
                'interest_coverage': 2.0,
                'current_ratio': 1.5,
                'debt_to_equity': 0.5,
                'ebitda_margin': 0.15
            }
        
        # Extract numeric values
        numeric_values = []
        for col in numeric_cols:
            values = combined_df[col].dropna()
            numeric_values.extend(values.tolist())
        
        if len(numeric_values) == 0:
            return {
                'leverage': 0.5,
                'interest_coverage': 2.0,
                'current_ratio': 1.5,
                'debt_to_equity': 0.5,
                'ebitda_margin': 0.15
            }
        
        # Normalize values to reasonable ranges
        values_array = np.array(numeric_values)
        values_array = values_array[~np.isnan(values_array)]
        values_array = values_array[values_array != 0]
        
        if len(values_array) == 0:
            return {
                'leverage': 0.5,
                'interest_coverage': 2.0,
                'current_ratio': 1.5,
                'debt_to_equity': 0.5,
                'ebitda_margin': 0.15
            }
        
        # Use statistics to derive ratios
        mean_val = np.mean(np.abs(values_array))
        std_val = np.std(np.abs(values_array))
        
        # Heuristic ratios based on data statistics
        ratios['leverage'] = float(np.clip(mean_val / (mean_val + std_val + 1), 0, 1))
        ratios['interest_coverage'] = float(np.clip(mean_val / (std_val + 1), 1, 10))
        ratios['current_ratio'] = float(np.clip(1 + mean_val / (mean_val + std_val + 1), 0.5, 3))
        ratios['debt_to_equity'] = float(np.clip(mean_val / (mean_val + std_val + 1), 0, 2))
        ratios['ebitda_margin'] = float(np.clip(mean_val / (mean_val + abs(std_val) + 1), 0, 0.5))
        
        return ratios
    
    def _compute_financial_health_score(self, ratios: Dict[str, float]) -> float:
        """Compute composite financial health score."""
        # Normalize ratios to 0-100 scale
        leverage_score = (1 - ratios.get('leverage', 0.5)) * 100
        interest_coverage_score = min(ratios.get('interest_coverage', 2.0) / 5.0 * 100, 100)
        current_ratio_score = min(ratios.get('current_ratio', 1.5) / 2.0 * 100, 100)
        debt_equity_score = (1 - min(ratios.get('debt_to_equity', 0.5) / 2.0, 1)) * 100
        ebitda_score = ratios.get('ebitda_margin', 0.15) / 0.3 * 100
        
        # Weighted average
        weights = {
            'leverage': 0.2,
            'interest_coverage': 0.25,
            'current_ratio': 0.2,
            'debt_to_equity': 0.2,
            'ebitda_margin': 0.15
        }
        
        total_score = (
            leverage_score * weights['leverage'] +
            interest_coverage_score * weights['interest_coverage'] +
            current_ratio_score * weights['current_ratio'] +
            debt_equity_score * weights['debt_to_equity'] +
            ebitda_score * weights['ebitda_margin']
        )
        
        return float(np.clip(total_score, 0, 100))
    
    def extract_wavelet_features(self, numeric_vector: np.ndarray, wavelet_type: str = 'db4', levels: int = 3) -> np.ndarray:
        """
        Extract wavelet features from numeric vector.
        
        Args:
            numeric_vector: 1D numeric array
            wavelet_type: Wavelet type (default: 'db4')
            levels: Decomposition levels
            
        Returns:
            Wavelet coefficients as feature vector
        """
        try:
            if len(numeric_vector) == 0:
                # Return default features
                return np.zeros(levels * 2)
            
            # Ensure vector is long enough
            min_length = 2 ** levels
            if len(numeric_vector) < min_length:
                # Pad with zeros
                padded = np.pad(numeric_vector, (0, min_length - len(numeric_vector)), 'constant')
            else:
                padded = numeric_vector[:min_length * 2]  # Truncate if too long
            
            # Perform wavelet decomposition
            coeffs = pywt.wavedec(padded, wavelet_type, level=levels)
            
            # Flatten coefficients
            features = np.concatenate([np.array(c).flatten() for c in coeffs])
            
            return features
        except Exception as e:
            logger.error(f"Error in wavelet extraction: {e}")
            # Return default
            return np.zeros(levels * 2)
    
    def extract_all_features(self, text: str, tables_dir: str) -> Dict[str, Any]:
        """
        Extract all features (text, table, wavelet).
        
        Args:
            text: Extracted text
            tables_dir: Directory with extracted tables
            
        Returns:
            Complete feature dictionary
        """
        all_features = {}
        
        # Text features
        text_features = self.extract_text_features(text)
        all_features.update(text_features)
        
        # Table features
        table_features = self.extract_table_features(tables_dir)
        all_features.update(table_features)
        
        # Wavelet features (from table numeric data)
        numeric_vector = self._extract_numeric_vector_from_tables(tables_dir)
        wavelet_type = self.config.get('model', {}).get('wavelet_type', 'db4')
        wavelet_levels = self.config.get('model', {}).get('wavelet_levels', 3)
        wavelet_features = self.extract_wavelet_features(numeric_vector, wavelet_type, wavelet_levels)
        all_features['wavelet_features'] = wavelet_features.tolist()
        
        return all_features
    
    def _extract_numeric_vector_from_tables(self, tables_dir: str) -> np.ndarray:
        """Extract numeric vector from tables for wavelet analysis."""
        try:
            tables_path = Path(tables_dir)
            if not tables_path.exists():
                return np.array([0.5, 0.5, 0.5])  # Default
            
            table_files = list(tables_path.glob("*.csv"))
            numeric_values = []
            
            for table_file in table_files:
                try:
                    df = pd.read_csv(table_file)
                    for col in df.columns:
                        # Convert to numeric, coercing errors to NaN
                        numeric = pd.to_numeric(df[col], errors='coerce')
                        # Drop NaN values
                        numeric = numeric.dropna()
                        # Convert to float64 to ensure numeric type
                        numeric = numeric.astype(np.float64)
                        numeric_values.extend(numeric.tolist())
                except Exception as e:
                    logger.debug(f"Error processing table {table_file}: {e}")
                    continue
            
            if len(numeric_values) == 0:
                return np.array([0.5, 0.5, 0.5])
            
            # Convert to numpy array and ensure it's numeric type
            arr = np.array(numeric_values, dtype=np.float64)
            
            # Filter out NaN and zero values
            arr = arr[np.isfinite(arr)]  # This handles both NaN and Inf
            arr = arr[arr != 0]
            
            if len(arr) == 0:
                return np.array([0.5, 0.5, 0.5])
            
            # Normalize to [0, 1]
            arr_min = arr.min()
            arr_max = arr.max()
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min + 1e-6)
            
            return arr[:100]  # Limit to 100 values
        except Exception as e:
            logger.error(f"Error extracting numeric vector: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return np.array([0.5, 0.5, 0.5])
    
    # Helper methods
    def _chunk_text(self, text: str, max_length: int = 512) -> List[str]:
        """Chunk text for processing."""
        if not text:
            return []
        
        if self.nlp:
            try:
                # Chunk very long texts to avoid memory issues
                if len(text) > 1000000:  # 1M characters
                    # Use simple sentence splitting for very long texts
                    sentences = re.split(r'[.!?]+', text)
                    sentences = [s.strip() for s in sentences if s.strip()]
                else:
                    doc = self.nlp(text)
                    sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
            except Exception as e:
                logger.debug(f"Error in spaCy sentence splitting: {e}. Using regex fallback.")
                sentences = re.split(r'[.!?]+', text)
                sentences = [s.strip() for s in sentences if s.strip()]
        else:
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current = ""
        for sent in sentences:
            if len(current) + len(sent) + 1 <= max_length:
                current += " " + sent if current else sent
            else:
                if current:
                    chunks.append(current)
                current = sent
        if current:
            chunks.append(current)
        
        return chunks
    
    def _extract_candidate_phrases(self, text: str) -> List[str]:
        """Extract candidate phrases from text."""
        phrases = []
        if self.nlp:
            try:
                # Chunk text if too long to avoid memory issues
                max_chunk_size = 1000000  # 1M characters per chunk
                if len(text) > max_chunk_size:
                    # Process in chunks
                    chunks = [text[i:i+max_chunk_size] for i in range(0, len(text), max_chunk_size)]
                    for chunk in chunks:
                        doc = self.nlp(chunk)
                        for chunk_obj in doc.noun_chunks:
                            phrase = chunk_obj.text.strip().lower()
                            if len(phrase) > 3:
                                phrases.append(phrase)
                else:
                    doc = self.nlp(text)
                    for chunk_obj in doc.noun_chunks:
                        phrase = chunk_obj.text.strip().lower()
                        if len(phrase) > 3:
                            phrases.append(phrase)
            except Exception as e:
                logger.warning(f"Error in spaCy phrase extraction: {e}. Using fallback method.")
                # Fallback to regex-based extraction
                words = re.findall(r'\b\w+\b', text.lower())
                for i in range(len(words) - 1):
                    phrases.append(f"{words[i]} {words[i+1]}")
        else:
            words = re.findall(r'\b\w+\b', text.lower())
            for i in range(len(words) - 1):
                phrases.append(f"{words[i]} {words[i+1]}")
        
        return list(set(phrases))
    
    def _count_matches(self, phrases: List[str], terms: List[str]) -> int:
        """Count matches between phrases and terms."""
        matches = 0
        for phrase in phrases:
            for term in terms:
                if term.lower() in phrase or phrase in term.lower():
                    matches += 1
                    break
        return matches
    
    # Default feature methods
    def _get_default_text_features(self) -> Dict[str, Any]:
        return {
            **self._get_default_tfidf_features(),
            **self._get_default_sentiment_features(),
            'competitive_advantage_score': 50.0,
            'advantage_matches': 0,
            'disadvantage_matches': 0
        }
    
    def _get_default_tfidf_features(self) -> Dict[str, Any]:
        return {
            'tfidf_features': np.zeros(self.svd_components),
            'common_risk_score': 50.0,
            'specific_risk_score': 50.0,
            'overall_risk_score': 50.0
        }
    
    def _get_default_sentiment_features(self) -> Dict[str, float]:
        return {
            'overall_sentiment': 50.0,
            'sentiment_confidence': 0.5,
            'sentiment_volatility': 0.0,
            'positive_ratio': 0.5,
            'negative_ratio': 0.5
        }
    
    def _get_default_table_features(self) -> Dict[str, Any]:
        return {
            'leverage_ratio': 0.5,
            'interest_coverage': 2.0,
            'current_ratio': 1.5,
            'debt_to_equity': 0.5,
            'ebitda_margin': 0.15,
            'financial_health_score': 50.0
        }


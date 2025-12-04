#!/usr/bin/env python3
"""
Extract features from processed prospectuses.
"""

import sys
import os
import yaml
import json
import logging
import numpy as np
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.master_sheet import MasterSheetManager
from src.features.bond_features import BondFeatureExtractor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    # Load config
    config_path = Path(__file__).parent.parent / "config.yml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    data_config = config.get('data', {})
    master_sheet_path = data_config.get('master_sheet_path', './data/master_sheet.csv')
    processed_dir = data_config.get('processed_dir', './data/processed')
    features_dir = os.path.join(processed_dir, 'features')
    
    # Create features directory
    Path(features_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize
    manager = MasterSheetManager(master_sheet_path, data_config.get('prospectus_dir', './data/prospectuses'))
    feature_extractor = BondFeatureExtractor(config)
    
    # Load master sheet
    master_df = manager.load_master_sheet()
    
    if len(master_df) == 0:
        logger.error("Master sheet is empty. Run extraction first.")
        return
    
    # Get processed files
    processed = master_df[master_df['processed'] == True]
    
    if len(processed) == 0:
        logger.error("No processed files found. Run extraction first.")
        return
    
    logger.info(f"Extracting features from {len(processed)} processed files...")
    
    all_features = []
    feature_metadata = []
    
    # Extract features for each file
    for idx, row in processed.iterrows():
        filename = row['filename']
        text_path = row['text_path']
        tables_path = row['tables_path']
        
        logger.info(f"Processing: {filename}")
        
        try:
            # Load text
            if pd.notna(text_path) and text_path and os.path.exists(text_path):
                with open(text_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            else:
                text = ""
                logger.warning(f"No text file found for {filename}")
            
            # Extract features
            features = feature_extractor.extract_all_features(text, tables_path)
            
            # Convert to feature vector
            feature_vector = _features_to_vector(features)
            all_features.append(feature_vector)
            
            # Store metadata
            metadata = {
                'filename': filename,
                'company_name': row.get('company_name', 'UNKNOWN'),
                'features': {k: v for k, v in features.items() if k != 'tfidf_features' and k != 'wavelet_features'}
            }
            feature_metadata.append(metadata)
            
            logger.info(f"✓ Extracted {len(feature_vector)} features from {filename}")
            
        except Exception as e:
            logger.error(f"Error extracting features from {filename}: {e}")
            # Use default features
            default_features = feature_extractor._get_default_text_features()
            default_features.update(feature_extractor._get_default_table_features())
            default_features['wavelet_features'] = [0.0] * 6
            feature_vector = _features_to_vector(default_features)
            all_features.append(feature_vector)
    
    # Convert to numpy array
    features_matrix = np.array(all_features, dtype=np.float32)
    
    # Save features
    features_path = os.path.join(features_dir, 'features_matrix.npy')
    np.save(features_path, features_matrix)
    logger.info(f"Saved features matrix: {features_matrix.shape} to {features_path}")
    
    # Save metadata
    metadata_path = os.path.join(features_dir, 'features_meta.json')
    with open(metadata_path, 'w') as f:
        json.dump(feature_metadata, f, indent=2)
    logger.info(f"Saved feature metadata to {metadata_path}")
    
    logger.info("Feature extraction completed!")


def _features_to_vector(features: dict) -> np.ndarray:
    """Convert feature dictionary to numerical vector."""
    vector = []
    
    # TF-IDF features
    tfidf = features.get('tfidf_features', [])
    if isinstance(tfidf, np.ndarray):
        vector.extend(tfidf.flatten().tolist())
    else:
        vector.extend(tfidf if isinstance(tfidf, list) else [0.0] * 50)
    
    # Risk scores
    vector.append(features.get('common_risk_score', 50.0))
    vector.append(features.get('specific_risk_score', 50.0))
    vector.append(features.get('overall_risk_score', 50.0))
    
    # Sentiment
    vector.append(features.get('overall_sentiment', 50.0))
    vector.append(features.get('sentiment_confidence', 0.5))
    vector.append(features.get('sentiment_volatility', 0.0))
    vector.append(features.get('positive_ratio', 0.5))
    vector.append(features.get('negative_ratio', 0.5))
    
    # Competitive advantage
    vector.append(features.get('competitive_advantage_score', 50.0))
    vector.append(float(features.get('advantage_matches', 0)))
    vector.append(float(features.get('disadvantage_matches', 0)))
    
    # Financial ratios
    vector.append(features.get('leverage_ratio', 0.5))
    vector.append(features.get('interest_coverage', 2.0))
    vector.append(features.get('current_ratio', 1.5))
    vector.append(features.get('debt_to_equity', 0.5))
    vector.append(features.get('ebitda_margin', 0.15))
    vector.append(features.get('financial_health_score', 50.0))
    
    # Wavelet features
    wavelet = features.get('wavelet_features', [])
    if isinstance(wavelet, list):
        vector.extend(wavelet)
    else:
        vector.extend([0.0] * 6)
    
    return np.array(vector, dtype=np.float32)


if __name__ == "__main__":
    main()


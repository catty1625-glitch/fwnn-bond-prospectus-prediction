#!/usr/bin/env python3
"""
Evaluate trained models and export results.
"""

import sys
import os
import yaml
import json
import logging
import numpy as np
import pickle
from pathlib import Path
import pandas as pd
import torch
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.fwnn import EnhancedFWNN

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
    processed_dir = data_config.get('processed_dir', './data/processed')
    features_dir = os.path.join(processed_dir, 'features')
    outputs_config = config.get('outputs', {})
    models_dir = outputs_config.get('models_dir', './outputs/models')
    predictions_dir = outputs_config.get('predictions_dir', './outputs/predictions')
    
    Path(predictions_dir).mkdir(parents=True, exist_ok=True)
    
    # Load features
    features_path = os.path.join(features_dir, 'features_matrix.npy')
    if not os.path.exists(features_path):
        logger.error("Features matrix not found. Run feature extraction first.")
        return
    
    features_matrix = np.load(features_path)
    logger.info(f"Loaded features matrix: {features_matrix.shape}")
    
    # Load targets
    master_sheet_path = data_config.get('master_sheet_path', './data/master_sheet.csv')
    master_df = pd.read_csv(master_sheet_path)
    
    if 'target' not in master_df.columns or master_df['target'].isna().all():
        logger.warning("No target column found. Using synthetic targets for evaluation.")
        # Generate synthetic targets
        synthetic_config = config.get('synthetic_target', {})
        targets = generate_synthetic_targets(features_matrix, seed=synthetic_config.get('seed', 42))
    else:
        targets = master_df['target'].values
        targets = targets[master_df['processed'] == True]
    
    # Ensure same length
    min_len = min(len(features_matrix), len(targets))
    features_matrix = features_matrix[:min_len]
    targets = targets[:min_len]
    
    # Load scaler
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    if not os.path.exists(scaler_path):
        logger.error("Scaler not found. Run training first.")
        return
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    # Scale features
    features_scaled = scaler.transform(features_matrix)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load and evaluate FWNN
    model_path = os.path.join(models_dir, 'fwnn_model.pth')
    if os.path.exists(model_path):
        logger.info("Evaluating FWNN model...")
        
        model_config = config.get('model', {})
        model = EnhancedFWNN(
            input_dim=features_scaled.shape[1],
            output_dim=1,
            hidden_layers=model_config.get('hidden_layers', [128, 64, 32]),
            dropout_rate=model_config.get('dropout_rate', 0.3),
            fuzzy_membership=model_config.get('fuzzy_membership', 'gaussian'),
            n_fuzzy_rules=model_config.get('n_fuzzy_rules', 16),
            wavelet_type=model_config.get('wavelet_type', 'db4'),
            wavelet_levels=model_config.get('wavelet_levels', 3)
        ).to(device)
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(features_scaled).to(device)
            predictions = model(X_tensor).cpu().numpy().flatten()
        
        # Calculate metrics
        mse = mean_squared_error(targets, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(targets, predictions)
        r2 = r2_score(targets, predictions)
        
        logger.info(f"FWNN Metrics:")
        logger.info(f"  MSE:  {mse:.4f}")
        logger.info(f"  RMSE: {rmse:.4f}")
        logger.info(f"  MAE:  {mae:.4f}")
        logger.info(f"  R²:   {r2:.4f}")
        
        # Save predictions
        # Ensure all arrays have the same length
        processed_files = master_df[master_df['processed'] == True]['filename'].values
        min_len = min(len(predictions), len(targets), len(processed_files))
        
        results_df = pd.DataFrame({
            'filename': processed_files[:min_len],
            'actual': targets[:min_len],
            'predicted': predictions[:min_len],
            'error': predictions[:min_len] - targets[:min_len]
        })
        
        results_path = os.path.join(predictions_dir, 'fwnn_predictions.csv')
        results_df.to_csv(results_path, index=False)
        logger.info(f"Saved predictions to {results_path}")
        
        # Save metrics
        metrics = {
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAE': float(mae),
            'R2': float(r2)
        }
        
        metrics_path = os.path.join(predictions_dir, 'evaluation_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Saved metrics to {metrics_path}")
    
    # Evaluate baselines if available
    for baseline_name in ['linear', 'svm']:
        baseline_path = os.path.join(models_dir, f'{baseline_name}_model.pkl')
        if os.path.exists(baseline_path):
            logger.info(f"Evaluating {baseline_name} model...")
            
            with open(baseline_path, 'rb') as f:
                baseline_model = pickle.load(f)
            
            predictions = baseline_model.predict(features_scaled)
            
            mse = mean_squared_error(targets, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(targets, predictions)
            r2 = r2_score(targets, predictions)
            
            logger.info(f"{baseline_name.upper()} Metrics:")
            logger.info(f"  MSE:  {mse:.4f}")
            logger.info(f"  RMSE: {rmse:.4f}")
            logger.info(f"  MAE:  {mae:.4f}")
            logger.info(f"  R²:   {r2:.4f}")
    
    logger.info("Evaluation completed!")


def generate_synthetic_targets(features_matrix: np.ndarray, seed: int = 42) -> np.ndarray:
    """Generate synthetic targets."""
    np.random.seed(seed)
    n_samples = features_matrix.shape[0]
    
    if features_matrix.shape[1] > 20:
        financial_scores = features_matrix[:, min(20, features_matrix.shape[1] - 1)]
    else:
        financial_scores = np.mean(features_matrix, axis=1)
    
    financial_scores = (financial_scores - financial_scores.min()) / (financial_scores.max() - financial_scores.min() + 1e-6)
    targets = financial_scores * 2 - 1
    targets += np.random.normal(0, 0.1, n_samples)
    
    return targets


if __name__ == "__main__":
    main()


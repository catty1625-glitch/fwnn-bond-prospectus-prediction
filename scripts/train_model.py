#!/usr/bin/env python3
"""
Train FWNN model and baseline models.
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
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.fwnn import EnhancedFWNN

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_synthetic_targets(features_matrix: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Generate synthetic targets based on financial health scores.
    
    Args:
        features_matrix: Feature matrix
        seed: Random seed
        
    Returns:
        Synthetic target values
    """
    np.random.seed(seed)
    
    # Extract financial health score (assuming it's in the feature vector)
    # For simplicity, use a combination of features
    n_samples = features_matrix.shape[0]
    
    # Use financial health score if available (approximate position)
    # Otherwise use weighted combination
    if features_matrix.shape[1] > 20:
        # Assume financial_health_score is around index 20
        financial_scores = features_matrix[:, min(20, features_matrix.shape[1] - 1)]
    else:
        financial_scores = np.mean(features_matrix, axis=1)
    
    # Normalize to [0, 1]
    financial_scores = (financial_scores - financial_scores.min()) / (financial_scores.max() - financial_scores.min() + 1e-6)
    
    # Generate targets: higher financial health -> better performance
    # Add some noise
    targets = financial_scores * 2 - 1  # Scale to [-1, 1]
    targets += np.random.normal(0, 0.1, n_samples)
    
    return targets


def train_fwnn(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, config: dict, device: torch.device) -> EnhancedFWNN:
    """Train FWNN model."""
    model_config = config.get('model', {})
    train_config = config.get('training', {})
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    X_val_tensor = torch.FloatTensor(X_val).to(device)
    y_val_tensor = torch.FloatTensor(y_val).to(device)
    
    # Initialize model
    model = EnhancedFWNN(
        input_dim=X_train.shape[1],
        output_dim=1,
        hidden_layers=model_config.get('hidden_layers', [128, 64, 32]),
        dropout_rate=model_config.get('dropout_rate', 0.3),
        fuzzy_membership=model_config.get('fuzzy_membership', 'gaussian'),
        n_fuzzy_rules=model_config.get('n_fuzzy_rules', 16),
        wavelet_type=model_config.get('wavelet_type', 'db4'),
        wavelet_levels=model_config.get('wavelet_levels', 3)
    ).to(device)
    
    # Optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=train_config.get('learning_rate', 0.001))
    criterion = nn.MSELoss()
    
    # Training loop
    epochs = train_config.get('epochs', 100)
    batch_size = train_config.get('batch_size', 32)
    patience = train_config.get('early_stopping_patience', 10)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    dataset = TensorDataset(X_train_tensor, y_train_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.squeeze(), batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs.squeeze(), y_val_tensor).item()
        
        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch}/{epochs}, Train Loss: {train_loss/len(dataloader):.4f}, Val Loss: {val_loss:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
    
    return model


def train_baseline(X_train: np.ndarray, y_train: np.ndarray, model_type: str = 'linear'):
    """Train baseline model."""
    if model_type == 'linear':
        model = LinearRegression()
    elif model_type == 'svm':
        model = SVR(kernel='rbf', C=1.0)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.fit(X_train, y_train)
    return model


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
    
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    
    # Load features
    features_path = os.path.join(features_dir, 'features_matrix.npy')
    if not os.path.exists(features_path):
        logger.error(f"Features matrix not found: {features_path}. Run feature extraction first.")
        return
    
    features_matrix = np.load(features_path)
    logger.info(f"Loaded features matrix: {features_matrix.shape}")
    
    # Generate or load targets
    master_sheet_path = data_config.get('master_sheet_path', './data/master_sheet.csv')
    master_df = pd.read_csv(master_sheet_path)
    
    if 'target' in master_df.columns and master_df['target'].notna().any():
        # Use existing targets
        targets = master_df['target'].values
        targets = targets[master_df['processed'] == True]
    else:
        # Generate synthetic targets
        logger.info("No target column found. Generating synthetic targets...")
        synthetic_config = config.get('synthetic_target', {})
        if synthetic_config.get('enabled', True):
            targets = generate_synthetic_targets(features_matrix, seed=synthetic_config.get('seed', 42))
        else:
            logger.error("No targets available and synthetic generation disabled.")
            return
    
    # Ensure same length
    min_len = min(len(features_matrix), len(targets))
    features_matrix = features_matrix[:min_len]
    targets = targets[:min_len]
    
    # Split data
    train_config = config.get('training', {})
    test_split = train_config.get('test_split', 0.2)
    val_split = train_config.get('validation_split', 0.2)
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        features_matrix, targets, test_size=test_split, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_split, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    logger.info(f"Saved scaler to {scaler_path}")
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Train FWNN
    logger.info("Training FWNN model...")
    fwnn_model = train_fwnn(X_train_scaled, y_train, X_val_scaled, y_val, config, device)
    
    # Save FWNN
    model_path = os.path.join(models_dir, 'fwnn_model.pth')
    torch.save(fwnn_model.state_dict(), model_path)
    logger.info(f"Saved FWNN model to {model_path}")
    
    # Export fuzzy rules
    rules = fwnn_model.export_fuzzy_rules()
    rules_path = os.path.join(models_dir, 'fuzzy_rules.json')
    with open(rules_path, 'w') as f:
        json.dump(rules, f, indent=2)
    logger.info(f"Exported fuzzy rules to {rules_path}")
    
    # Train baselines
    logger.info("Training baseline models...")
    
    # Linear Regression
    linear_model = train_baseline(X_train_scaled, y_train, 'linear')
    linear_path = os.path.join(models_dir, 'linear_model.pkl')
    with open(linear_path, 'wb') as f:
        pickle.dump(linear_model, f)
    logger.info(f"Saved linear model to {linear_path}")
    
    # SVM
    svm_model = train_baseline(X_train_scaled, y_train, 'svm')
    svm_path = os.path.join(models_dir, 'svm_model.pkl')
    with open(svm_path, 'wb') as f:
        pickle.dump(svm_model, f)
    logger.info(f"Saved SVM model to {svm_path}")
    
    # Evaluate on test set
    logger.info("Evaluating models on test set...")
    
    # FWNN
    fwnn_model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
        fwnn_preds = fwnn_model(X_test_tensor).cpu().numpy().flatten()
    
    # Baselines
    linear_preds = linear_model.predict(X_test_scaled)
    svm_preds = svm_model.predict(X_test_scaled)
    
    # Metrics
    metrics = {}
    for name, preds in [('FWNN', fwnn_preds), ('Linear', linear_preds), ('SVM', svm_preds)]:
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, preds)
        metrics[name] = {'MSE': float(mse), 'RMSE': float(rmse), 'R2': float(r2)}
        logger.info(f"{name} - MSE: {mse:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
    
    # Save metrics
    metrics_path = os.path.join(models_dir, 'training_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {metrics_path}")
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()


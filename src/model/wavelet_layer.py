"""
Wavelet transformation layer for multi-resolution analysis.
"""

import torch
import torch.nn as nn
import numpy as np
import pywt


class WaveletLayer(nn.Module):
    """
    Wavelet decomposition layer using PyWavelets.
    """
    
    def __init__(self, input_dim: int, wavelet_type: str = 'db4', levels: int = 3):
        """
        Initialize wavelet layer.
        
        Args:
            input_dim: Input feature dimension
            wavelet_type: Wavelet type (e.g., 'db4', 'haar', 'sym5')
            levels: Decomposition levels
        """
        super(WaveletLayer, self).__init__()
        self.input_dim = input_dim
        self.wavelet_type = wavelet_type
        self.levels = levels
        
        # Learnable weights for wavelet coefficients
        # Estimate output size
        self.output_dim = self._estimate_output_dim()
        self.coeff_weights = nn.Parameter(torch.ones(self.output_dim))
    
    def _estimate_output_dim(self) -> int:
        """Estimate output dimension after wavelet decomposition."""
        # For each feature, we get approximation + detail coefficients at each level
        # Simplified estimate: input_dim * (levels + 1) * 2
        return self.input_dim * (self.levels + 1) * 2
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through wavelet layer.
        
        Args:
            x: Input tensor [batch, input_dim]
            
        Returns:
            Wavelet features [batch, output_dim]
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Move to CPU for numpy operations
        x_np = x.detach().cpu().numpy()
        
        all_features = []
        
        for sample in x_np:
            sample_features = []
            
            for feature_idx in range(self.input_dim):
                feature_value = sample[feature_idx]
                
                # Create a simple signal from the feature value
                # Pad to minimum length for wavelet transform
                min_length = 2 ** self.levels
                if min_length > 1:
                    # Create a simple signal
                    signal = np.array([feature_value] * min_length)
                else:
                    signal = np.array([feature_value, feature_value])
                
                try:
                    # Perform wavelet decomposition
                    coeffs = pywt.wavedec(signal, self.wavelet_type, level=self.levels)
                    
                    # Flatten coefficients
                    coeff_flat = np.concatenate([np.array(c).flatten() for c in coeffs])
                    sample_features.extend(coeff_flat.tolist())
                except:
                    # Fallback: use feature value directly
                    sample_features.extend([feature_value] * (self.levels + 1))
            
            # Pad or truncate to expected size
            if len(sample_features) < self.output_dim:
                sample_features.extend([0.0] * (self.output_dim - len(sample_features)))
            else:
                sample_features = sample_features[:self.output_dim]
            
            all_features.append(sample_features)
        
        # Convert to tensor
        features_tensor = torch.tensor(all_features, dtype=torch.float32, device=device)
        
        # Apply learnable weights
        weighted_features = features_tensor * torch.abs(self.coeff_weights)
        
        return weighted_features
    
    def get_output_dim(self) -> int:
        """Get output dimension."""
        return self.output_dim


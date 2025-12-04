"""
Enhanced Fuzzy-Wavelet Neural Network for bond prospectus prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import List, Optional

from .fuzzy_layer import FuzzyLayer
from .wavelet_layer import WaveletLayer

logger = logging.getLogger(__name__)


class EnhancedFWNN(nn.Module):
    """
    Enhanced Fuzzy-Wavelet Neural Network.
    
    Architecture:
    1. Wavelet Layer: Multi-resolution decomposition
    2. Fuzzy Layer: Learnable membership functions
    3. Neural Network: Multi-layer feedforward network
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_layers: List[int] = [128, 64, 32],
        dropout_rate: float = 0.3,
        fuzzy_membership: str = 'gaussian',
        n_fuzzy_rules: int = 16,
        wavelet_type: str = 'db4',
        wavelet_levels: int = 3
    ):
        """
        Initialize Enhanced FWNN.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Output dimension (1 for regression)
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout rate
            fuzzy_membership: Fuzzy membership type
            n_fuzzy_rules: Number of fuzzy membership functions per feature
            wavelet_type: Wavelet type
            wavelet_levels: Wavelet decomposition levels
        """
        super(EnhancedFWNN, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        
        # Wavelet Layer
        self.wavelet = WaveletLayer(
            input_dim=input_dim,
            wavelet_type=wavelet_type,
            levels=wavelet_levels
        )
        wavelet_output_dim = self.wavelet.get_output_dim()
        
        # Dimension reduction if needed
        self.dim_reduction = None
        if wavelet_output_dim > 1000:
            reduced_dim = min(512, wavelet_output_dim // 2)
            self.dim_reduction = nn.Linear(wavelet_output_dim, reduced_dim)
            fuzzy_input_dim = reduced_dim
        else:
            fuzzy_input_dim = wavelet_output_dim
        
        # Fuzzy Layer
        self.fuzzy = FuzzyLayer(
            input_dim=fuzzy_input_dim,
            n_members=n_fuzzy_rules,
            membership_type=fuzzy_membership
        )
        fuzzy_output_dim = self.fuzzy.get_output_dim()
        
        # Neural Network Layers
        layers = []
        prev_dim = fuzzy_output_dim
        
        for hidden_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
        
        logger.info(f"FWNN initialized: input={input_dim}, "
                   f"wavelet_out={wavelet_output_dim}, "
                   f"fuzzy_out={fuzzy_output_dim}, "
                   f"hidden={hidden_layers}")
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch, input_dim]
            
        Returns:
            Output tensor [batch, output_dim]
        """
        try:
            # Wavelet decomposition
            wavelet_features = self.wavelet(x)
            
            # Dimension reduction if needed
            if self.dim_reduction is not None:
                wavelet_features = self.dim_reduction(wavelet_features)
            
            # Fuzzy logic processing
            fuzzy_features = self.fuzzy(wavelet_features)
            
            # Neural network processing
            output = self.net(fuzzy_features)
            
            return output
        except Exception as e:
            logger.error(f"Error in forward pass: {e}")
            batch_size = x.size(0)
            return torch.zeros(batch_size, self.output_dim, device=x.device)
    
    def export_fuzzy_rules(self, feature_names: Optional[List[str]] = None) -> List[dict]:
        """
        Export fuzzy rules for interpretability.
        
        Args:
            feature_names: Optional list of feature names
            
        Returns:
            List of fuzzy rule dictionaries
        """
        rules = []
        
        with torch.no_grad():
            mu = self.fuzzy.mu.cpu().numpy()
            sigma = torch.abs(self.fuzzy.sigma).cpu().numpy()
            
            for i in range(self.fuzzy.input_dim):
                feature_name = feature_names[i] if feature_names and i < len(feature_names) else f"feature_{i}"
                
                for j in range(self.fuzzy.n_members):
                    rule = {
                        'feature': feature_name,
                        'membership_function': j,
                        'center': float(mu[i, j]),
                        'width': float(sigma[i, j])
                    }
                    rules.append(rule)
        
        return rules


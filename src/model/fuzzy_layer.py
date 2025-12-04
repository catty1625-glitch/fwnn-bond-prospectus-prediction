"""
Differentiable fuzzy layer with Gaussian membership functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FuzzyLayer(nn.Module):
    """
    Differentiable fuzzy layer with learnable Gaussian membership functions.
    """
    
    def __init__(self, input_dim: int, n_members: int = 5, membership_type: str = 'gaussian'):
        """
        Initialize fuzzy layer.
        
        Args:
            input_dim: Number of input features
            n_members: Number of membership functions per feature
            membership_type: Type of membership function ('gaussian', 'triangular')
        """
        super(FuzzyLayer, self).__init__()
        self.input_dim = input_dim
        self.n_members = n_members
        self.membership_type = membership_type
        
        # Learnable parameters: centers (mu) and widths (sigma)
        self.mu = nn.Parameter(torch.randn(input_dim, n_members) * 0.5)
        self.sigma = nn.Parameter(torch.ones(input_dim, n_members) * 0.5)
        
        # Initialize centers uniformly
        with torch.no_grad():
            for i in range(input_dim):
                self.mu[i, :] = torch.linspace(-1, 1, n_members)
    
    def gaussian_membership(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Gaussian membership values.
        
        Args:
            x: Input tensor [batch, input_dim]
            
        Returns:
            Membership values [batch, input_dim, n_members]
        """
        batch_size = x.shape[0]
        
        # Expand for broadcasting: [batch, input_dim, n_members]
        x_expanded = x.unsqueeze(-1).expand(-1, -1, self.n_members)
        mu_expanded = self.mu.unsqueeze(0).expand(batch_size, -1, -1)
        sigma_expanded = torch.abs(self.sigma).unsqueeze(0).expand(batch_size, -1, -1) + 1e-6
        
        # Gaussian: exp(-0.5 * ((x - mu) / sigma)^2)
        diff = (x_expanded - mu_expanded) / sigma_expanded
        membership = torch.exp(-0.5 * diff ** 2)
        
        return membership
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through fuzzy layer.
        
        Args:
            x: Input tensor [batch, input_dim]
            
        Returns:
            Flattened membership values [batch, input_dim * n_members]
        """
        if self.membership_type == 'gaussian':
            membership = self.gaussian_membership(x)
        else:
            # Default to Gaussian
            membership = self.gaussian_membership(x)
        
        # Flatten: [batch, input_dim * n_members]
        batch_size = x.shape[0]
        return membership.reshape(batch_size, -1)
    
    def get_output_dim(self) -> int:
        """Get output dimension."""
        return self.input_dim * self.n_members


"""
FiLM (Feature-wise Linear Modulation) modules for domain-conditioned 3D detection.

Modulates sparse backbone features based on LiDAR sensor metadata,
allowing the model to adapt its processing per-domain in multi-dataset fusion.
"""

import torch
import torch.nn as nn

from ...utils.spconv_utils import replace_feature


class FiLMConditioner(nn.Module):
    """Maps LiDAR metadata vector to (gamma, beta) for feature modulation."""

    def __init__(self, meta_dim, feature_dim, hidden_dim=64, meta_stats=None):
        super().__init__()
        self.feature_dim = feature_dim

        # Z-score normalization buffers for metadata
        if meta_stats is not None:
            self.register_buffer('meta_mean', torch.tensor(meta_stats['mean'], dtype=torch.float32))
            self.register_buffer('meta_std', torch.tensor(meta_stats['std'], dtype=torch.float32))
        else:
            self.register_buffer('meta_mean', None)
            self.register_buffer('meta_std', None)

        self.encoder = nn.Sequential(
            nn.Linear(meta_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim * 2)  # gamma + beta
        )
        # Initialize as identity: gamma=1, beta=0
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)
        self.encoder[-1].bias.data[:feature_dim] = 1.0  # gamma=1

    def forward(self, lidar_meta):
        """
        Args:
            lidar_meta: (B, meta_dim) LiDAR sensor metadata
        Returns:
            gamma: (B, feature_dim) scale parameters
            beta: (B, feature_dim) shift parameters
        """
        if self.meta_mean is not None:
            lidar_meta = (lidar_meta - self.meta_mean) / (self.meta_std + 1e-6)
        params = self.encoder(lidar_meta)  # (B, feature_dim*2)
        gamma, beta = params.chunk(2, dim=-1)  # each (B, feature_dim)
        return gamma, beta


class FiLMLayer(nn.Module):
    """Applies FiLM modulation to sparse conv features."""

    def __init__(self, meta_dim, feature_dim, hidden_dim=64, meta_stats=None):
        super().__init__()
        self.conditioner = FiLMConditioner(meta_dim, feature_dim, hidden_dim, meta_stats=meta_stats)

    def forward(self, sp_tensor, lidar_meta):
        """
        Args:
            sp_tensor: spconv SparseConvTensor with .features (N, C) and .indices (N, 4+)
            lidar_meta: (B, meta_dim) LiDAR sensor metadata
        Returns:
            modulated sp_tensor with same sparsity pattern
        """
        gamma, beta = self.conditioner(lidar_meta)  # (B, C)

        batch_indices = sp_tensor.indices[:, 0].long()  # (N,)
        gamma_per_voxel = gamma[batch_indices]  # (N, C)
        beta_per_voxel = beta[batch_indices]    # (N, C)

        modulated = gamma_per_voxel * sp_tensor.features + beta_per_voxel
        return replace_feature(sp_tensor, modulated)

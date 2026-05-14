"""
FiLM-enhanced VoxelNeXt backbone for domain-conditioned multi-dataset fusion.

Subclasses VoxelResBackBone8xVoxelNeXt and adds FiLM modulation layers
that condition features on LiDAR sensor metadata.
"""

import torch

from ...utils.spconv_utils import spconv
from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt
from .film_modules import FiLMLayer


class VoxelResBackBone8xVoxelNeXtFiLM(VoxelResBackBone8xVoxelNeXt):
    """VoxelNeXt backbone with FiLM conditioning on LiDAR metadata.

    FILM_MODE controls where modulation is applied:
        'minimal':  After shared_conv only (1 FiLM layer)
        'standard': After each conv stage transition + shared_conv (6 FiLM layers)
    """

    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__(model_cfg, input_channels, grid_size, **kwargs)

        meta_dim = model_cfg.get('LIDAR_META_DIM', 5)
        film_hidden = model_cfg.get('FILM_HIDDEN_DIM', 64)
        channels = model_cfg.get('CHANNELS', [16, 32, 64, 128, 128])
        out_channel = model_cfg.get('OUT_CHANNEL', 128)

        self.film_mode = model_cfg.get('FILM_MODE', 'minimal')

        # Optional metadata normalization stats
        meta_stats_cfg = model_cfg.get('FILM_META_STATS', None)
        meta_stats = None
        if meta_stats_cfg is not None:
            meta_stats = {
                'mean': meta_stats_cfg['mean'],
                'std': meta_stats_cfg['std'],
            }

        # Always present: FiLM after shared_conv (2D BEV features)
        self.film_shared = FiLMLayer(meta_dim, out_channel, film_hidden, meta_stats=meta_stats)

        if self.film_mode in ('standard',):
            self.film_conv2 = FiLMLayer(meta_dim, channels[1], film_hidden, meta_stats=meta_stats)
            self.film_conv3 = FiLMLayer(meta_dim, channels[2], film_hidden, meta_stats=meta_stats)
            self.film_conv4 = FiLMLayer(meta_dim, channels[3], film_hidden, meta_stats=meta_stats)
            self.film_conv5 = FiLMLayer(meta_dim, channels[4], film_hidden, meta_stats=meta_stats)
            self.film_conv6 = FiLMLayer(meta_dim, channels[4], film_hidden, meta_stats=meta_stats)

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
                lidar_meta: (B, 5) LiDAR sensor metadata
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = batch_dict['voxel_features'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        lidar_meta = batch_dict['lidar_meta']  # (B, 5)

        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        x = self.conv_input(input_sp_tensor)

        x_conv1 = self.conv1(x)

        x_conv2 = self.conv2(x_conv1)
        if self.film_mode == 'standard':
            x_conv2 = self.film_conv2(x_conv2, lidar_meta)

        x_conv3 = self.conv3(x_conv2)
        if self.film_mode == 'standard':
            x_conv3 = self.film_conv3(x_conv3, lidar_meta)

        x_conv4 = self.conv4(x_conv3)
        if self.film_mode == 'standard':
            x_conv4 = self.film_conv4(x_conv4, lidar_meta)

        x_conv5 = self.conv5(x_conv4)
        if self.film_mode == 'standard':
            x_conv5 = self.film_conv5(x_conv5, lidar_meta)

        x_conv6 = self.conv6(x_conv5)
        if self.film_mode == 'standard':
            x_conv6 = self.film_conv6(x_conv6, lidar_meta)

        # Multi-scale fusion (same as parent)
        x_conv5.indices[:, 1:] *= 2
        x_conv6.indices[:, 1:] *= 4
        x_conv4 = x_conv4.replace_feature(torch.cat([x_conv4.features, x_conv5.features, x_conv6.features]))
        x_conv4.indices = torch.cat([x_conv4.indices, x_conv5.indices, x_conv6.indices])

        out = self.bev_out(x_conv4)

        out = self.conv_out(out)
        out = self.shared_conv(out)

        # FiLM after shared_conv (always applied)
        out = self.film_shared(out, lidar_meta)

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })
        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })

        return batch_dict

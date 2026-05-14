# FiLM Domain Modulation for Multi-Dataset 3D Object Detection

## 1. Problem Statement

The baseline MDF (Multi-Dataset Fusion) pipeline trains a single VoxelNeXt model on Waymo + NuScenes data simultaneously. Both datasets pass through identical encoder stages and share all BatchNorm statistics. However, these datasets originate from fundamentally different LiDAR sensors:

| Property | Waymo (Top LiDAR) | NuScenes (Velodyne HDL-32E) |
|----------|--------------------|-----------------------------|
| Beam count | 64 | 32 |
| Max range | 75 m | ~70 m |
| Rotation rate | 10 Hz | 20 Hz |
| Vertical FOV | ~20 deg | ~40 deg |
| Avg points/frame | ~180,000 | ~35,000 |

This means voxel feature distributions differ significantly between domains. Dense, high-resolution Waymo scans produce voxels with more points on average and more uniform spatial coverage, whereas sparser NuScenes scans yield fewer active voxels with different occupancy statistics. When a single set of BatchNorm layers learns shared running mean/variance, it converges to a compromise that is suboptimal for both domains. This is a well-documented problem in multi-domain learning often called "domain interference" or "BatchNorm mismatch."

## 2. Approach: Feature-wise Linear Modulation (FiLM)

We adopt FiLM conditioning (Perez et al., 2018) to let the backbone adapt its feature representations based on the source sensor's characteristics. The core idea is simple: after each processing stage, apply a learned affine transformation whose parameters are predicted from a sensor metadata vector.

Given intermediate features **h** of shape (N, C) at some layer and a metadata vector **m** of shape (B, 5), a small MLP produces per-channel scale and shift parameters:

```
gamma, beta = MLP(m)          # each (B, C)
h' = gamma * h + beta         # element-wise, broadcast per-voxel via batch index
```

### 2.1 Why FiLM over Alternatives

Several domain adaptation strategies were considered:

1. **Domain-specific BatchNorm** (as in CDN, TransNorm): Maintains separate BN statistics per domain. Effective but requires knowing the domain at test time, and adding a third dataset means adding a third BN branch. Does not generalize to unseen domains.

2. **Scatter partitioning** (OneDet3D): Partitions the point cloud into domain-specific subsets and processes them through separate branches. Heavyweight — essentially doubles the backbone for two domains.

3. **Domain adversarial training** (gradient reversal): Encourages domain-invariant features. Useful for transfer but counterproductive in MDF where we *want* the model to distinguish domains to make better predictions on each.

4. **FiLM conditioning on sensor metadata** (our approach): Lightweight affine modulation that adapts features without separating the network. Conditions on *continuous sensor properties* rather than a discrete domain ID, meaning a new dataset with known sensor specs can be supported without retraining. Parameter overhead is minimal (~10K per injection point). Identity initialization means training starts from the exact same baseline.

### 2.2 Why Condition on Sensor Metadata Instead of Domain ID

A one-hot domain ID (Waymo=0, NuScenes=1) would work for two datasets but does not capture *why* the domains differ. By conditioning on a 5-dimensional sensor metadata vector `[num_beams, max_range, rotation_rate, vertical_fov, avg_points_per_frame]`, the model can learn continuous relationships. For example, it can learn that lower beam count requires amplifying certain spatial features to compensate for sparsity, or that wider vertical FOV changes the distribution of voxel heights. This also means at test time, you set the metadata to match whichever sensor produced the data.

The metadata values are static per dataset (not computed per frame). They come from the dataset config YAML and are injected into `batch_dict` during data loading. The FiLM MLP can learn arbitrary input scaling internally, so no manual normalization is applied.

## 3. Architecture

### 3.1 VoxelNeXt Backbone Recap

The VoxelNeXt backbone (`VoxelResBackBone8xVoxelNeXt`) is a 3D sparse convolutional encoder with the following stages, using the MDF channel configuration `CHANNELS: [32, 64, 128, 256, 256]` and `OUT_CHANNEL: 256`:

```
conv_input: 4 -> 32 channels    (SubMConv3d, no downsampling)
conv1:      32 -> 32 channels   (2x SparseBasicBlock, 1x stride)
conv2:      32 -> 64 channels   (SparseConv3d 2x stride + 2x SparseBasicBlock)
conv3:      64 -> 128 channels  (SparseConv3d 2x stride + 2x SparseBasicBlock)
conv4:      128 -> 256 channels (SparseConv3d 2x stride + 2x SparseBasicBlock)
conv5:      256 -> 256 channels (SparseConv3d 2x stride + 2x SparseBasicBlock)
conv6:      256 -> 256 channels (SparseConv3d 2x stride + 2x SparseBasicBlock)

Multi-scale fusion: concat conv4 + upscaled conv5 + upscaled conv6 features
BEV projection: collapse Z dimension via unique index aggregation
conv_out:   256 -> 256 channels (SparseConv2d, BEV domain)
shared_conv: 256 -> 256 channels (SubMConv2d + BN + ReLU)
-> dense_head (VoxelNeXtHead)
```

Each `SparseBasicBlock` contains: SubMConv3d -> BN -> ReLU -> SubMConv3d -> BN -> residual add -> ReLU.

The total 8x downsampling is achieved through conv2/conv3/conv4 (each 2x), while conv5/conv6 provide additional multi-scale context that is fused back at the conv4 resolution before BEV projection.

### 3.2 FiLM Module Implementation

Two modules in `pcdet/models/backbones_3d/film_modules.py`:

**FiLMConditioner**: A 2-layer MLP that maps the metadata vector to (gamma, beta) pairs:
```
Linear(5, 64) -> ReLU -> Linear(64, C*2)
```
The output is split into gamma (first C dims) and beta (last C dims). The final layer is initialized with zero weights and bias set to [1,1,...,1, 0,0,...,0] so that gamma=1 and beta=0 at initialization. This is critical: it means the FiLM backbone starts training as a functional identity to the original backbone, causing no disruption to early training dynamics.

**FiLMLayer**: Takes a spconv `SparseConvTensor` and the metadata vector. Calls `FiLMConditioner` to get (gamma, beta) of shape (B, C), then scatters them to per-voxel using `sp_tensor.indices[:, 0]` (the batch index column of the sparse tensor). The modulation `gamma * features + beta` is applied element-wise across all active voxels, and the result replaces the sparse tensor's features via `replace_feature()`.

The batch-index scattering is the key technical detail for sparse tensors: unlike dense tensors where you can directly index by batch dimension, sparse tensors store all active voxels from all batch items in a flat (N, C) array. The first column of `sp_tensor.indices` encodes which batch item each voxel belongs to, so we use it to look up the correct gamma/beta for each voxel.

### 3.3 FiLM Injection Points

The FiLM backbone (`VoxelResBackBone8xVoxelNeXtFiLM`) subclasses the original and supports two injection modes controlled by the `FILM_MODE` config parameter:

**`minimal` mode** (default, 1 FiLM layer):
```
conv_input -> conv1 -> conv2 -> conv3 -> conv4 -> conv5 -> conv6
-> multi-scale fusion -> bev_out -> conv_out -> shared_conv -> [FiLM] -> dense_head
```
A single FiLM layer after `shared_conv`, right before the detection head. This is the narrowest possible intervention: it modulates the final 256-dim BEV features that the head consumes. Rationale: since the head generates heatmaps, regression, and IoU predictions directly from these features, modulating them adapts all downstream task outputs at once. This is the recommended starting point because (a) it has the fewest added parameters (~33K), (b) it's easiest to validate (one injection point), and (c) the shared_conv output is the highest-level feature representation where domain differences should be most abstracted.

**`standard` mode** (6 FiLM layers):
```
conv_input -> conv1 -> conv2 -> [FiLM] -> conv3 -> [FiLM] -> conv4 -> [FiLM]
-> conv5 -> [FiLM] -> conv6 -> [FiLM] -> multi-scale fusion -> bev_out
-> conv_out -> shared_conv -> [FiLM] -> dense_head
```
FiLM layers after each downsampling stage (conv2 through conv6) plus after shared_conv. This allows the model to adapt feature distributions at every spatial resolution. Early FiLM layers (conv2, conv3) operate on fine-grained 3D features with lower channel counts (64, 128), while later ones (conv4-conv6) operate on coarser features with 256 channels. The hypothesis is that domain differences manifest at multiple scales: fine-scale density patterns differ due to beam count, while coarse-scale spatial coverage differs due to max range and FOV.

FiLM is **not** applied after conv_input or conv1 because: (a) these operate at the highest spatial resolution with the most active voxels, so the per-voxel scatter is most expensive here, (b) the feature channels are only 32-dim at this point, and (c) the initial encoding of raw voxel features (x,y,z,intensity) into 32 channels is a relatively domain-agnostic operation.

### 3.4 Why Subclass Instead of Modify the Parent

The FiLM backbone overrides only `forward()` in the subclass, replicating the parent's forward logic with FiLM layers inserted. This was chosen over modifying the parent class because:

1. The baseline `VoxelResBackBone8xVoxelNeXt` remains untouched — no risk of breaking non-MDF training.
2. The parent's `forward()` is ~30 lines with no hooks or points of extension, making subclassing with a reimplemented forward the cleanest approach.
3. All convolutional layers (`conv1`-`conv6`, `conv_out`, `shared_conv`) are inherited from the parent `__init__()`. Only the FiLM layers are newly created in the subclass `__init__()`.

## 4. Data Pipeline Integration

### 4.1 Metadata Injection

Each dataset's `__getitem__` method conditionally adds `lidar_meta` and `dataset_id` to the sample dict when `LIDAR_META` is present in the dataset config:

```python
# In WaymoDataset.__getitem__ and NuScenesDataset.__getitem__:
input_dict['lidar_meta'] = np.array([
    meta.NUM_BEAMS, meta.MAX_RANGE, meta.ROTATION_RATE,
    meta.VERTICAL_FOV, meta.AVG_POINTS_PER_FRAME,
], dtype=np.float32)
input_dict['dataset_id'] = np.array([self.dataset_cfg.get('DATASET_ID', 0)], dtype=np.int32)
```

This is injected *before* `self.prepare_data()`, which processes points/boxes but passes through unrecognized keys untouched. The numpy arrays then flow through the existing collation and GPU transfer pipeline without any modifications:

1. `collate_batch` (in `dataset.py`): The `lidar_meta` key hits the `else` branch at line 319, which calls `np.stack(val, axis=0)`, producing a `(B, 5)` array.
2. `load_data_to_gpu` (in `pcdet/models/__init__.py`): The `else` branch at line 36 calls `torch.from_numpy(val).float().cuda()`, producing a `(B, 5)` float32 CUDA tensor.

No changes were needed to collation, GPU transfer, or the training loop. The MDF training loop (`train_mdf_utils.py`) processes each dataset's batch independently through `model_func`, so Waymo batches carry Waymo metadata and NuScenes batches carry NuScenes metadata naturally.

### 4.2 Config Additions

The metadata is defined statically in each dataset config YAML:

**Waymo** (`waymo_dataset_mdf.yaml`):
```yaml
DATASET_ID: 0
LIDAR_META:
    NUM_BEAMS: 64
    MAX_RANGE: 75.0
    ROTATION_RATE: 10.0
    VERTICAL_FOV: 20.0
    AVG_POINTS_PER_FRAME: 180000.0
```

**NuScenes** (`nuscenes_dataset_mdf.yaml`):
```yaml
DATASET_ID: 1
LIDAR_META:
    NUM_BEAMS: 32
    MAX_RANGE: 70.0
    ROTATION_RATE: 20.0
    VERTICAL_FOV: 40.0
    AVG_POINTS_PER_FRAME: 35000.0
```

These values are read once at dataset init via `self.dataset_cfg.LIDAR_META` (EasyDict). The `DATASET_ID` is included for potential future use (e.g., domain classifier auxiliary loss) but is not used by the FiLM backbone itself.

### 4.3 Backward Compatibility

All additions are gated on config presence:
- Dataset `__getitem__`: Only adds metadata if `self.dataset_cfg.get('LIDAR_META', None) is not None`
- FiLM backbone: Only exists as a separate registered class; the original backbone is unchanged
- Non-MDF configs: Have no `LIDAR_META` key, so datasets produce no metadata, and training works exactly as before

## 5. File Inventory

### New Files

| File | Contents |
|------|----------|
| `pcdet/models/backbones_3d/film_modules.py` | `FiLMConditioner`, `FiLMLayer` |
| `pcdet/models/backbones_3d/spconv_backbone_voxelnext_film.py` | `VoxelResBackBone8xVoxelNeXtFiLM` |
| `tools/cfgs/MDF/waymo_nusc/voxelnext_mdf_film.yaml` | Training config for FiLM MDF |

### Modified Files

| File | Change |
|------|--------|
| `pcdet/datasets/waymo/waymo_dataset.py` | +8 lines: inject `lidar_meta` and `dataset_id` in `__getitem__` |
| `pcdet/datasets/nuscenes/nuscenes_dataset.py` | +8 lines: inject `lidar_meta` and `dataset_id` in `__getitem__` |
| `pcdet/models/backbones_3d/__init__.py` | +2 lines: import and register `VoxelResBackBone8xVoxelNeXtFiLM` |
| `tools/cfgs/dataset_configs/waymo/MDF/waymo_dataset_mdf.yaml` | +7 lines: `DATASET_ID` and `LIDAR_META` block |
| `tools/cfgs/dataset_configs/nuscenes/MDF/nuscenes_dataset_mdf.yaml` | +7 lines: `DATASET_ID` and `LIDAR_META` block |

### Unmodified Files

| File | Why No Changes |
|------|----------------|
| `pcdet/datasets/dataset.py` | `prepare_data()` passes through unknown keys; `collate_batch` handles numpy arrays generically |
| `pcdet/models/__init__.py` | `load_data_to_gpu()` handles numpy arrays generically via else branch |
| `tools/train_mdf.py` | Training script unchanged; metadata flows through `model_func` automatically |
| `tools/train_utils/train_mdf_utils.py` | Merged loss loop unchanged; each batch carries its own metadata |

## 6. Parameter Budget

Per FiLM layer at channel dimension C with hidden_dim=64:
```
Linear(5, 64):    5*64 + 64      = 384 params
Linear(64, 2*C):  64*2*C + 2*C   = 130*C params (for C=256: 33,280)
```

| Mode | Injection Points | Channels | Total FiLM Params |
|------|-----------------|----------|-------------------|
| minimal | shared_conv (C=256) | 256 | ~33K |
| standard | conv2(64), conv3(128), conv4(256), conv5(256), conv6(256), shared(256) | mixed | ~130K |

For reference, the full VoxelNeXt backbone with `CHANNELS=[32,64,128,256,256]` has ~5.5M parameters. The FiLM layers add 0.6% (minimal) to 2.4% (standard) overhead.

## 7. Usage

### Training
```bash
# Minimal mode (recommended starting point)
python tools/train_mdf.py --cfg_file tools/cfgs/MDF/waymo_nusc/voxelnext_mdf_film.yaml

# Standard mode: edit the yaml or override
# FILM_MODE: standard
```

### Experiment Matrix

| Experiment | Backbone Config | Description |
|------------|----------------|-------------|
| Baseline MDF | `voxelnext_mdf.yaml` | No FiLM, shared BN |
| FiLM-minimal | `voxelnext_mdf_film.yaml` (FILM_MODE=minimal) | FiLM at shared_conv only |
| FiLM-standard | `voxelnext_mdf_film.yaml` (FILM_MODE=standard) | FiLM at each stage + shared_conv |

## 8. References

- Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: Visual reasoning with a general conditioning layer. AAAI.
- Chen, Y., et al. (2023). 3DTrans: An Open-source Codebase for Exploring Transferable 3D Perception. NeurIPS Datasets and Benchmarks.
- Peng, S., et al. (2023). OneDet3D: Towards One-Model 3D Object Detection. arXiv.
- Li, Q., et al. (2023). CDN: Conditional Domain Normalization for Multi-Dataset 3D Object Detection.
- Chen, Y., et al. (2023). VoxelNeXt: Fully Sparse VoxelNet for 3D Object Detection and Tracking. CVPR.

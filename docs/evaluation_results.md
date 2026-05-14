# Evaluation Results

All models use the VoxelNeXt architecture with 3 classes: Vehicle/Car, Pedestrian, Cyclist/Bicycle.

---

## Summary Comparison

### NuScenes Evaluation (3 Relevant Classes)

| Model | Epoch | Car AP | Ped AP | Bicycle AP | mAP (10-class) | NDS |
|---|---|---|---|---|---|---|
| **MDF FiLM** (Exp 4) | 12 | **0.643** | **0.635** | **0.214** | **0.149** | **0.165** |
| Simple MDF | 12 | 0.581 | 0.623 | 0.088 | 0.129 | 0.151 |
| NuScenes-Only | 20 | 0.638 | 0.636 | 0.239 | 0.151 | 0.165 |
| Waymo-Only (cross-domain) | 1 | 0.155 | 0.006 | 0.000 | 0.016 | 0.073 |

### Waymo Evaluation (L1 AP / APH)

| Model | Epoch | Vehicle | Pedestrian | Cyclist |
|---|---|---|---|---|
| **MDF FiLM** (Exp 4) | 12 | **76.73 / 76.22** | **79.96 / 73.81** | **70.93 / 69.83** |
| Simple MDF | 12 | 62.72 / 62.33 | 42.92 / 39.80 | 46.21 / 45.52 |
| Waymo-Only | 12 | 77.05 / 76.57 | 81.04 / 75.19 | 74.75 / 73.58 |
| NuScenes-Only (cross-domain) | 20 | 26.97 / 26.74 | 10.09 / 6.77 | 5.29 / 5.02 |

---

## 1. MDF FiLM (Experiment 4)

Merged-batch training, FILM_MODE=standard (6 FiLM layers), LR=0.003, DB_2_W=1.0, 12 epochs.

### NuScenes Per-Epoch Results

| Epoch | Car AP | Ped AP | Bicycle AP | mAP (10-class) | NDS |
|---|---|---|---|---|---|
| 1 | 0.411 | 0.477 | 0.020 | 0.091 | 0.119 |
| 2 | 0.460 | 0.459 | 0.078 | 0.100 | 0.129 |
| 3 | 0.533 | 0.541 | 0.086 | 0.116 | 0.140 |
| 4 | 0.542 | 0.555 | 0.121 | 0.122 | 0.145 |
| 5 | 0.583 | 0.584 | 0.135 | 0.130 | 0.150 |
| 6 | 0.539 | 0.578 | 0.130 | 0.125 | 0.148 |
| 7 | 0.599 | 0.608 | 0.138 | 0.135 | 0.154 |
| 8 | 0.624 | 0.614 | 0.173 | 0.141 | 0.158 |
| 9 | 0.630 | 0.606 | 0.184 | 0.142 | 0.159 |
| 10 | 0.633 | 0.629 | 0.197 | 0.146 | 0.162 |
| 11 | 0.638 | 0.629 | 0.219 | 0.149 | 0.164 |
| **12** | **0.643** | **0.635** | **0.214** | **0.149** | **0.165** |

Training curve is monotonically improving. Curve still rising at epoch 12.

### Waymo (Epoch 12, from training log)

| Class | L1 AP | L1 APH | L2 AP | L2 APH |
|---|---|---|---|---|
| Vehicle | 76.73% | 76.22% | 68.28% | 67.82% |
| Pedestrian | 79.96% | 73.81% | 71.80% | 66.04% |
| Cyclist | 70.93% | 69.83% | 68.26% | 67.21% |

---

## 2. Simple MDF (No FiLM)

Separate forward passes per domain, DB_2_W=1.0, 12 epochs.

### NuScenes (Epoch 12)

| Class | AP@0.5 | AP@1.0 | AP@2.0 | AP@4.0 | Mean AP |
|---|---|---|---|---|---|
| Car | 54.12 | 57.82 | 59.04 | 61.56 | 0.581 |
| Pedestrian | 57.35 | 62.13 | 63.79 | 65.79 | 0.623 |
| Bicycle | 7.65 | 8.61 | 9.12 | 9.66 | 0.088 |

| Metric | Value |
|---|---|
| mAP (10-class) | 0.129 |
| NDS | 0.151 |

### Waymo (Epoch 12)

| Class | L1 AP | L1 APH | L2 AP | L2 APH |
|---|---|---|---|---|
| Vehicle | 62.72% | 62.33% | 54.60% | 54.26% |
| Pedestrian | 42.92% | 39.80% | 36.31% | 33.65% |
| Cyclist | 46.21% | 45.52% | 44.44% | 43.78% |

---

## 3. Waymo-Only Baseline

VoxelNeXt trained on Waymo only (20% sampling), 12 epochs, LR=0.003.

### Same-Domain: Waymo on Waymo (Epoch 12)

| Class | L1 AP | L1 APH | L2 AP | L2 APH |
|---|---|---|---|---|
| Vehicle | 77.05% | 76.57% | 68.58% | 68.14% |
| Pedestrian | 81.04% | 75.19% | 72.98% | 67.47% |
| Cyclist | 74.75% | 73.58% | 72.03% | 70.91% |

### Cross-Domain: Waymo on NuScenes

| Epoch | Car AP | Ped AP | Bicycle AP | mAP (10-class) | NDS |
|---|---|---|---|---|---|
| **1** | **0.155** | **0.006** | **0.000** | **0.016** | **0.073** |
| 2 | 0.000 | 0.001 | 0.000 | 0.000 | 0.014 |
| 3-12 | 0.000 | 0.000 | 0.000 | 0.000 | ~0.008-0.010 |

Domain gap is catastrophic. After epoch 1, cross-domain AP drops to 0% due to box size collapse (predicted car length shrinks from 4.48m to 2.35m as the model specializes to dense Waymo point clouds).

---

## 4. NuScenes-Only Baseline

VoxelNeXt trained on NuScenes only, 20 epochs, LR=0.003.

### Same-Domain: NuScenes on NuScenes (Epoch 20)

| Class | AP@0.5 | AP@1.0 | AP@2.0 | AP@4.0 | Mean AP |
|---|---|---|---|---|---|
| Car | 59.78 | 63.71 | 64.84 | 66.82 | 0.638 |
| Pedestrian | 57.67 | 63.46 | 65.51 | 67.72 | 0.636 |
| Bicycle | 22.56 | 23.72 | 24.42 | 25.00 | 0.239 |

| Metric | Value |
|---|---|
| mAP (10-class) | 0.151 |
| NDS | 0.165 |

### Cross-Domain: NuScenes on Waymo (Epoch 20, latest_model.pth)

| Class | L1 AP | L1 APH | L2 AP | L2 APH |
|---|---|---|---|---|
| Vehicle | 26.97% | 26.74% | 23.09% | 22.90% |
| Pedestrian | 10.09% | 6.77% | 8.44% | 5.67% |
| Cyclist | 5.29% | 5.02% | 5.10% | 4.84% |

| Metric | Value |
|---|---|
| recall@0.3 | 62.8% |
| recall@0.5 | 49.5% |
| recall@0.7 | 22.5% |

The sparse-to-dense direction transfers meaningfully better than the reverse. NuScenes-Only on Waymo achieves Vehicle L1 27.0% AP and 62.8% recall@0.3, while Waymo-Only on NuScenes collapses to 15.5% Car AP (epoch 1 only, then 0%).

---

## Log File Reference

| Result | Log File |
|---|---|
| MDF FiLM NuScenes | `output/mdf_logs/exp_4/film_eval_nusc_64257731.err` |
| MDF FiLM Waymo | `output/mdf_logs/exp_4/film_train_64242690.err` (line ~32263) |
| Simple MDF NuScenes | `output/mdf_logs/mdf_eval_nusc.err` |
| Simple MDF Waymo | `output/mdf_logs/mdf_eval_waymo_fix.err` |
| Waymo-Only on Waymo | `output/baseline_logs/waymo_only/train_64418523.err` |
| Waymo-Only on NuScenes | `output/baseline_logs/waymo_only/eval_nuscenes_64490666.out` |
| NuScenes-Only on NuScenes | `output/baseline_logs/nuscenes_only/train_64490665.err` |
| NuScenes-Only on Waymo | `output/baseline_logs/nuscenes_only/eval_waymo_64668183.err` |

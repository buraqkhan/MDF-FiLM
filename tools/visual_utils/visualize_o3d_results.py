# import _init_path  # pylint: disable=unused-import

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from pcdet.config import cfg, cfg_from_yaml_file
from tools.visual_utils.open3d_vis_utils import draw_scenes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Visualize detection results stored in result.pkl with Open3D.'
    )
    parser.add_argument('--cfg-file', required=True, help='Experiment yaml used to run evaluation.')
    parser.add_argument('--result-path', required=True, help='Path to result.pkl produced by evaluation.')
    parser.add_argument('--frame-id', help='Specific frame id to visualize (overrides --index).')
    parser.add_argument('--index', type=int, default=0, help='Entry index in result.pkl when --frame-id is not set.')
    parser.add_argument('--score-threshold', type=float, default=0.0, help='Score threshold applied to predictions.')
    parser.add_argument(
        '--data-root', type=str, default=None,
        help='Override dataset root directory. Defaults to DATA_PATH from cfg.'
    )
    parser.add_argument(
        '--apply-shift', action='store_true',
        help='Add dataset SHIFT_COOR to predictions and points before visualization (rarely needed).'
    )
    parser.add_argument(
        '--intensity-colors', action='store_true',
        help='Color points based on lidar intensity (requires points to contain intensity channel).'
    )
    return parser.parse_args()


def resolve_dataset_cfg() -> Dict:
    if cfg.get('DATA_CONFIG_TAR', None):
        return cfg.DATA_CONFIG_TAR
    return cfg.DATA_CONFIG


def resolve_data_root(dataset_cfg, override: Optional[str]) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    root = Path(dataset_cfg.DATA_PATH)
    if not root.is_absolute():
        repo_root = Path(__file__).resolve().parents[2]
        root = (repo_root / root).resolve()
    return root


def load_predictions(path: Path) -> List[Dict[str, Any]]:
    with open(path, 'rb') as f:
        return pickle.load(f)


def pick_entry(predictions: List[Dict[str, Any]], frame_id: Optional[str], index: int) -> Dict[str, Any]:
    if frame_id is not None:
        for entry in predictions:
            if entry['frame_id'] == frame_id:
                return entry
        raise KeyError(f'Frame id {frame_id} not found in predictions.')

    total = len(predictions)
    if index < 0:
        index = total + index
    if index < 0 or index >= total:
        raise IndexError(f'Index {index} out of range (total {total}).')
    return predictions[index]


def load_point_cloud(data_root: Path, frame_id: str) -> np.ndarray:
    for split in ('training', 'testing'):
        candidate = data_root / split / 'velodyne' / f'{frame_id}.bin'
        if candidate.exists():
            points = np.fromfile(candidate, dtype=np.float32).reshape(-1, 4)
            return points
    raise FileNotFoundError(f'Cannot locate lidar file for frame {frame_id} under {data_root}.')


def map_labels_to_indices(names: np.ndarray, class_names: Iterable[str]) -> Optional[np.ndarray]:
    if names.size == 0:
        return None
    if class_names is None:
        return None
    label_map = {name.lower(): idx for idx, name in enumerate(class_names, start=1)}
    return np.array([label_map.get(name.lower(), 0) for name in names], dtype=np.int32)


def color_points_by_intensity(points: np.ndarray) -> np.ndarray:
    intensities = points[:, 3]
    max_i = intensities.max(initial=1.0)
    min_i = intensities.min(initial=0.0)
    denom = max(max_i - min_i, 1e-3)
    norm = (intensities - min_i) / denom
    colors = np.stack([norm, 1.0 - norm, 0.5 * np.ones_like(norm)], axis=1)
    return colors


def main():
    args = parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    dataset_cfg = resolve_dataset_cfg()
    # data_root = resolve_data_root(dataset_cfg, args.data_root)
    data_root = Path('/gpfs/helios/home/buraq/OpenPCDet/data/nuscenes/v1.0-trainval/samples/LIDAR_TOP/').expanduser().resolve()
    class_names = dataset_cfg.get('CLASS_NAMES', None)
    shift = np.array(dataset_cfg.get('SHIFT_COOR', [0.0, 0.0, 0.0]), dtype=np.float32)

    result_path = Path(args.result_path).expanduser().resolve()
    predictions = load_predictions(result_path)
    entry = pick_entry(predictions, args.frame_id, args.index)

    boxes = np.array(entry['boxes_lidar'])
    scores = np.array(entry['score'])
    names = entry['name']
    rot_y = np.array(entry.get('rotation_y', []))

    if isinstance(names, list):
        names = np.array(names)

    mask = scores >= args.score_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    names = names[mask]
    rot_y = rot_y[mask] if rot_y.size else rot_y

    points = load_point_cloud(data_root, entry['frame_id'])

    if args.apply_shift and np.linalg.norm(shift) > 0:
        points[:, :3] += shift
        if boxes.size > 0:
            boxes = boxes.copy()
            boxes[:, :3] += shift

    ref_labels = map_labels_to_indices(names, class_names)

    if rot_y.size:
        ref_dirs = -(rot_y + np.pi / 2.0)
    else:
        ref_dirs = boxes[:, 6] if boxes.size else np.array([])
    point_colors = color_points_by_intensity(points) if args.intensity_colors else None

    if boxes.size == 0:
        print(f'[visualize_open3d_results] No predictions remain after filtering for frame {entry["frame_id"]}. Showing points only.')

    draw_scenes(
        points=points,
        ref_boxes=boxes if boxes.size > 0 else None,
        ref_labels=ref_labels if ref_labels is not None else None,
        ref_scores=scores if boxes.size > 0 else None,
        ref_dirs=ref_dirs if ref_dirs.size else None,
        point_colors=point_colors,
    )


if __name__ == '__main__':
    main()

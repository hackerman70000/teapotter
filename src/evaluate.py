import numpy as np
import trimesh
import torch
from scipy.spatial import cKDTree

from src.config import VOXEL_RESOLUTION, EVAL_NUM_POINTS
from src.losses import chamfer_distance


def voxelize_points(
    points: np.ndarray,
    resolution: int = VOXEL_RESOLUTION,
    radius: float | None = None,
) -> np.ndarray:
    pts = points.copy()
    centroid = (pts.max(axis=0) + pts.min(axis=0)) / 2
    pts -= centroid
    scale = (pts.max(axis=0) - pts.min(axis=0)).max()
    pts /= scale
    pts *= 0.95

    if radius is None:
        radius = 1.5 / resolution

    grid = np.linspace(-0.5, 0.5, resolution)
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    grid_pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=-1)

    tree = cKDTree(pts)
    dists, _ = tree.query(grid_pts, k=1)
    occupancy = dists < radius
    return occupancy.reshape(resolution, resolution, resolution)


def compute_iou(grid_a: np.ndarray, grid_b: np.ndarray) -> float:
    intersection = np.logical_and(grid_a, grid_b).sum()
    union = np.logical_or(grid_a, grid_b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_dice(grid_a: np.ndarray, grid_b: np.ndarray) -> float:
    intersection = np.logical_and(grid_a, grid_b).sum()
    total = grid_a.sum() + grid_b.sum()
    if total == 0:
        return 0.0
    return float(2 * intersection / total)


def compute_chamfer(points_a: np.ndarray, points_b: np.ndarray) -> float:
    a = torch.from_numpy(points_a).unsqueeze(0).float()
    b = torch.from_numpy(points_b).unsqueeze(0).float()
    return chamfer_distance(a, b).item()


def evaluate_deformation_mesh(
    deformed_mesh: trimesh.Trimesh,
    target_mesh: trimesh.Trimesh,
    resolution: int = VOXEL_RESOLUTION,
    n_eval_points: int = EVAL_NUM_POINTS,
) -> dict[str, float]:
    deformed_points, _ = trimesh.sample.sample_surface(deformed_mesh, n_eval_points)
    target_points, _ = trimesh.sample.sample_surface(target_mesh, n_eval_points)

    target_grid = voxelize_points(target_points.astype(np.float32), resolution)
    deformed_grid = voxelize_points(deformed_points.astype(np.float32), resolution)

    return {
        "iou": compute_iou(deformed_grid, target_grid),
        "dice": compute_dice(deformed_grid, target_grid),
        "chamfer": compute_chamfer(
            deformed_points.astype(np.float32),
            target_points.astype(np.float32),
        ),
    }

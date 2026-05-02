import trimesh
import torch
import numpy as np
from scipy.spatial.transform import Rotation

from src.config import DECIMATE_FACES, TRAIN_NUM_POINTS


from pathlib import Path


def load_and_prepare_mesh(path: str | Path, target_faces: int = DECIMATE_FACES) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh")
    if mesh.faces.shape[0] > target_faces:
        reduction = 1.0 - (target_faces / mesh.faces.shape[0])
        mesh = mesh.simplify_quadric_decimation(percent=reduction)
    mesh.vertices -= mesh.bounding_box.centroid
    scale = mesh.bounding_box.extents.max()
    mesh.vertices /= scale
    return mesh


def sample_points_from_mesh(mesh: trimesh.Trimesh, n_points: int = TRAIN_NUM_POINTS) -> np.ndarray:
    points, _ = trimesh.sample.sample_surface(mesh, n_points)
    return points.astype(np.float32)


def random_rotation_matrix(batch_size: int = 1) -> np.ndarray:
    return Rotation.random(num=batch_size).as_matrix().astype(np.float32)


def random_scale(batch_size: int = 1, low: float = 0.7, high: float = 1.3) -> np.ndarray:
    return np.random.uniform(low, high, size=(batch_size, 1, 1)).astype(np.float32)


def augment_points(points: torch.Tensor) -> torch.Tensor:
    batch_size = points.shape[0]
    rot = torch.from_numpy(random_rotation_matrix(batch_size)).to(points.device)
    scale = torch.from_numpy(random_scale(batch_size)).to(points.device)
    return torch.bmm(points, rot.transpose(1, 2)) * scale


class MeshPairDataset:
    def __init__(
        self,
        source_mesh: trimesh.Trimesh,
        target_mesh: trimesh.Trimesh,
        n_points: int = TRAIN_NUM_POINTS,
        batch_size: int = 4,
    ):
        self.source_mesh = source_mesh
        self.target_mesh = target_mesh
        self.n_points = n_points
        self.batch_size = batch_size

    def sample_batch(self, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        source_batch = []
        target_batch = []
        for _ in range(self.batch_size):
            src = sample_points_from_mesh(self.source_mesh, self.n_points)
            tgt = sample_points_from_mesh(self.target_mesh, self.n_points)
            source_batch.append(src)
            target_batch.append(tgt)

        source = torch.from_numpy(np.stack(source_batch)).to(device)
        target = torch.from_numpy(np.stack(target_batch)).to(device)
        return source, target

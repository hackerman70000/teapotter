import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import trimesh
import typer
from loguru import logger
from scipy.spatial.transform import Rotation

from src.config import (
    DEVICE_MLP,
    OUTPUT_DIR,
    SOURCE_MESHES,
    TARGET_MESH,
    TEST_MESH,
)
from src.data import load_and_prepare_mesh
from src.evaluate import evaluate_deformation_mesh
from src.train import load_flow_field
from src.visualize import render_deformation_steps, render_rotation_invariance

app = typer.Typer()

NUM_VIS_STEPS = 5


def deform_mesh(model, mesh: trimesh.Trimesh, t: float = 1.0) -> trimesh.Trimesh:
    verts = torch.from_numpy(mesh.vertices.astype(np.float32)).unsqueeze(0).to(DEVICE_MLP)
    with torch.no_grad():
        deformed_verts = model(verts, t=t)
    new_verts = deformed_verts.squeeze(0).cpu().numpy()
    return trimesh.Trimesh(vertices=new_verts, faces=mesh.faces.copy(), process=False)


def run_evaluation(model, source_mesh, target_mesh, name: str) -> dict[str, float]:
    deformed = deform_mesh(model, source_mesh, t=1.0)
    metrics = evaluate_deformation_mesh(deformed, target_mesh)
    logger.info(f"[{name}] IoU: {metrics['iou']:.4f}, Dice: {metrics['dice']:.4f}, Chamfer: {metrics['chamfer']:.6f}")
    return metrics


def run_visualization(model, source_mesh: trimesh.Trimesh, name: str):
    step_meshes = []
    for i in range(NUM_VIS_STEPS):
        t = i / (NUM_VIS_STEPS - 1)
        if t == 0.0:
            step_meshes.append(source_mesh)
        else:
            step_meshes.append(deform_mesh(model, source_mesh, t=t))

    path = render_deformation_steps(step_meshes, name)
    logger.info(f"[{name}] Visualization saved to {path}")


def run_rotation_invariance_test(model, source_mesh: trimesh.Trimesh, name: str):
    rotations = [
        ("original", np.eye(3)),
        ("rot 90° X", Rotation.from_euler("x", 90, degrees=True).as_matrix()),
        ("rot 45° Y+Z", Rotation.from_euler("yz", [45, 45], degrees=True).as_matrix()),
        ("rot random", Rotation.random(random_state=42).as_matrix()),
    ]

    meshes_per_rotation = []
    for label, rot_matrix in rotations:
        rotated_mesh = source_mesh.copy()
        rotated_mesh.vertices = rotated_mesh.vertices @ rot_matrix.T

        output_mesh = deform_mesh(model, rotated_mesh, t=1.0)
        meshes_per_rotation.append([rotated_mesh, output_mesh])

    path = render_rotation_invariance(
        meshes_per_rotation,
        [r[0] for r in rotations],
        name,
    )
    logger.info(f"[{name}] Rotation invariance test saved to {path}")


@app.command()
def evaluate(checkpoint: str = typer.Option("best", help="Checkpoint to load (best/final)")):
    target_mesh = load_and_prepare_mesh(TARGET_MESH)

    results = {}

    for name, path in SOURCE_MESHES.items():
        logger.info(f"Evaluating: {name}")
        source_mesh = load_and_prepare_mesh(path)
        model = load_flow_field(name, checkpoint)
        flow_key = f"{name}_flow"
        results[flow_key] = run_evaluation(model, source_mesh, target_mesh, flow_key)
        run_visualization(model, source_mesh, name)
        run_rotation_invariance_test(model, source_mesh, name)

    logger.info("Evaluating generalization: asian_dragon")
    dragon_mesh = load_and_prepare_mesh(TEST_MESH)
    for name in SOURCE_MESHES:
        model = load_flow_field(name, checkpoint)
        key = f"{name}_flow_asian_dragon"
        results[key] = run_evaluation(model, dragon_mesh, target_mesh, key)
        run_visualization(model, dragon_mesh, f"asian_dragon_via_{name}")

    print_results_table(results)
    save_results(results)


def print_results_table(results: dict[str, dict[str, float]]):
    header = f"{'Metoda':<30} {'IoU':>8} {'Dice':>8} {'Chamfer':>10}"
    logger.info(header)
    logger.info("-" * len(header))
    for name, metrics in results.items():
        row = f"{name:<30} {metrics['iou']:>8.4f} {metrics['dice']:>8.4f} {metrics['chamfer']:>10.6f}"
        logger.info(row)


def save_results(results: dict[str, dict[str, float]]):
    output_dir = OUTPUT_DIR / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metrics.txt"
    with path.open("w") as f:
        f.write(f"{'Metoda':<30} {'IoU':>8} {'Dice':>8} {'Chamfer':>10}\n")
        f.write("-" * 60 + "\n")
        for name, metrics in results.items():
            f.write(f"{name:<30} {metrics['iou']:>8.4f} {metrics['dice']:>8.4f} {metrics['chamfer']:>10.6f}\n")
    logger.info(f"Results saved to {path}")


if __name__ == "__main__":
    app()

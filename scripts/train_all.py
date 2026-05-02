import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from loguru import logger

from src.config import BATCH_SIZE, NUM_EPOCHS, SOURCE_MESHES, TARGET_MESH, TRAIN_NUM_POINTS
from src.data import MeshPairDataset, load_and_prepare_mesh
from src.train import train_flow_field

app = typer.Typer()


@app.command()
def train(
    epochs: int = typer.Option(NUM_EPOCHS, help="Number of training epochs"),
    mesh_name: str = typer.Option("all", help="Which mesh to train (bunny/dragon/armadillo/all)"),
):
    logger.info("Loading and preparing target mesh (teapot)")
    target_mesh = load_and_prepare_mesh(TARGET_MESH)

    meshes_to_train = SOURCE_MESHES if mesh_name == "all" else {mesh_name: SOURCE_MESHES[mesh_name]}

    for name, path in meshes_to_train.items():
        logger.info(f"Loading source mesh: {name}")
        source_mesh = load_and_prepare_mesh(path)
        logger.info(f"  Source: {source_mesh.vertices.shape[0]} vertices, {source_mesh.faces.shape[0]} faces")

        dataset = MeshPairDataset(
            source_mesh=source_mesh,
            target_mesh=target_mesh,
            n_points=TRAIN_NUM_POINTS,
            batch_size=BATCH_SIZE,
        )

        train_flow_field(dataset, name=name, num_epochs=epochs)


if __name__ == "__main__":
    app()

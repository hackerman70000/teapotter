from pathlib import Path

import torch
from loguru import logger
from tqdm import tqdm

from src.config import (
    DEVICE_3D,
    DEVICE_MLP,
    LEARNING_RATE,
    NUM_EPOCHS,
    OUTPUT_DIR,
    TRAIN_NUM_POINTS,
)
from src.data import MeshPairDataset, augment_points, sample_points_from_mesh
from src.losses import total_loss
from src.model import FlowField


def train_flow_field(
    dataset: MeshPairDataset,
    name: str,
    num_epochs: int = NUM_EPOCHS,
    lr: float = LEARNING_RATE,
) -> FlowField:
    model = FlowField().to(DEVICE_MLP)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    logger.info(f"Training flow field: {name}")
    checkpoints_dir = OUTPUT_DIR / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")

    for epoch in tqdm(range(num_epochs), desc=name):
        source, target = dataset.sample_batch(device=DEVICE_3D)
        source_aug = augment_points(source)

        source_mlp = source_aug.to(DEVICE_MLP)
        target_mlp = target.to(DEVICE_MLP)

        deformed = model(source_mlp)

        loss, metrics = total_loss(
            pred=deformed,
            target=target_mlp,
            source=source_mlp,
            deformed=deformed,
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 100 == 0:
            logger.info(f"[{name}] Epoch {epoch}: {metrics}")

        if metrics["total"] < best_loss:
            best_loss = metrics["total"]
            torch.save(model.state_dict(), checkpoints_dir / f"{name}_best.pt")

    torch.save(model.state_dict(), checkpoints_dir / f"{name}_final.pt")
    logger.info(f"[{name}] Training complete. Best loss: {best_loss:.6f}")
    return model


def load_flow_field(name: str, checkpoint: str = "best") -> FlowField:
    model = FlowField().to(DEVICE_MLP)
    path = OUTPUT_DIR / "checkpoints" / f"{name}_{checkpoint}.pt"
    model.load_state_dict(torch.load(path, map_location=DEVICE_MLP, weights_only=True))
    model.eval()
    return model

import torch


def chamfer_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    d2 = torch.cdist(x, y, p=2.0).pow(2)
    d_xy = d2.min(dim=2).values.mean(dim=1)
    d_yx = d2.min(dim=1).values.mean(dim=1)
    return (d_xy + d_yx).mean()


def smoothness_loss(points: torch.Tensor, deformed: torch.Tensor, k: int = 8) -> torch.Tensor:
    dist = torch.cdist(points, points, p=2.0)
    _, idx = dist.topk(k + 1, dim=-1, largest=False)
    idx = idx[:, :, 1:]

    displacement = deformed - points
    batch_size, n_points, dim = displacement.shape

    neighbors_disp = torch.gather(
        displacement.unsqueeze(2).expand(-1, -1, k, -1),
        1,
        idx.unsqueeze(-1).expand(-1, -1, -1, dim),
    )

    point_disp = displacement.unsqueeze(2).expand_as(neighbors_disp)
    return (neighbors_disp - point_disp).pow(2).mean()


def total_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    source: torch.Tensor,
    deformed: torch.Tensor,
    w_chamfer: float = 1.0,
    w_smooth: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    cd = chamfer_distance(pred, target)
    smooth = smoothness_loss(source, deformed)
    loss = w_chamfer * cd + w_smooth * smooth
    return loss, {"chamfer": cd.item(), "smooth": smooth.item(), "total": loss.item()}

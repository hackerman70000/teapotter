import torch
from torch import nn


class FourierFeatures(nn.Module):
    def __init__(self, input_dim: int = 3, num_frequencies: int = 6):
        super().__init__()
        freqs = 2.0 ** torch.arange(num_frequencies).float()
        self.register_buffer("freqs", freqs)
        self.output_dim = input_dim * num_frequencies * 2 + input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = x.unsqueeze(-1) * self.freqs
        return torch.cat([x, x_proj.sin().flatten(-2), x_proj.cos().flatten(-2)], dim=-1)


class DeformationMLP(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_layers: int = 8, num_frequencies: int = 6):
        super().__init__()
        self.fourier = FourierFeatures(3, num_frequencies)
        mid = num_layers // 2
        input_dim = self.fourier.output_dim

        first_layers = []
        in_dim = input_dim
        for _ in range(mid):
            first_layers.append(nn.Linear(in_dim, hidden_dim))
            first_layers.append(nn.ReLU())
            in_dim = hidden_dim
        self.first_half = nn.Sequential(*first_layers)

        second_layers = []
        in_dim = hidden_dim + input_dim
        for _ in range(num_layers - mid):
            second_layers.append(nn.Linear(in_dim, hidden_dim))
            second_layers.append(nn.ReLU())
            in_dim = hidden_dim
        self.second_half = nn.Sequential(*second_layers)

        self.output = nn.Linear(hidden_dim, 3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.fourier(x)
        h = self.first_half(encoded)
        h = torch.cat([h, encoded], dim=-1)
        h = self.second_half(h)
        return self.output(h)


class FlowField(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_layers: int = 8, num_frequencies: int = 6):
        super().__init__()
        self.deformation = DeformationMLP(hidden_dim, num_layers, num_frequencies)

    def forward(self, points: torch.Tensor, t: float = 1.0) -> torch.Tensor:
        delta = self.deformation(points)
        return points + t * delta

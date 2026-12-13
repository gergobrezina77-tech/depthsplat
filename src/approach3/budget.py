import math

import torch
from torch import Tensor, nn


class BudgetEmbedding(nn.Module):
    def __init__(self, dim: int, n_freqs: int = 16) -> None:
        super().__init__()
        self.register_buffer(
            "freqs", math.pi * 2.0 ** torch.linspace(0, 6, n_freqs), persistent=False
        )
        self.mlp = nn.Sequential(
            nn.Linear(2 * n_freqs + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, k: Tensor) -> Tensor:
        # k: [n] in (0, 1]; u maps k = 1 to 0 and k = 0.01 to 1.
        u = -torch.log(k) / math.log(100)
        angles = u[:, None] * self.freqs
        feat = torch.cat([angles.sin(), angles.cos(), u[:, None]], dim=-1)
        return self.mlp(feat)

"""Q-networks for game state and for pixels."""

from __future__ import annotations

import torch
from torch import nn


class DuelingHead(nn.Module):
    def __init__(self, in_features: int, n_actions: int) -> None:
        super().__init__()
        self.value = nn.Sequential(nn.Linear(in_features, 128), nn.ReLU(), nn.Linear(128, 1))
        self.advantage = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.value(x)
        advantage = self.advantage(x)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class StateDQN(nn.Module):
    def __init__(self, input_dim: int, n_actions: int, dueling: bool = False) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.head = DuelingHead(128, n_actions) if dueling else nn.Linear(128, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(obs.float()))


class PixelDQN(nn.Module):
    """Two small convolutions, so that the page can run them in well under a millisecond."""

    def __init__(
        self, input_shape: tuple[int, int, int], n_actions: int, dueling: bool = False
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(input_shape[0], 16, kernel_size=5, stride=3),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            features = self.body(torch.zeros(1, *input_shape)).shape[1]
        self.head = (
            DuelingHead(features, n_actions)
            if dueling
            else nn.Sequential(nn.Linear(features, 128), nn.ReLU(), nn.Linear(128, n_actions))
        )

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(views.float() / 255.0))

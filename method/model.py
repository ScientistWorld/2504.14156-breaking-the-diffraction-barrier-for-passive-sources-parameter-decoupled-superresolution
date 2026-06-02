from __future__ import annotations

import torch
from torch import nn


class PhysicsInformedCNN(nn.Module):
    """CNN with average pooling and six sigmoid HG-ratio outputs."""

    def __init__(self, pixels: int = 38, modes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, pixels, pixels)
            flat = self.features(dummy).numel()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, modes),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


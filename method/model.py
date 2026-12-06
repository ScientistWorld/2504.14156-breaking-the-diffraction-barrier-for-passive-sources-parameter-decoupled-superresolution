from __future__ import annotations

import torch
from torch import nn


class PhysicsInformedCNN(nn.Module):
    """Convolutional layers with average pooling and six sigmoid HG-mode outputs (paper Fig. 1b).

    The number of filters grows through the convolutional stack; down-sampling
    uses average pooling (paper Methods 4.2). `width` scales every layer.
    `forward` returns the six sigmoid outputs; `logits` returns the values
    before the sigmoid (used by the training loss).
    """

    def __init__(self, pixels: int = 38, modes: int = 6, width: int = 1):
        super().__init__()
        c1, c2, c3, hidden = 16 * width, 32 * width, 64 * width, 128 * width
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )
        with torch.no_grad():
            flat = self.features(torch.zeros(1, 1, pixels, pixels)).numel()
        # Same parameter layout as earlier checkpoints (head.1 and head.3 are the dense layers).
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, modes),
        )

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x))

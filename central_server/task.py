"""Shared lightweight model definition for the federated-learning demo."""

from collections import OrderedDict
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

NUM_CLASSES = 7


class Net(nn.Module):
    """Small CNN designed for quick CPU-based live demonstrations."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(48, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_parameters(model: nn.Module) -> list[np.ndarray]:
    """Convert a PyTorch state dictionary to Flower NumPy parameters."""
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def set_parameters(model: nn.Module, parameters: Iterable[np.ndarray]) -> None:
    """Load Flower NumPy parameters into a PyTorch model."""
    state_dict = OrderedDict(
        (key, torch.as_tensor(value))
        for key, value in zip(model.state_dict().keys(), parameters)
    )
    model.load_state_dict(state_dict, strict=True)

from __future__ import annotations

import torch
import torch.nn as nn


class MRISliceEncoder(nn.Module):
    """CNN encoder for axial MRI slices used in pathology classification."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.features(x))


class MRIVolumeClassifier(nn.Module):
    """Aggregates slice embeddings for volume-level MRI classification."""

    LABELS = ("normal", "lesion_suspected", "requires_review")

    def __init__(self, in_channels: int = 1, feature_dim: int = 128, num_classes: int = 3) -> None:
        super().__init__()
        self.encoder = MRISliceEncoder(in_channels, feature_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, slices: torch.Tensor) -> torch.Tensor:
        batch, num_slices, channels, height, width = slices.shape
        encoded = self.encoder(slices.view(batch * num_slices, channels, height, width))
        encoded = encoded.view(batch, num_slices, -1).mean(dim=1)
        return self.classifier(encoded)

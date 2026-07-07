from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet3D(nn.Module):
    """Lightweight 3D U-Net for brain/tissue segmentation on MRI volumes."""

    def __init__(self, in_channels: int = 1, num_classes: int = 3, base_features: int = 16) -> None:
        super().__init__()
        f1, f2, f3, f4 = base_features, base_features * 2, base_features * 4, base_features * 8

        self.enc1 = ConvBlock3D(in_channels, f1)
        self.enc2 = ConvBlock3D(f1, f2)
        self.enc3 = ConvBlock3D(f2, f3)
        self.enc4 = ConvBlock3D(f3, f4)

        self.pool = nn.MaxPool3d(2)
        self.bottleneck = ConvBlock3D(f4, f4 * 2)

        self.up4 = nn.ConvTranspose3d(f4 * 2, f4, kernel_size=2, stride=2)
        self.dec4 = ConvBlock3D(f4 * 2, f4)
        self.up3 = nn.ConvTranspose3d(f4, f3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(f3 * 2, f3)
        self.up2 = nn.ConvTranspose3d(f3, f2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(f2 * 2, f2)
        self.up1 = nn.ConvTranspose3d(f2, f1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(f1 * 2, f1)

        self.head = nn.Conv3d(f1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.head(d1)

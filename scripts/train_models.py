"""Train segmentation and classification models on synthetic MRI data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mri_agent.config import AgentConfig
from mri_agent.data.io import create_synthetic_brain_mri, extract_axial_slices, normalize_volume
from mri_agent.models.classifier import MRIVolumeClassifier
from mri_agent.models.unet3d import UNet3D


class SyntheticMRIDataset(Dataset):
    def __init__(self, num_samples: int = 32, seed: int = 0) -> None:
        self.samples = []
        rng = np.random.default_rng(seed)
        for i in range(num_samples):
            volume = create_synthetic_brain_mri(seed=int(rng.integers(0, 10_000)))
            center = np.array(volume.shape) / 2.0
            zz, yy, xx = np.mgrid[0 : volume.shape[0], 0 : volume.shape[1], 0 : volume.shape[2]]
            dist = np.linalg.norm(np.stack([zz, yy, xx], axis=-1) - center, axis=-1)
            labels = np.zeros_like(volume, dtype=np.int64)
            labels[dist < volume.shape[0] * 0.42] = 1
            labels[dist < 8] = 2
            self.samples.append((volume, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        volume, labels = self.samples[idx]
        return (
            torch.from_numpy(volume).unsqueeze(0).float(),
            torch.from_numpy(labels).long(),
        )


def train_segmentation(config: AgentConfig, epochs: int = 3) -> None:
    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = UNet3D(in_channels=1, num_classes=3).to(device)
    loader = DataLoader(SyntheticMRIDataset(), batch_size=2, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for volumes, labels in loader:
            volumes, labels = volumes.to(device), labels.to(device)
            logits = model(volumes)
            if logits.shape[2:] != labels.shape[1:]:
                logits = F.interpolate(logits, size=labels.shape[1:], mode="trilinear", align_corners=False)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[segmentation] epoch {epoch + 1}/{epochs} loss={total_loss / len(loader):.4f}")

    torch.save(model.state_dict(), config.model_dir / "unet3d.pt")
    print(f"Saved segmentation model to {config.model_dir / 'unet3d.pt'}")


def train_classifier(config: AgentConfig, epochs: int = 5) -> None:
    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = MRIVolumeClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    volumes: list[torch.Tensor] = []
    labels: list[int] = []
    for seed in range(40):
        volume = create_synthetic_brain_mri(seed=seed)
        slices = extract_axial_slices(normalize_volume(volume))
        volumes.append(torch.from_numpy(slices).unsqueeze(1))
        labels.append(1 if seed % 3 == 0 else 0)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for vol, label in zip(volumes, labels):
            batch = vol.unsqueeze(0).to(device)
            target = torch.tensor([label], device=device)
            logits = model(batch)
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[classifier] epoch {epoch + 1}/{epochs} loss={total_loss / len(volumes):.4f}")

    torch.save(model.state_dict(), config.model_dir / "classifier.pt")
    print(f"Saved classifier to {config.model_dir / 'classifier.pt'}")


def main() -> None:
    config = AgentConfig()
    config.ensure_dirs()
    train_segmentation(config)
    train_classifier(config)


if __name__ == "__main__":
    main()

"""Initialize untrained model checkpoints for demo inference."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mri_agent.config import AgentConfig
from mri_agent.models.classifier import MRIVolumeClassifier
from mri_agent.models.unet3d import UNet3D


def main() -> None:
    config = AgentConfig()
    config.ensure_dirs()

    unet = UNet3D(in_channels=1, num_classes=3, base_features=16)
    classifier = MRIVolumeClassifier()

    torch.save(unet.state_dict(), config.model_dir / "unet3d.pt")
    torch.save(classifier.state_dict(), config.model_dir / "classifier.pt")

    print(f"Saved demo checkpoints to {config.model_dir}")


if __name__ == "__main__":
    main()

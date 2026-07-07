from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def load_nifti(path: str | Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    image = nib.load(str(path))
    data = np.asarray(image.dataobj, dtype=np.float32)
    return data, image


def save_nifti(path: str | Path, data: np.ndarray, reference: nib.Nifti1Image | None = None) -> str:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if reference is not None:
        affine = reference.affine
        header = reference.header.copy()
    else:
        affine = np.eye(4)
        header = nib.Nifti1Header()

    nib.save(nib.Nifti1Image(data.astype(np.float32), affine, header), str(output_path))
    return str(output_path)


def normalize_volume(volume: np.ndarray, percentile_clip: tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    low, high = np.percentile(volume, percentile_clip)
    clipped = np.clip(volume, low, high)
    if high <= low:
        return np.zeros_like(clipped, dtype=np.float32)
    normalized = (clipped - low) / (high - low)
    return normalized.astype(np.float32)


def resample_volume(volume: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    factors = [target / current for target, current in zip(target_shape, volume.shape)]
    return zoom(volume, factors, order=1).astype(np.float32)


def pad_or_crop(volume: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    result = np.zeros(target_shape, dtype=np.float32)
    slices = tuple(slice(0, min(current, target)) for current, target in zip(volume.shape, target_shape))
    result[slices] = volume[slices]
    return result


def create_synthetic_brain_mri(
    shape: tuple[int, int, int] = (96, 96, 96),
    seed: int = 42,
) -> np.ndarray:
    """Generate a synthetic T1-like brain volume for demo and testing."""
    rng = np.random.default_rng(seed)
    volume = np.zeros(shape, dtype=np.float32)

    center = np.array(shape) / 2.0
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    coords = np.stack([zz, yy, xx], axis=-1)
    dist = np.linalg.norm(coords - center, axis=-1)

    brain_mask = dist < min(shape) * 0.42
    volume[brain_mask] = 0.45 + 0.15 * rng.random(brain_mask.sum())

    ventricle_mask = dist < min(shape) * 0.12
    volume[ventricle_mask] = 0.85

    lesion_center = center + np.array([8, -6, 10])
    lesion_dist = np.linalg.norm(coords - lesion_center, axis=-1)
    lesion_mask = lesion_dist < 8
    volume[lesion_mask] = 0.25

    volume = gaussian_filter(volume, sigma=0.8)
    return normalize_volume(volume)


def extract_axial_slices(volume: np.ndarray, num_slices: int = 8, size: int = 64) -> np.ndarray:
    depth = volume.shape[0]
    indices = np.linspace(depth // 4, 3 * depth // 4, num_slices, dtype=int)
    slices = []
    for idx in indices:
        slc = volume[idx]
        resized = zoom(slc, (size / slc.shape[0], size / slc.shape[1]), order=1)
        slices.append(resized)
    return np.stack(slices, axis=0).astype(np.float32)

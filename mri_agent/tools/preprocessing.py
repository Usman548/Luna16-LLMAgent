from __future__ import annotations

from pathlib import Path

from mri_agent.config import AgentConfig
from mri_agent.data.io import create_synthetic_brain_mri, load_nifti, normalize_volume, resample_volume, save_nifti
from mri_agent.schemas import StepResult, WorkflowState


def load_volume(state: WorkflowState, config: AgentConfig, parameters: dict) -> StepResult:
    input_path = parameters.get("input_path") or state.input_path

    if input_path and Path(input_path).exists():
        volume, reference = load_nifti(input_path)
        output_path = config.output_dir / state.session_id / "loaded.nii.gz"
        saved = save_nifti(output_path, volume, reference)
        metadata = {"source": "file", "shape": list(volume.shape)}
    else:
        volume = create_synthetic_brain_mri()
        output_path = config.output_dir / state.session_id / "synthetic_input.nii.gz"
        saved = save_nifti(output_path, volume)
        metadata = {"source": "synthetic", "shape": list(volume.shape)}

    return StepResult(
        step_id=parameters.get("_step_id", 0),
        tool_name="load_volume",
        success=True,
        message=f"Loaded MRI volume with shape {metadata['shape']}",
        outputs={"volume_path": saved, "input_path": saved, "metadata": metadata},
        artifacts=[saved],
    )


def preprocess_volume(state: WorkflowState, config: AgentConfig, parameters: dict) -> StepResult:
    source = state.volume_path or state.input_path
    if not source:
        return StepResult(
            step_id=parameters.get("_step_id", 0),
            tool_name="preprocess_volume",
            success=False,
            message="No volume available. Run load_volume first.",
        )

    volume, reference = load_nifti(source)
    normalized = normalize_volume(volume)
    target_shape = tuple(parameters.get("target_shape", [96, 96, 96]))
    processed = resample_volume(normalized, target_shape)

    output_path = config.output_dir / state.session_id / "preprocessed.nii.gz"
    saved = save_nifti(output_path, processed, reference)

    return StepResult(
        step_id=parameters.get("_step_id", 0),
        tool_name="preprocess_volume",
        success=True,
        message=f"Preprocessed volume to shape {list(processed.shape)}",
        outputs={"preprocessed_path": saved, "volume_path": saved, "metadata": {"target_shape": list(target_shape)}},
        artifacts=[saved],
    )


def skull_strip(state: WorkflowState, config: AgentConfig, parameters: dict) -> StepResult:
    import numpy as np
    from scipy.ndimage import binary_closing, binary_fill_holes

    source = state.preprocessed_path or state.volume_path
    if not source:
        return StepResult(
            step_id=parameters.get("_step_id", 0),
            tool_name="skull_strip",
            success=False,
            message="No preprocessed volume found.",
        )

    volume, reference = load_nifti(source)
    mask = volume > 0.15
    mask = binary_closing(mask, iterations=2)
    mask = binary_fill_holes(mask)
    stripped = volume * mask.astype(np.float32)

    output_path = config.output_dir / state.session_id / "skull_stripped.nii.gz"
    saved = save_nifti(output_path, stripped, reference)

    return StepResult(
        step_id=parameters.get("_step_id", 0),
        tool_name="skull_strip",
        success=True,
        message="Applied skull stripping",
        outputs={"skull_stripped_path": saved, "volume_path": saved},
        artifacts=[saved],
    )

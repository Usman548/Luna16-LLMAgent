from __future__ import annotations

import numpy as np

from mri_agent.config import AgentConfig
from mri_agent.data.io import load_nifti, resample_volume, save_nifti
from mri_agent.schemas import StepResult, WorkflowState


def register_to_template(state: WorkflowState, config: AgentConfig, parameters: dict) -> StepResult:
    source = state.skull_stripped_path or state.preprocessed_path or state.volume_path
    if not source:
        return StepResult(
            step_id=parameters.get("_step_id", 0),
            tool_name="register_to_template",
            success=False,
            message="No volume available for registration.",
        )

    volume, reference = load_nifti(source)
    template_shape = (96, 96, 96)
    registered = resample_volume(volume, template_shape)

    # Demo registration: intensity-based centering onto template grid
    coords = np.argwhere(registered > 0.1)
    if len(coords) > 0:
        centroid = coords.mean(axis=0)
        shift = np.array(template_shape) / 2 - centroid
        shifted = np.roll(registered, shift.astype(int), axis=(0, 1, 2))
    else:
        shifted = registered

    output_path = config.output_dir / state.session_id / "registered.nii.gz"
    saved = save_nifti(output_path, shifted, reference)

    return StepResult(
        step_id=parameters.get("_step_id", 0),
        tool_name="register_to_template",
        success=True,
        message="Registered volume to template grid (demo rigid alignment)",
        outputs={"registered_path": saved, "volume_path": saved},
        artifacts=[saved],
    )

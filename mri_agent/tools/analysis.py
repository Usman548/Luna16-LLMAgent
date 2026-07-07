from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from mri_agent.config import AgentConfig
from mri_agent.data.io import extract_axial_slices, load_nifti
from mri_agent.models.classifier import MRIVolumeClassifier
from mri_agent.schemas import StepResult, WorkflowState


def analyze_segmentation(state: WorkflowState, config: AgentConfig, parameters: dict) -> StepResult:
    if not state.segmentation_path:
        return StepResult(
            step_id=parameters.get("_step_id", 0),
            tool_name="analyze_segmentation",
            success=False,
            message="Segmentation mask not found.",
        )

    labels, _ = load_nifti(state.segmentation_path)
    total_voxels = labels.size
    tissue_voxels = int((labels == 1).sum())
    lesion_voxels = int((labels == 2).sum())

    voxel_volume_mm3 = 1.0  # demo spacing
    analysis = {
        "tissue_volume_mm3": tissue_voxels * voxel_volume_mm3,
        "lesion_volume_mm3": lesion_voxels * voxel_volume_mm3,
        "lesion_fraction": float(lesion_voxels / max(total_voxels, 1)),
        "tissue_fraction": float(tissue_voxels / max(total_voxels, 1)),
    }

    return StepResult(
        step_id=parameters.get("_step_id", 0),
        tool_name="analyze_segmentation",
        success=True,
        message="Computed segmentation statistics",
        outputs={"analysis_results": analysis},
    )


def classify_volume(state: WorkflowState, config: AgentConfig, parameters: dict) -> StepResult:
    source = state.registered_path or state.skull_stripped_path or state.preprocessed_path or state.volume_path
    if not source:
        return StepResult(
            step_id=parameters.get("_step_id", 0),
            tool_name="classify_volume",
            success=False,
            message="No volume available for classification.",
        )

    volume, _ = load_nifti(source)
    slices = extract_axial_slices(volume, num_slices=8, size=64)
    tensor = torch.from_numpy(slices).unsqueeze(0).unsqueeze(2)  # (1, S, 1, H, W)

    device = torch.device("cuda" if config.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = MRIVolumeClassifier().to(device)
    model.eval()

    checkpoint = config.model_dir / "classifier.pt"
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    with torch.no_grad():
        logits = model(tensor.to(device))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    predicted_idx = int(np.argmax(probs))
    classification = {
        "label": MRIVolumeClassifier.LABELS[predicted_idx],
        "confidence": float(probs[predicted_idx]),
        "probabilities": {label: float(probs[i]) for i, label in enumerate(MRIVolumeClassifier.LABELS)},
    }

    return StepResult(
        step_id=parameters.get("_step_id", 0),
        tool_name="classify_volume",
        success=True,
        message=f"Classification: {classification['label']} ({classification['confidence']:.2%})",
        outputs={"classification": classification},
    )


def generate_report(state: WorkflowState, config: AgentConfig, parameters: dict) -> StepResult:
    report = {
        "session_id": state.session_id,
        "input": state.input_path,
        "artifacts": {k: v for k, v in state.artifact_map().items() if v},
        "analysis": state.analysis_results,
        "classification": state.classification,
        "steps_executed": len(state.step_results),
        "summary": _build_summary(state),
    }

    report_path = config.output_dir / state.session_id / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return StepResult(
        step_id=parameters.get("_step_id", 0),
        tool_name="generate_report",
        success=True,
        message="Generated workflow report",
        outputs={"metadata": {"report_path": str(report_path)}},
        artifacts=[str(report_path)],
    )


def _build_summary(state: WorkflowState) -> str:
    parts = ["MRI workflow completed."]
    if state.classification:
        parts.append(
            f"Classification: {state.classification.get('label')} "
            f"({state.classification.get('confidence', 0):.1%} confidence)."
        )
    if state.analysis_results:
        lesion_vol = state.analysis_results.get("lesion_volume_mm3", 0)
        parts.append(f"Estimated lesion volume: {lesion_vol:.1f} mm³.")
    return " ".join(parts)

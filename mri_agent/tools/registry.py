from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mri_agent.config import AgentConfig
from mri_agent.schemas import StepResult, WorkflowState


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[WorkflowState, AgentConfig, dict[str, Any]], StepResult]


class ToolRegistry:
    """Registry of MRI workflow tools available to the agent."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def catalog_for_llm(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters_schema,
            }
            for spec in self._tools.values()
        ]

    def execute(self, name: str, state: WorkflowState, config: AgentConfig, parameters: dict[str, Any]) -> StepResult:
        return self.get(name).handler(state, config, parameters)


def build_default_registry() -> ToolRegistry:
    from mri_agent.tools.analysis import analyze_segmentation, classify_volume, generate_report
    from mri_agent.tools.preprocessing import load_volume, preprocess_volume, skull_strip
    from mri_agent.tools.registration import register_to_template
    from mri_agent.tools.segmentation import run_segmentation

    registry = ToolRegistry()
    for handler, name, description, params in [
        (load_volume, "load_volume", "Load an MRI volume from NIfTI or generate synthetic demo data.", {"input_path": "optional path to .nii/.nii.gz"}),
        (preprocess_volume, "preprocess_volume", "Normalize intensity and resample the MRI volume.", {"target_shape": "optional [D,H,W] shape, default [96,96,96]"}),
        (skull_strip, "skull_strip", "Remove non-brain tissue using intensity thresholding and morphological cleanup.", {}),
        (run_segmentation, "run_segmentation", "Run 3D U-Net segmentation to label background, brain tissue, and lesion regions.", {}),
        (register_to_template, "register_to_template", "Align the volume to a standard MNI-like template grid.", {}),
        (analyze_segmentation, "analyze_segmentation", "Compute volumetric statistics from segmentation labels.", {}),
        (classify_volume, "classify_volume", "Classify the MRI volume using a deep CNN aggregator.", {}),
        (generate_report, "generate_report", "Summarize workflow outputs into a structured radiology-style report.", {}),
    ]:
        registry.register(ToolSpec(name=name, description=description, parameters_schema=params, handler=handler))
    return registry

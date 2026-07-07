from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class WorkflowStep:
    step_id: int
    tool_name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    depends_on: list[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowStep:
        return cls(
            step_id=int(data["step_id"]),
            tool_name=str(data["tool_name"]),
            description=str(data.get("description", "")),
            parameters=dict(data.get("parameters", {})),
            depends_on=[int(x) for x in data.get("depends_on", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowPlan:
    goal: str
    rationale: str
    steps: list[WorkflowStep]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkflowPlan:
        return cls(
            goal=str(data["goal"]),
            rationale=str(data.get("rationale", "")),
            steps=[WorkflowStep.from_dict(step) for step in data["steps"]],
        )

    def to_dict(self) -> dict[str, Any]:
        return {"goal": self.goal, "rationale": self.rationale, "steps": [s.to_dict() for s in self.steps]}

    def tool_names(self) -> list[str]:
        return [step.tool_name for step in self.steps]


@dataclass
class StepResult:
    step_id: int
    tool_name: str
    success: bool
    message: str
    outputs: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)


@dataclass
class WorkflowState:
    session_id: str
    input_path: str | None = None
    volume_path: str | None = None
    preprocessed_path: str | None = None
    skull_stripped_path: str | None = None
    segmentation_path: str | None = None
    registered_path: str | None = None
    analysis_results: dict[str, Any] = field(default_factory=dict)
    classification: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    step_results: list[StepResult] = field(default_factory=list)

    def artifact_map(self) -> dict[str, str | None]:
        return {
            "input_path": self.input_path,
            "volume_path": self.volume_path,
            "preprocessed_path": self.preprocessed_path,
            "skull_stripped_path": self.skull_stripped_path,
            "segmentation_path": self.segmentation_path,
            "registered_path": self.registered_path,
        }

    def update_from_result(self, result: StepResult) -> None:
        self.step_results.append(result)
        for key, value in result.outputs.items():
            if hasattr(self, key) and value is not None and key not in {"analysis_results", "classification", "metadata"}:
                setattr(self, key, value)
            elif key == "analysis_results" and isinstance(value, dict):
                self.analysis_results.update(value)
            elif key == "classification" and isinstance(value, dict):
                self.classification.update(value)
            elif key == "metadata" and isinstance(value, dict):
                self.metadata.update(value)

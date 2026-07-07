from __future__ import annotations

import uuid
from dataclasses import dataclass

from mri_agent.agent.executor import WorkflowExecutor
from mri_agent.agent.planner import WorkflowPlanner
from mri_agent.config import AgentConfig
from mri_agent.schemas import WorkflowPlan, WorkflowState
from mri_agent.tools.registry import ToolRegistry, build_default_registry


@dataclass
class AgentRunResult:
    session_id: str
    plan: WorkflowPlan
    state: WorkflowState

    @property
    def success(self) -> bool:
        return bool(self.state.step_results) and self.state.step_results[-1].success

    @property
    def report_path(self) -> str | None:
        return self.state.metadata.get("report_path")


class MRIWorkflowAgent:
    """LLM-based agent that plans and executes multi-step MRI imaging workflows."""

    def __init__(self, config: AgentConfig | None = None, registry: ToolRegistry | None = None) -> None:
        self.config = config or AgentConfig()
        self.config.ensure_dirs()
        self.registry = registry or build_default_registry()
        self.planner = WorkflowPlanner(self.registry, self.config)
        self.executor = WorkflowExecutor(self.registry, self.config)

    def run(self, goal: str, input_path: str | None = None, session_id: str | None = None) -> AgentRunResult:
        session_id = session_id or uuid.uuid4().hex[:12]
        state = WorkflowState(session_id=session_id, input_path=input_path)

        print(f"\n=== MRI Workflow Agent — session {session_id} ===")
        print(f"Goal: {goal}\n")

        print("Planning workflow...")
        plan = self.planner.plan(goal, input_path)
        self._print_plan(plan)

        print("\nExecuting workflow...")
        state = self.executor.execute(plan, state)

        print("\n=== Workflow complete ===")
        if state.metadata.get("report_path"):
            print(f"Report: {state.metadata['report_path']}")

        return AgentRunResult(session_id=session_id, plan=plan, state=state)

    def _print_plan(self, plan: WorkflowPlan) -> None:
        print(f"Rationale: {plan.rationale}")
        for step in plan.steps:
            deps = f" (depends on {step.depends_on})" if step.depends_on else ""
            print(f"  {step.step_id}. {step.tool_name}: {step.description}{deps}")

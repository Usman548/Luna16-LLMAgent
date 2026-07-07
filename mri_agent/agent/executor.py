from __future__ import annotations

from mri_agent.config import AgentConfig
from mri_agent.schemas import StepResult, WorkflowPlan, WorkflowState
from mri_agent.tools.registry import ToolRegistry


class WorkflowExecutor:
    """Executes planned MRI workflow steps sequentially with state tracking."""

    def __init__(self, registry: ToolRegistry, config: AgentConfig) -> None:
        self.registry = registry
        self.config = config

    def execute(self, plan: WorkflowPlan, state: WorkflowState) -> WorkflowState:
        completed: set[int] = set()

        for step in plan.steps[: self.config.max_execution_steps]:
            if step.depends_on and not all(dep in completed for dep in step.depends_on):
                result = StepResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    success=False,
                    message=f"Unmet dependencies: {step.depends_on}",
                )
                state.update_from_result(result)
                break

            params = dict(step.parameters)
            params["_step_id"] = step.step_id

            try:
                result = self.registry.execute(step.tool_name, state, self.config, params)
            except Exception as exc:
                result = StepResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    success=False,
                    message=f"Execution error: {exc}",
                )

            state.update_from_result(result)
            print(f"  [{'OK' if result.success else 'FAIL'}] Step {step.step_id}: {step.tool_name} — {result.message}")

            if result.success:
                completed.add(step.step_id)
            else:
                break

        return state

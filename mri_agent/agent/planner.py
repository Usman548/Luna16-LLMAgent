from __future__ import annotations

import json
import re

from mri_agent.config import AgentConfig
from mri_agent.schemas import WorkflowPlan, WorkflowStep
from mri_agent.tools.registry import ToolRegistry


SYSTEM_PROMPT = """You are an expert MRI imaging workflow planner.
Given a user goal, produce a JSON workflow plan that chains available tools in a logical order.

Rules:
- Use ONLY tools from the provided catalog
- Each step must have: step_id (1-based int), tool_name, description, parameters (dict), depends_on (list of step_ids)
- Typical pipelines: load -> preprocess -> skull_strip -> (segmentation and/or registration) -> analysis/classification -> report
- Keep plans between 3 and 10 steps
- Return ONLY valid JSON matching this schema:
{
  "goal": "...",
  "rationale": "...",
  "steps": [
    {"step_id": 1, "tool_name": "...", "description": "...", "parameters": {}, "depends_on": []}
  ]
}
"""


class WorkflowPlanner:
    """Plans multi-step MRI workflows using an LLM or rule-based fallback."""

    def __init__(self, registry: ToolRegistry, config: AgentConfig) -> None:
        self.registry = registry
        self.config = config

    def plan(self, goal: str, input_path: str | None = None) -> WorkflowPlan:
        if self.config.use_llm and self.config.llm_api_key:
            try:
                return self._plan_with_llm(goal, input_path)
            except Exception as exc:
                print(f"[planner] LLM planning failed ({exc}); using rule-based fallback.")

        return self._plan_with_rules(goal, input_path)

    def _plan_with_llm(self, goal: str, input_path: str | None) -> WorkflowPlan:
        from openai import OpenAI

        client = OpenAI(api_key=self.config.llm_api_key, base_url=self.config.llm_base_url)
        catalog = json.dumps(self.registry.catalog_for_llm(), indent=2)

        user_message = f"Goal: {goal}\n"
        if input_path:
            user_message += f"Input MRI path: {input_path}\n"
        user_message += f"\nAvailable tools:\n{catalog}"

        last_error: Exception | None = None
        for attempt in range(self.config.max_planning_retries):
            response = client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message if attempt == 0 else f"Fix JSON. Error: {last_error}"},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
            try:
                payload = json.loads(content)
                plan = WorkflowPlan.from_dict(payload)
                self._validate_plan(plan)
                return plan
            except Exception as exc:
                last_error = exc

        raise RuntimeError(f"Failed to produce valid plan after {self.config.max_planning_retries} attempts: {last_error}")

    def _validate_plan(self, plan: WorkflowPlan) -> None:
        known = set(self.registry.names())
        for step in plan.steps:
            if step.tool_name not in known:
                raise ValueError(f"Unknown tool in plan: {step.tool_name}")

    def _plan_with_rules(self, goal: str, input_path: str | None) -> WorkflowPlan:
        goal_lower = goal.lower()
        steps: list[WorkflowStep] = []
        step_id = 1

        load_params: dict = {}
        if input_path:
            load_params["input_path"] = input_path

        steps.append(
            WorkflowStep(
                step_id=step_id,
                tool_name="load_volume",
                description="Load MRI volume from file or synthetic demo",
                parameters=load_params,
            )
        )
        step_id += 1

        steps.append(
            WorkflowStep(
                step_id=step_id,
                tool_name="preprocess_volume",
                description="Normalize and resample volume",
                parameters={"target_shape": [96, 96, 96]},
                depends_on=[1],
            )
        )
        step_id += 1

        steps.append(
            WorkflowStep(
                step_id=step_id,
                tool_name="skull_strip",
                description="Remove non-brain tissue",
                depends_on=[2],
            )
        )
        step_id += 1

        if any(kw in goal_lower for kw in ("segment", "tumor", "lesion", "mask")):
            steps.append(
                WorkflowStep(
                    step_id=step_id,
                    tool_name="run_segmentation",
                    description="Segment brain tissue and lesions",
                    depends_on=[3],
                )
            )
            seg_step = step_id
            step_id += 1
            steps.append(
                WorkflowStep(
                    step_id=step_id,
                    tool_name="analyze_segmentation",
                    description="Compute volumetric metrics",
                    depends_on=[seg_step],
                )
            )
            step_id += 1

        if any(kw in goal_lower for kw in ("register", "align", "template", "mni")):
            steps.append(
                WorkflowStep(
                    step_id=step_id,
                    tool_name="register_to_template",
                    description="Register to standard template",
                    depends_on=[3],
                )
            )
            step_id += 1

        if any(kw in goal_lower for kw in ("classify", "diagnos", "detect", "screen", "pathology")):
            steps.append(
                WorkflowStep(
                    step_id=step_id,
                    tool_name="classify_volume",
                    description="Run deep learning volume classifier",
                    depends_on=[3],
                )
            )
            step_id += 1
        elif not any(s.tool_name == "classify_volume" for s in steps):
            steps.append(
                WorkflowStep(
                    step_id=step_id,
                    tool_name="classify_volume",
                    description="Screen volume with CNN classifier",
                    depends_on=[3],
                )
            )
            step_id += 1

        steps.append(
            WorkflowStep(
                step_id=step_id,
                tool_name="generate_report",
                description="Generate structured workflow report",
                depends_on=[s.step_id for s in steps],
            )
        )

        rationale = "Rule-based plan selected tools matching keywords in the goal."
        if re.search(r"full|complete|end.to.end|pipeline", goal_lower):
            rationale = "Full MRI analysis pipeline: load, preprocess, skull strip, segment, classify, report."

        return WorkflowPlan(goal=goal, rationale=rationale, steps=steps)

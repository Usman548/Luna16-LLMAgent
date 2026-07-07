"""Smoke tests for the MRI workflow agent."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mri_agent.agent.agent import MRIWorkflowAgent
from mri_agent.config import AgentConfig
from mri_agent.tools.registry import build_default_registry


class AgentTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        root = Path(self._tmpdir.name)
        config = AgentConfig(
            use_llm=False,
            device="cpu",
            output_dir=root / "outputs",
            model_dir=root / "checkpoints",
        )
        config.ensure_dirs()
        self.agent = MRIWorkflowAgent(config=config, registry=build_default_registry())

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_registry_has_expected_tools(self) -> None:
        names = build_default_registry().names()
        self.assertIn("load_volume", names)
        self.assertIn("run_segmentation", names)
        self.assertIn("classify_volume", names)
        self.assertIn("generate_report", names)

    def test_full_workflow_runs(self) -> None:
        result = self.agent.run(
            goal="Segment brain lesions and classify pathology",
            session_id="test-session",
        )
        self.assertTrue(result.success)
        self.assertIsNotNone(result.report_path)
        self.assertTrue(Path(result.report_path).exists())

    def test_rule_planner_includes_segmentation(self) -> None:
        plan = self.agent.planner.plan("Segment tumor and generate report")
        self.assertIn("run_segmentation", plan.tool_names())
        self.assertIn("generate_report", plan.tool_names())


if __name__ == "__main__":
    unittest.main()

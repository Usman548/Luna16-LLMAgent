#!/usr/bin/env python3
"""CLI entry point (also exposed as `mri-agent` console script)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mri_agent.agent.agent import MRIWorkflowAgent
from mri_agent.config import AgentConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-based agent for planning and executing multi-step MRI imaging workflows.",
    )
    parser.add_argument(
        "goal",
        nargs="?",
        default="Run a full brain MRI analysis pipeline with segmentation and classification",
        help="Natural language description of the desired MRI workflow",
    )
    parser.add_argument("--input", "-i", dest="input_path", help="Path to input NIfTI (.nii/.nii.gz)")
    parser.add_argument("--no-llm", action="store_true", help="Use rule-based planner instead of LLM")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="PyTorch device for DL models")
    parser.add_argument("--output-dir", type=str, help="Directory for workflow outputs")
    parser.add_argument("--json", action="store_true", help="Print result summary as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = AgentConfig(device=args.device, use_llm=not args.no_llm)
    if args.output_dir:
        config.output_dir = Path(args.output_dir)

    agent = MRIWorkflowAgent(config=config)
    result = agent.run(goal=args.goal, input_path=args.input_path)

    if args.json:
        summary = {
            "session_id": result.session_id,
            "success": result.success,
            "plan": result.plan.to_dict(),
            "classification": result.state.classification,
            "analysis": result.state.analysis_results,
            "report_path": result.report_path,
            "artifacts": result.state.artifact_map(),
        }
        print(json.dumps(summary, indent=2))

    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
